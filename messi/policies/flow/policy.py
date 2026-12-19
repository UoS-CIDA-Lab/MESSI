"""Flow policy v0: a stateful layer over the rule policy.

The rule policy still decides every on-ball action, restart, goalkeeper action, chase and press. The
flow layer replaces, in open play:

* the attacking team's free off-ball movement (rule role shape) with a
  space-seeking choice among candidate spots around each player's lane, held for a while in memory;
* the defending team's shape / cover (and marking) movement with a compact zonal block;
* the carrier's immediate release after an unpressed reception with a short settle (dribble touches).

Memory (State.policy_memory, team frame of each player):
  player_float[:, 0:2]  committed spot
  player_int[:, 0]      commit expiry tick
  player_int[:, 1]      mode of the commitment (1 attack, 2 defend)
  player_int[:, 2]      settle expiry tick
  player_int[:, 3]      possessor at the previous frame (0/1)
  player_int[:, 4]      tracked a rule target at the previous frame (0/1)
  player_float[:, 2:4]  that rule target (team frame)
  player_float[:, 4:6]  smoothed flow movement spot; player_int[:, 5] = 1 when it is valid
  player_int[:, 6]      the rule move role this frame (analysis only)
  team_float[t, 0]      held line ball x of world team t in its frame (line_retreat_mps); team_int[t, 7] valid
  player_float[:, 6:8]  lane base the committed attacking spot was chosen against (commit_follows_base)
  team_int[t, 0]        depth run expiry tick of world team t
  team_int[t, 1]        depth runner index + 1 (0: none)
  team_int[t, 2]        next tick a run may start
  team_int[t, 3:6]      on-ball overrides so far (runner pass, escape pass, risky-pass swap; diagnostics)
  team_int[t, 6]        protected-dribble frames so far (diagnostics)
"""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from messi.core.action import INTENT_CONTROL, INTENT_MOVE, INTENT_PASS, INTENT_SHOOT, IntentAction
from messi.core.action_mapping import linf_radial_decode, linf_radial_encode
from messi.core.constants import RK_NONE
from messi.core.state import PolicyMemory, empty_policy_memory
from messi.core.timebase import DEFAULT_TIMEBASE
from messi.policies.flow.config import DEFAULT_FLOW_POLICY_CONFIG, SPACE_OFFSETS, FlowPolicyConfig
from messi.policies.flow.onball import REASON_ESCAPE, REASON_RISKY, REASON_RUNNER, apply_onball, onball_choice
from messi.policies.flow.engine.rule_based import MOVE_ROLE_NAMES, observe_policy, rule_policy_with_diagnostics
from messi.policies.flow.engine.rule_config import _normalize_rule_tactical_plan

_ROLE = {name: index for index, name in enumerate(MOVE_ROLE_NAMES)}
# Box and through runs stay with the rule policy (timed with its pass choice).
_ATTACK_FREE_ROLES = (_ROLE["shape"],)
_DEFEND_ZONAL_ROLES = (_ROLE["shape"],)
_HALF_LENGTH = 52.5
_HALF_WIDTH = 34.0
_MODE_ATTACK = 1
_MODE_DEFEND = 2
_CONTROL_DT = float(DEFAULT_TIMEBASE.control_dt)
# Rule movement roles never paced by the flow schedule: duels and the ball.
_RULE_UNPACED_ROLES = ("chase_due", "concede", "goal_side_press", "jockey", "retry_press", "contain",
                       "carrier_rush", "mouth_assigned", "goalkeeper", "possessor")


def _smoothstep(x):
    x = jnp.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def budget_reserve(stamina_long, control_tick, config):
    """[0, 1] reserve against the long-stamina match schedule (1 at or above it, 0 one band below), smoothed."""

    elapsed = jnp.asarray(control_tick, jnp.float32) * jnp.float32(_CONTROL_DT)
    schedule = 1.0 - (1.0 - config.budget_end_long) * jnp.clip(elapsed / config.budget_match_s, 0.0, 1.0)
    ratio = jnp.asarray(stamina_long, jnp.float32) / jnp.maximum(schedule, 1.0e-3)
    return _smoothstep((ratio - (1.0 - config.budget_band)) / config.budget_band)


def _in(values, codes):
    out = jnp.zeros(values.shape, jnp.bool_)
    for code in codes:
        out = out | (values == code)
    return out


def _position_value(xy):
    """Static value of a spot in the attacking team frame: rises toward the opponent goal and its centre."""

    x, y = xy[..., 0], xy[..., 1]
    progress = jnp.square((x + _HALF_LENGTH) / (2.0 * _HALF_LENGTH))
    zone = jnp.exp(-(jnp.square(x - 40.0) / 200.0 + jnp.square(y) / 150.0))
    return progress + 0.5 * zone


def _segment_distance(start, end, point):
    """Distance from point(s) to the segment start->end; shapes broadcast over the last axis (2)."""

    seg = end - start
    length_sq = jnp.maximum(jnp.sum(seg * seg, axis=-1, keepdims=True), 1.0e-6)
    t = jnp.clip(jnp.sum((point - start) * seg, axis=-1, keepdims=True) / length_sq, 0.0, 1.0)
    closest = start + t * seg
    return jnp.sqrt(jnp.sum(jnp.square(point - closest), axis=-1) + 1.0e-9)


_SHIELD_ANGLES = np.deg2rad(np.arange(-150.0, 181.0, 30.0)).astype(np.float32)        # 12 around the goal direction


def _shield_dribble(scene, position, others, opponent, possessor, intent, force, move, nearest_opponent, max_speed,
                    config):
    """Protected dribble touch for pressed dribbling carriers; returns (force, move, shielding)."""

    goal = jnp.asarray((_HALF_LENGTH, 0.0), jnp.float32) - position
    goal = goal / jnp.sqrt(jnp.sum(goal * goal, -1, keepdims=True) + 1e-9)
    cos, sin = jnp.cos(_SHIELD_ANGLES), jnp.sin(_SHIELD_ANGLES)
    turned = jnp.stack((goal[:, None, 0] * cos - goal[:, None, 1] * sin,
                        goal[:, None, 0] * sin + goal[:, None, 1] * cos), -1)            # [N,12,2]
    touch = linf_radial_decode(force)
    candidates = jnp.concatenate((turned, touch.direction[:, None, :]), axis=1)        # [N,13,2] (last: the rule's)
    point = position[:, None, :] + config.shield_lead_m * candidates
    opp_future = others + config.shield_opp_lead_s * scene.relative_velocity             # observer frame, approx.
    opp_gap = jnp.sqrt(jnp.sum(jnp.square(point[:, :, None, :] - opp_future[:, None, :, :]), -1) + 1e-9)
    margin = jnp.min(jnp.where(opponent[:, None, :], opp_gap, jnp.inf), axis=-1) - config.shield_lead_m
    safety = jnp.clip(margin / config.shield_safety_scale_m, -1.0, 1.0)
    inside = ((jnp.abs(point[..., 0]) < _HALF_LENGTH - 1.0) & (jnp.abs(point[..., 1]) < _HALF_WIDTH - 1.0))
    progress = jnp.sum(candidates * goal[:, None, :], -1)
    score = config.shield_progress_weight * progress + safety - 4.0 * (~inside)
    allowed = jnp.concatenate((jnp.asarray(np.abs(_SHIELD_ANGLES) <= np.deg2rad(config.shield_max_angle_deg) + 1e-6),
                               jnp.ones((1,), jnp.bool_)))
    score = jnp.where(allowed[None, :], score, -jnp.inf)
    best = jnp.argmax(score, axis=-1)
    direction = jnp.take_along_axis(candidates, best[:, None, None], axis=1)[:, 0]
    shielding = (possessor & (intent == INTENT_CONTROL) & (nearest_opponent < config.shield_pressure_m)
                 & (jnp.abs(position[:, 0]) < _HALF_LENGTH - 4.0) & (jnp.abs(position[:, 1]) < _HALF_WIDTH - 2.0)
                 & (position[:, 0] < config.shield_max_x))
    force = jnp.where(shielding[:, None], linf_radial_encode(direction, touch.power), force)
    carrier_move = linf_radial_decode(move)
    power = carrier_move.power
    if config.shield_speed_mps is not None:
        power = jnp.minimum(power, config.shield_speed_mps / jnp.maximum(max_speed, 1e-3))
    move = jnp.where(shielding[:, None], linf_radial_encode(direction, power), move)
    return force, move, shielding


def flow_policy(state, roster, tactical_plan, key, *, flow_team=None,
                config: FlowPolicyConfig = DEFAULT_FLOW_POLICY_CONFIG):
    """Return (IntentAction, PolicyMemory) for every player.

    flow_team: None (both teams play the flow layer), or a team index (0/1, traced allowed) whose players
    play it; the other team plays the plain rule policy with its tactical plan.
    """

    memory = state.policy_memory
    if memory is None:
        memory = empty_policy_memory(state.players.position.shape[0])
    observation = observe_policy(state, roster, config=config.rule)
    flow_rule = (replace(config.rule, possessor_control_contact_extension_enabled=True)
                 if config.carrier_contact_control else config.rule)
    rule_action, diagnostics = rule_policy_with_diagnostics(
        observation, config=flow_rule, tactical_plan=tactical_plan, key=key
    )
    if config.carrier_contact_control and flow_team is not None:
        # the other team plays the plain rule policy
        plain_action, plain_diagnostics = rule_policy_with_diagnostics(
            observation, config=config.rule, tactical_plan=tactical_plan, key=key
        )
        mine = roster.team_id == jnp.asarray(flow_team, jnp.int32)
        count_ = mine.shape[0]

        def pick(a, b):
            if a.ndim >= 1 and a.shape[0] == count_:
                return jnp.where(mine.reshape((count_,) + (1,) * (a.ndim - 1)), a, b)
            return a

        rule_action = jax.tree.map(pick, rule_action, plain_action)
        diagnostics = jax.tree.map(pick, diagnostics, plain_diagnostics)
    scene = observation.scene
    count = scene.valid.shape[0]
    indices = jnp.arange(count, dtype=jnp.int32)
    tick = state.control_tick.astype(jnp.int32)
    team = roster.team_id
    is_goalkeeper = observation.is_goalkeeper
    position = scene.position_team                       # [N,2], each player's own team frame
    ball = scene.ball_position_team                      # [N,2]
    open_play = scene.ball_live & (observation.restart_kind == RK_NONE)
    if flow_team is not None:
        open_play = open_play & (team == jnp.asarray(flow_team, jnp.int32))

    # Team in possession: the recorded owner, else the team of the last touch while the ball is live.
    last_actor = observation.last_contact_actor
    last_valid = (last_actor >= 0) & (last_actor < count)
    last_team = jnp.where(last_valid, team[jnp.clip(last_actor, 0, count - 1)], -1)
    owner_team = observation.possession_team
    attacking_team = jnp.where(owner_team >= 0, owner_team, last_team)
    attacking = team == attacking_team
    defending = (attacking_team >= 0) & (~attacking)

    # Everyone's positions in each observer's frame: [N(observer), N(other), 2].
    others = position[:, None, :] + scene.relative_position
    opponent = scene.opponent & scene.valid[None, :]
    teammate = scene.teammate & scene.valid[None, :]

    # Offside line per observer: second-last opponent x, never behind the ball or the halfway line.
    opponent_x = jnp.where(opponent, others[..., 0], -jnp.inf)
    second_last = jax.lax.top_k(opponent_x, 2)[0][:, 1]
    offside_line = jnp.maximum(jnp.maximum(second_last, ball[:, 0]), 0.0) - config.offside_margin_m

    move_power_rule = linf_radial_decode(rule_action.move).power
    max_speed = observation.max_speed
    speed_cap = jnp.minimum(scene.speed_limit_fraction, 1.0)

    # ------------------------------------------------------------------ attacking off-ball spots
    anchor = observation.formation_anchor
    team_float = memory.team_float
    team_int_line = memory.team_int[:, 7]
    line_ball_x = ball[:, 0]
    if config.line_retreat_mps is not None:
        member_t = jnp.stack([jnp.argmax(team == t) for t in (0, 1)])
        ball_x_t = ball[member_t, 0]
        hold_t = jnp.stack([attacking_team == t for t in (0, 1)]) & jnp.any(open_play)
        held_t = jnp.where(hold_t & (team_int_line == 1),
                           jnp.maximum(ball_x_t, team_float[:, 0] - config.line_retreat_mps * _CONTROL_DT), ball_x_t)
        team_float = team_float.at[:, 0].set(held_t)
        team_int_line = hold_t.astype(jnp.int32)
        line_ball_x = held_t[jnp.clip(team, 0, 1)]
    base = jnp.stack(
        (
            line_ball_x * config.attack_follow_ball
            + (anchor[:, 0] - config.attack_reference_x) * config.attack_depth_scale,
            anchor[:, 1] * config.attack_width_scale + ball[:, 1] * config.attack_ball_y_follow,
        ),
        axis=-1,
    )
    offsets = jnp.asarray(SPACE_OFFSETS, jnp.float32)                       # [K,2]
    candidates = jnp.concatenate((base[:, None, :] + offsets[None], position[:, None, :]), axis=1)  # [N,K+1,2]
    candidates = jnp.stack(
        (
            jnp.minimum(jnp.clip(candidates[..., 0], -_HALF_LENGTH + 3.0, _HALF_LENGTH - 3.0),
                        offside_line[:, None]),
            jnp.clip(candidates[..., 1], -_HALF_WIDTH + 2.0, _HALF_WIDTH - 2.0),
        ),
        axis=-1,
    )
    own_time = jnp.sqrt(jnp.sum(jnp.square(candidates - position[:, None, :]), -1) + 1e-6) / (
        config.own_speed_fraction * max_speed[:, None]
    )
    opp_gap = candidates[:, :, None, :] - others[:, None, :, :]              # [N,K,N,2]
    opp_distance = jnp.sqrt(jnp.sum(opp_gap * opp_gap, -1) + 1e-6)
    opp_time = jnp.min(
        jnp.where(opponent[:, None, :], opp_distance / config.opponent_speed_mps + config.opponent_reaction_s,
                  jnp.inf),
        axis=-1,
    )
    openness = jnp.clip((opp_time - own_time) / 1.5, -1.0, 1.0)
    lane_distance = jnp.min(
        jnp.where(
            opponent[:, None, :],
            _segment_distance(ball[:, None, None, :], candidates[:, :, None, :], others[:, None, :, :]),
            jnp.inf,
        ),
        axis=-1,
    )
    lane = jnp.clip((lane_distance - 1.0) / 4.0, 0.0, 1.0)
    value = _position_value(candidates)
    committed_spot = memory.player_float[:, 0:2]
    committed = (memory.player_int[:, 0] > tick) & (memory.player_int[:, 1] == _MODE_ATTACK)
    mate_spot = jnp.where(committed[None, :, None], committed_spot[None, :, :] - position[None, :, :] + others,
                          others)  # teammates' committed spots in the observer frame (same team: same frame)
    mate_gap = jnp.sqrt(jnp.sum(jnp.square(candidates[:, :, None, :] - mate_spot[:, None, :, :]), -1) + 1e-6)
    crowd = jnp.sum(
        jnp.where(teammate[:, None, :], jnp.square(jnp.clip(1.0 - mate_gap / config.spacing_radius_m, 0.0, 1.0)),
                  0.0),
        axis=-1,
    )
    ball_gap = jnp.sqrt(jnp.sum(jnp.square(candidates - ball[:, None, :]), -1) + 1e-6)
    ball_crowd = jnp.clip(1.0 - ball_gap / config.ball_crowd_m, 0.0, 1.0)
    move_cost = jnp.sqrt(jnp.sum(jnp.square(candidates - position[:, None, :]), -1) + 1e-6) / config.move_cost_m
    lane_prior = jnp.abs(candidates[..., 1] - anchor[:, None, 1]) / config.lane_prior_m
    score = (
        config.weight_open * openness + config.weight_lane * lane + config.weight_value * value
        - config.weight_spacing * crowd - config.weight_ball_crowd * ball_crowd
        - config.weight_move * move_cost - config.weight_lane_prior * lane_prior
    )
    if config.weight_behind_base > 0.0:
        behind = jnp.maximum(base[:, None, 0] - candidates[..., 0], 0.0) / config.behind_base_m
        score = score - config.weight_behind_base * behind
    best = jnp.argmax(score, axis=-1)
    chosen = jnp.take_along_axis(candidates, best[:, None, None], axis=1)[:, 0, :]

    attack_free = (
        jnp.bool_(config.attack_spaces) & open_play & attacking & (~is_goalkeeper) & (~scene.possessor) & scene.valid
        & (rule_action.intent == INTENT_MOVE) & _in(diagnostics.move_role, _ATTACK_FREE_ROLES)
    )
    keep = attack_free & committed
    held_spot = committed_spot
    if config.commit_follows_base:
        held_spot = committed_spot + (base - memory.player_float[:, 6:8])
        held_spot = jnp.stack((jnp.clip(held_spot[:, 0], -_HALF_LENGTH + 3.0, _HALF_LENGTH - 3.0),
                               jnp.clip(held_spot[:, 1], -_HALF_WIDTH + 2.0, _HALF_WIDTH - 2.0)), axis=-1)
    attack_spot = jnp.where(keep[:, None], held_spot, chosen)
    # a held spot that has become offside moves back onto the line
    attack_spot = attack_spot.at[:, 0].set(jnp.minimum(attack_spot[:, 0], offside_line))
    new_commit = attack_free & (~keep)
    expiry = tick + config.commit_ticks + (indices * 3) % 8

    # ------------------------------------------------------------------ depth holder and timed runs
    reserve = budget_reserve(scene.stamina_long, tick, config)
    team_int = memory.team_int
    run_expiry_t, runner_t, next_run_t = team_int[:, 0], team_int[:, 1] - 1, team_int[:, 2]
    team_index = jnp.clip(team, 0, 1)
    depth_roles = _ATTACK_FREE_ROLES + ((_ROLE["through_runner"],) if config.depth_takes_rule_runs else ())
    depth_pool = (
        jnp.bool_(config.attack_spaces) & open_play & attacking & (~is_goalkeeper) & (~scene.possessor)
        & scene.valid & (rule_action.intent == INTENT_MOVE) & _in(diagnostics.move_role, depth_roles)
    )
    eligible = depth_pool & (anchor[:, 0] >= config.depth_min_anchor_x) & jnp.bool_(config.depth_runner)
    holder_key = jnp.where(eligible, anchor[:, 0] - 1.0e-3 * indices, -jnp.inf)
    holder_t = jnp.stack([jnp.argmax(jnp.where(team == t, holder_key, -jnp.inf)) for t in (0, 1)])
    has_holder_t = jnp.stack([jnp.any(eligible & (team == t)) for t in (0, 1)])
    run_active_t = (run_expiry_t > tick) & (runner_t >= 0)
    runner_i = run_active_t[team_index] & (runner_t[team_index] == indices) & depth_pool
    holder_i = has_holder_t[team_index] & (holder_t[team_index] == indices) & (~runner_i)
    # trigger: a team-mate on the ball with room, the ball not deep in our half, the holder near the line,
    # fresh enough, no run in progress and off cooldown
    possessor_index = jnp.argmax(scene.possessor)
    carrier_room = jnp.sqrt(jnp.min(jnp.where(opponent[possessor_index], scene.distance_squared[possessor_index],
                                              jnp.inf)))
    carrier_team = jnp.where(jnp.any(scene.possessor), team[possessor_index], -1)
    line_gap = offside_line - position[:, 0]
    start_i = (
        holder_i & (carrier_team == team) & (carrier_room > config.run_carrier_space_m)
        & (ball[:, 0] >= config.run_min_ball_x) & (line_gap <= config.run_max_line_gap_m)
        & (scene.stamina_short >= config.run_min_short) & (reserve >= config.run_min_budget)
        & (~run_active_t[team_index]) & (tick >= next_run_t[team_index])
    )
    start_t = jnp.stack([jnp.any(start_i & (team == t)) for t in (0, 1)])
    run_expiry_t = jnp.where(start_t, tick + config.run_ticks, run_expiry_t)
    runner_t = jnp.where(start_t, holder_t, runner_t)
    next_run_t = jnp.where(start_t, tick + config.run_ticks + config.run_cooldown_ticks, next_run_t)
    runner_i = runner_i | start_i
    holder_i = holder_i & (~start_i)
    # a run ends when the team loses the ball
    lost_t = jnp.stack([(attacking_team >= 0) & (attacking_team != t) for t in (0, 1)])
    run_expiry_t = jnp.where(lost_t, 0, run_expiry_t)
    runner_i = runner_i & (~lost_t[team_index])
    line_spot = jnp.stack((offside_line, base[:, 1]), axis=-1)
    run_spot = jnp.stack(
        (jnp.minimum(offside_line + config.offside_margin_m + config.run_depth_m, _HALF_LENGTH - 4.0),
         base[:, 1] * config.run_y_scale), axis=-1)
    attack_spot = jnp.where(holder_i[:, None], line_spot, jnp.where(runner_i[:, None], run_spot, attack_spot))
    team_int = team_int.at[:, 0].set(run_expiry_t).at[:, 1].set(runner_t + 1).at[:, 2].set(next_run_t)
    attack_free = attack_free | holder_i | runner_i

    # ------------------------------------------------------------------ defending zonal block
    behind_ball = config.block_line_behind_ball_m
    if config.block_line_plan_behind_ball_m is not None:
        plans = _normalize_rule_tactical_plan(tactical_plan)
        behind_ball = jnp.asarray(config.block_line_plan_behind_ball_m, jnp.float32)[plans[team]]
    line_x = jnp.clip(ball[:, 0] - behind_ball, config.block_line_min_x,
                      config.block_line_max_x)
    outfield = scene.valid & (~is_goalkeeper)
    same_team = team[:, None] == team[None, :]
    team_outfield = same_team & outfield[None, :]
    anchor_min = jnp.min(jnp.where(team_outfield, anchor[None, :, 0], jnp.inf), axis=-1)
    anchor_max = jnp.max(jnp.where(team_outfield, anchor[None, :, 0], -jnp.inf), axis=-1)
    depth_scale = config.block_depth_m / jnp.maximum(anchor_max - anchor_min, 1.0)
    block_spot = jnp.stack(
        (
            line_x + (anchor[:, 0] - anchor_min) * depth_scale,
            jnp.clip(anchor[:, 1] * config.block_width_scale + ball[:, 1] * config.block_ball_y_follow,
                     -_HALF_WIDTH + 2.0, _HALF_WIDTH - 2.0),
        ),
        axis=-1,
    )
    zonal_roles = (_DEFEND_ZONAL_ROLES + ((_ROLE["marking"],) if config.zonal_replaces_marking else ())
                   + ((_ROLE["cover"],) if config.zonal_replaces_cover else ()))
    defend_zonal = (
        jnp.bool_(config.zonal_roles) & open_play & defending & (~is_goalkeeper) & scene.valid
        & (rule_action.intent == INTENT_MOVE) & _in(diagnostics.move_role, zonal_roles)
    )

    # ------------------------------------------------------------------ movement toward the spots
    spot = jnp.where(attack_free[:, None], attack_spot, block_spot)
    smooth_valid = (memory.player_int[:, 5] == 1) & (~runner_i)       # a run starts at once
    spot = jnp.where(smooth_valid[:, None],
                     memory.player_float[:, 4:6] + config.spot_smoothing * (spot - memory.player_float[:, 4:6]), spot)
    arrive = jnp.where(attack_free, config.arrive_s, config.defend_arrive_s)
    gap = spot - position
    distance = jnp.sqrt(jnp.sum(gap * gap, -1) + 1e-9)
    if config.pacing:
        speed_now = jnp.sqrt(jnp.sum(jnp.square(scene.velocity_team), -1) + 1e-9)
        urgent = (distance > config.sprint_distance_m) | runner_i
        desired = jnp.where(runner_i, max_speed, distance / arrive)
        cruise = jnp.float32(config.cruise_mps)
        if config.attack_cruise_mps is not None:
            cruise = jnp.where(attack_free & (gap[:, 0] > 0.0), jnp.float32(config.attack_cruise_mps), cruise)
        calm_cap = cruise * (config.budget_calm_floor + (1.0 - config.budget_calm_floor) * reserve)
        calm = jnp.clip(jnp.minimum(desired, calm_cap), speed_now - config.calm_decel_mps2 * _CONTROL_DT,
                        speed_now + config.calm_accel_mps2 * _CONTROL_DT)
        calm = jnp.where((distance < 0.4) & (speed_now < 1.0), 0.0, calm)
        power = jnp.where(urgent, desired, calm) / max_speed
        short_cap = config.short_pace_floor + (1.0 - config.short_pace_floor) * _smoothstep(
            (scene.stamina_short - config.short_pace_low) / (config.short_pace_high - config.short_pace_low))
        urgent_cap = jnp.minimum(
            short_cap, config.budget_urgent_floor + (1.0 - config.budget_urgent_floor) * reserve)
        power = jnp.clip(jnp.where(urgent, jnp.minimum(power, urgent_cap), power), 0.0, 1.0)
    else:
        power = jnp.clip(distance / (arrive * max_speed), 0.0, 1.0)
        power = jnp.where(distance > config.sprint_distance_m, power, jnp.minimum(power, config.jog_power))
        power = jnp.where(distance < 0.4, 0.0, power)
    power = jnp.minimum(power, speed_cap)
    flow_move = linf_radial_encode(gap, power)
    flow_moves = attack_free | defend_zonal
    move = jnp.where(flow_moves[:, None], flow_move, rule_action.move)
    track_on = jnp.zeros((count,), jnp.bool_)
    if config.track_roles:
        target = diagnostics.move_target
        track_on = (open_play & (~is_goalkeeper) & scene.valid & (~scene.possessor) & (~flow_moves)
                    & (rule_action.intent == INTENT_MOVE)
                    & _in(diagnostics.move_role, tuple(_ROLE[r] for r in config.track_roles)))
        previous = memory.player_float[:, 2:4]
        step = target - previous
        step_norm = jnp.sqrt(jnp.sum(step * step, -1) + 1e-9)
        target_velocity = jnp.where(((memory.player_int[:, 4] == 1) & (step_norm <= config.track_jump_m))[:, None],
                                    step / _CONTROL_DT, 0.0)
        tv_norm = jnp.sqrt(jnp.sum(target_velocity * target_velocity, -1) + 1e-9)
        target_velocity = target_velocity * jnp.minimum(1.0, 9.0 / tv_norm)[:, None]
        tv_norm = jnp.minimum(tv_norm, 9.0)
        track_gap = target - position
        track_distance = jnp.sqrt(jnp.sum(track_gap * track_gap, -1) + 1e-9)
        wanted = target_velocity + track_gap / config.track_tau_s
        wanted_speed = jnp.sqrt(jnp.sum(wanted * wanted, -1) + 1e-9)
        speed_now = jnp.sqrt(jnp.sum(jnp.square(scene.velocity_team), -1) + 1e-9)
        urgent_t = (track_distance > config.track_urgent_m) | (tv_norm > config.track_urgent_target_mps)
        calm_cap_t = config.track_cruise_mps * (config.budget_calm_floor + (1.0 - config.budget_calm_floor) * reserve)
        calm_t = jnp.clip(jnp.minimum(wanted_speed, calm_cap_t), speed_now - config.track_decel_mps2 * _CONTROL_DT,
                          speed_now + config.track_accel_mps2 * _CONTROL_DT)
        calm_t = jnp.where((track_distance < 0.4) & (tv_norm < 0.5) & (speed_now < 1.0), 0.0, calm_t)
        short_cap_t = config.short_pace_floor + (1.0 - config.short_pace_floor) * _smoothstep(
            (scene.stamina_short - config.short_pace_low) / (config.short_pace_high - config.short_pace_low))
        urgent_cap_t = jnp.minimum(
            short_cap_t, config.budget_urgent_floor + (1.0 - config.budget_urgent_floor) * reserve)
        power_t = jnp.where(urgent_t, jnp.minimum(wanted_speed / max_speed, urgent_cap_t), calm_t / max_speed)
        power_t = jnp.minimum(jnp.clip(power_t, 0.0, 1.0), speed_cap)
        move = jnp.where(track_on[:, None], linf_radial_encode(wanted, power_t), move)
    limit_groups = (
        (config.rule_limit_roles, config.rule_accel_limit_mps2,
         config.rule_decel_limit_mps2 if config.rule_accel_limit_mps2 is not None else None),
        (config.duel_limit_roles, config.duel_accel_limit_mps2, config.duel_decel_limit_mps2),
        (config.run_limit_roles, config.run_accel_limit_mps2, config.run_decel_limit_mps2),
    )
    limit_groups = tuple(g for g in limit_groups if g[0] and (g[1] is not None or g[2] is not None))
    if limit_groups:
        rule_moved = (open_play & (~is_goalkeeper) & (~scene.possessor) & (~flow_moves) & (~track_on)
                      & (rule_action.intent == INTENT_MOVE))
        now = jnp.sqrt(jnp.sum(jnp.square(scene.velocity_team), -1) + 1e-9)
        current = linf_radial_decode(move)
        requested = current.power * max_speed
        if config.limit_deadband_mps > 0.0:
            requested = jnp.where(jnp.abs(requested - now) < config.limit_deadband_mps,
                                  jnp.minimum(now, max_speed), requested)
        upper = jnp.full((count,), jnp.inf, jnp.float32)
        lower = jnp.full((count,), -jnp.inf, jnp.float32)
        limited = jnp.zeros((count,), jnp.bool_)
        for roles, accel, decel in limit_groups:
            member = rule_moved & _in(diagnostics.move_role, tuple(_ROLE[r] for r in roles))
            limited = limited | member
            if accel is not None:
                upper = jnp.where(member, now + accel * _CONTROL_DT, upper)
            if decel is not None:
                lower = jnp.where(member, now - decel * _CONTROL_DT, lower)
        wanted_mps = jnp.clip(requested, lower, upper)
        move = jnp.where(limited[:, None],
                         linf_radial_encode(current.direction, jnp.clip(wanted_mps / max_speed, 0.0, 1.0)), move)
    if config.carrier_cruise_mps is not None or config.press_approach_mps is not None:
        nearest_opp = jnp.sqrt(jnp.min(jnp.where(opponent, scene.distance_squared, jnp.inf), axis=-1))
        ball_distance = jnp.sqrt(jnp.sum(jnp.square(scene.ball_relative_position), -1))
        cap_mps = jnp.full((count,), jnp.inf, jnp.float32)
        if config.carrier_cruise_mps is not None:
            free_carrier = open_play & scene.possessor & (~is_goalkeeper) & (nearest_opp > config.carrier_free_m)
            cap_mps = jnp.where(free_carrier, config.carrier_cruise_mps, cap_mps)
        if config.press_approach_mps is not None:
            pressers = _in(diagnostics.move_role, tuple(_ROLE[r] for r in (
                "chase_due", "goal_side_press", "jockey", "retry_press", "contain")))
            closing = (open_play & defending & (~is_goalkeeper) & pressers & (owner_team >= 0)
                       & (ball_distance < config.press_close_m))
            cap_mps = jnp.where(closing, config.press_approach_mps, cap_mps)
        current = linf_radial_decode(move)
        move = jnp.where(jnp.isfinite(cap_mps)[:, None],
                         linf_radial_encode(current.direction, jnp.minimum(current.power, cap_mps / max_speed)),
                         move)
    if config.pace_rule_moves:
        # the rest of the flow team's movement (not the ball, duels or the press) follows the schedule too
        rule_paced = (open_play & (~flow_moves) & (~is_goalkeeper) & (rule_action.intent == INTENT_MOVE)
                      & (~_in(diagnostics.move_role, tuple(_ROLE[r] for r in _RULE_UNPACED_ROLES))))
        rule_cap = config.rule_budget_floor + (1.0 - config.rule_budget_floor) * reserve
        rule_move = linf_radial_decode(rule_action.move)
        move = jnp.where(rule_paced[:, None],
                         linf_radial_encode(rule_move.direction, jnp.minimum(rule_move.power, rule_cap)), move)

    # ------------------------------------------------------------------ on-ball settle after a reception
    nearest_opponent = jnp.sqrt(jnp.min(jnp.where(opponent, scene.distance_squared, jnp.inf), axis=-1))
    possessor = scene.possessor & open_play & (~is_goalkeeper)
    new_possessor = possessor & (memory.player_int[:, 3] == 0)
    settle_expiry = jnp.where(
        new_possessor & (nearest_opponent > config.settle_space_m),
        tick + config.settle_ticks,
        jnp.where(possessor, memory.player_int[:, 2], 0),
    )
    control_available = diagnostics.availability[:, INTENT_CONTROL]
    settling = (
        possessor & (tick < settle_expiry) & (nearest_opponent > config.settle_release_pressure_m)
        & ((rule_action.intent == INTENT_PASS) | (rule_action.intent == INTENT_SHOOT))
        & (ball[:, 0] < 30.0) & control_available
    )
    settle_direction = jnp.where(
        (move_power_rule > 1e-3)[:, None], linf_radial_decode(rule_action.move).direction,
        jnp.asarray((1.0, 0.0), jnp.float32),
    )
    intent = jnp.where(settling, INTENT_CONTROL, rule_action.intent)
    force = jnp.where(
        settling[:, None],
        linf_radial_encode(settle_direction, jnp.full((count,), config.settle_touch_power, jnp.float32)),
        rule_action.force_to_ball,
    )

    shielding = jnp.zeros((count,), jnp.bool_)
    if config.shield_dribble:
        force, move, shielding = _shield_dribble(scene, position, others, opponent, possessor, intent, force, move,
                                                 nearest_opponent, max_speed, config)
    action = rule_action._replace(intent=intent.astype(jnp.int32), move=move, force_to_ball=force)
    choice = onball_choice(observation, rule_action, diagnostics, possessor, _position_value, runner_i, config)
    action = apply_onball(action, choice)
    passer_team = jnp.clip(team[choice.passer], 0, 1)
    team_int = team_int.at[0, 6].add(jnp.sum(shielding & (team == 0)).astype(jnp.int32))
    team_int = team_int.at[1, 6].add(jnp.sum(shielding & (team == 1)).astype(jnp.int32))
    for column, reason in ((3, REASON_RUNNER), (4, REASON_ESCAPE), (5, REASON_RISKY)):
        hit = (choice.override & (choice.reason == reason)).astype(jnp.int32)
        team_int = team_int.at[passer_team, column].add(hit)
    player_float = memory.player_float.at[:, 0:2].set(
        jnp.where(new_commit[:, None], chosen, memory.player_float[:, 0:2])
    )
    player_float = player_float.at[:, 2:4].set(diagnostics.move_target)
    if config.commit_follows_base:
        player_float = player_float.at[:, 6:8].set(
            jnp.where(new_commit[:, None], base, memory.player_float[:, 6:8]))
    player_float = player_float.at[:, 4:6].set(jnp.where(flow_moves[:, None], spot, 0.0))
    player_int = memory.player_int
    player_int = player_int.at[:, 0].set(jnp.where(new_commit, expiry, jnp.where(attack_free, player_int[:, 0], 0)))
    player_int = player_int.at[:, 1].set(jnp.where(attack_free, _MODE_ATTACK,
                                                   jnp.where(defend_zonal, _MODE_DEFEND, 0)))
    player_int = player_int.at[:, 2].set(settle_expiry)
    player_int = player_int.at[:, 3].set(possessor.astype(jnp.int32))
    player_int = player_int.at[:, 4].set(track_on.astype(jnp.int32))
    player_int = player_int.at[:, 5].set(flow_moves.astype(jnp.int32))
    player_int = player_int.at[:, 6].set(diagnostics.move_role.astype(jnp.int32))   # for analysis only
    new_memory = PolicyMemory(
        player_int=player_int.astype(jnp.int32), player_float=player_float.astype(jnp.float32),
        team_int=team_int.at[:, 7].set(team_int_line).astype(jnp.int32) if config.line_retreat_mps is not None
        else team_int.astype(jnp.int32), team_float=team_float,
    )
    return action, new_memory


__all__ = ["flow_policy"]

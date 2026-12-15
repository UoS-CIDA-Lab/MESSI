"""Static configuration, tactical codes and fixed coefficients of the rule policy (no behaviour graph)."""

from dataclasses import dataclass, replace
from enum import IntEnum
from numbers import Integral

import math
import jax
import jax.numpy as jnp
import numpy as np

from messi.core.geometry import BallGeometry
from messi.core.numeric import (
    require_bounded_integer,
    require_float32_field_half_extent,
    require_float32_representable,
)
from messi.core.timebase import DEFAULT_TIMEBASE

# Numeric envelope used only to validate the static config's lead-distance arithmetic. It does not
# clip real ball velocities or define the physics' supported range.
_PRESSURE_COVER_SPEED_ENVELOPE_MPS = 60.0


class RuleTacticalPlan(IntEnum):
    """Four behaviour-based tactical codes, fixed per team at kick-off."""

    BALANCE = 0
    GEGENPRESSING = 1
    POSSESSION = 2
    TIKI_TAKA = 3

    # Aliases for the neutral and gegenpressing names used by older callers.
    DFL_BASE = BALANCE
    BALANCED = BALANCE
    GEGENPRESS = GEGENPRESSING


DEFAULT_RULE_TACTICAL_POOL = (
    RuleTacticalPlan.BALANCE,
    RuleTacticalPlan.GEGENPRESSING,
    RuleTacticalPlan.POSSESSION,
    RuleTacticalPlan.TIKI_TAKA,
)


@dataclass(frozen=True, slots=True)
class RuleTacticalPlanSpec:
    """Host-side descriptive tactical contract; not used on the JIT hot path."""

    plan: RuleTacticalPlan
    principle: str
    in_possession: str
    out_of_possession: str
    tradeoff: str
    intended_advantage_over: RuleTacticalPlan | None


RULE_TACTICAL_PLAN_SPECS = (
    RuleTacticalPlanSpec(
        RuleTacticalPlan.BALANCE,
        "Neutral rule policy anchored to the pooled real-match reference",
        "Common pass, shot and shape choices",
        "Common pressure, cover and marking",
        "Baseline for comparing the match flow of the other plans",
        None,
    ),
    RuleTacticalPlanSpec(
        RuleTacticalPlan.GEGENPRESSING,
        "Nearby players press together the moment the ball is lost or an opponent receives",
        "Quick regain and short forward re-attack",
        "Prioritise close pressure and cover",
        "Accepts space behind the pressers and a late-match stamina cost",
        None,
    ),
    RuleTacticalPlanSpec(
        RuleTacticalPlan.POSSESSION,
        "Keeps safe passing links and stretches the space to combine possession with chances to progress",
        "Progresses steadily with a mix of short passes and switches of play",
        "Common defensive shape and risk management",
        "Favours links and possession over immediate progress, which can slow the attack",
        None,
    ),
    RuleTacticalPlanSpec(
        RuleTacticalPlan.TIKI_TAKA,
        "Circulates the ball quickly with short passes and close support positions",
        "Prioritises short links and nearby support and limits long passes",
        "Quick pressure by nearby players right after losing the ball",
        "Tight support spacing can be vulnerable to opponent pressure and counter-attacks",
        RuleTacticalPlan.GEGENPRESSING,
    ),
)


RULE_TACTICAL_PLAN_SCHEMA = "messi.rule-tactical-plan/31"
RULE_POLICY_DFL_REFERENCE_SCHEMA = "messi.dfl-rule-policy-reference/22"
RULE_POLICY_DFL_REFERENCE_SHA256 = (
    "080c17637d33b1a11574bc55c52f3245f6e6e637894719e10299f43e656aa18f"
)


# Columns: attack width/depth, defensive width/depth, pass/progression value,
# counterpress ticks/cover, fullback advance, cross depth/width. Values are
# bounded design priors, not fitted estimates.
_TACTICAL_PROFILE = jnp.asarray(
    (
        (1.00, 0.70, 1.00, 0.70, 1.00, 0.00, 1.00, 1.00, 0.0, 0.0, 0.0),
        (0.96, 0.74, 0.94, 0.76, 0.95, 0.06, 1.35, 0.70, 2.0, 0.0, 0.0),
        (1.08, 0.75, 1.00, 0.70, 1.05, 0.14, 1.00, 1.00, 1.5, 0.0, 0.0),
        (0.98, 0.66, 1.00, 0.70, 1.04, 0.00, 1.15, 0.90, 0.0, 0.0, 0.0),
    ),
    dtype=jnp.float32,
)
(
    _TACTIC_ATTACK_WIDTH,
    _TACTIC_ATTACK_DEPTH_SCALE,
    _TACTIC_DEFEND_WIDTH,
    _TACTIC_DEFEND_DEPTH_SCALE,
    _TACTIC_PASS_SCALE,
    _TACTIC_PROGRESS_BONUS,
    _TACTIC_COUNTERPRESS_TICKS,
    _TACTIC_COUNTERPRESS_COVER,
    _TACTIC_FULLBACK_ADVANCE,
    _TACTIC_CROSS_DEPTH_DELTA,
    _TACTIC_CROSS_WIDTH_DELTA,
) = range(_TACTICAL_PROFILE.shape[1])

# GEGENPRESSING's advance and pressing intensity eases towards the BALANCE profile as long-term
# stamina drops. The floor keeps the plan's identity; 1.0 for the other three plans keeps their
# profile exactly. A policy design prior that limits late-match passing collapse, not a data fit.
_TACTIC_FATIGUE_FLOOR = jnp.asarray((1.0, 0.55, 1.0, 1.0), jnp.float32)
_TACTIC_FATIGUE_KNEE = jnp.float32(0.25)

# Pass preferences distinguish safe possession from very short, nearby combinations.
_TACTIC_SHORT_PASS_GAIN = jnp.asarray((0.0, 0.50, 0.35, 0.90), jnp.float32)
_TACTIC_DIRECT_PASS_GAIN = jnp.asarray((0.0, 0.60, 0.70, 0.00), jnp.float32)
_TACTIC_DEFENSIVE_LINE_SHIFT = jnp.asarray((0.0, 2.0, 0.0, 0.0), jnp.float32)
_TACTIC_GEGENPRESS_SUPPORT = jnp.float32(0.10)
_TACTIC_TIKI_SUPPORT = jnp.asarray((0.0, 0.0, 0.0, 0.65), jnp.float32)
_TACTIC_NARROW_BLOCK_SWITCH_VALUE = jnp.asarray((0.0, 0.05, 0.45, 0.05), jnp.float32)


def _tactical_plan_code(value, *, name: str) -> int:
    if isinstance(value, str):
        try:
            return int(RuleTacticalPlan[value.strip().upper()])
        except KeyError as exc:
            choices = ", ".join(plan.name for plan in RuleTacticalPlan)
            raise ValueError(f"{name} must be one of {choices}.") from exc
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be a RuleTacticalPlan, a name or an integer code")
    try:
        return int(RuleTacticalPlan(int(value)))
    except ValueError as exc:
        raise ValueError(
            f"{name} must be one of {', '.join(plan.name for plan in RuleTacticalPlan)}."
        ) from exc


def make_rule_tactical_plan(
    team_0: RuleTacticalPlan | str | int = RuleTacticalPlan.BALANCE,
    team_1: RuleTacticalPlan | str | int = RuleTacticalPlan.BALANCE,
) -> jax.Array:
    """Build the validated runtime tactical codes of both teams as `int32[2]`."""

    return jnp.asarray(
        (
            _tactical_plan_code(team_0, name="team_0"),
            _tactical_plan_code(team_1, name="team_1"),
        ),
        dtype=jnp.int32,
    )


def migrate_rule_tactical_plan(tactical_plan, *, source_schema: str) -> jax.Array:
    """Migrate saved host-side plan IDs without silently changing their meaning.

    Schema /30's Balance and Gegenpressing IDs have direct equivalents. Its
    Zona Mista, Total Football, and Catenaccio IDs are intentionally rejected.
    """
    values = np.asarray(tactical_plan)
    if values.shape != (2,) or not np.issubdtype(values.dtype, np.integer):
        raise ValueError("saved tactical_plan must be an integer array of shape (2,)")
    if source_schema == RULE_TACTICAL_PLAN_SCHEMA:
        if np.any((values < 0) | (values > int(RuleTacticalPlan.TIKI_TAKA))):
            raise ValueError("contains codes not in the current tactical schema")
        return jnp.asarray(values, dtype=jnp.int32)
    if source_schema != "messi.rule-tactical-plan/30":
        raise ValueError(f"unsupported tactical schema: {source_schema}")
    retired = sorted(set(map(int, values.ravel())) - {0, 3})
    if retired:
        raise ValueError(
            "schema /30 Zona Mista, Total Football and Catenaccio IDs "
            "cannot be converted to the new plans automatically: "
            + ", ".join(map(str, retired))
        )
    migrated = np.where(values == 3, int(RuleTacticalPlan.GEGENPRESSING), 0)
    return jnp.asarray(migrated, dtype=jnp.int32)


DEFAULT_RULE_TACTICAL_PLAN = make_rule_tactical_plan()


def _normalize_rule_tactical_plan(tactical_plan) -> jax.Array:
    plan = (
        DEFAULT_RULE_TACTICAL_PLAN
        if tactical_plan is None
        else jnp.asarray(tactical_plan)
    )
    if plan.shape != (2,):
        raise ValueError("tactical_plan shape must be (2,)")
    if not jnp.issubdtype(plan.dtype, jnp.integer):
        raise TypeError("tactical_plan dtype must be integer")
    plan = plan.astype(jnp.int32)
    valid = (
        (plan == int(RuleTacticalPlan.BALANCE))
        | (plan == int(RuleTacticalPlan.GEGENPRESSING))
        | (plan == int(RuleTacticalPlan.POSSESSION))
        | (plan == int(RuleTacticalPlan.TIKI_TAKA))
    )
    # JIT runtime values cannot raise Python exceptions, so out-of-range codes fail closed to the
    # neutral BALANCE instead of wrapping around in indexing.
    return jnp.where(valid, plan, jnp.int32(RuleTacticalPlan.BALANCE))


@jax.tree_util.register_static
@dataclass(frozen=True, slots=True)
class RulePolicyConfig:
    shoot_distance_m: float = 24.0
    challenge_distance_m: float = 1.35
    challenge_stochastic: bool = True
    # Per-tick probability of submitting an eligible challenge; chosen from staged scenarios.
    challenge_attempt_probability: float = 0.75
    # Force power of a CHALLENGE touch. The environment treats it as a control request
    # (exit velocity = player velocity + power x control_request_speed_max_mps along the
    # player-ball direction), so the full power used by default pokes the won ball 9+ m/s
    # away and often out of play. A dribble-level power keeps it at the tackler's feet. None = full power (default).
    challenge_control_power: float | None = None
    # Pass release window (space to kick, pass value scale) measured to the nearest opponent who can
    # touch the ball now (observation contact_ready), not to one still in his post-dispossession or
    # challenge recovery lock. Otherwise a tackle winner keeps dribbling next to the locked loser
    # instead of releasing an available pass.
    release_space_ready_opponents_only: bool = False
    # A team that has just lost the ball does not challenge the new carrier for this many
    # control ticks (10 Hz) after the change, except within challenge_emergency_goal_distance_m
    # of its goal: with a dribble-level challenge power the dispossessed player otherwise
    # tackled straight back at once. 0 = off.
    challenge_turnover_grace_ticks: int = 0
    # A player already on a yellow card challenges with this fraction of the per-tick attempt
    # probability (real players foul less after a booking).
    # 1.0 = off (a booked player challenges like any other).
    booked_challenge_probability_scale: float = 1.0
    # Blocking challenges in the box would leave shots unopposed, so the positional cap stays neutral;
    # a defender refused on a risky approach contains goal-side and retries. Limiting penalties is left
    # to the contact-context probabilities of ContestPhysics.
    challenge_penalty_area_probability_cap: float = 1.0
    challenge_context_logit_limit: float = 2.20
    challenge_proximity_gain: float = 0.55
    challenge_opportunity_gain: float = 0.65
    challenge_foul_avoidance_gain: float = 1.00
    # Submit a regular challenge only when the contest-style context (controlled closing, signed
    # position, reach, control) is at least this favourable. Emergencies near the own goal bypass it
    # via a separate distance.
    challenge_success_favourability_floor: float = 0.50
    challenge_emergency_goal_distance_m: float = 8.0
    receive_distance_m: float = 1.15
    # Arm CONTROL for a loose ball whose predicted closest approach within this horizon is within carry
    # reach (0 = off: CONTROL only when the ball is within receive_distance_m at the frame start).
    loose_contact_arm_horizon_s: float = 0.0
    # Arm only when the ball arrives at chest/head height (above the pelvis), and only when an opponent of
    # the player is within this distance of the ball now (0 = no rival needed).
    loose_contact_arm_aerial_only: bool = False
    loose_contact_arm_rival_distance_m: float = 0.0
    possessor_control_contact_extension_enabled: bool = False
    pressure_distance_m: float = 4.0
    pass_release_lookahead_s: float = 0.1
    pass_lead_m: float = 2.0
    pass_arrival_speed_mps: float = 7.0
    # Ground-pass power from the environment's own strike law: bisect the force power whose
    # strike (incoming ball and passer velocity included) leaves at the intended release
    # speed. The default treats power x kick_speed_max_mps as the release speed, but a strike
    # must first cancel the ball's velocity across the aim: a passer running 6 m/s who plays
    # square at power 0.15 releases 0.5 m/s instead of 8. False = the default linear power.
    pass_power_strike_inverse: bool = False
    cross_spin_ground_eta_prior_enabled: bool = False
    pass_lead_time_cap_s: float = 1.15
    pass_lead_distance_cap_m: float = 8.0
    planned_receiver_forward_lead_m: float = 3.0
    planned_receiver_velocity_lead_s: float = 0.35
    kick_speed_max_mps: float = 34.76
    opponent_reaction_s: float = 0.18
    # Ground lanes (pass_power_strike_inverse paths): an opponent's reach after the reaction is
    # closing speed x t + a t^2 / 2, capped at his top speed x t. The environment's players
    # accelerate at about 8 m/s^2 from a stand; the default is 4.
    pass_lane_opponent_acceleration_mps2: float = 4.0
    opponent_intercept_speed_mps: float = 8.0
    pass_lane_softness_m: float = 0.75
    # An opponent plays a ball passing within foot reach of it at once (carry
    # radius 1.1 m + ball). Added to the distance an opponent can cover before the
    # ball arrives; 0 = off (only movement is counted, so a lane just past a standing
    # presser looks safe).
    pass_lane_contact_reach_m: float = 0.0
    receiver_cover_speed_mps: float = 4.0
    pass_completion_gain: float = 8.0
    pass_reception_gain: float = 4.0
    pass_distance_penalty_per_m: float = 0.02
    receiver_arrival_distance_fraction: float = 0.0
    progressive_pass_value_gain: float = 0.60
    backward_pass_penalty: float = 0.25
    pass_completion_threshold: float = 0.55
    progressive_pass_min_m: float = 4.0
    clearance_depth_m: float = -24.0
    clearance_respects_safe_pass: bool = False
    clearance_requires_release_contest: bool = True
    # An outfield clearance goes to the side away from the nearest opponent when
    # that opponent is in front and within this distance (0 = off: the fixed
    # forward diagonal, which presser-blocked clearances kept hitting).
    clearance_avoid_opponent_m: float = 0.0
    pressure_cover_distance_m: float = 4.8
    # > 0: against a settled opponent possession (outside counterpress and the fresh-receiver press) the
    # cover stands max(pressure_cover_distance_m, this x ball-goal distance) behind the ball, at most
    # pressure_cover_max_m, so the cover drops deeper when the ball is far from goal, as in real tracking
    # data. 0 = off.
    pressure_cover_per_goal_m: float = 0.0
    pressure_cover_max_m: float = 10.0
    pressure_cover_ball_lead_s: float = 0.18
    marking_activation_distance_m: float = 12.0
    # Off-ball move power per role. If everyone uses the same normalised move, the outfield players
    # translate in parallel with the ball. Order follows ROLE_* (GK, CB, FB, CM, WM, CF, WF); all 1.0 =
    # uniform power. A per-player gather from the role, so no extra pairwise work.
    role_offball_power: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    # Arrive instead of sprinting: an off-ball player's move power is
    # clip(distance to his target / (max_speed x this time), offball_arrival_power_floor, 1),
    # so he sprints only when far from his spot and walks once there. Chasers, pressers and
    # the carrier are not off-ball and keep their power. None = off (full power at any distance).
    offball_arrival_time_s: float | None = None
    offball_arrival_power_floor: float = 0.0
    # Arrival time for players of the team in possession in its attacking shape (None = the
    # same offball_arrival_time_s): they trail their attacking targets by ~8-11 m because
    # possession turns over before they arrive.
    offball_arrival_attack_time_s: float | None = None
    # Defending players (the opponent holds the ball, or it is loose) arrive this way only
    # when farther than this from the ball; nearer, they track moving targets at full power
    # (arrival everywhere leaves goals open). None = all.
    offball_arrival_defending_ball_distance_m: float | None = None
    # Stop at the spot instead of running through it: an off-ball player asks for at most the speed
    # from which this deceleration stops him at his target, sqrt(2 x decel x distance) (with
    # offball_arrival_defending_ball_distance_m, defenders near the ball otherwise ask for full power
    # 1.5 m from a target, overshoot and turn back). Targets farther than vmax^2 / (2 decel) still get full power. None = off.
    offball_arrival_stop_decel_mps2: float | None = None
    # Count a loose ball last touched by the own team (a dribble between touches) as own possession
    # for the defending-near-ball full-power rule. False = any loose ball counts as defending.
    offball_arrival_defending_needs_opponent_touch: bool = False
    # Movement roles treat a loose ball as still held by the last toucher while it stays within this
    # distance of him and his team had it (a dribble between touches). None = off (raw env flag).
    possession_dribble_hold_m: float | None = None
    # Choose the chaser and the cover from positions this far ahead (own and ball velocity) instead of
    # current distances. None = current distances.
    role_selection_lead_s: float | None = None
    # Pace of a carrier dribbling while not under pressure (the possessor's CONTROL move
    # power; pressed carriers keep 1.0). None = full power.
    carrier_free_move_power: float | None = None
    # The same for a carrier under pressure (an opponent within pressure_distance_m), who
    # otherwise sprints at full power towards his dribble target. None = full power.
    carrier_pressed_move_power: float | None = None
    # Apply the two carrier paces above also to the dribbler between his touches: his CONTROL touch was
    # the last contact, nobody possesses the ball and it is within this distance of him. Without it he
    # chases his own touch at full power even with carrier_pressed_move_power set. None = off.
    carrier_pace_between_touches_m: float | None = None
    # A carrier at or beyond carrier_unsupported_from_x_m (team-frame ball x) with at most
    # carrier_unsupported_max_ahead outfield team-mates ahead of the ball caps his move power at this
    # value (pressed or not), so the support can get ahead before he goes on. None = off.
    carrier_unsupported_move_power: float | None = None
    carrier_unsupported_max_ahead: int = 1
    carrier_unsupported_from_x_m: float = 0.0
    # Pacing by the anaerobic reserve (observed short stamina), so players stay mostly above the
    # environment's speed-cap knee (0.55) as real players do. When set, the requested move power of a
    # live outfield player is capped at floor + (1 - floor) * smoothstep((short - low) / (high - low)): full power with a full reserve,
    # down to the floor at `low`. Floors: carrier, chaser (ball chase or press retry) and everyone else.
    # None = off.
    stamina_pace_short_high: float | None = None
    stamina_pace_short_low: float = 0.55
    stamina_pace_offball_floor: float = 0.5
    stamina_pace_chaser_floor: float = 0.8
    stamina_pace_carrier_floor: float = 0.7
    # Also pace dead-ball repositioning (restarts pending). False = live play only.
    stamina_pace_dead_ball: bool = False
    # Gentle acceleration for non-urgent movement: a live outfield player who neither has the ball nor
    # chases it may ask for at most his current speed plus this acceleration over one control frame,
    # which saves short stamina (acceleration load). None = off.
    offball_accel_limit_mps2: float | None = None
    # The same for slowing down: ask for at least the current speed minus this over one control frame
    # (the motor brakes at full force otherwise, and every stop is paid again by the next start).
    # None = off.
    offball_decel_limit_mps2: float | None = None
    # With either limit on: a calm player keeps his current speed when the request is within this band
    # of it (no speed hunting around a moving target). 0 = off.
    offball_speed_deadband_mps: float = 0.0
    # With either limit on: a calm player moving faster than 1 m/s turns his requested heading at most this
    # many degrees per control frame away from his velocity, so he curves round instead of braking to a stop
    # and running back. With the deceleration limit he also slows by it through such a turn, so he does not
    # orbit his target. None = off.
    offball_turn_limit_deg: float | None = None
    # Off-ball arrival power is distance / (speed x arrival time). False uses the fatigued speed
    # cap, so a tired player asks for a faster run than a fresh one to the same point (power is decoded
    # against the roster max speed); True uses the roster max speed, i.e. the same requested speed.
    offball_arrival_full_speed_scale: bool = False
    # Players within this distance of the ball count as urgent for the pacing and smoothing above: the
    # chaser's pacing floor and no speed or turn smoothing (defending a dribbler, support runs); smoothing
    # them lets dribblers beat defenders too easily. 0 = nobody.
    offball_urgent_ball_distance_m: float = 0.0
    # None: those players are not smoothed at all. A value k >= 1: they keep the smoothing with the
    # acceleration, deceleration and turn limits k times wider (no speed deadband).
    offball_urgent_limit_scale: float | None = None
    # Bit i set = movement role MOVE_ROLE_NAMES[i] (rule_based) is smoothed by the limits above;
    # other roles keep full force. None = every calm player.
    offball_smoothing_role_mask: int | None = None
    # The near-ball exemption (offball_urgent_ball_distance_m) applies only to players whose team does
    # not hold the ball. False = everybody near the ball.
    offball_urgent_defending_only: bool = False
    # Plans (bit = RuleTacticalPlan) whose players near the ball keep full force also while their team has
    # the ball, under offball_urgent_defending_only: support players offering a short option. 0 = none.
    offball_urgent_attack_plan_mask: int = 0
    # Per-plan radius (m, by RuleTacticalPlan) of the near-ball exemption from smoothing, in place of
    # offball_urgent_ball_distance_m. None = offball_urgent_ball_distance_m for every plan. Stamina pacing
    # keeps offball_urgent_ball_distance_m.
    offball_urgent_plan_ball_distance_m: tuple[float, float, float, float] | None = None
    # Support catch-up: an off-ball player of the team with the ball whose live move target is ahead
    # of the ball (team frame) and at least this far ahead of him runs at full force (no smoothing),
    # so support keeps up with a dribbling carrier. 0 = off.
    offball_support_catchup_m: float = 0.0
    # Attack support catch-up (every plan): with the ball live in the final third (ball x >= attack_support_from_x_m,
    # team frame) and the team in its attacking shape, an off-ball team-mate whose move target is at least this
    # far ahead of him (x) runs without the long-stamina role floor, the off-ball speed smoothing or the off-ball
    # short-stamina pacing floor (he gets stamina_pace_chaser_floor). 0 = off.
    attack_support_catchup_m: float = 0.0
    attack_support_from_x_m: float = 17.5
    # When long stamina falls below the knee, only non-essential off-ball movement is reduced by a
    # smoothstep down to a per-role floor. The chaser and the possessor are exempt, and the defensive
    # cover keeps a separate minimum power. Floors follow ROLE_* order (GK, CB, FB, CM, WM, CF, WF).
    stamina_conservation_knee: float = 0.60
    # Stamina budget over the match: with stamina_budget_end_long > 0 the conservation knee above becomes a
    # schedule, long stamina falling evenly from 1 at kick-off to this value at stamina_budget_match_s of clock
    # time (roughly the long-stamina decline of real players through the same model). A player
    # on or above the schedule runs at full power, one at (1 - stamina_budget_band) x the schedule at his role
    # floor. 0 = off.
    stamina_budget_end_long: float = 0.0
    stamina_budget_band: float = 0.3
    # Full power only at (1 + margin) x the schedule or above (0: on the schedule).
    stamina_budget_margin: float = 0.0
    stamina_budget_match_s: float = 5400.0
    # With the budget on and stamina_pace_short_high set: every live outfield movement (carrier, chaser and
    # off-ball) is also capped at stamina_budget_pace_floor + (1 - floor) x the schedule reserve (smoothstep), so
    # near-ball running is budgeted too.
    stamina_budget_pace: bool = False
    stamina_budget_pace_floor: float = 0.7
    # The budget cap at a full schedule reserve (1 = no cap; < 1 also caps fresh players, whose full short
    # reserve otherwise lets them over-run early in the match), and the distance from the
    # ball within which a defender (his team without the ball) is not budgeted (duels; 0 = none).
    stamina_budget_pace_max: float = 1.0
    stamina_budget_duel_m: float = 0.0
    # The ball chaser and the pressing retry are not budgeted either (budgeting them suppresses challenge
    # attempts).
    stamina_budget_exempt_chaser: bool = False
    # The attack-support catch-up runner (attack_support_catchup_m) is not budgeted either, so the running the
    # budget saves elsewhere goes into getting the team up behind a wide attack.
    stamina_budget_exempt_catchup: bool = False
    role_fatigue_power_floor: tuple[float, ...] = (
        0.80,
        0.85,
        0.70,
        0.70,
        0.38,
        0.45,
        0.38,
    )
    cover_fatigue_power_floor: float = 0.90
    # Within a line, ball-side players should follow the ball more and far-side players keep width to
    # create space. Scales the ball-follow coefficient by the product of the anchor's and the ball's
    # lateral side. 0 = everyone uses the same coefficient. Two tanh and two products, no pairwise work.
    ball_side_follow_asymmetry: float = 0.0
    # Within this distance of the own goal, collapsing around the ball takes priority over shape;
    # otherwise anchors hold their spacing even in the box and leave the ball's surroundings empty.
    box_threat_distance_m: float = 24.0
    # Collapse factor. 1.0 keeps the spacing; smaller gathers players around the ball. Relative order
    # is kept, so players never overlap at one point.
    box_collapse_compression: float = 0.82
    # Strength with which the five deepest players keep lateral lanes covered in their own box, common
    # to all formations. 0 = plain anchor/chaser/cover behaviour.
    box_lane_guard_strength: float = 0.75
    # So the last defenders do not lose goal-mouth runners while holding anchors near the ball, under an
    # own-box threat they each take a different opponent in order of goal threat.
    box_runner_tracking_strength: float = 1.0
    # In a back five without wide midfielders/forwards, only the ball-side full-back advances as a
    # wing-back outlet. Decided from the role topology, not the formation ID.
    wingback_advance_m: float = 5.0
    # Damps runaway leads: only the leading team gradually commits fewer players forward between a
    # 3-goal and a 5-goal lead.
    lead_protection_start_gap: int = 3
    lead_protection_full_gap: int = 5
    lead_protection_attack_depth_retreat_m: float = 4.0
    lead_protection_fullback_retreat_m: float = 6.0
    # CHALLENGE is refused during tackle recovery, and running straight at the ball would abandon the
    # press, so within this distance the player stands between the opponent and his goal to block the lane.
    challenge_contain_distance_m: float = 4.0
    # Containment means staying tight, not dropping off. marking_target's velocity lead overshoots a fast
    # carrier and releases the pressure, so the player stands this far goal-side of the carrier's current
    # position.
    challenge_contain_standoff_m: float = 1.1
    # A failed challenger chases the carrier's near-future position at full power during recovery.
    challenge_retry_lead_s: float = 0.20
    marking_goal_side_m: float = 2.0
    marking_lead_s: float = 0.25
    # Zonal looseness: the marker's goal-side gap grows by this many metres per metre the marked
    # opponent stands from the ball, capped at marking_goal_side_max_m, so receivers far from the ball
    # get more space as in real tracking data. 0 = off (every marked opponent within 12 m gets the fixed gap).
    marking_goal_side_per_ball_m: float = 0.0
    marking_goal_side_max_m: float = 6.0
    aerial_intercept_height_m: float = 0.8
    aerial_intercept_horizon_s: float = 2.0
    ground_intercept_horizon_s: float = 3.0
    ground_intercept_velocity_factor: float = 0.75
    gravity_mps2: float = 9.81
    goal_width_m: float = 7.32
    shot_target_half_width_fraction: float = 0.70
    # Experimental: keeps the fixed power of foot shots at every range and inverts the incoming horizontal
    # ball velocity. Does not account for bounce/spin or the keeper's future motion.
    shot_residual_velocity_compensation: bool = False
    # SHOT macro damping by distance, independent of eligibility/quality/power. 1.0 = off.
    shot_distance_macro_floor: float = 1.0
    shot_distance_macro_near_m: float = 8.0
    shot_distance_macro_far_m: float = 24.0
    # Perfect aim puts too many shots on target and too few wide. Base standard deviation, as a fraction of
    # the goal-mouth half-width, plus distance, pressure, body-alignment and fatigue gains, capped by
    # shot_aim_noise_max_fraction (chosen from staged scenarios). 0 = deterministic aim (gains disabled too).
    shot_aim_noise_fraction: float = 0.8
    # Scales the base error down only for close, unpressured, aligned chances. The distance, pressure and
    # fatigue gains still apply, so difficult shots keep their spread.
    shot_aim_clean_base_scale: float = 0.65
    shot_aim_distance_gain: float = 0.22
    shot_aim_pressure_gain: float = 0.25
    shot_aim_alignment_gain: float = 0.18
    shot_aim_fatigue_gain: float = 0.18
    shot_aim_noise_max_fraction: float = 1.6
    # Upper bound of active outfield reach (default carry + ball = 1.21 m). The keeper's hand and the
    # outfield passive body radius are independent of this cap.
    shot_block_radius_m: float = 1.5
    shot_quality_threshold: float = 0.50
    shot_release_contest_relief_enabled: bool = False
    # Floor of the pressure penalty on shot quality. Lane/contact legality and aim noise are separate.
    # Not a probability or an xG.
    shot_pressure_quality_floor: float = 0.75
    # Regular shot candidates open up to 24 m; this extra quality margin is required only outside the
    # penalty area (0 = none). A scalar added to the existing position and quality, so no new pairwise
    # geometry or branch.
    outside_box_shot_quality_margin: float = 0.0
    # The three base terms of shot quality: range is a sigmoid at the shoot-distance boundary, opening the
    # actual angle between the posts, centrality uses the penalty-area width. The final quality is also
    # multiplied by the goalkeeper/nearest-outfield release-space factor.
    shot_range_weight: float = 0.52
    shot_opening_weight: float = 0.28
    shot_centrality_weight: float = 0.20
    shot_pass_tradeoff: float = 0.75
    # A single threshold on the monotonically decreasing shot_quality only yields "shoot when close".
    # Long shots beyond shoot_distance_m instead pass a dedicated opportunity gate (open lane, no
    # pressure, central).
    long_shot_distance_m: float = 30.0
    # 0.85 = within 5.1 m either side of the centre.
    long_shot_centrality_min: float = 0.85
    # Always check the shot lane (otherwise blockers are ignored when no pass target exists).
    shot_requires_open_lane: bool = True
    shot_value_gain: float = 1.15
    # Lowers the value of SHOT outside the box only in an established possessor's SHOT/PASS/CONTROL macro
    # ranking; eligibility and execution are unchanged. 1.0 = neutral.
    outside_box_shot_macro_scale: float = 0.90
    # A valid shot right after a regain in the box stays in the macro ranking. PASS/CONTROL are scaled
    # separately by whether the receiver would create a better shot; eligibility is unchanged.
    inside_box_transition_shot_floor: float = 0.75
    inside_box_control_macro_scale: float = 0.65
    inside_box_recycle_pass_scale: float = 0.80
    inside_box_receiver_shot_gain: float = 0.50
    shot_forced_distance_fraction: float = 0.22
    # A loose ball skips the macro PASS/CONTROL competition, so the regular gate alone chains low-quality
    # rebounds and first-time releases. Requires a higher quality only for first-time contacts; an
    # established possessor's choice is unchanged.
    first_time_shot_quality_threshold: float = 0.58
    # A loose ball whose last deliberate release was a SHOOT is struck again only on a clearer chance than
    # a regular first-time ball. Narrows rebound chains without extra time state.
    rebound_shot_quality_threshold: float = 0.68
    close_shot_distance_m: float = 8.0
    close_shot_power: float = 0.82
    # Briefly discounts low-quality shots right after a regain or rebound in the macro ranking. Shots after
    # a team-mate's pass and clear chances above the quality bound are not discounted.
    turnover_shot_settle_ticks: int = 8
    turnover_shot_value_scale: float = 0.35
    # IntentAction.launch is signed [-1, 1] and decodes to [0, 1]. -0.55 gives a low goal-directed
    # trajectory of about 0.06 rad from ground contact.
    shot_launch: float = -0.55
    boundary_control_margin_m: float = 2.0
    boundary_control_power: float = 0.45
    dribble_control_power: float = 0.06
    # Dribble touch power of a carrier under pressure (an opponent within pressure_distance_m). The touch
    # sends the ball at the carrier's velocity plus power x control_request_speed_max_mps (9 m/s), so the
    # default 0.06 pushes it 0.54 m/s ahead of a carrier who keeps running at ~5 m/s, so pressed dribbles
    # often leave the carrier's reach. None = dribble_control_power.
    dribble_pressed_control_power: float | None = None
    dribble_evasion_gain: float = 0.55
    # 0 = lateral evasion of the nearest opponent. > 0: carry towards open space using a weighted mean of
    # opponent directions within this radius, from the already computed [N, N] geometry.
    dribble_space_radius_m: float = 0.0
    cross_min_depth_m: float = 25.0
    cross_min_width_m: float = 15.0
    cross_min_power: float = 0.35
    cross_launch: float = 0.25
    clearance_launch: float = 0.28
    clearance_carry_m: float = 35.0
    goalkeeper_distribution_launch: float = 0.22
    goalkeeper_distribution_carry_m: float = 45.0
    aerial_carry_factor: float = 0.80
    restart_fallback_power: float = 0.55
    # Choosing a receiver at the edge of the carry envelope at kick-off amounts to a self-tap. A policy
    # quality constraint, not a Law 8 minimum. 0 = off.
    kickoff_min_receiver_distance_m: float = 4.0
    counterpress_control_ticks: int = 40
    fresh_receiver_pressure_control_ticks: int = DEFAULT_TIMEBASE.control_steps_for(1.0)
    counterpress_cover_distance_m: float = 2.5
    quick_relay_control_ticks: int = 20
    quick_relay_completion_floor: float = 0.60
    quick_relay_alignment_floor: float = 0.20
    quick_relay_arrival_advantage_floor: float = 0.25
    quick_relay_value_bonus: float = 0.10
    # Prevents a new carrier from kicking the ball on at once every frame. Pressure, a contextual quick
    # relay or a clear high-completion progressive service still release immediately. 0 = gate off.
    progressive_carry_min_ticks: int = 0
    progressive_carry_release_completion: float = 0.78
    progressive_carry_release_m: float = 8.0
    pass_min_episode_ticks: int = 0
    # Stops a pressed carrier from repeating CONTROL while a safe outlet exists. At the 10 Hz decision
    # cadence 20 ticks are 2 s; before that the carry/evasion competition is untouched. Afterwards CONTROL
    # leaves the macro candidates only when the lane completion is high enough, escaping by shot or safe pass.
    pressure_escape_min_ticks: int = 20
    pressure_escape_completion_floor: float = 0.80
    # Only an opponent level with or ahead of the carrier (towards the attacked goal)
    # forces the escape: one trailing more than this many metres behind him is chasing,
    # not blocking, and a real carrier running at goal keeps the ball. 0 = off (any opponent within
    # pressure_distance_m counts, so a chased front runner recycles after 2 s).
    pressure_escape_trailing_exempt_m: float = 0.0
    # Early release: with an opponent within this distance (m) and a pass of completion at least
    # early_release_completion, the carrier does not dribble on (CONTROL leaves the macro choice) after
    # early_release_min_ticks of possession, for plans in early_release_plan_mask. 0 = off. Without it pressed
    # carriers rarely pass although a good pass is usually available.
    early_release_distance_m: float = 0.0
    early_release_completion: float = 0.75
    early_release_min_ticks: int = 0
    early_release_plan_mask: int = 0b1111
    # Only carriers behind this x (team frame, m): in the final third a pressed carrier still dribbles and shoots.
    early_release_max_x_m: float = 52.5
    # The same for the dribble (CONTROL) value: its carrier space counts only opponents
    # level with or ahead of him, or less than this many metres behind. 0 = off (the
    # nearest opponent anywhere; a chaser 2 m behind cuts the space term to a quarter).
    carrier_space_trailing_exempt_m: float = 0.0
    shot_min_episode_ticks: int = 5
    pass_macro_value_scale: float = 0.50
    progressive_pass_macro_scale: float = 0.80
    # Lowers the CONTROL ranking only in long possessions that still have a real PASS/SHOT candidate.
    # Without candidates it stays 1.0, so no out-of-bounds kicks or mechanical releases.
    release_urgency_start_ticks: int = 10
    release_urgency_full_ticks: int = 40
    release_urgency_control_floor: float = 0.75
    # CONTROL (keep dribbling) gives up the release the carrier already has. With a
    # SHOOT candidate the dribble value is scaled by 1 - cost x shot value, with a
    # progressive PASS candidate by 1 - cost x progressive service quality
    # (completion^4 x progress). 0 = off: the dribble value ignores both, so a
    # carrier with space keeps dribbling past good shots and forward passes.
    carry_shot_opportunity_cost: float = 0.0
    carry_pass_opportunity_cost: float = 0.0
    # > 0: a SHOOT candidate whose lane a defender can reach stays eligible, with
    # its macro value scaled by this. 0 = off (a blocked lane forbids the shot).
    shot_blocked_lane_value_scale: float = 0.0
    # > 0: when the opposing carrier is within this distance of our goal, one free
    # defender (not presser or cover) takes the carrier-goal line
    # shot_lane_block_offset_m goal-side of the ball. 0 = off.
    shot_lane_block_distance_m: float = 0.0
    shot_lane_block_offset_m: float = 3.0
    # > 0: when the opposing carrier is within defend_goal_side_distance_m of our
    # goal, the defend_goal_side_rank deepest outfield players of the formation
    # (not presser or cover) keep nearer our goal centre than the carrier by
    # defend_goal_side_margin_m: a target farther out is pulled radially toward
    # the goal centre, keeping its angle (lane). Between the carrier's touches
    # (loose ball last touched by the opponent) the ball is the reference. 0 = off.
    defend_goal_side_rank: int = 0
    defend_goal_side_distance_m: float = 30.0
    defend_goal_side_margin_m: float = 1.0
    # > 0: a selected player who is still farther from our goal than the carrier
    # recovers with at least this off-ball power (the stamina conservation that
    # slows non-essential runs does not apply to a recovery run). 0 = off.
    defend_goal_side_recovery_power: float = 0.0
    # In [0, 1]: the selected players' target angle (seen from our goal centre) moves
    # this fraction toward the ball's angle, so the block narrows into the shot cone
    # instead of keeping each player's lane. 0 = keep the lane.
    defend_goal_side_lane_pull: float = 0.0
    # > 0: within defend_goal_side_distance_m of our goal the presser (chaser) runs to
    # this far goal-side of the carrier on the carrier-goal line (inside the shot cone)
    # instead of straight at the ball; the challenge still fires within reach. 0 = off.
    defend_goal_side_press_standoff_m: float = 0.0
    # Anywhere on the pitch, the chaser of an opposing carrier jockeys: he stands this far
    # from the carrier on the carrier-own-goal line instead of running at the ball, and
    # challenges only when the ball comes within challenge reach. The goal-side
    # press, when on, takes precedence near goal. 0 = off (the chaser runs at the ball).
    press_jockey_standoff_m: float = 0.0
    # While an opponent's ground pass is in flight, the chaser concedes the reception when the
    # opponents' fastest interceptor meets the ball path more than this many seconds before him:
    # instead of running onto the reception point he stops pass_flight_concede_standoff_m
    # goal-side of it, instead of contesting every reception. None = off (the chaser runs at
    # his own intercept point).
    pass_flight_concede_margin_s: float | None = None
    # > 0 with press_jockey_standoff_m: the jockeying chaser matches the carrier's velocity and
    # closes the remaining gap to his jockey point over this many seconds, instead of running
    # at full power through it and overshooting. None = off.
    press_jockey_arrival_s: float | None = None
    pass_flight_concede_standoff_m: float = 3.0
    # > 0: outside the team's pressing windows (counterpress after losing the ball, press on a fresh
    # receiver) the jockeying chaser stands farther off the further the carrier is from our goal:
    # standoff = clip(this x carrier-goal distance, press_jockey_standoff_m, press_zone_standoff_max_m).
    # Inside the windows he keeps press_jockey_standoff_m. Matches the real tendency of the nearest
    # opponent to stand off further from a carrier far from goal. 0 = off.
    press_zone_standoff_per_goal_m: float = 0.0
    press_zone_standoff_max_m: float = 7.0
    # Plans (bit mask: BALANCE, GEGENPRESSING, POSSESSION, TIKI_TAKA) whose chaser keeps the short
    # standoff in the fresh-receiver press window; the others use the zone standoff after a reception
    # too (counterpress still keeps it short). 0b1111 = every plan.
    press_zone_fresh_receiver_plan_mask: int = 0b1111
    # > 0 with press_jockey_arrival_s: the jockeying chaser closes the gap to his point at most this fast
    # relative to the carrier (a measured approach rather than a sprint). None = off (gap / press_jockey_arrival_s).
    press_jockey_close_speed_mps: float | None = None
    # > 0 (at most 2 and defend_goal_side_rank): while the carrier (or the loose ball he
    # touched last) is within defend_goal_side_mouth_distance_m of our goal, the deepest
    # this many goal-side players stand in the goal mouth on the ball-goal line,
    # defend_goal_side_mouth_depth_m from the goal centre (two players side by side,
    # defend_goal_side_mouth_spacing_m apart, each on his own side). 0 = off.
    defend_goal_side_mouth_count: int = 0
    defend_goal_side_mouth_distance_m: float = 25.0
    defend_goal_side_mouth_depth_m: float = 5.5
    defend_goal_side_mouth_spacing_m: float = 1.8
    defensive_depth_m: float = -20.0
    attack_ball_follow_x: float = 0.35
    attack_ball_follow_y: float = 0.18
    attack_pass_flight_support_enabled: bool = True
    attack_pass_flight_min_speed_mps: float = 1.0
    defend_ball_follow_x: float = 0.28
    defend_ball_follow_y: float = 0.22
    attack_width_scale: float = 1.05
    offside_shoulder_margin_m: float = 1.0
    offside_shoulder_enabled: bool = True
    # Forwards (centre and wide) hold the opponents' last line, offside_shoulder_margin_m
    # short of the onside limit, whenever the team has the ball at or beyond this team-frame
    # ball x (otherwise the final-third shape brings them there too late). None = off.
    attack_forward_line_hold_from_x_m: float | None = None
    # On a loose live ball the team that touched it last keeps its attacking shape (and the
    # other team its defending shape) instead of both dropping into the defending shape: with
    # possession changing every ~3 s the off-ball targets otherwise flip at every loose ball
    # and the forwards never arrive. False = both defend.
    attack_shape_on_loose_last_touch: bool = False
    # Ball-relative depth floor in the attacking shape, (full back, centre midfielder, wide
    # midfielder) metres relative to the team-frame ball x: with the ball at or beyond
    # attack_ball_relative_from_x_m those off-ball roles stand no deeper than ball x + offset
    # (never beyond the onside limit); the anchor alone (0.35 of ball x on a fixed depth) leaves the
    # midfield far behind the ball. None = off.
    attack_ball_relative_floor_m: tuple[float, float, float] | None = None
    attack_ball_relative_from_x_m: float = 0.0
    # Ground-pass completion also prices the receiver's marker: lane completion is multiplied
    # by 1 - w (1 - sigmoid(slope (marker_eta - ball_eta))), marker_eta = (receiver-to-nearest-
    # opponent distance - reach) / that opponent's max speed, ball_eta = pass distance / (0.8 x
    # expected release speed). Lane completion alone ignores the marker and overestimates short
    # passes. 0 = off.
    # A pressed receiver of a ground ball takes the first touch at this control power away
    # from the nearest opponent (turned toward goal by reception_first_touch_away_goal_weight)
    # instead of cushioning it toward himself, where he is easily challenged. Power x control_request_speed_max_mps
    # is the ball's speed relative to the receiver. None = off.
    # Open-play lofted long passes: receivers at least long_aerial_min_m away and 10 m forward
    # also get the aerial-route evaluation (otherwise only crosses and corners do), launched
    # at this signed launch. Ground lanes of 30 m+ rarely clear, so without it long passes
    # are rare. None = off.
    long_aerial_launch: float | None = None
    long_aerial_min_m: float = 30.0
    # A lofted long pass may be contested: an opponent may reach the ball up to this margin
    # before the receiver. Such a pass is scored with long_aerial_contested_completion
    # (about the real completion rate of 30 m+ open-play passes). 0 = receiver first only.
    long_aerial_contested_margin_s: float = 0.0
    long_aerial_contested_completion: float = 0.55
    reception_first_touch_away_power: float | None = None
    reception_first_touch_away_goal_weight: float = 0.5
    pass_reception_contest_weight: float = 0.0
    pass_reception_contest_reach_m: float = 1.2
    pass_reception_contest_slope_per_s: float = 6.0
    defend_width_scale: float = 0.92
    goalkeeper_claim_radius_m: float = 2.0
    goalkeeper_claim_horizon_s: float = 0.1
    goalkeeper_receiver_penalty: float = 3.0
    own_goal_hazard_margin_m: float = 2.0
    own_goal_hazard_overrun_m: float = 30.0
    own_goal_hazard_penalty: float = 6.0
    # x-only compression that preserves the outfield team centroid and y.
    attack_longitudinal_compression: float = 0.95
    defend_longitudinal_compression: float = 0.98
    own_goal_line_hazard_penalty: float = 2.0
    goalkeeper_intercept_horizon_s: float = 1.5
    goalkeeper_intercept_radius_m: float = 3.0
    goalkeeper_intercept_max_ball_speed_mps: float = 12.0
    # Short velocity lead so the goalkeeper anchor does not just trail the current ball position on slow
    # carries/crosses. Fast shots are outside the intercept speed gate and are not predicted.
    goalkeeper_position_ball_lead_s: float = 0.12
    # Optional early goalkeeper close-down against a central ball carrier.
    # Zero = off.
    goalkeeper_carrier_rush_distance_m: float = 0.0
    goalkeeper_carrier_rush_standoff_m: float = 1.5
    goalkeeper_goal_line_guard_depth_m: float = 0.0
    goal_mouth_screen_depth_m: float = 0.0
    balance_goalkeeper_goal_line_guard_depth_m: float = 1.25
    balance_goal_mouth_screen_depth_m: float = 5.0
    balance_goal_mouth_screen_min_control_ticks: int = 10
    balance_carrier_defense_distance_m: float = 0.0
    balance_carrier_goalkeeper_distance_m: float = 0.0
    balance_carrier_goalkeeper_depth_m: float = 0.0
    balance_carrier_min_episode_ticks: int = 0
    balance_carrier_cover_enabled: bool = False
    balance_carrier_cover_blend: float = 1.0
    balance_carrier_cover_ramp_m: float = 0.0
    balance_carrier_lane_enabled: bool = False
    balance_goalkeeper_wide_carrier_distance_m: float = 0.0
    balance_goalkeeper_wide_lateral_limit_m: float = 0.0
    balance_wide_screen_distance_m: float = 0.0
    balance_wide_screen_min_episode_ticks: int = 3
    balance_wide_screen_min_goalward_speed_mps: float = 0.0
    balance_wide_screen_min_inward_speed_mps: float = 0.0
    balance_wide_cover_distance_m: float = 0.0
    balance_wide_cover_blend: float = 0.0
    goalkeeper_carrier_hand_challenge_enabled: bool = True
    goalkeeper_carrier_foul_avoidance_threshold: float = 0.6
    # Plans whose goalkeeper uses the carrier hand challenge (bit mask over plan
    # IDs). Separate from solo_defense_plan_mask so BALANCE keeps its outfield
    # defence but its keeper still challenges a carrier in reach.
    goalkeeper_carrier_challenge_plan_mask: int = 0b1111
    # Let the goalkeeper challenge out to its legal hand reach
    # (ContactPhysics.goalkeeper_radius_m) instead of the outfield challenge reach.
    goalkeeper_challenge_hand_reach: bool = True
    # A goalkeeper holding the ball keeps it (MOVE) while an opponent is within this
    # distance, until it has held for goalkeeper_hold_max_control_ticks. 0 = off.
    goalkeeper_hold_pressure_distance_m: float = 3.0
    goalkeeper_hold_max_control_ticks: int = 50
    # A keeper in hand reach but beyond standing reach (goalkeeper_standing_radius_m)
    # of an approaching carrier closes in instead of diving, if the predicted gap
    # within this horizon falls to standing reach. A full-extension hand challenge
    # loses more often and adds dive recovery. 0 = challenge at full hand reach.
    goalkeeper_standing_challenge_horizon_s: float = 0.2
    # Extra closing speed credited to the keeper's own approach in that prediction.
    goalkeeper_standing_challenge_approach_mps: float = 0.0
    # Attack-style preferences. Zero/False = off.
    # Cross: open-play aerial service from a wide final-third carrier to a box receiver.
    cross_preference_gain: float = 4.0
    # Minimum aerial-route score for an open-play cross by a plan in
    # attack_style_plan_mask (corners and other plans keep 0.65).
    cross_route_min_score: float = 0.45
    # Contested open-play cross: allow a deliverable cross when an opponent may arrive
    # first by at most this margin (s). 0 disables (strictly safe crosses only).
    cross_contested_margin_s: float = 0.3  # attack_style_plan_mask plans only
    cross_contested_quality: float = 0.45
    cross_contested_completion: float = 0.40
    # Cross trigger: a wide carrier at least this deep (or pressed) with a deliverable
    # box receiver crosses instead of recycling along the wing. 0 disables.
    cross_force_depth_m: float = 32.0
    # Through ball: forward pass to an onside receiver already running past the line.
    through_ball_gain: float = 3.0
    through_ball_min_run_speed_mps: float = 3.5
    through_ball_lead_s: float = 1.0
    through_ball_min_completion: float = 0.65
    # Long pass: open-play forward service of at least long_pass_min_m.
    long_pass_gain: float = 2.0
    long_pass_min_m: float = 30.0
    long_pass_min_completion: float = 0.70
    # Wing outlet: forward service to a wide receiver in the attacking half, which
    # creates the crossing positions that open-play crosses start from.
    wing_outlet_gain: float = 0.0
    wing_outlet_min_x_m: float = 15.0
    # Tactical plans that use the attack-style options, as a bit mask over plan IDs
    # (bit i = RuleTacticalPlan i). 0b1111 applies them to all four plans.
    attack_style_plan_mask: int = 0b0110
    # Plans (bit mask) that also get the through-ball preference alone, without the cross,
    # long-pass and wing styles (e.g. 0b1000: TIKI_TAKA's short combinations end in a ball in
    # behind). 0 = off.
    through_ball_extra_plan_mask: int = 0
    # Plans (bit mask) that switch play under pressure when no safe forward outlet is open
    # (designed for POSSESSION only, 0b0100).
    pressure_escape_plan_mask: int = 0b0100
    # Open-play cross launch for plans in attack_style_plan_mask (0 = cross_launch).
    # A higher launch clears a presser standing off the crosser.
    attack_cross_launch: float = 0.35
    # Macro bonus that lets a style pass beat CONTROL when its target was selected.
    attack_style_macro_bonus: float = 0.25
    # Off-ball box occupation while a teammate carries the ball wide in the final third.
    cross_box_run_enabled: bool = True
    cross_box_run_min_depth_m: float = 30.0
    cross_box_runners: int = 2
    # Extra plans (bit mask) that get the open-play cross options (cross preference, contested crosses, cross
    # launch, cross box runs) without the other attack styles of attack_style_plan_mask. 0 = off.
    cross_extra_plan_mask: int = 0
    # If > 0: the carrier depth (team frame x) from which the cross box runs start, instead of
    # max(cross_min_depth_m, cross_box_run_min_depth_m).
    cross_box_run_from_x_m: float = 0.0
    # Wide hold (plans in attack_style_plan_mask | cross_extra_plan_mask): a carrier at x >= wide_hold_from_x_m and
    # |y| >= cross_min_width_m, not pressed, whose selected pass is not a cross, gets at least this CONTROL macro
    # value while his control lasts less than wide_hold_max_ticks. 0 = off.
    # Cross to a runner (plans in attack_style_plan_mask | cross_extra_plan_mask): from a cross origin, a team-mate
    # outside the box moving at 2 m/s or more whose position after this lead (s) is inside the box is evaluated and
    # served at that point, as real crosses mostly meet a runner arriving during the flight. 0 = off.
    cross_runner_lead_s: float = 0.0
    wide_hold_control_value: float = 0.0
    wide_hold_from_x_m: float = 25.0
    wide_hold_max_ticks: int = 25
    # Pass to a space (plans in attack_style_plan_mask | cross_extra_plan_mask): from a cross origin, a team-mate
    # outside the box who reaches one of cross_space_points (metres from the goal line, metres toward the ball's
    # side; default near post, penalty spot, far post) within this time (straight line at max speed) is a
    # candidate aimed at the point where he beats the opponents by the most, raced in the air from where he is.
    # 0 = off.
    cross_space_max_eta_s: float = 0.0
    cross_space_points: tuple = ((6.0, 2.5), (11.0, 0.0), (6.0, -3.5))
    # Wide release (every plan): a carrier at x >= wide_release_from_x_m and |y| >= cross_min_width_m in open play
    # uses this pass release window: no pass while the nearest opponent is within about wide_release_close_m plus
    # 28 % of the gap to wide_release_useful_m, the full pass value from wide_release_useful_m, and the urgency
    # bonus between one and two useful distances. 0 = off (challenge reach 1.51 m and pressure distance 4 m).
    wide_release_close_m: float = 0.0
    wide_release_useful_m: float = 4.0
    wide_release_from_x_m: float = 17.5
    # With the wide release window on: the carrier's CONTROL value there is cut by this share times the pressure
    # urgency (1 within one useful distance, 0 beyond two).
    wide_release_control_cut: float = 0.0
    # Central box run: while a team-mate carries the ball at or beyond central_box_run_from_x_m (team frame)
    # outside the cross phase, the central_box_runners most advanced off-ball team-mates (every plan) run to
    # central slots central_box_run_slot_m from the goal line (capped at the onside limit): the first just
    # off the centre on the far side from the ball, the second wider on the ball side. They are box runners
    # (not smoothed under offball_smoothing_role_mask 225). 0 = off.
    central_box_runners: int = 0
    central_box_run_from_x_m: float = 17.5
    central_box_run_slot_m: float = 9.0
    # Box receiver preference: in open play, a legal team-mate inside the opponent box who is at least
    # box_receiver_min_gain_m nearer the goal centre than the carrier, with a lane completion at or above
    # pass_completion_threshold, gets box_receiver_pass_gain x completion added to his receiver score and,
    # when he is the chosen target, box_receiver_macro_bonus x completion added to the PASS macro value
    # (against CONTROL), so carriers pass into the box instead of dribbling on. 0 = off.
    box_receiver_pass_gain: float = 0.0
    box_receiver_macro_bonus: float = 0.0
    box_receiver_min_gain_m: float = 3.0
    # Off-ball run in behind by the most advanced forward while a teammate carries.
    through_run_enabled: bool = False
    through_run_depth_m: float = 8.0
    # Line runs: while a team-mate carries the ball, the line_runners most advanced off-ball
    # team-mates (plans in line_run_plan_mask) that are no more than line_run_behind_carrier_m behind the carrier
    # and within line_run_window_m of the onside limit hold the shoulder of the last line (line_run_shoulder_m
    # onside) in a lane pulled line_run_inside_share toward the goal centre; an onside runner within
    # line_run_break_distance_m of the limit breaks for a point line_run_depth_m beyond it (at most
    # line_run_goal_margin_m from the goal line) while the carrier is unpressed and at least line_run_from_x_m deep,
    # and returns to the shoulder once past it. They are through runners (not smoothed). 0 = off.
    line_runners: int = 0
    # Per plan (BALANCE, GEGENPRESSING, POSSESSION, TIKI_TAKA): runners for that plan instead of line_runners, each
    # in [0, line_runners] (line_runners is the cap and must be > 0 for any run). None = line_runners for every plan.
    line_run_plan_runners: tuple[int, int, int, int] | None = None
    line_run_plan_mask: int = 0b1111
    line_run_window_m: float = 12.0
    line_run_behind_carrier_m: float = 5.0
    line_run_shoulder_m: float = 1.0
    line_run_break_distance_m: float = 2.5
    line_run_depth_m: float = 10.0
    line_run_goal_margin_m: float = 6.0
    line_run_inside_share: float = 0.3
    line_run_from_x_m: float = -15.0
    # If > 0: the carrier counts as free for the break when his nearest opponent is at least this far (instead of
    # outside pressure_distance_m, which carriers rarely are, so runs seldom break).
    line_run_free_distance_m: float = 0.0
    # Pass to a breaking runner (plans in line_run_plan_mask): a legal team-mate at least 3 m ahead of the carrier,
    # running forward at line_run_pass_min_speed_mps or more, onside now and led (through_ball_lead_s) at least
    # 1 m past the onside limit, with lane completion >= pass_completion_threshold, gets line_run_pass_gain x
    # completion on his receiver score and, as the target, line_run_macro_bonus x completion on the PASS macro
    # value (against CONTROL); line runs alone almost never get the ball. 0 = off.
    line_run_pass_gain: float = 0.0
    line_run_macro_bonus: float = 0.0
    line_run_pass_min_speed_mps: float = 3.0
    # Lower first-time shot quality threshold for airborne balls in the box (headers).
    aerial_shot_quality_relief: float = 0.0
    # Solo-dribble defence. Zero/False = off.
    # Goalkeeper drops toward the goal line when the ball is this close to it, closing
    # the corridor between the keeper and the line that byline dribbles exploit.
    goalkeeper_byline_guard_distance_m: float = 8.0
    goalkeeper_byline_guard_min_depth_m: float = 0.45
    # Only guard the line when the ball is at least this far wide of the centre line.
    goalkeeper_byline_guard_min_abs_y_m: float = 4.5
    # A trailing chaser/presser runs to the carrier's projected goal-side point.
    carrier_cutoff_lead_s: float = 0.5
    carrier_cutoff_goal_distance_m: float = 35.0
    # One outfield defender covers the goal mouth while a carrier is in the byline channel.
    byline_mouth_defender_enabled: bool = True
    # Plans (bit mask over plan IDs) that use the three options above and the
    # goalkeeper carrier hand challenge. 0b1111 applies them to all plans; the
    # default leaves BALANCE on its own goal-line guard and screens.
    solo_defense_plan_mask: int = 0b1110
    # Rest defence: the two deepest outfield defenders stay this far goal-side of an
    # opposing carrier (0 = off) so a dribbler cannot run into an empty back line.
    rest_defense_depth_m: float = 0.0
    rest_defense_goal_distance_m: float = 45.0
    # Share of GEGENPRESSING-style pressing per plan (BALANCE, GEGENPRESSING,
    # POSSESSION, TIKI_TAKA): defensive depth, counterpress time and cover, the 2 m
    # line shift, the local squeeze and the press on a fresh receiver. Each plan
    # moves from its own setting (GEGENPRESSING: from BALANCE's) toward
    # GEGENPRESSING's design value. (0, 1, 0, 0) keeps every plan as designed.
    plan_press_intensity: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 0.0)
    # Per-plan pass preferences and fullback advance (BALANCE, GEGENPRESSING,
    # POSSESSION, TIKI_TAKA). Defaults are the designed plan values.
    plan_short_pass_gain: tuple[float, float, float, float] = (0.0, 0.50, 0.35, 0.90)
    plan_direct_pass_gain: tuple[float, float, float, float] = (0.0, 0.60, 0.70, 0.00)
    plan_fullback_advance_m: tuple[float, float, float, float] = (0.0, 2.0, 1.5, 0.0)
    # Per-plan close support while the team has the ball (BALANCE, GEGENPRESSING, POSSESSION,
    # TIKI_TAKA): midfielders and wide players drop toward the ball (up to 2.5 m deeper) and
    # toward its side (up to 3 m) times this weight, offering short options. Default is
    # TIKI_TAKA's designed 0.65.
    plan_close_support: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.65)
    # Per-plan pass progression bonus: the pass macro value is scaled by (pass scale + this
    # x forward progress as a fraction of the half-length). None keeps the designed profile
    # (0, 0.06, 0.14, 0).
    plan_pass_progress_bonus: tuple[float, float, float, float] | None = None
    # Per-plan completion floor for the short-pass preference when the passer is in his own
    # third (x < -field_half_length_m / 3): build-up short passes earn the bonus only when this
    # safe. None keeps the general floor 0.65 everywhere.
    plan_own_third_short_completion: tuple[float, float, float, float] | None = None
    # TIKI_TAKA's short-combination bonus (a short forward pass to a receiver with a further
    # forward outlet) applies from this passer depth (team frame, m; designed 10 = opponent half).
    tiki_chain_min_passer_x: float = 10.0
    penalty_area_length_m: float = 16.5
    penalty_area_half_width_m: float = 20.16
    field_half_length_m: float = 52.5
    field_half_width_m: float = 34.0
    ball_radius_m: float = 0.11

    def __post_init__(self) -> None:
        press = tuple(float(v) for v in self.plan_press_intensity)
        if len(press) != 4 or not all(0.0 <= v <= 1.0 for v in press):
            raise ValueError("plan_press_intensity must be 4 values in [0, 1]")
        object.__setattr__(self, "plan_press_intensity", press)
        for name, upper in (("plan_short_pass_gain", 3.0), ("plan_direct_pass_gain", 3.0),
                            ("plan_fullback_advance_m", 10.0), ("plan_close_support", 2.0)):
            values = tuple(float(v) for v in getattr(self, name))
            if len(values) != 4 or not all(0.0 <= v <= upper for v in values):
                raise ValueError(f"{name} must be 4 values in [0, {upper}]")
            object.__setattr__(self, name, values)
        if self.plan_pass_progress_bonus is not None:
            values = tuple(float(v) for v in self.plan_pass_progress_bonus)
            if len(values) != 4 or not all(0.0 <= v <= 0.5 for v in values):
                raise ValueError("plan_pass_progress_bonus must be None or 4 values in [0, 0.5]")
            object.__setattr__(self, "plan_pass_progress_bonus", values)
        if not -52.5 <= float(self.tiki_chain_min_passer_x) <= 52.5:
            raise ValueError("tiki_chain_min_passer_x must be in [-52.5, 52.5] m")
        if self.plan_own_third_short_completion is not None:
            values = tuple(float(v) for v in self.plan_own_third_short_completion)
            if len(values) != 4 or not all(0.0 <= v <= 1.0 for v in values):
                raise ValueError("plan_own_third_short_completion must be None or 4 values in [0, 1]")
            object.__setattr__(self, "plan_own_third_short_completion", values)
        nonnegative = (
            "shoot_distance_m",
            "challenge_distance_m",
            "challenge_context_logit_limit",
            "challenge_penalty_area_probability_cap",
            "challenge_proximity_gain",
            "challenge_opportunity_gain",
            "challenge_foul_avoidance_gain",
            "challenge_success_favourability_floor",
            "challenge_emergency_goal_distance_m",
            "receive_distance_m",
            "loose_contact_arm_horizon_s",
            "loose_contact_arm_rival_distance_m",
            "attack_pass_flight_min_speed_mps",
            "pressure_distance_m",
            "pass_release_lookahead_s",
            "pass_lead_m",
            "pass_arrival_speed_mps",
            "pass_lead_time_cap_s",
            "pass_lead_distance_cap_m",
            "planned_receiver_forward_lead_m",
            "planned_receiver_velocity_lead_s",
            "kick_speed_max_mps",
            "opponent_reaction_s",
            "pass_lane_opponent_acceleration_mps2",
            "opponent_intercept_speed_mps",
            "pass_lane_softness_m",
            "receiver_cover_speed_mps",
            "pass_completion_gain",
            "pass_reception_gain",
            "pass_distance_penalty_per_m",
            "receiver_arrival_distance_fraction",
            "progressive_pass_value_gain",
            "backward_pass_penalty",
            "pass_completion_threshold",
            "progressive_pass_min_m",
            "pressure_cover_distance_m",
            "pressure_cover_ball_lead_s",
            "marking_activation_distance_m",
            "stamina_conservation_knee",
            "stamina_budget_end_long",
            "stamina_budget_pace_floor",
            "stamina_budget_margin",
            "stamina_budget_duel_m",
            "cover_fatigue_power_floor",
            "ball_side_follow_asymmetry",
            "box_threat_distance_m",
            "box_collapse_compression",
            "box_lane_guard_strength",
            "box_runner_tracking_strength",
            "wingback_advance_m",
            "lead_protection_attack_depth_retreat_m",
            "lead_protection_fullback_retreat_m",
            "challenge_contain_distance_m",
            "challenge_contain_standoff_m",
            "challenge_retry_lead_s",
            "marking_goal_side_m",
            "marking_goal_side_per_ball_m",
            "marking_goal_side_max_m",
            "marking_lead_s",
            "aerial_intercept_height_m",
            "aerial_intercept_horizon_s",
            "ground_intercept_horizon_s",
            "ground_intercept_velocity_factor",
            "gravity_mps2",
            "goal_width_m",
            "shot_target_half_width_fraction",
            "shot_aim_noise_fraction",
            "shot_aim_clean_base_scale",
            "shot_aim_distance_gain",
            "shot_aim_pressure_gain",
            "shot_aim_alignment_gain",
            "shot_aim_fatigue_gain",
            "shot_aim_noise_max_fraction",
            "shot_block_radius_m",
            "shot_quality_threshold",
            "shot_pressure_quality_floor",
            "outside_box_shot_quality_margin",
            "shot_range_weight",
            "shot_opening_weight",
            "shot_centrality_weight",
            "shot_pass_tradeoff",
            "long_shot_distance_m",
            "long_shot_centrality_min",
            "shot_value_gain",
            "shot_forced_distance_fraction",
            "outside_box_shot_macro_scale",
            "inside_box_transition_shot_floor",
            "inside_box_control_macro_scale",
            "inside_box_recycle_pass_scale",
            "inside_box_receiver_shot_gain",
            "first_time_shot_quality_threshold",
            "rebound_shot_quality_threshold",
            "close_shot_distance_m",
            "close_shot_power",
            "turnover_shot_value_scale",
            "boundary_control_margin_m",
            "boundary_control_power",
            "dribble_control_power",
            "dribble_evasion_gain",
            "dribble_space_radius_m",
            "cross_min_depth_m",
            "cross_min_width_m",
            "cross_min_power",
            "cross_launch",
            "cross_space_max_eta_s",
            "wide_release_close_m",
            "wide_release_useful_m",
            "wide_release_control_cut",
            "attack_support_catchup_m",
            "clearance_carry_m",
            "clearance_avoid_opponent_m",
            "pass_lane_contact_reach_m",
            "goalkeeper_distribution_carry_m",
            "aerial_carry_factor",
            "restart_fallback_power",
            "kickoff_min_receiver_distance_m",
            "counterpress_cover_distance_m",
            "quick_relay_completion_floor",
            "quick_relay_alignment_floor",
            "quick_relay_arrival_advantage_floor",
            "quick_relay_value_bonus",
            "pressure_escape_completion_floor",
            "pressure_escape_trailing_exempt_m",
            "early_release_distance_m",
            "early_release_completion",
            "press_jockey_standoff_m",
            "pass_flight_concede_standoff_m",
            "press_zone_standoff_per_goal_m",
            "pressure_cover_per_goal_m",
            "pressure_cover_max_m",
            "press_zone_standoff_max_m",
            "carrier_space_trailing_exempt_m",
            "release_urgency_control_floor",
            "carry_shot_opportunity_cost",
            "carry_pass_opportunity_cost",
            "shot_blocked_lane_value_scale",
            "shot_lane_block_distance_m",
            "shot_lane_block_offset_m",
            "defend_goal_side_distance_m",
            "defend_goal_side_margin_m",
            "defend_goal_side_recovery_power",
            "defend_goal_side_lane_pull",
            "defend_goal_side_press_standoff_m",
            "defend_goal_side_mouth_distance_m",
            "defend_goal_side_mouth_depth_m",
            "defend_goal_side_mouth_spacing_m",
            "attack_longitudinal_compression",
            "defend_longitudinal_compression",
            "progressive_carry_release_completion",
            "progressive_carry_release_m",
            "pass_macro_value_scale",
            "progressive_pass_macro_scale",
            "attack_ball_follow_x",
            "attack_ball_follow_y",
            "defend_ball_follow_x",
            "defend_ball_follow_y",
            "attack_width_scale",
            "offside_shoulder_margin_m",
            "defend_width_scale",
            "goalkeeper_claim_radius_m",
            "goalkeeper_claim_horizon_s",
            "goalkeeper_receiver_penalty",
            "own_goal_hazard_margin_m",
            "own_goal_hazard_overrun_m",
            "own_goal_hazard_penalty",
            "own_goal_line_hazard_penalty",
            "goalkeeper_intercept_horizon_s",
            "goalkeeper_intercept_radius_m",
            "goalkeeper_intercept_max_ball_speed_mps",
            "goalkeeper_position_ball_lead_s",
            "goalkeeper_carrier_rush_distance_m",
            "goalkeeper_carrier_rush_standoff_m",
            "goalkeeper_goal_line_guard_depth_m",
            "goal_mouth_screen_depth_m",
            "balance_goalkeeper_goal_line_guard_depth_m",
            "balance_goal_mouth_screen_depth_m",
            "balance_carrier_defense_distance_m",
            "balance_carrier_goalkeeper_distance_m",
            "balance_carrier_goalkeeper_depth_m",
            "balance_carrier_cover_blend",
            "balance_carrier_cover_ramp_m",
            "balance_goalkeeper_wide_carrier_distance_m",
            "balance_goalkeeper_wide_lateral_limit_m",
            "balance_wide_screen_distance_m",
            "balance_wide_screen_min_goalward_speed_mps",
            "balance_wide_screen_min_inward_speed_mps",
            "balance_wide_cover_distance_m",
            "balance_wide_cover_blend",
            "penalty_area_length_m",
            "penalty_area_half_width_m",
        )
        for name in nonnegative:
            if require_float32_representable(name, getattr(self, name)) < 0.0:
                raise ValueError(f"{name} must be non-negative")
        field_half_length, field_half_width = require_float32_field_half_extent(
            (self.field_half_length_m, self.field_half_width_m),
            name="rule policy field_half_extent",
        )
        object.__setattr__(self, "field_half_length_m", field_half_length)
        object.__setattr__(self, "field_half_width_m", field_half_width)
        object.__setattr__(self, "goal_width_m", float(np.float32(self.goal_width_m)))
        object.__setattr__(
            self,
            "boundary_control_margin_m",
            float(np.float32(self.boundary_control_margin_m)),
        )
        BallGeometry(radius_m=self.ball_radius_m)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            maximum_position_delta = np.float32(2.0) * np.maximum(
                np.float32(self.field_half_length_m),
                np.float32(self.field_half_width_m),
            ) + np.maximum(
                np.float32(self.pressure_cover_distance_m),
                np.float32(self.counterpress_cover_distance_m),
            )
            maximum_cover_component = maximum_position_delta + (
                np.float32(self.pressure_cover_ball_lead_s)
                * np.float32(_PRESSURE_COVER_SPEED_ENVELOPE_MPS)
            )
            maximum_cover_distance_squared = (
                np.float32(2.0) * maximum_cover_component * maximum_cover_component
            )
        if not np.isfinite(maximum_cover_distance_squared):
            raise ValueError(
                "the float32 squared cover-target distance of pressure_cover_ball_lead_s "
                "must be finite"
            )
        represented_kick_speed = np.float32(self.kick_speed_max_mps)
        represented_arrival_speed = np.float32(self.pass_arrival_speed_mps)
        if represented_kick_speed < np.finfo(np.float32).tiny:
            raise ValueError(
                "kick_speed_max_mps must be at least the smallest positive float32 normal"
            )
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            kick_speed_reciprocal = np.reciprocal(represented_kick_speed)
        if not np.isfinite(kick_speed_reciprocal):
            raise ValueError("the float32 reciprocal of kick_speed_max_mps must be finite")
        if represented_arrival_speed > represented_kick_speed:
            raise ValueError(
                "pass_arrival_speed_mps must be at most kick_speed_max_mps"
            )
        for name in (
            "pass_arrival_speed_mps",
            "shoot_distance_m",
            "challenge_distance_m",
            "receive_distance_m",
            "pressure_distance_m",
            "shot_block_radius_m",
            "marking_activation_distance_m",
            "dribble_space_radius_m",
            "kickoff_min_receiver_distance_m",
        ):
            represented = np.float32(getattr(self, name))
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                squared = represented * represented
            if not np.isfinite(squared):
                raise ValueError(f"{name} must have a finite float32 square")
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            goalkeeper_claim_extent = np.float32(
                np.float32(self.goalkeeper_claim_radius_m)
                + np.float32(self.ball_radius_m)
            )
            goalkeeper_claim_squared = goalkeeper_claim_extent * goalkeeper_claim_extent
        if not np.isfinite(goalkeeper_claim_squared):
            raise ValueError(
                "the float32 square of goalkeeper_claim_radius_m + ball_radius_m "
                "must be finite"
            )
        for name in (
            "shot_launch",
            "clearance_launch",
            "goalkeeper_distribution_launch",
        ):
            signed_launch = require_float32_representable(name, getattr(self, name))
            if not -1.0 <= signed_launch <= 1.0:
                raise ValueError(f"{name} must be in [-1, 1]")
        if self.aerial_carry_factor <= 0.0 or self.aerial_carry_factor > 1.0:
            raise ValueError("aerial_carry_factor must be in (0, 1]")
        if self.press_jockey_arrival_s is not None and self.press_jockey_arrival_s <= 0.0:
            raise ValueError("press_jockey_arrival_s must be None or positive")
        if self.press_jockey_close_speed_mps is not None and not (
            np.isfinite(self.press_jockey_close_speed_mps) and self.press_jockey_close_speed_mps > 0.0
        ):
            raise ValueError("press_jockey_close_speed_mps must be None or positive")
        if self.press_zone_standoff_per_goal_m > 0.0 and (
            self.press_zone_standoff_max_m < self.press_jockey_standoff_m
        ):
            raise ValueError("press_zone_standoff_max_m must be at least press_jockey_standoff_m")
        if self.pressure_cover_per_goal_m > 0.0 and self.pressure_cover_max_m < self.pressure_cover_distance_m:
            raise ValueError("pressure_cover_max_m must be at least pressure_cover_distance_m")
        if self.pass_flight_concede_margin_s is not None and self.pass_flight_concede_margin_s < 0.0:
            raise ValueError("pass_flight_concede_margin_s must be None or non-negative")
        if self.ground_intercept_velocity_factor > 1.0:
            raise ValueError("ground_intercept_velocity_factor must be at most 1")
        defensive_depth = require_float32_representable(
            "defensive_depth_m", self.defensive_depth_m
        )
        clearance_depth = require_float32_representable(
            "clearance_depth_m", self.clearance_depth_m
        )
        if abs(defensive_depth) > self.field_half_length_m:
            raise ValueError("defensive_depth_m must be inside the field")
        if self.offball_arrival_time_s is not None:
            arrival = require_float32_representable("offball_arrival_time_s", self.offball_arrival_time_s)
            if not 0.0 < arrival <= 10.0:
                raise ValueError("offball_arrival_time_s must be in (0, 10]")
        if self.offball_arrival_stop_decel_mps2 is not None:
            decel = require_float32_representable("offball_arrival_stop_decel_mps2", self.offball_arrival_stop_decel_mps2)
            if not 0.0 < decel <= 20.0:
                raise ValueError("offball_arrival_stop_decel_mps2 must be in (0, 20]")
        if not isinstance(self.offball_urgent_defending_only, bool):
            raise TypeError("offball_urgent_defending_only must be a bool")
        if self.offball_urgent_plan_ball_distance_m is not None:
            radii = tuple(float(v) for v in self.offball_urgent_plan_ball_distance_m)
            if len(radii) != len(RuleTacticalPlan) or not all(0.0 <= r <= 105.0 for r in radii):
                raise ValueError("offball_urgent_plan_ball_distance_m must be 4 values in [0, 105]")
            object.__setattr__(self, "offball_urgent_plan_ball_distance_m", radii)
        if isinstance(self.offball_urgent_attack_plan_mask, bool) or not isinstance(self.offball_urgent_attack_plan_mask, int):
            raise TypeError("offball_urgent_attack_plan_mask must be an int")
        if not 0 <= self.offball_urgent_attack_plan_mask < (1 << len(RuleTacticalPlan)):
            raise ValueError("offball_urgent_attack_plan_mask must be in [0, 2^plans)")
        if self.offball_smoothing_role_mask is not None:
            if isinstance(self.offball_smoothing_role_mask, bool) or not isinstance(self.offball_smoothing_role_mask, int):
                raise TypeError("offball_smoothing_role_mask must be an int")
            if not 0 <= self.offball_smoothing_role_mask < (1 << 19):
                raise ValueError("offball_smoothing_role_mask must be in [0, 2^19)")
        if self.role_selection_lead_s is not None:
            lead = require_float32_representable("role_selection_lead_s", self.role_selection_lead_s)
            if not 0.0 < lead <= 2.0:
                raise ValueError("role_selection_lead_s must be in (0, 2]")
        if self.possession_dribble_hold_m is not None:
            hold = require_float32_representable("possession_dribble_hold_m", self.possession_dribble_hold_m)
            if not 0.0 < hold <= 10.0:
                raise ValueError("possession_dribble_hold_m must be in (0, 10]")
        if not isinstance(self.offball_arrival_defending_needs_opponent_touch, bool):
            raise TypeError("offball_arrival_defending_needs_opponent_touch must be a bool")
        if self.offball_arrival_defending_ball_distance_m is not None:
            far = require_float32_representable(
                "offball_arrival_defending_ball_distance_m", self.offball_arrival_defending_ball_distance_m)
            if not 0.0 <= far <= 120.0:
                raise ValueError("offball_arrival_defending_ball_distance_m must be in [0, 120]")
        if self.offball_arrival_attack_time_s is not None:
            attack_arrival = require_float32_representable(
                "offball_arrival_attack_time_s", self.offball_arrival_attack_time_s
            )
            if not 0.0 < attack_arrival <= 10.0:
                raise ValueError("offball_arrival_attack_time_s must be in (0, 10]")
        if not 0.0 <= self.offball_arrival_power_floor <= 1.0:
            raise ValueError("offball_arrival_power_floor must be in [0, 1]")
        if self.carrier_pace_between_touches_m is not None:
            between = require_float32_representable(
                "carrier_pace_between_touches_m", self.carrier_pace_between_touches_m)
            if not 0.0 < between <= 10.0:
                raise ValueError("carrier_pace_between_touches_m must be in (0, 10]")
        if self.dribble_pressed_control_power is not None:
            pressed_touch = require_float32_representable(
                "dribble_pressed_control_power", self.dribble_pressed_control_power)
            if not 0.0 <= pressed_touch <= 1.0:
                raise ValueError("dribble_pressed_control_power must be in [0, 1]")
        if self.carrier_pressed_move_power is not None:
            pressed = require_float32_representable("carrier_pressed_move_power", self.carrier_pressed_move_power)
            if not 0.0 < pressed <= 1.0:
                raise ValueError("carrier_pressed_move_power must be in (0, 1]")
        if self.offball_urgent_limit_scale is not None and not (
            require_float32_representable("offball_urgent_limit_scale", self.offball_urgent_limit_scale) >= 1.0
        ):
            raise ValueError("offball_urgent_limit_scale must be at least 1")
        if require_float32_representable("offball_urgent_ball_distance_m", self.offball_urgent_ball_distance_m) < 0.0:
            raise ValueError("offball_urgent_ball_distance_m must be non-negative")
        if require_float32_representable("offball_speed_deadband_mps", self.offball_speed_deadband_mps) < 0.0:
            raise ValueError("offball_speed_deadband_mps must be non-negative")
        if self.offball_turn_limit_deg is not None:
            turn = require_float32_representable("offball_turn_limit_deg", self.offball_turn_limit_deg)
            if not 0.0 < turn <= 180.0:
                raise ValueError("offball_turn_limit_deg must be in (0, 180]")
        for name in ("offball_accel_limit_mps2", "offball_decel_limit_mps2"):
            if getattr(self, name) is not None:
                limit = require_float32_representable(name, getattr(self, name))
                if not limit > 0.0:
                    raise ValueError(f"{name} must be positive")
        if self.stamina_pace_short_high is not None:
            high = require_float32_representable("stamina_pace_short_high", self.stamina_pace_short_high)
            low = require_float32_representable("stamina_pace_short_low", self.stamina_pace_short_low)
            if not 0.0 <= low < high <= 1.0:
                raise ValueError("stamina_pace_short_low < stamina_pace_short_high is required, both in [0, 1]")
            for name in ("stamina_pace_offball_floor", "stamina_pace_chaser_floor", "stamina_pace_carrier_floor"):
                floor = require_float32_representable(name, getattr(self, name))
                if not 0.0 < floor <= 1.0:
                    raise ValueError(f"{name} must be in (0, 1]")
        if self.carrier_free_move_power is not None:
            pace = require_float32_representable("carrier_free_move_power", self.carrier_free_move_power)
            if not 0.0 < pace <= 1.0:
                raise ValueError("carrier_free_move_power must be in (0, 1]")
        if self.carrier_unsupported_move_power is not None:
            pace = require_float32_representable(
                "carrier_unsupported_move_power", self.carrier_unsupported_move_power)
            if not 0.0 < pace <= 1.0:
                raise ValueError("carrier_unsupported_move_power must be in (0, 1]")
        if isinstance(self.carrier_unsupported_max_ahead, bool) or not isinstance(
                self.carrier_unsupported_max_ahead, int) or not 0 <= self.carrier_unsupported_max_ahead <= 9:
            raise ValueError("carrier_unsupported_max_ahead must be an integer in [0, 9]")
        if not -52.5 <= require_float32_representable(
                "carrier_unsupported_from_x_m", self.carrier_unsupported_from_x_m) <= 52.5:
            raise ValueError("carrier_unsupported_from_x_m must be in [-52.5, 52.5]")
        if isinstance(self.central_box_runners, bool) or not isinstance(self.central_box_runners, int) \
                or not 0 <= self.central_box_runners <= 2:
            raise ValueError("central_box_runners must be an integer in [0, 2]")
        if not -52.5 <= require_float32_representable(
                "central_box_run_from_x_m", self.central_box_run_from_x_m) <= 52.5:
            raise ValueError("central_box_run_from_x_m must be in [-52.5, 52.5]")
        if not 4.0 <= require_float32_representable("central_box_run_slot_m", self.central_box_run_slot_m) <= 16.5:
            raise ValueError("central_box_run_slot_m must be in [4, 16.5]")
        for name, top in (("box_receiver_pass_gain", 50.0), ("box_receiver_macro_bonus", 1.0),
                          ("box_receiver_min_gain_m", 40.0)):
            if not 0.0 <= require_float32_representable(name, getattr(self, name)) <= top:
                raise ValueError(f"{name} must be in [0, {top}]")
        if not 0.0 <= require_float32_representable(
                "offball_support_catchup_m", self.offball_support_catchup_m) <= 105.0:
            raise ValueError("offball_support_catchup_m must be in [0, 105]")
        if self.challenge_control_power is not None:
            power = require_float32_representable("challenge_control_power", self.challenge_control_power)
            if not 0.0 < power <= 1.0:
                raise ValueError("challenge_control_power must be in (0, 1]")
        if self.attack_forward_line_hold_from_x_m is not None:
            hold_from = require_float32_representable(
                "attack_forward_line_hold_from_x_m", self.attack_forward_line_hold_from_x_m
            )
            if abs(hold_from) > self.field_half_length_m:
                raise ValueError("attack_forward_line_hold_from_x_m must be inside the field")
        if self.penalty_area_length_m > 2.0 * self.field_half_length_m:
            raise ValueError("penalty_area_length_m cannot exceed the field length")
        if self.penalty_area_half_width_m > self.field_half_width_m:
            raise ValueError("penalty_area_half_width_m cannot exceed the field width")
        if not 0.0 < self.challenge_attempt_probability < 1.0:
            raise ValueError("challenge_attempt_probability must be in (0, 1)")
        if not 0.0 < self.booked_challenge_probability_scale <= 1.0:
            raise ValueError("booked_challenge_probability_scale must be in (0, 1]")
        if self.challenge_penalty_area_probability_cap > 1.0:
            raise ValueError("challenge_penalty_area_probability_cap must be at most 1")
        for name in (
            "challenge_proximity_gain",
            "challenge_opportunity_gain",
            "challenge_success_favourability_floor",
        ):
            if getattr(self, name) > 1.0:
                raise ValueError(f"{name} must be at most 1")
        if self.challenge_foul_avoidance_gain > 2.0:
            raise ValueError("challenge_foul_avoidance_gain must be at most 2")
        if self.pass_completion_threshold > 1.0:
            raise ValueError("pass_completion_threshold must be at most 1")
        if self.progressive_carry_release_completion > 1.0:
            raise ValueError("progressive_carry_release_completion must be at most 1")
        if self.early_release_completion > 1.0:
            raise ValueError("early_release_completion must be at most 1")
        if self.pressure_escape_completion_floor > 1.0:
            raise ValueError("pressure_escape_completion_floor must be at most 1")
        if self.receiver_arrival_distance_fraction > 1.0:
            raise ValueError("receiver_arrival_distance_fraction must be at most 1")
        if clearance_depth > 0.0:
            raise ValueError("clearance_depth_m must be at most 0")
        if self.gravity_mps2 <= 0.0:
            raise ValueError("gravity_mps2 must be positive")
        if self.goal_width_m <= 0.0:
            raise ValueError("goal_width_m must be positive")
        if np.float32(self.goal_width_m) > np.float32(2.0 * self.field_half_width_m):
            raise ValueError("goal_width_m must be at most the full field width")
        if np.float32(self.boundary_control_margin_m) > np.float32(
            min(self.field_half_length_m, self.field_half_width_m)
        ):
            raise ValueError(
                "boundary_control_margin_m must be at most the smaller field half extent"
            )
        if self.shot_target_half_width_fraction > 1.0:
            raise ValueError("shot_target_half_width_fraction must be at most 1")
        if not 0.0 < self.shot_aim_clean_base_scale <= 1.0:
            raise ValueError("shot_aim_clean_base_scale must be in (0, 1]")
        if self.shot_aim_noise_fraction > self.shot_aim_noise_max_fraction:
            raise ValueError(
                "shot_aim_noise_max_fraction must be at least shot_aim_noise_fraction"
            )
        if self.shot_forced_distance_fraction > 1.0:
            raise ValueError("shot_forced_distance_fraction must be at most 1")
        if (
            self.outside_box_shot_macro_scale > 1.0
            or self.inside_box_transition_shot_floor > 1.0
            or self.inside_box_control_macro_scale > 1.0
            or self.inside_box_recycle_pass_scale > 1.0
            or self.inside_box_receiver_shot_gain > 1.0
        ):
            raise ValueError("shot macro scales and gains must be at most 1")
        if self.attack_ball_follow_x > 1.0 or self.defend_ball_follow_x > 1.0:
            raise ValueError("ball follow coefficients must be at most 1")
        if not 0.0 < self.attack_longitudinal_compression <= 1.0:
            raise ValueError("attack_longitudinal_compression must be in (0, 1]")
        if not 0.0 < self.defend_longitudinal_compression <= 1.0:
            raise ValueError("defend_longitudinal_compression must be in (0, 1]")
        if self.attack_ball_follow_y > 1.0 or self.defend_ball_follow_y > 1.0:
            raise ValueError("ball follow coefficients must be at most 1")
        if (
            self.shot_quality_threshold > 1.0
            or self.shot_pressure_quality_floor > 1.0
            or self.shot_quality_threshold + self.outside_box_shot_quality_margin > 1.0
            or self.shot_pass_tradeoff > 1.0
            or self.first_time_shot_quality_threshold > 1.0
            or self.rebound_shot_quality_threshold > 1.0
            or self.close_shot_power > 1.0
            or self.turnover_shot_value_scale > 1.0
        ):
            raise ValueError(
                "shot quality settings (and threshold + outside-box margin) must be at most 1"
            )
        weight_total = (
            self.shot_range_weight
            + self.shot_opening_weight
            + self.shot_centrality_weight
        )
        if abs(weight_total - 1.0) > 1.0e-6:
            raise ValueError("shot quality weights must sum to 1")
        powers = tuple(self.role_offball_power)
        if len(powers) != 7:
            raise ValueError("role_offball_power must have 7 values, one per ROLE_*")
        canonical_powers = []
        for value in powers:
            scaled = require_float32_representable("role_offball_power", value)
            if not 0.0 < scaled <= 1.0:
                raise ValueError("role_offball_power must be in (0, 1]")
            canonical_powers.append(scaled)
        object.__setattr__(self, "role_offball_power", tuple(canonical_powers))
        fatigue_floors = tuple(self.role_fatigue_power_floor)
        if len(fatigue_floors) != 7:
            raise ValueError("role_fatigue_power_floor must have 7 values, one per ROLE_*")
        canonical_floors = []
        for value in fatigue_floors:
            floor = require_float32_representable("role_fatigue_power_floor", value)
            if not 0.0 < floor <= 1.0:
                raise ValueError("role_fatigue_power_floor must be in (0, 1]")
            canonical_floors.append(floor)
        object.__setattr__(self, "role_fatigue_power_floor", tuple(canonical_floors))
        if self.stamina_conservation_knee <= 0.0:
            raise ValueError("stamina_conservation_knee must be positive")
        if self.cover_fatigue_power_floor > 1.0:
            raise ValueError("cover_fatigue_power_floor must be at most 1")
        if self.ball_side_follow_asymmetry > 1.0:
            raise ValueError("ball_side_follow_asymmetry must be in [0, 1]")
        if not 0.0 < self.box_collapse_compression <= 1.0:
            raise ValueError("box_collapse_compression must be in (0, 1]")
        if self.box_lane_guard_strength > 1.0:
            raise ValueError("box_lane_guard_strength must be at most 1")
        if self.box_runner_tracking_strength > 1.0:
            raise ValueError("box_runner_tracking_strength must be at most 1")
        if self.long_shot_centrality_min > 1.0:
            raise ValueError("long_shot_centrality_min must be at most 1")
        if self.long_shot_distance_m < self.shoot_distance_m:
            raise ValueError("long_shot_distance_m must be at least shoot_distance_m")
        if not isinstance(self.attack_shape_on_loose_last_touch, bool):
            raise TypeError("attack_shape_on_loose_last_touch must be a bool")
        if not 0.0 <= require_float32_representable(
            "pass_reception_contest_weight", self.pass_reception_contest_weight
        ) <= 1.0:
            raise ValueError("pass_reception_contest_weight must be in [0, 1]")
        if not 0.0 <= require_float32_representable(
            "pass_reception_contest_reach_m", self.pass_reception_contest_reach_m
        ) <= 5.0:
            raise ValueError("pass_reception_contest_reach_m must be in [0, 5]")
        if not 0.0 < require_float32_representable(
            "pass_reception_contest_slope_per_s", self.pass_reception_contest_slope_per_s
        ) <= 50.0:
            raise ValueError("pass_reception_contest_slope_per_s must be in (0, 50]")
        if self.long_aerial_launch is not None:
            launch = require_float32_representable("long_aerial_launch", self.long_aerial_launch)
            if not 0.0 < launch <= 1.0:
                raise ValueError("long_aerial_launch must be in (0, 1]")
        if not 0.0 <= require_float32_representable(
            "long_aerial_contested_margin_s", self.long_aerial_contested_margin_s
        ) <= 2.0:
            raise ValueError("long_aerial_contested_margin_s must be in [0, 2]")
        if not 0.0 <= require_float32_representable(
            "long_aerial_contested_completion", self.long_aerial_contested_completion
        ) <= 1.0:
            raise ValueError("long_aerial_contested_completion must be in [0, 1]")
        if not 10.0 <= require_float32_representable("long_aerial_min_m", self.long_aerial_min_m) <= 105.0:
            raise ValueError("long_aerial_min_m must be in [10, 105]")
        if self.reception_first_touch_away_power is not None:
            touch = require_float32_representable(
                "reception_first_touch_away_power", self.reception_first_touch_away_power
            )
            if not 0.0 < touch <= 1.0:
                raise ValueError("reception_first_touch_away_power must be in (0, 1]")
        if not 0.0 <= require_float32_representable(
            "reception_first_touch_away_goal_weight", self.reception_first_touch_away_goal_weight
        ) <= 2.0:
            raise ValueError("reception_first_touch_away_goal_weight must be in [0, 2]")
        if self.attack_ball_relative_floor_m is not None:
            floor = self.attack_ball_relative_floor_m
            if not isinstance(floor, tuple) or len(floor) != 3:
                raise TypeError("attack_ball_relative_floor_m must be a tuple of length 3")
            for value in floor:
                offset = require_float32_representable("attack_ball_relative_floor_m", value)
                if abs(offset) > self.field_half_length_m:
                    raise ValueError("attack_ball_relative_floor_m must be within the field length")
        from_x = require_float32_representable(
            "attack_ball_relative_from_x_m", self.attack_ball_relative_from_x_m
        )
        if abs(from_x) > self.field_half_length_m:
            raise ValueError("attack_ball_relative_from_x_m must be inside the field")
        if not isinstance(self.pass_power_strike_inverse, bool):
            raise TypeError("pass_power_strike_inverse must be a bool")
        if not isinstance(self.shot_requires_open_lane, bool):
            raise TypeError("shot_requires_open_lane must be a bool")
        try:
            space_points = tuple((float(a), float(b)) for a, b in self.cross_space_points)
        except (TypeError, ValueError) as error:
            raise TypeError("cross_space_points must be a tuple of (goal-line distance, lateral distance toward the ball) pairs") from error
        if not space_points or any(not (math.isfinite(a) and math.isfinite(b) and a > 0.0)
                                   for a, b in space_points):
            raise ValueError("cross_space_points must be non-empty finite pairs with a positive goal-line distance")
        if not isinstance(self.stamina_budget_exempt_chaser, bool):
            raise TypeError("stamina_budget_exempt_chaser must be a bool")
        if isinstance(self.line_runners, bool) or not isinstance(self.line_runners, int) \
                or not 0 <= self.line_runners <= 4:
            raise ValueError("line_runners must be an integer in [0, 4]")
        if self.line_run_plan_runners is not None:
            counts = tuple(self.line_run_plan_runners)
            if len(counts) != len(RuleTacticalPlan) or not all(
                    float(v) == int(v) and 0 <= int(v) <= self.line_runners for v in counts):
                raise ValueError("line_run_plan_runners must be 4 integers in [0, line_runners]")
            object.__setattr__(self, "line_run_plan_runners", tuple(int(v) for v in counts))
        if isinstance(self.line_run_plan_mask, bool) or not isinstance(self.line_run_plan_mask, int) \
                or not 0 <= self.line_run_plan_mask <= 0b1111:
            raise ValueError("line_run_plan_mask must be an integer in [0, 15]")
        for _name, _low, _high in (
            ("line_run_window_m", 0.0, 60.0), ("line_run_behind_carrier_m", -20.0, 40.0),
            ("line_run_shoulder_m", 0.2, 10.0), ("line_run_break_distance_m", 0.0, 20.0),
            ("line_run_depth_m", 0.0, 30.0), ("line_run_goal_margin_m", 0.0, 20.0),
            ("line_run_inside_share", 0.0, 1.0), ("line_run_from_x_m", -52.5, 52.5),
            ("line_run_free_distance_m", 0.0, 20.0), ("line_run_pass_gain", 0.0, 50.0),
            ("line_run_macro_bonus", 0.0, 1.0), ("line_run_pass_min_speed_mps", 0.0, 12.0),
        ):
            if not _low <= require_float32_representable(_name, getattr(self, _name)) <= _high:
                raise ValueError(f"{_name} must be in [{_low}, {_high}]")
        if self.line_run_break_distance_m < self.line_run_shoulder_m:
            raise ValueError("line_run_break_distance_m must be at least line_run_shoulder_m")
        if not isinstance(self.stamina_budget_exempt_catchup, bool):
            raise TypeError("stamina_budget_exempt_catchup must be a bool")
        if not isinstance(self.stamina_budget_pace, bool):
            raise TypeError("stamina_budget_pace must be a bool")
        if not (0.0 <= self.stamina_budget_pace_floor <= self.stamina_budget_pace_max <= 1.0):
            raise ValueError("0 <= stamina_budget_pace_floor <= stamina_budget_pace_max <= 1 is required")
        if self.stamina_budget_end_long >= 1.0:
            raise ValueError("stamina_budget_end_long must be in [0, 1)")
        for name in ("stamina_budget_band", "stamina_budget_match_s"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be positive and finite")
        if self.stamina_budget_band > 1.0:
            raise ValueError("stamina_budget_band must be in (0, 1]")
        if self.wide_release_control_cut > 1.0:
            raise ValueError("wide_release_control_cut must be in [0, 1]")
        if not isinstance(self.cross_spin_ground_eta_prior_enabled, bool):
            raise TypeError("cross_spin_ground_eta_prior_enabled must be a bool")
        if not isinstance(self.clearance_respects_safe_pass, bool):
            raise TypeError("clearance_respects_safe_pass must be a bool")
        if not isinstance(self.clearance_requires_release_contest, bool):
            raise TypeError("clearance_requires_release_contest must be a bool")
        if not isinstance(self.shot_release_contest_relief_enabled, bool):
            raise TypeError("shot_release_contest_relief_enabled must be a bool")
        if not isinstance(self.shot_residual_velocity_compensation, bool):
            raise TypeError("shot_residual_velocity_compensation must be a bool")
        if not isinstance(self.possessor_control_contact_extension_enabled, bool):
            raise TypeError("possessor_control_contact_extension_enabled must be a bool")
        if not isinstance(self.goalkeeper_carrier_hand_challenge_enabled, bool):
            raise TypeError("goalkeeper_carrier_hand_challenge_enabled must be a bool")
        if not isinstance(self.goalkeeper_challenge_hand_reach, bool):
            raise TypeError("goalkeeper_challenge_hand_reach must be a bool")
        hold_distance = require_float32_representable(
            "goalkeeper_hold_pressure_distance_m",
            self.goalkeeper_hold_pressure_distance_m,
        )
        if not 0.0 <= hold_distance <= 20.0:
            raise ValueError("goalkeeper_hold_pressure_distance_m must be in [0, 20]")
        standing_horizon = require_float32_representable(
            "goalkeeper_standing_challenge_horizon_s",
            self.goalkeeper_standing_challenge_horizon_s,
        )
        if not 0.0 <= standing_horizon <= 1.0:
            raise ValueError("goalkeeper_standing_challenge_horizon_s must be in [0, 1]")
        standing_approach = require_float32_representable(
            "goalkeeper_standing_challenge_approach_mps",
            self.goalkeeper_standing_challenge_approach_mps,
        )
        if not 0.0 <= standing_approach <= 10.0:
            raise ValueError("goalkeeper_standing_challenge_approach_mps must be in [0, 10]")
        if not isinstance(self.balance_carrier_cover_enabled, bool):
            raise TypeError("balance_carrier_cover_enabled must be a bool")
        if not isinstance(self.balance_carrier_lane_enabled, bool):
            raise TypeError("balance_carrier_lane_enabled must be a bool")
        keeper_risk_threshold = require_float32_representable(
            "goalkeeper_carrier_foul_avoidance_threshold",
            self.goalkeeper_carrier_foul_avoidance_threshold,
        )
        if not 0.0 <= keeper_risk_threshold <= 1.0:
            raise ValueError("goalkeeper_carrier_foul_avoidance_threshold must be in [0, 1]")
        floor = require_float32_representable("shot_distance_macro_floor", self.shot_distance_macro_floor)
        near = require_float32_representable("shot_distance_macro_near_m", self.shot_distance_macro_near_m)
        far = require_float32_representable("shot_distance_macro_far_m", self.shot_distance_macro_far_m)
        if not 0.0 <= floor <= 1.0:
            raise ValueError("shot_distance_macro_floor must be in [0, 1]")
        if near < 0.0 or far <= near:
            raise ValueError("shot_distance_macro distances must satisfy 0 <= near < far")
        if not isinstance(self.attack_pass_flight_support_enabled, bool):
            raise TypeError("attack_pass_flight_support_enabled must be a bool")
        if self.carry_shot_opportunity_cost > 1.0 or self.carry_pass_opportunity_cost > 1.0:
            raise ValueError("carry opportunity costs must be in [0, 1]")
        if self.shot_blocked_lane_value_scale > 1.0:
            raise ValueError("shot_blocked_lane_value_scale must be in [0, 1]")
        if self.pass_macro_value_scale > 1.0 or self.progressive_pass_macro_scale > 1.0:
            raise ValueError("pass macro scale must be at most 1")
        if self.progressive_pass_macro_scale < self.pass_macro_value_scale:
            raise ValueError(
                "progressive_pass_macro_scale must be at least pass_macro_value_scale"
            )
        if self.boundary_control_power > 1.0 or self.dribble_control_power > 1.0:
            raise ValueError("control power must be at most 1")
        if self.goalkeeper_claim_horizon_s > 1.0:
            raise ValueError("goalkeeper_claim_horizon_s must be at most 1 s")
        if self.goalkeeper_goal_line_guard_depth_m > self.penalty_area_length_m:
            raise ValueError("goalkeeper_goal_line_guard_depth_m must be inside the penalty area")
        if self.goal_mouth_screen_depth_m > self.penalty_area_length_m:
            raise ValueError("goal_mouth_screen_depth_m must be inside the penalty area")
        if self.balance_goalkeeper_goal_line_guard_depth_m > self.penalty_area_length_m:
            raise ValueError("balance_goalkeeper_goal_line_guard_depth_m must be inside the penalty area")
        if self.balance_goal_mouth_screen_depth_m > self.penalty_area_length_m:
            raise ValueError("balance_goal_mouth_screen_depth_m must be inside the penalty area")
        if self.balance_carrier_goalkeeper_depth_m > self.penalty_area_length_m:
            raise ValueError("balance_carrier_goalkeeper_depth_m must be inside the penalty area")
        if self.balance_carrier_goalkeeper_distance_m > self.balance_carrier_defense_distance_m:
            raise ValueError("balance_carrier_goalkeeper_distance_m must be at most balance_carrier_defense_distance_m")
        if self.balance_carrier_goalkeeper_distance_m > 0.0 and self.balance_carrier_goalkeeper_depth_m <= 0.0:
            raise ValueError("balance_carrier_goalkeeper_depth_m must be positive when enabled")
        if self.balance_carrier_cover_blend > 1.0:
            raise ValueError("balance_carrier_cover_blend must be at most 1")
        if self.balance_wide_cover_blend > 1.0:
            raise ValueError("balance_wide_cover_blend must be at most 1")
        if self.balance_goalkeeper_wide_lateral_limit_m > self.penalty_area_half_width_m:
            raise ValueError("balance_goalkeeper_wide_lateral_limit_m must be inside the penalty area")
        if self.pass_release_lookahead_s > 1.0:
            raise ValueError("pass_release_lookahead_s must be at most 1 s")
        if (
            self.cross_min_power > 1.0
            or self.cross_launch > 1.0
            or self.restart_fallback_power > 1.0
        ):
            raise ValueError("cross control must be at most 1")
        for name in (
            "counterpress_control_ticks",
            "fresh_receiver_pressure_control_ticks",
            "quick_relay_control_ticks",
            "progressive_carry_min_ticks",
            "pass_min_episode_ticks",
            "pressure_escape_min_ticks",
            "early_release_min_ticks",
            "challenge_turnover_grace_ticks",
            "release_urgency_start_ticks",
            "release_urgency_full_ticks",
            "shot_min_episode_ticks",
            "turnover_shot_settle_ticks",
            "balance_goal_mouth_screen_min_control_ticks",
            "balance_carrier_min_episode_ticks",
            "balance_wide_screen_min_episode_ticks",
            "cross_box_runners",
            "central_box_runners",
            "attack_style_plan_mask",
            "through_ball_extra_plan_mask",
            "cross_extra_plan_mask",
            "wide_hold_max_ticks",
            "pressure_escape_plan_mask",
            "early_release_plan_mask",
            "solo_defense_plan_mask",
            "press_zone_fresh_receiver_plan_mask",
            "offball_urgent_attack_plan_mask",
            "goalkeeper_carrier_challenge_plan_mask",
            "goalkeeper_hold_max_control_ticks",
            "lead_protection_start_gap",
            "lead_protection_full_gap",
            "defend_goal_side_rank",
            "defend_goal_side_mouth_count",
        ):
            try:
                value = require_bounded_integer(name, getattr(self, name), minimum=0)
            except TypeError as error:
                raise ValueError(f"{name} must be a non-negative integer") from error
            object.__setattr__(
                self,
                name,
                value,
            )
        if self.defend_goal_side_lane_pull > 1.0:
            raise ValueError("defend_goal_side_lane_pull must be in [0, 1]")
        if self.defend_goal_side_recovery_power > 1.0:
            raise ValueError("defend_goal_side_recovery_power must be in [0, 1]")
        if self.defend_goal_side_rank > 10:
            raise ValueError("defend_goal_side_rank must be at most the 10 outfield players")
        if self.defend_goal_side_mouth_count > min(2, self.defend_goal_side_rank):
            raise ValueError(
                "defend_goal_side_mouth_count must be at most 2 and at most defend_goal_side_rank"
            )
        if not 0.0 < self.defend_goal_side_mouth_depth_m <= self.penalty_area_length_m:
            raise ValueError("defend_goal_side_mouth_depth_m must be in (0, penalty area length]")
        if self.release_urgency_full_ticks <= self.release_urgency_start_ticks:
            raise ValueError(
                "release_urgency_full_ticks must be greater than release_urgency_start_ticks"
            )
        if not 0.0 < self.release_urgency_control_floor <= 1.0:
            raise ValueError("release_urgency_control_floor must be in (0, 1]")
        if self.lead_protection_start_gap < 1:
            raise ValueError("lead_protection_start_gap must be at least 1")
        if self.lead_protection_full_gap < self.lead_protection_start_gap:
            raise ValueError(
                "lead_protection_full_gap must be at least lead_protection_start_gap"
            )
        if (
            self.quick_relay_completion_floor > 1.0
            or self.quick_relay_alignment_floor > 1.0
            or self.quick_relay_arrival_advantage_floor > 1.0
        ):
            raise ValueError("quick relay threshold must be at most 1")


# DEFAULT_RULE_POLICY_CONFIG layers the tuned settings below on the dataclass field defaults.

# The four plans brought to a similar level: BALANCE gets the shared solo-dribble defence, attack styles and
# GEGENPRESSING's pass preferences, and drops its keeper goal-line guard and goal-mouth screens; BALANCE and
# TIKI_TAKA press like GEGENPRESSING, POSSESSION at half.
DEFAULT_RULE_POLICY_CONFIG = replace(
    RulePolicyConfig(),
    solo_defense_plan_mask=0b1111,
    attack_style_plan_mask=0b0111,
    plan_press_intensity=(1.0, 1.0, 0.5, 1.0),
    plan_short_pass_gain=(0.50, 0.50, 0.35, 0.90),
    plan_direct_pass_gain=(0.60, 0.60, 0.70, 0.0),
    balance_goalkeeper_goal_line_guard_depth_m=0.0,
    balance_goal_mouth_screen_depth_m=0.0,
)

# Realism settings for rule-vs-rule play. Off-ball players arrive instead of sprinting (2 s; 1 s for the team
# in possession; defenders near the ball exempt), free carriers dribble at 0.4 power, the chaser jockeys 2 m
# goal-side of the carrier and challenges with probability 0.3 per tick, a tackle keeps the ball (power 0.3)
# and the team that just lost it waits 0.5 s, a pressed receiver's first touch goes away from the marker,
# forwards hold the last line, ground-pass power follows the environment's strike law and long passes may be
# lofted and contested. The carrier gives up dribbling for a progressive pass (opportunity cost 1.0) and, with
# a release available, from 0.5 s of holding the dribble value falls to 0.3 at 2.5 s. Pass lanes keep contact
# reach 0 (a lane reach suppresses passing without improving completion).
DEFAULT_RULE_POLICY_CONFIG = replace(
    DEFAULT_RULE_POLICY_CONFIG,
    offball_arrival_time_s=2.0,
    offball_arrival_attack_time_s=1.0,
    offball_arrival_defending_ball_distance_m=25.0,
    carrier_free_move_power=0.4,
    press_jockey_standoff_m=2.0,
    challenge_contain_standoff_m=2.0,
    challenge_attempt_probability=0.3,
    challenge_control_power=0.3,
    challenge_turnover_grace_ticks=5,
    reception_first_touch_away_power=0.3,
    attack_forward_line_hold_from_x_m=0.0,
    pass_power_strike_inverse=True,
    long_aerial_launch=0.3,
    long_aerial_contested_margin_s=0.3,
    long_pass_min_completion=0.5,
    carry_pass_opportunity_cost=1.0,
    release_urgency_start_ticks=5,
    release_urgency_full_ticks=25,
    release_urgency_control_floor=0.3,
)

# Fewer duels without more take-ons: the chaser jockeys 3 m goal-side and brakes into his point (velocity
# matching the carrier, closing the rest over 0.5 s) instead of sprinting through it, and concedes an opponent
# ground pass the receiver reaches first, waiting 3 m goal-side of the reception.
DEFAULT_RULE_POLICY_CONFIG = replace(
    DEFAULT_RULE_POLICY_CONFIG,
    press_jockey_standoff_m=3.0,
    press_jockey_arrival_s=0.5,
    pass_flight_concede_margin_s=0.0,
    pass_flight_concede_standoff_m=3.0,
)

# Zonal pressure volume: outside the pressing windows the chaser stands off clip(0.09 x carrier-goal distance,
# 3, 7) m and closes at most 2.5 m/s faster than the carrier; the cover stands clip(0.13 x ball-goal distance,
# 4.8, 10) m behind the ball against a settled possession; a conceded reception is awaited 4.5 m goal-side.
# Counterpress keeps the 3 m standoff for every plan, the fresh-receiver press for GEGENPRESSING and
# POSSESSION only. The carrier's release ramp returns to the field defaults (10, 40, 0.75) and the carry-pass
# cost halves, so the time won is not just passed away.
DEFAULT_RULE_POLICY_CONFIG = replace(
    DEFAULT_RULE_POLICY_CONFIG,
    press_zone_standoff_per_goal_m=0.09,
    press_zone_standoff_max_m=7.0,
    press_jockey_close_speed_mps=2.5,
    pressure_cover_per_goal_m=0.13,
    pressure_cover_max_m=10.0,
    pass_flight_concede_standoff_m=4.5,
    press_zone_fresh_receiver_plan_mask=0b0110,
    release_urgency_start_ticks=10,
    release_urgency_full_ticks=40,
    release_urgency_control_floor=0.75,
    carry_pass_opportunity_cost=0.5,
)

# Stamina-aware movement: players pace themselves when short-term stamina is low (stamina_pace_short_high
# 0.85), and off-ball movement is smoothed (accel 1, decel 2 m/s^2, turn 20 deg per tick, 1 m/s speed deadband,
# arrival scaled to the full speed). Only the shape, marking, goal-side-player and box-runner-marking movement
# roles are smoothed (mask 225 = bits 0, 5, 6, 7 of rule_based.MOVE_ROLE_NAMES); duel roles and runners keep
# full force, and so does every defender within 15 m of the ball while his team does not have it.
DEFAULT_RULE_POLICY_CONFIG = replace(
    DEFAULT_RULE_POLICY_CONFIG,
    stamina_pace_short_high=0.85,
    offball_accel_limit_mps2=1.0,
    offball_decel_limit_mps2=2.0,
    offball_turn_limit_deg=20.0,
    offball_speed_deadband_mps=1.0,
    offball_arrival_full_speed_scale=True,
    offball_smoothing_role_mask=225,
    offball_urgent_ball_distance_m=15.0,
    offball_urgent_defending_only=True,
)


# POSSESSION and TIKI_TAKA defenders keep full force only within 8 m of the ball (BALANCE and GEGENPRESSING
# 15 m), so these two plans' defenders further out are smoothed and keep their shape.
DEFAULT_RULE_POLICY_CONFIG = replace(
    DEFAULT_RULE_POLICY_CONFIG,
    offball_urgent_plan_ball_distance_m=(15.0, 15.0, 8.0, 8.0),
)


# Line runs on and behind the last line: three runners for BALANCE and POSSESSION, two for GEGENPRESSING and
# TIKI_TAKA, with a light pass preference for a breaking runner.
DEFAULT_RULE_POLICY_CONFIG = replace(
    DEFAULT_RULE_POLICY_CONFIG,
    line_runners=3,
    line_run_plan_runners=(3, 2, 3, 2),
    line_run_free_distance_m=2.0,
    line_run_shoulder_m=2.0,
    line_run_break_distance_m=6.0,
    line_run_pass_gain=3.0,
    line_run_macro_bonus=0.3,
)


# The pass release window ignores opponents who cannot touch the ball now (dispossession or challenge
# recovery lock), so a tackle winner releases an available pass instead of dribbling on.
DEFAULT_RULE_POLICY_CONFIG = replace(
    DEFAULT_RULE_POLICY_CONFIG,
    release_space_ready_opponents_only=True,
)

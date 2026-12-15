"""Fixed-shape rule-based player policy that reuses the shared scene."""

from dataclasses import dataclass
from enum import IntEnum
from numbers import Integral
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from messi.core.action import (
    INTENT_CHALLENGE,
    INTENT_CONTROL,
    INTENT_MOVE,
    INTENT_PASS,
    INTENT_SHOOT,
    IntentAction,
)
from messi.core.action_mapping import linf_radial_encode
from messi.core.ball import BallPhysics
from messi.core.constants import (
    RK_CORNER,
    RK_FREEKICK,
    RK_GOALKICK,
    RK_KICKOFF,
    RK_OFFSIDE,
    RK_PENALTY,
    RK_THROWIN,
    STANDARD_PLAYER_SLOTS,
)
from messi.core.contact import ContactPhysics
from messi.core.impact import (
    SEGMENT_FOOT,
    SEGMENT_HEAD,
    cushion,
    segment_coefficients,
    strike,
)
from messi.core.contest import (
    ContestPhysics,
    _challenge_success_favourability as _contest_challenge_success_favourability,
)
from messi.core.formation import (
    ROLE_CENTRE_BACK,
    ROLE_CENTRE_FORWARD,
    ROLE_CENTRE_MIDFIELDER,
    ROLE_FULL_BACK,
    ROLE_WIDE_FORWARD,
    ROLE_WIDE_MIDFIELDER,
)
from messi.core.geometry import BallGeometry
from messi.core.goalkeeper import goalkeeper_hand_allowed_mask, held_ball_mask
from messi.core.movement import PlayerPhysics
from messi.core.stamina import LongStamina, ShortStamina
from messi.core.numeric import (
    require_bounded_integer,
    require_float32_field_half_extent,
    require_float32_representable,
)
from messi.core.offside import (
    DEFAULT_OFFSIDE_GEOMETRY,
    OffsideGeometry,
    prospective_offside_mask,
)
from messi.core.passive_contact import DEFAULT_PASSIVE_CONTACT_PHYSICS
from messi.core.randomness import (
    RandomEvent,
    event_random_key,
    validate_prng_key,
)
from messi.core.timebase import DEFAULT_TIMEBASE, MAX_PHYSICS_DT_S, Timebase
from messi.environment.observation import (
    PolicyObservation,
    SharedScene,
    intent_availability,
    observe_all,
)
from messi.policies.flow.engine.aerial import aerial_route
from messi.policies.flow.engine.ground_lane import ground_arrival_times
from messi.policies.flow.engine.rule_actions import (
    _shot_compensation_eligible,
    _shot_request_direction,
    _shot_release_velocity,
    _nominal_shot_target_y,
    _shot_lane_open,
    _shot_aim_noise_scale,
    _smooth_release_space,
    _shot_opportunity_quality,
    _shot_quality_context,
    _regular_shot_quality_threshold,
    _shot_macro_ranking_value,
    _interior_limit_m,
    _unit,
    _ground_launch_angle,
)

# [restart kind, side (0 restart team / 1 defending team), pitch third,
#  (centroid x, positive-ball-side centroid y, x std, y std)]. Team moments compressed from a
# restart position field fitted to real-match positions.
_RESTART_SHAPE_MOMENTS = jnp.asarray(
    (
        (((0.0, 0.0, 0.0, 0.0),) * 3,) * 2,
        (((0.0, 0.0, 0.0, 0.0),) * 3,) * 2,
        (
            (
                (-26.136, 17.232, 9.932, 8.525),
                (2.184, 12.497, 9.048, 10.415),
                (31.300, 12.479, 8.774, 6.415),
            ),
            (
                (-35.615, 11.804, 5.288, 4.716),
                (-8.131, 13.985, 6.853, 8.132),
                (19.632, 18.576, 9.340, 6.619),
            ),
        ),
        (
            (
                (-9.900, 4.888, 11.715, 12.392),
                (0.0, 0.0, 0.0, 0.0),
                (0.0, 0.0, 0.0, 0.0),
            ),
            ((0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0), (5.665, 5.080, 10.182, 9.794)),
        ),
        (
            ((0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0), (35.535, 1.582, 4.336, 4.349)),
            (
                (-41.315, 0.571, 1.257, 1.262),
                (0.0, 0.0, 0.0, 0.0),
                (0.0, 0.0, 0.0, 0.0),
            ),
        ),
        (
            (
                (-3.699, 5.972, 9.285, 11.273),
                (10.844, 2.362, 8.553, 11.086),
                (34.235, -0.249, 4.607, 3.067),
            ),
            (
                (-40.510, 1.254, 0.354, 1.992),
                (-16.736, 2.334, 6.251, 8.731),
                (-1.467, 6.303, 7.904, 9.279),
            ),
        ),
        (((0.0, 0.0, 0.0, 0.0),) * 3,) * 2,
        (((0.0, 0.0, 0.0, 0.0),) * 3,) * 2,
        (((0.0, 0.0, 0.0, 0.0),) * 3,) * 2,
    ),
    dtype=jnp.float32,
)
_RESTART_SHAPE_VALID = jnp.any(jnp.abs(_RESTART_SHAPE_MOMENTS) > 0.0, axis=-1)
from messi.policies.flow.engine.rule_actions import POLICY_STRIKE_LEVELS
from messi.policies.flow.engine.rule_config import (
    _PRESSURE_COVER_SPEED_ENVELOPE_MPS,
    RuleTacticalPlan,
    RuleTacticalPlanSpec,
    RULE_TACTICAL_PLAN_SPECS,
    RULE_TACTICAL_PLAN_SCHEMA,
    RULE_POLICY_DFL_REFERENCE_SCHEMA,
    RULE_POLICY_DFL_REFERENCE_SHA256,
    _TACTICAL_PROFILE,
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
    _TACTIC_FATIGUE_FLOOR,
    _TACTIC_FATIGUE_KNEE,
    _TACTIC_GEGENPRESS_SUPPORT,
    _TACTIC_TIKI_SUPPORT,
    _TACTIC_NARROW_BLOCK_SWITCH_VALUE,
    _TACTIC_SHORT_PASS_GAIN,
    _TACTIC_DIRECT_PASS_GAIN,
    _TACTIC_DEFENSIVE_LINE_SHIFT,
    _tactical_plan_code,
    make_rule_tactical_plan,
    migrate_rule_tactical_plan,
    DEFAULT_RULE_TACTICAL_PLAN,
    DEFAULT_RULE_TACTICAL_POOL,
    _normalize_rule_tactical_plan,
    RulePolicyConfig,
    DEFAULT_RULE_POLICY_CONFIG,
)




from messi.policies.flow.engine.rule_specialists import (
    _specialist_pass_bonus,
    _possession_pressure_escape_bonus,
    _possession_midfield_outlet_bonus,
    _possession_halfspace_entry_bonus,
    _tiki_chain_bonus,
    _tiki_press_break_bonus,
    _fresh_receiver_pressure,
    _effective_tactical_profile,
)











def _predicted_header_speed(
    ball_velocity, ball_vertical_velocity, player_velocity, force, contact_physics
):
    """Nominal header exit speed under the environment's collision law."""

    ball_velocity = jnp.asarray(ball_velocity, jnp.float32)
    vertical = jnp.broadcast_to(
        jnp.asarray(ball_vertical_velocity, jnp.float32), ball_velocity.shape[:-1]
    )
    v3 = jnp.concatenate((ball_velocity, vertical[..., None]), axis=-1)
    zero = jnp.zeros(ball_velocity.shape[:-1] + (1,), jnp.float32)
    pv3 = jnp.concatenate(
        (jnp.broadcast_to(jnp.asarray(player_velocity, jnp.float32), ball_velocity.shape), zero),
        axis=-1,
    )
    power = jnp.minimum(jnp.sqrt(jnp.sum(force * force, axis=-1) + jnp.float32(1.0e-12)), 1.0)
    d3 = jnp.concatenate((_unit(force), zero), axis=-1)
    transfer, mass_ratio, speed_max = segment_coefficients(
        contact_physics.impact,
        SEGMENT_HEAD,
        BallPhysics().mass_kg,
        foot_speed_max_mps=contact_physics.kick_speed_max_mps,
    )
    out = strike(
        v3,
        pv3,
        d3,
        power,
        transfer=transfer,
        mass_ratio=mass_ratio,
        segment_speed_max=speed_max,
        friction_coefficient=contact_physics.impact.friction_coefficient, levels_per_call=POLICY_STRIKE_LEVELS,
    )
    return jnp.sqrt(jnp.sum(out * out, axis=-1) + jnp.float32(1.0e-6))

def _specialist_defensive_target(target, anchor, ball, role, plan, counterpress, eligible, *, position,
                                 press_intensity=(0.0, 1.0, 0.0, 0.0)):
    """Add gegenpressing local pressure to the [N, 2] team-frame targets."""
    mobile_role = (
        (role == ROLE_CENTRE_MIDFIELDER) | (role == ROLE_WIDE_MIDFIELDER)
        | (role == ROLE_CENTRE_FORWARD) | (role == ROLE_WIDE_FORWARD)
    )
    local = jnp.sum((position - ball) ** 2, axis=-1) <= 18.0**2
    # GEGENPRESSING and TIKI_TAKA squeeze at 0.30 by design, GEGENPRESSING's
    # pressing raises it to 0.45; other plans squeeze only with press intensity.
    base = jnp.asarray((0.0, 0.30, 0.0, 0.30), jnp.float32)[plan]
    press = jnp.asarray(press_intensity, jnp.float32)[plan]
    squeeze = eligible & counterpress & mobile_role & local & ((base > 0.0) | (press > 0.0))
    # Only nearby players narrow the goal-side outlet; sides are kept so not everyone collapses centrally.
    side = jnp.where(position[:, 1] < ball[:, 1], -1.0, 1.0)
    press_target = ball + jnp.stack((-jnp.full_like(side, 2.0), 3.0 * side), axis=-1)
    intensity = base + press * (jnp.float32(0.45) - base)
    delta = jnp.clip(
        intensity[:, None] * (press_target - target),
        jnp.asarray((-6.0, -4.0)),
        jnp.asarray((6.0, 4.0)),
    )
    return jnp.where(squeeze[:, None], target + delta, target)


def _specialist_support_offset(
    role: jax.Array,
    lateral_anchor: jax.Array,
    ball_y: jax.Array,
    player_tactical_plan: jax.Array,
    close_support=None,
) -> jax.Array:
    """Preserve Gegenpress movement and add Tiki-Taka close support in O(N)."""
    same_ball_side = jnp.tanh(lateral_anchor * ball_y / jnp.float32(180.0))
    participation = jnp.float32(0.72) + jnp.float32(0.28) * same_ball_side
    rotation_x = jnp.select(
        (
            role == ROLE_FULL_BACK,
            role == ROLE_CENTRE_MIDFIELDER,
            role == ROLE_WIDE_MIDFIELDER,
            role == ROLE_CENTRE_FORWARD,
            role == ROLE_WIDE_FORWARD,
        ),
        (6.0, -2.5, 2.0, -1.0, 2.5),
        default=0.0,
    ).astype(jnp.float32)
    rotation_y = jnp.select(
        (
            role == ROLE_FULL_BACK,
            role == ROLE_CENTRE_MIDFIELDER,
            role == ROLE_WIDE_MIDFIELDER,
            role == ROLE_CENTRE_FORWARD,
            role == ROLE_WIDE_FORWARD,
        ),
        (-0.28, 0.18, -0.18, 0.10, -0.34),
        default=0.0,
    ).astype(jnp.float32)
    gegen_strength = jnp.where(
        player_tactical_plan == int(RuleTacticalPlan.GEGENPRESSING),
        _TACTIC_GEGENPRESS_SUPPORT * participation,
        0.0,
    )
    gegen_offset = gegen_strength[:, None] * jnp.stack(
        (rotation_x, rotation_y * lateral_anchor), axis=-1
    )
    toward_ball = jnp.clip((ball_y - lateral_anchor) * 0.30, -3.0, 3.0)
    role_depth = jnp.select(
        (
            role == ROLE_CENTRE_MIDFIELDER,
            role == ROLE_WIDE_MIDFIELDER,
            role == ROLE_WIDE_FORWARD,
        ),
        (-2.5, -1.5, -1.0),
        default=0.0,
    ).astype(jnp.float32)
    closeness = (_TACTIC_TIKI_SUPPORT if close_support is None
                 else jnp.asarray(close_support, jnp.float32))[player_tactical_plan]
    tiki_offset = closeness[:, None] * jnp.stack((role_depth, toward_ball), axis=-1)
    return gegen_offset + tiki_offset


def _narrow_block_switch_bonus(
    pass_relative: jax.Array,
    lane_completion: jax.Array,
    opponent_mask: jax.Array,
    position_y: jax.Array,
    tactical_plan: jax.Array,
    field_half_width_m: float,
) -> jax.Array:
    """Raise, in O(N), the value of safe lateral switch candidates against a narrow block."""

    half_width = jnp.asarray(field_half_width_m, jnp.float32)
    opponent_min = jnp.min(jnp.where(opponent_mask, position_y, jnp.inf))
    opponent_max = jnp.max(jnp.where(opponent_mask, position_y, -jnp.inf))
    has_opponent = jnp.any(opponent_mask)
    opponent_width = jnp.where(
        has_opponent, opponent_max - opponent_min, 2.0 * half_width
    )
    narrowness = jnp.clip(
        1.0 - opponent_width / jnp.maximum(2.0 * half_width, 1.0), 0.0, 1.0
    )
    lateral_fraction = jnp.clip(
        jnp.abs(pass_relative[:, 1]) / jnp.maximum(half_width, 1.0), 0.0, 1.0
    )
    return (
        _TACTIC_NARROW_BLOCK_SWITCH_VALUE[tactical_plan]
        * narrowness
        * lateral_fraction
        * lane_completion
    )


def _lead_protection_intensity(
    score_for: jax.Array, score_against: jax.Array, config: "RulePolicyConfig"
) -> jax.Array:
    """Continuous game-state intensity that rises from 0 to 1 only with a large lead."""

    span = jnp.float32(
        config.lead_protection_full_gap - config.lead_protection_start_gap + 1
    )
    value = (
        jnp.clip(
            (score_for - score_against).astype(jnp.float32)
            - jnp.float32(config.lead_protection_start_gap - 1),
            0.0,
            span,
        )
        / span
    )
    return value * value * (jnp.float32(3.0) - jnp.float32(2.0) * value)


def _stamina_budget_reserve(stamina_long, control_tick, config: "RulePolicyConfig") -> jax.Array:
    """[0, 1]: 1 at (1 + stamina_budget_margin) x the long-stamina match schedule or above, 0 at
    (1 - stamina_budget_band) x the schedule (linear in the ratio, so the budget still binds near the end of the
    match; a margin > 0 paces a player who is just on the schedule, e.g. everybody at kick-off)."""

    elapsed = jnp.asarray(control_tick, jnp.float32) * jnp.float32(DEFAULT_TIMEBASE.control_dt)
    schedule = jnp.float32(1.0) - jnp.float32(1.0 - config.stamina_budget_end_long) * jnp.clip(
        elapsed / jnp.float32(config.stamina_budget_match_s), 0.0, 1.0
    )
    band = jnp.float32(config.stamina_budget_band)
    ratio = jnp.asarray(stamina_long, jnp.float32) / jnp.maximum(schedule, jnp.float32(1.0e-3))
    return jnp.clip(
        (ratio - (jnp.float32(1.0) - band)) / (band + jnp.float32(config.stamina_budget_margin)), 0.0, 1.0
    )


def _stamina_offball_power(
    role: jax.Array,
    stamina_long: jax.Array,
    is_cover: jax.Array,
    config: "RulePolicyConfig",
    control_tick: jax.Array | None = None,
) -> jax.Array:
    """Long-term stamina conservation factor for non-essential off-ball movement.

    With stamina_budget_end_long > 0 the knee is a match schedule instead of a fixed level: the long stamina
    should fall evenly from 1 at kick-off to stamina_budget_end_long at stamina_budget_match_s (clock time from
    control_tick); a player at or above the schedule runs at full power, one stamina_budget_band below it at
    his role floor.
    """

    if config.stamina_budget_end_long > 0.0 and control_tick is not None:
        reserve = _stamina_budget_reserve(stamina_long, control_tick, config)
    else:
        reserve = jnp.clip(
            jnp.asarray(stamina_long, jnp.float32)
            / jnp.float32(config.stamina_conservation_knee),
            0.0,
            1.0,
        )
    reserve = reserve * reserve * (jnp.float32(3.0) - jnp.float32(2.0) * reserve)
    floor = jnp.asarray(config.role_fatigue_power_floor, jnp.float32)[
        jnp.clip(role.astype(jnp.int32), 0, 6)
    ]
    power = floor + (jnp.float32(1.0) - floor) * reserve
    cover_floor = jnp.float32(config.cover_fatigue_power_floor)
    return jnp.where(is_cover, jnp.maximum(power, cover_floor), power)


def _topology_wingback_advance(
    role: jax.Array,
    same_team: jax.Array,
    lateral_anchor: jax.Array,
    ball_y: jax.Array,
    config: "RulePolicyConfig",
) -> jax.Array:
    """Ball-side full-back advance for a five-man back line without a wide attacker."""

    wide_role = (role == ROLE_WIDE_MIDFIELDER) | (role == ROLE_WIDE_FORWARD)
    team_wide_role_count = jnp.sum(
        (same_team & wide_role[None, :]).astype(jnp.int32), axis=-1
    )
    defensive_role = (role == ROLE_CENTRE_BACK) | (role == ROLE_FULL_BACK)
    defensive_role_count = jnp.sum(
        (same_team & defensive_role[None, :]).astype(jnp.int32), axis=-1
    )
    ball_side_fullback = (
        (role == ROLE_FULL_BACK)
        & (team_wide_role_count == 0)
        & (defensive_role_count >= 5)
        & (lateral_anchor * ball_y >= 0.0)
    )
    return ball_side_fullback.astype(jnp.float32) * jnp.asarray(
        config.wingback_advance_m, jnp.float32
    )


def _box_runner_tracking_mask(
    opponent_position: jax.Array,
    defensive_box_phase: jax.Array,
    box_guard: jax.Array,
    is_chaser: jax.Array,
    is_cover: jax.Array,
    is_primary_marker: jax.Array,
    config: "RulePolicyConfig",
) -> jax.Array:
    """Keep the primary marker of the own-box defensive phase independent of the 12 m gate."""

    in_threat_zone = (
        opponent_position[:, 0]
        <= -jnp.float32(config.field_half_length_m)
        + jnp.float32(config.box_threat_distance_m)
    ) & (
        jnp.abs(opponent_position[:, 1])
        <= jnp.float32(config.penalty_area_half_width_m + 4.0)
    )
    return (
        defensive_box_phase
        & box_guard
        & (~is_chaser)
        & (~is_cover)
        & is_primary_marker
        & in_threat_zone
    )














from messi.policies.flow.engine.rule_decision import (
    _inside_box_receiver_score_bonus,
    _release_urgency_control_scale,
    _box_possession_macro_values,
    _select_receiver,
    _select_possession_macro,
)




def _compress_longitudinal_team_shape(
    target: jax.Array,
    same_team: jax.Array,
    outfield: jax.Array,
    compression: jax.Array,
) -> jax.Array:
    """Compress only the x spread of the targets, preserving the outfield team centroid and y."""

    target = jnp.asarray(target, jnp.float32)
    team_outfield = (
        jnp.asarray(same_team, jnp.bool_) & jnp.asarray(outfield, jnp.bool_)[None, :]
    )
    count = jnp.maximum(jnp.sum(team_outfield, axis=-1), 1)
    centroid_x = (
        jnp.sum(jnp.where(team_outfield, target[None, :, 0], 0.0), axis=-1) / count
    )
    compressed_x = centroid_x + jnp.asarray(compression, jnp.float32) * (
        target[:, 0] - centroid_x
    )
    return target.at[:, 0].set(
        jnp.where(jnp.asarray(outfield, jnp.bool_), compressed_x, target[:, 0])
    )




def _pass_release_contest_clear(
    scene: SharedScene, actor: jax.Array, max_speed: jax.Array,
    goalkeeper_claim_available: jax.Array, config: "RulePolicyConfig",
    contact_physics: ContactPhysics,
    *, is_goalkeeper: jax.Array,
) -> jax.Array:
    """Observation-based danger approximation over a fixed planning horizon; future intent is not predicted."""
    ball_distance = jnp.linalg.norm(scene.ball_relative_position, axis=-1)
    ball_speed = jnp.linalg.norm(scene.ball_velocity_team[actor])
    ordinary_ready = scene.contact_ready
    challenge_ready = ordinary_ready & scene.challenge_ready
    radius = jnp.where(challenge_ready, contact_physics.challenge_radius_m,
                       contact_physics.carry_radius_m)
    # Predictive claim=false does not mean hands are impossible on a future release. The legal-hand mask
    # itself is not observed, so the keeper keeps the hand width as a conservative upper bound.
    radius = jnp.where(is_goalkeeper, jnp.maximum(radius, contact_physics.goalkeeper_radius_m), radius)
    reach = radius + config.ball_radius_m + (
        jnp.maximum(max_speed, 0.)+ball_speed
    )*jnp.float32(config.pass_release_lookahead_s)
    ready = ordinary_ready | goalkeeper_claim_available
    finite = (jnp.all(jnp.isfinite(ball_distance)) & jnp.all(jnp.isfinite(max_speed))
              & jnp.isfinite(ball_speed))
    threat = scene.opponent[actor] & ready & (ball_distance <= reach)
    return finite & (~jnp.any(threat))


def _pass_release_window(
    nearest_opponent_distance: jax.Array,
    config: "RulePolicyConfig",
    contact_physics: ContactPhysics,
    *,
    contest_clear=None,
    close_distance=None,
    useful_distance=None,
) -> tuple[jax.Array, jax.Array]:
    """Bounded pass window that separates pressure urgency from actual kicking space.

    close_distance/useful_distance (m) override the challenge-reach and pressure-distance defaults.

    With a distant presser the pass ranking is nearly unchanged; inside the pressure envelope the value rises so
    the pass is released a little earlier than CONTROL. When the presser almost overlaps the challenge reach,
    readiness closes even with high completion, because there is no normal kicking space.
    """

    close_distance = jnp.asarray(
        contact_physics.challenge_radius_m + config.ball_radius_m
        if close_distance is None else close_distance,
        jnp.float32,
    )
    useful_distance = jnp.maximum(
        jnp.asarray(config.pressure_distance_m if useful_distance is None else useful_distance, jnp.float32),
        close_distance + jnp.float32(1.0e-3),
    )
    release_space = _smooth_release_space(
        nearest_opponent_distance, close_distance, useful_distance
    )
    minimum_release_space = jnp.float32(0.20)
    if contest_clear is not None:
        release_space = jnp.where(
            contest_clear, jnp.maximum(release_space, minimum_release_space), release_space
        )
    urgency = jnp.float32(1.0) - _smooth_release_space(
        nearest_opponent_distance,
        useful_distance,
        jnp.float32(2.0) * useful_distance,
    )
    # The ranking at long range is preserved exactly; only inside the effective pressure distance is an urgency
    # bonus of up to 50% given. The close-space attenuation still dominates after this bonus.
    value_scale = release_space * (jnp.float32(1.0) + jnp.float32(0.50) * urgency)
    return value_scale, release_space >= minimum_release_space






from messi.policies.flow.engine.rule_features import (
    _RulePolicyFeatures,
    _policy_features,
    _target_relative_velocity,
    _receiver_arrival_eta,
    _inside_attacking_penalty_area,
    _inside_own_penalty_area,
)









# Bounded tactical design prior, not a tracking-data fit. The ball-follow and width coefficients are exposed
# as static fields of RulePolicyConfig.
_GOALKEEPER_MIN_DEPTH_M = 3.0
_GOALKEEPER_MAX_DEPTH_M = 8.0
_GOALKEEPER_POST_MARGIN_M = 0.35




# Live movement roles in the order their targets override each other (diagnostics: move_role).
MOVE_ROLE_NAMES = (
    "shape", "planned_receiver", "box_runner", "through_runner", "cover", "marking", "box_runner_marking",
    "goal_side_player", "chase_due", "concede", "goal_side_press", "jockey", "retry_press", "contain",
    "trailing", "mouth_assigned", "carrier_rush", "goalkeeper", "possessor",
)


class RulePolicyDiagnostics(NamedTuple):
    intent: jax.Array
    target_player: jax.Array
    pressure: jax.Array
    ball_distance: jax.Array
    availability: jax.Array
    prospective_offside: jax.Array
    goalkeeper_claim: jax.Array
    goalkeeper_holding: jax.Array
    pass_completion: jax.Array
    cross: jax.Array
    clearance: jax.Array
    counterpress: jax.Array
    carrier_valid: jax.Array
    carrier: jax.Array
    carrier_local_teammates: jax.Array
    carrier_local_opponents: jax.Array
    target_direction_family: jax.Array
    target_score_gap: jax.Array
    target_next_outlet_quality: jax.Array
    # Live-ball movement target of every player (team frame), before the move power.
    move_target: jax.Array
    # Which live movement role set the target last (MOVE_ROLE_NAMES index; diagnostics only).
    move_role: jax.Array








def _move_role_code(scope: dict, count: int) -> jax.Array:
    """Last live movement role whose mask is set (MOVE_ROLE_NAMES order; absent masks are skipped)."""
    code = jnp.zeros((count,), jnp.int32)
    extra = {"cover": "is_cover", "goalkeeper": "is_goalkeeper"}
    for index, name in enumerate(MOVE_ROLE_NAMES[1:], 1):
        mask = scope.get(extra.get(name, name))
        if name == "cover":
            own = scope.get("own_possession")
            mask = None if mask is None or own is None else mask & (~own)
        if name == "possessor":
            mask = scope["scene"].possessor
        if mask is None or getattr(mask, "shape", None) != (count,):
            continue
        code = jnp.where(mask, jnp.int32(index), code)
    return code


def _height_compensated_launch(
    signed_launch: jax.Array, ball_height: jax.Array, contact_physics: ContactPhysics
) -> jax.Array:
    """Compensate the actuator floor, which drops with ball height, to keep the ground-relative angle.

    The foot actuator lowers the launch floor as the ball gets higher, so the same signed control becomes a
    downward volley on a bouncing ball and rebounds off the turf. The policy defines launch as an angle relative
    to the ground and converts it to the control that realises that angle at the observed ball height. The value
    is clipped to [-1, 1]; nothing is computed pairwise.
    """

    down = jnp.float32(contact_physics.ground_launch_down_max_radians)
    launch_max = jnp.float32(contact_physics.launch_max_radians)
    reference = jnp.float32(contact_physics.ground_launch_down_reference_height_m)
    radius = jnp.float32(BallGeometry().radius_m)
    target_angle = _ground_launch_angle(signed_launch, contact_physics)
    height_fraction = jnp.clip(
        (ball_height - radius) / jnp.maximum(reference - radius, 1.0e-3), 0.0, 1.0
    )
    floor = -(down + (launch_max - down) * height_fraction)
    unit = (target_angle - floor) / jnp.maximum(launch_max - floor, 1.0e-3)
    return jnp.clip(2.0 * unit - 1.0, -1.0, 1.0)


def _lofted_release_power(
    carry_m, signed_launch, config: RulePolicyConfig, contact_physics: ContactPhysics
):
    """Kick power whose ballistic range realises the target carry distance.

    Inverts the vacuum range v² sin(2θ)/g multiplied by `aerial_carry_factor`, which approximates free-ball drag.
    Full-power clearances, crosses and distributions then land near the target instead of leaving the pitch.
    """

    angle = _ground_launch_angle(signed_launch, contact_physics)
    range_term = jnp.maximum(
        jnp.sin(2.0 * angle) * jnp.float32(config.aerial_carry_factor), 0.05
    )
    speed = jnp.sqrt(
        jnp.maximum(jnp.asarray(carry_m, jnp.float32), 0.0)
        * jnp.float32(config.gravity_mps2)
        / range_term
    )
    return jnp.clip(speed / jnp.float32(config.kick_speed_max_mps), 0.05, 1.0)


def _aerial_receiver_quality(
    scene, distance, height, reach_height, max_speed, ball_control, is_goalkeeper, launch,
    minimum_power, ball_height, config, contact_physics,
):
    """[N] nominal aerial contest score [0, 1] of receiver candidates. SI team-frame inputs.

    Uses the existing [N, N] distances and opponent mask to compare with the tallest-reaching opponent who can
    get there within the flight time. Reach is an absolute height including jump and posture, so body height is
    not added twice. Small players can still receive in open space. Not an exact flight/interception solver.
    """
    power = jnp.maximum(
        _lofted_release_power(distance, launch, config, contact_physics), minimum_power
    )
    angle = _ground_launch_angle(launch, contact_physics)
    vertical_speed = power * jnp.float32(config.kick_speed_max_mps) * jnp.sin(angle)
    gravity = jnp.maximum(jnp.float32(config.gravity_mps2), 1.e-3)
    radius = jnp.float32(config.ball_radius_m)
    release_height = jnp.maximum(ball_height - radius, 0.0)
    flight_time = (vertical_speed + jnp.sqrt(vertical_speed**2 + 2.0 * gravity * release_height)) / gravity
    apex = release_height + vertical_speed**2 / (2.0 * gravity)
    # The keeper's wide hand reach is used only when the landing point is in the opponent penalty area.
    keeper_area = (
        (scene.position_team[:, 0] >= config.field_half_length_m - config.penalty_area_length_m)
        & (jnp.abs(scene.position_team[:, 1]) <= config.penalty_area_half_width_m)
    )
    contact_radius = jnp.where(
        keeper_area[:, None] & is_goalkeeper[None, :],
        contact_physics.goalkeeper_radius_m, contact_physics.carry_radius_m,
    )
    opponent_eta = jnp.maximum(
        jnp.sqrt(scene.distance_squared + 1.e-6) - (contact_radius + radius), 0.0
    ) / jnp.maximum(max_speed[None, :], 1.e-3)
    contenders = scene.opponent & (opponent_eta <= flight_time[:, None])
    opponent_reach = jnp.minimum(reach_height[None, :], apex[:, None])
    opponent_strength = opponent_reach + 0.15 * ball_control[None, :]
    strongest = jnp.max(jnp.where(contenders, opponent_strength, -100.0), axis=-1)
    reachable_height = jnp.minimum(reach_height, apex)
    advantage = reachable_height + 0.15 * ball_control - strongest
    offered_height = jnp.minimum(apex, 2.2)
    reach_margin = jnp.maximum(reach_height - height, 1.e-3)
    jump_effort = jnp.clip((offered_height - height) / reach_margin, 0.0, 1.0)
    contested = jnp.any(contenders, axis=-1)
    quality = jax.nn.sigmoid(advantage / 0.35) - 0.08 * jump_effort
    quality = jnp.where(reach_height >= offered_height, quality, 0.0)
    return jnp.where(contested, jnp.clip(quality, 0.0, 1.0), 1.0)








def _ground_pass_controls(
    target_relative: jax.Array,
    target_velocity: jax.Array,
    config: RulePolicyConfig,
    *,
    ball_physics: BallPhysics = BallPhysics(),
    passer_position: jax.Array | None = None,
    release_speed_max_mps: jax.Array | None = None,
    boundary_safe_ground: jax.Array = False,
):
    """Bounded lead and rolling-distance power from the team-frame receiver relative velocity.

    release_speed_max_mps is the actuator's upper bound in m/s; when omitted the kick limit is used.
    Throw release height, flight and bounce are not modelled here.
    """

    initial_distance = jnp.sqrt(
        jnp.sum(target_relative * target_relative, axis=-1) + 1.0e-6
    )
    arrival = jnp.asarray(config.pass_arrival_speed_mps, dtype=jnp.float32)
    if passer_position is not None:
        receiver_y = passer_position[..., 1] + target_relative[:, 1]
        # A missed lateral pass should lose speed before it reaches the line.
        inside_after_receiver = jnp.maximum(
            jnp.asarray(config.field_half_width_m, jnp.float32)
            - jnp.abs(receiver_y) - jnp.float32(2.0),
            0.0,
        )
        safe_arrival = jnp.clip(
            jnp.float32(1.0) + jnp.float32(0.30) * inside_after_receiver,
            jnp.float32(1.5),
            arrival,
        )
        arrival = jnp.where(boundary_safe_ground, safe_arrival, arrival)
    knots = jnp.asarray(ball_physics.rolling_speed_knots_mps, dtype=jnp.float32)
    deceleration = jnp.asarray(
        ball_physics.rolling_deceleration_knots_mps2, dtype=jnp.float32
    )
    initial_estimate = jnp.sqrt(
        arrival * arrival + 2.0 * jnp.float32(2.0) * initial_distance
    )
    midpoint_speed = 0.5 * (arrival + initial_estimate)
    effective_deceleration = jnp.interp(midpoint_speed, knots, deceleration)
    release_speed = jnp.sqrt(
        arrival * arrival + 2.0 * effective_deceleration * initial_distance
    )
    mean_speed = jnp.maximum(0.5 * (release_speed + arrival), 1.0e-3)
    lead_time = jnp.minimum(
        initial_distance / mean_speed,
        jnp.asarray(config.pass_lead_time_cap_s, dtype=jnp.float32),
    )
    raw_lead = target_velocity * lead_time[:, None]
    lead_norm = jnp.sqrt(jnp.sum(raw_lead * raw_lead, axis=-1) + 1.0e-6)
    lead_scale = jnp.minimum(
        1.0,
        jnp.asarray(config.pass_lead_distance_cap_m, dtype=jnp.float32)
        / jnp.maximum(lead_norm, 1.0e-6),
    )
    lead = raw_lead * lead_scale[:, None]
    if passer_position is not None:
        # Do not lead receivers near the boundary off the pitch. A receiver already closer to the boundary than
        # the 1 m margin keeps its current position so a short pass is not reversed.
        receiver_position = passer_position + target_relative
        limits = jnp.asarray(
            (
                _interior_limit_m(config.field_half_length_m, 1.0),
                _interior_limit_m(config.field_half_width_m, 1.0),
            ),
            dtype=jnp.float32,
        )
        lead = jnp.clip(
            lead,
            jnp.minimum(-limits - receiver_position, 0.0),
            jnp.maximum(limits - receiver_position, 0.0),
        )
    led_target = target_relative + lead
    distance = jnp.sqrt(jnp.sum(led_target * led_target, axis=-1) + 1.0e-6)
    # A lead changes the distance and with it the speed-band rolling deceleration. Reusing the deceleration
    # chosen at the initial receiver distance slightly mis-sizes passes to moving receivers, so it is refined
    # once at the led distance.
    led_initial_estimate = jnp.sqrt(
        arrival * arrival + 2.0 * effective_deceleration * distance
    )
    led_midpoint_speed = 0.5 * (arrival + led_initial_estimate)
    effective_deceleration = jnp.interp(led_midpoint_speed, knots, deceleration)
    release_speed = jnp.sqrt(
        arrival * arrival + 2.0 * effective_deceleration * distance
    )
    speed_max = jnp.asarray(
        config.kick_speed_max_mps
        if release_speed_max_mps is None
        else release_speed_max_mps,
        dtype=jnp.float32,
    )
    power = jnp.clip(
        release_speed / jnp.maximum(speed_max, jnp.float32(1.0e-3)),
        0.05,
        1.0,
    )
    return _unit(led_target), power


def _cross_spin_ground_eta_prior(
    release_speed, surface_cross, ball_height, vertical_velocity, vertical_spin,
    goalkeeper_holding, restart_kind, config,
):
    """Optional mean-speed prior for ground rows lacking only cross-spin support; NaN elsewhere.

    Not a physical ETA or a conservative bound. Only finite positive releases are used, and the prior is never
    slower than the terminal speed. NaN marks the lane helper's fallback.
    """
    speed = jnp.maximum(
        .5 * release_speed + .5 * config.pass_arrival_speed_mps,
        jnp.asarray(config.pass_arrival_speed_mps, jnp.float32),
    )
    eligible = (
        (ball_height <= config.ball_radius_m + .02)
        & (jnp.abs(vertical_velocity) <= .1)
        & (jnp.abs(vertical_spin) <= 1.)
        & (jnp.abs(surface_cross) > .5)
        & (~goalkeeper_holding)
        & (restart_kind == 0)
        & jnp.isfinite(ball_height) & jnp.isfinite(vertical_velocity)
        & jnp.isfinite(vertical_spin) & jnp.isfinite(surface_cross)
        & jnp.isfinite(release_speed) & (release_speed > 0.) & jnp.isfinite(speed)
    )
    return jnp.where(eligible, speed, jnp.float32(jnp.nan))


def _pass_lane_completion(
    receiver_relative: jax.Array,
    opponent_relative: jax.Array,
    opponent_mask: jax.Array,
    config: RulePolicyConfig,
    *,
    release_speed=None,
    surface_velocity=None,
    ground_valid=None,
    opponent_velocity=None,
    opponent_max_speed=None,
    release_origin_offset=None,
    receiver_distance=None,
    fallback_arrival_speed=None,
    extra_ground_distances=None,
    ball_physics: BallPhysics = BallPhysics(),
    opponent_index=None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Low-cost interception completion of every receiver lane for one passer.

    Given `opponent_index` [M] (static length), the interceptor columns are reduced to those players. The result
    is unchanged when every player with opponent_mask true is included (columns outside the mask have safe=1
    and do not affect the min).
    """

    if opponent_index is not None:
        opponent_relative = opponent_relative[opponent_index]
        opponent_mask = opponent_mask[opponent_index]
        if opponent_velocity is not None:
            opponent_velocity = opponent_velocity[opponent_index]
        if opponent_max_speed is not None:
            opponent_max_speed = opponent_max_speed[opponent_index]
    physical_ground = release_speed is not None
    if extra_ground_distances is not None and not physical_ground:
        raise ValueError("extra ground distances require physical ground arrival")
    fallback_valid = None
    if fallback_arrival_speed is not None:
        fallback_valid = jnp.isfinite(fallback_arrival_speed) & (fallback_arrival_speed > 0.)
        if physical_ground:
            fallback_valid &= ~ground_valid
    lane_opponent_relative = opponent_relative[None, :, :]
    if release_origin_offset is not None:
        # Rows without ETA support also use the ray geometry from the real release origin.
        receiver_relative = receiver_relative/jnp.maximum(
            jnp.linalg.norm(receiver_relative, axis=-1, keepdims=True), 1.e-6,
        )*receiver_distance[:, None]
        lane_opponent_relative = opponent_relative[None, :, :]-release_origin_offset
    length_squared = jnp.sum(receiver_relative * receiver_relative, axis=-1)
    projection = jnp.sum(
        receiver_relative[:, None, :] * lane_opponent_relative, axis=-1
    ) / jnp.maximum(length_squared[:, None], 1.0e-6)
    projection = jnp.clip(projection, 0.0, 1.0)
    closest = projection[..., None] * receiver_relative[:, None, :]
    lateral = jnp.sqrt(
        jnp.sum((lane_opponent_relative - closest) ** 2, axis=-1) + 1.0e-6
    )
    distance = jnp.sqrt(length_squared + 1.0e-6)
    lane_arrival_speed = jnp.maximum(
        jnp.asarray(config.pass_arrival_speed_mps, dtype=jnp.float32), 1.0e-3
    )
    time_distance = distance
    if fallback_valid is not None:
        # Rescale only the [N] distances, keeping the scalar division order and values of non-target rows.
        selected_speed = jnp.where(
            fallback_valid, fallback_arrival_speed, lane_arrival_speed,
        )
        time_distance = distance * jnp.where(
            fallback_valid, lane_arrival_speed / selected_speed, 1.,
        )
    ball_time = projection * time_distance[:, None] / lane_arrival_speed
    if physical_ground:
        query = jnp.concatenate((projection*distance[:, None], distance[:, None]), axis=1)
        if extra_ground_distances is not None:
            # Sideline queries share this candidate's release speed and surface motion.
            query = jnp.concatenate((query, extra_ground_distances), axis=1)
        arrival = ground_arrival_times(
            query, release_speed, surface_velocity, physics=ball_physics,
            integration_dt_s=MAX_PHYSICS_DT_S,
        )
        ball_time = jnp.where(
            ground_valid[:, None], arrival[:, :projection.shape[1]], ball_time
        )
    # The receiver also guards its own end of the lane. A marker behind the receiver (goal side) cannot reach
    # the ball before the receiver, so it is a reception contest rather than a lane block, handled by the
    # separate arrival advantage. An interceptor must beat whichever of the ball and the receiver arrives first.
    receiver_time = (
        (1.0 - projection)
        * distance[:, None]
        / jnp.maximum(
            jnp.asarray(config.receiver_cover_speed_mps, dtype=jnp.float32), 1.0e-3
        )
    )
    response_time = jnp.maximum(
        jnp.minimum(ball_time, receiver_time)
        - jnp.asarray(config.opponent_reaction_s, dtype=jnp.float32),
        0.0,
    )
    reachable = (
        jnp.asarray(config.opponent_intercept_speed_mps, dtype=jnp.float32)
        * response_time
    )
    if physical_ground:
        gap = lane_opponent_relative-closest
        closing_speed = jnp.maximum(
            -jnp.sum(opponent_velocity[None, :, :]*gap/lateral[..., None], axis=-1), 0.,
        )
        # Bounded prior that accelerates from the observed velocity; it does not know future intent.
        observed_reach = jnp.minimum(
            closing_speed*response_time
            + jnp.float32(.5*config.pass_lane_opponent_acceleration_mps2)*response_time**2,
            opponent_max_speed[None, :]*response_time,
        )
        reachable = jnp.where(ground_valid[:, None], observed_reach, reachable)
    margin = (
        lateral - reachable - jnp.asarray(config.pass_lane_contact_reach_m, dtype=jnp.float32)
    ) / jnp.maximum(
        jnp.asarray(config.pass_lane_softness_m, dtype=jnp.float32), 0.05
    )
    safe = jax.nn.sigmoid(margin)
    if physical_ground:
        passive = DEFAULT_PASSIVE_CONTACT_PHYSICS
        body_radius = passive.body_radius_m + config.ball_radius_m
        direct_body = (projection > 0.) & (projection < 1.) & (lateral <= body_radius)
        safe = jnp.where(ground_valid[:, None] & direct_body, 0., safe)
    safe = jnp.where(opponent_mask[None, :], safe, 1.0)
    completion = jnp.min(safe, axis=-1)
    if physical_ground:
        completion = jnp.where(
            ground_valid & ~jnp.isfinite(arrival[:, projection.shape[1]]),
            0., completion,
        )
    if extra_ground_distances is not None:
        return completion, arrival[:, -extra_ground_distances.shape[1]:]
    return completion


def _contextual_bernoulli(reference_probability, context, logit_limit):
    """Bernoulli probability that adjusts a reference probability by observed context, bounded.

    A `context` of `0.5` keeps the reference probability; `0`/`1` shift the logit by `±logit_limit`. The
    probability therefore always stays in `(0, 1)`.
    """

    reference = jnp.asarray(reference_probability, jnp.float32)
    logit = jnp.log(reference) - jnp.log1p(-reference)
    shift = jnp.asarray(logit_limit, jnp.float32) * (
        2.0 * jnp.clip(context, 0.0, 1.0) - 1.0
    )
    return jax.nn.sigmoid(logit + shift)


def _challenge_context(
    scene: SharedScene,
    features: _RulePolicyFeatures,
    config: RulePolicyConfig,
) -> jax.Array:
    """Observation-only context that adjusts the challenge commit probability.

    Combines three bounded terms: higher when the ball is close (proximity), higher when an opponent actually
    controls the ball and there is a chance to win it back (opportunity), and lower for a dangerous fast-closing
    contact rather than position alone (foul risk). Reuses existing `[N]` features and the nearest-opponent
    gather; no new pairwise tensor is built.
    """

    ball_distance = jnp.sqrt(features.ball_distance_squared + 1.0e-6)
    proximity = 1.0 - jnp.clip(
        ball_distance / jnp.maximum(jnp.float32(config.challenge_distance_m), 1.0e-3),
        0.0,
        1.0,
    )
    opponent_controls = jnp.any(scene.opponent & scene.possessor[None, :], axis=-1)
    opportunity = jnp.where(opponent_controls, jnp.float32(1.0), jnp.float32(0.35))
    # The real contest kernel uses the relative velocity of the actor and the verified carrier. Ball velocity
    # can differ from the carrier's between dribble contacts, so it is not used for the foul-risk proxy either.
    # The same carrier-relative closing component is computed from the observed possessor identity.
    carrier = jnp.argmax(scene.possessor.astype(jnp.int32)).astype(jnp.int32)
    carrier_relative_position = scene.relative_position[:, carrier]
    carrier_relative_velocity = scene.relative_velocity[:, carrier]
    approach = jnp.sum(
        -carrier_relative_velocity * _unit(carrier_relative_position), axis=-1
    )
    approach_risk = jnp.clip(approach / jnp.float32(6.0), 0.0, 1.0)
    foul_risk = approach_risk
    return jnp.clip(
        jnp.float32(config.challenge_proximity_gain) * proximity
        + jnp.float32(config.challenge_opportunity_gain) * opportunity
        - jnp.float32(config.challenge_foul_avoidance_gain) * foul_risk,
        0.0,
        1.0,
    )


def _challenge_success_favourability(
    scene: SharedScene,
    features: _RulePolicyFeatures,
    carrier: jax.Array,
    ball_control: jax.Array,
    max_speed: jax.Array,
    contact: ContactPhysics,
    config: RulePolicyConfig,
) -> jax.Array:
    """Advantage of the challenge posture, from the same observed geometry as the contest."""

    count = scene.valid.shape[0]
    indices = jnp.arange(count, dtype=jnp.int32)
    safe_carrier = jnp.clip(carrier, 0, count - 1)
    actor_to_carrier = scene.relative_position[indices, safe_carrier]
    separation = jnp.sqrt(
        jnp.sum(actor_to_carrier * actor_to_carrier, axis=-1) + jnp.float32(1.0e-9)
    )
    approach = actor_to_carrier / separation[:, None]
    carrier_relative_velocity = scene.relative_velocity[indices, safe_carrier]
    closing = jnp.clip(
        jnp.maximum(jnp.sum(-carrier_relative_velocity * approach, axis=-1), 0.0)
        / jnp.maximum(max_speed + max_speed[safe_carrier], jnp.float32(1.0e-6)),
        0.0,
        1.0,
    )
    carrier_body = scene.body_forward_team[safe_carrier]
    carrier_body_observer = jnp.stack(
        (
            carrier_body[0]
            * scene.attack_direction[safe_carrier]
            * scene.attack_direction,
            jnp.full(count, carrier_body[1], dtype=jnp.float32),
        ),
        axis=-1,
    )
    rear_alignment = jnp.clip(
        jnp.sum(approach * _unit(carrier_body_observer), axis=-1), -1.0, 1.0
    )
    ball_distance = jnp.sqrt(features.ball_distance_squared + jnp.float32(1.0e-9))
    horizontal_extension = jnp.maximum(
        ball_distance - jnp.asarray(config.ball_radius_m, jnp.float32), 0.0
    )
    lunge = jnp.clip(
        (horizontal_extension - jnp.asarray(contact.carry_radius_m, jnp.float32))
        / jnp.maximum(
            jnp.asarray(
                contact.challenge_radius_m - contact.carry_radius_m, jnp.float32
            ),
            jnp.float32(1.0e-6),
        ),
        0.0,
        1.0,
    )
    control_advantage = jnp.clip(
        0.5 + 0.5 * (ball_control - ball_control[safe_carrier]), 0.0, 1.0
    )
    return _contest_challenge_success_favourability(
        closing,
        rear_alignment,
        lunge,
        control_advantage,
    )




def _challenge_attempt_probability(
    scene: SharedScene,
    features: _RulePolicyFeatures,
    nearest_opponent_relative: jax.Array,
    config: RulePolicyConfig,
) -> jax.Array:
    probability = _contextual_bernoulli(
        config.challenge_attempt_probability,
        _challenge_context(scene, features, config),
        config.challenge_context_logit_limit,
    )
    return jnp.where(
        _inside_own_penalty_area(scene, config),
        jnp.minimum(
            probability,
            jnp.asarray(config.challenge_penalty_area_probability_cap, jnp.float32),
        ),
        probability,
    )


def _contextual_quick_relay(
    control_ticks: jax.Array,
    completion: jax.Array,
    pressured: jax.Array,
    alignment: jax.Array,
    arrival_advantage: jax.Array,
    progress_m: jax.Array,
    config: RulePolicyConfig,
) -> jax.Array:
    """Decide a safe first-reception relay under pressure or with a sure forward outlet."""

    return (
        (control_ticks <= config.quick_relay_control_ticks)
        & (completion >= config.quick_relay_completion_floor)
        & (
            pressured
            | (
                (completion >= config.progressive_carry_release_completion)
                & (progress_m >= config.progressive_carry_release_m)
            )
        )
        & (alignment >= config.quick_relay_alignment_floor)
        & (arrival_advantage >= config.quick_relay_arrival_advantage_floor)
        & (progress_m >= -jnp.float32(2.0))
    )


def _ground_path_intercept(
    ball_position: jax.Array,
    ball_velocity: jax.Array,
    position: jax.Array,
    max_speed: jax.Array,
    config: RulePolicyConfig,
) -> tuple[jax.Array, jax.Array]:
    """Earliest time and point at which each player meets the rolling ball's path.

    Solves |d + v t| = s t for the smallest positive root in closed form. If the path cannot be met within the
    horizon, the value only ranks players by adding the remaining chase distance to the path point at the
    horizon. Rolling deceleration is approximated conservatively by a velocity factor; only player-axis
    broadcasting is used, with no pairwise tensor.
    """

    velocity = ball_velocity * jnp.asarray(
        config.ground_intercept_velocity_factor, jnp.float32
    )
    delta = ball_position - position
    speed_squared = jnp.maximum(max_speed * max_speed, jnp.float32(1.0e-6))
    ball_speed_squared = jnp.sum(velocity * velocity, axis=-1)
    quadratic = ball_speed_squared - speed_squared
    linear = 2.0 * jnp.sum(delta * velocity, axis=-1)
    constant = jnp.sum(delta * delta, axis=-1)
    raw_discriminant = linear * linear - 4.0 * quadratic * constant
    root = jnp.sqrt(jnp.maximum(raw_discriminant, 0.0))
    player_faster = quadratic < 0.0
    faster_time = (linear + root) / jnp.maximum(-2.0 * quadratic, jnp.float32(1.0e-6))
    slower_time = (-linear - root) / jnp.maximum(2.0 * quadratic, jnp.float32(1.0e-6))
    # When the ball is faster, it can be met only if a real root exists and is positive. Judging with a clipped
    # discriminant would wrongly treat an approaching but unreachable ball as reachable.
    slower_feasible = (
        (~player_faster) & (raw_discriminant >= 0.0) & (-linear - root > 0.0)
    )
    horizon = jnp.asarray(config.ground_intercept_horizon_s, jnp.float32)
    feasible = player_faster | slower_feasible
    feasible_time = jnp.clip(
        jnp.where(player_faster, faster_time, slower_time), 0.0, horizon
    )
    # When the ball is faster and cannot be met, rank by the remaining chase distance to the path point after
    # the horizon. That value exceeds the horizon, so players who can really intercept always come first.
    horizon_delta = delta + velocity * horizon
    infeasible_time = horizon + jnp.sqrt(
        jnp.sum(horizon_delta * horizon_delta, axis=-1) + 1.0e-6
    ) / jnp.sqrt(speed_squared)
    time = jnp.where(feasible, feasible_time, infeasible_time)
    point = ball_position + velocity * jnp.minimum(time, horizon)[:, None]
    return time, point


def _current_speed_cap(observation) -> jax.Array:
    """Speed each player can run at now: roster max speed times the observed cap.

    The cap covers fatigue and a goalkeeper getting up after a dive. Every rule
    timing estimate uses it, so a downed keeper is not planned at full speed.
    It is the cap now, not later: a keeper whose cap is still rising is planned
    slower than it will be, and the plan is redone every control frame.
    """

    return observation.max_speed * jnp.clip(observation.scene.speed_limit_fraction, 0.0, 1.0)


_DEFAULT_PRESS_INTENSITY = (0.0, 1.0, 0.0, 0.0)


def _apply_press_intensity(profile, player_tactical_plan, press_intensity):
    """Move each plan's pressing columns toward GEGENPRESSING's by its intensity.

    The start point is the plan's own profile, except GEGENPRESSING's, which
    starts from BALANCE's. With the default intensities nothing changes.
    """

    if tuple(press_intensity) == _DEFAULT_PRESS_INTENSITY:
        return profile
    gegen_plan = int(RuleTacticalPlan.GEGENPRESSING)
    gegen = player_tactical_plan == gegen_plan
    start = jnp.where(gegen[:, None], _TACTICAL_PROFILE[int(RuleTacticalPlan.BALANCE)][None, :], profile)
    # GEGENPRESSING's own (fatigue-adjusted) profile is the target for itself;
    # other plans aim at the designed GEGENPRESSING row.
    target = jnp.where(gegen[:, None], profile, _TACTICAL_PROFILE[gegen_plan][None, :])
    intensity = jnp.asarray(press_intensity, jnp.float32)[player_tactical_plan]
    columns = jnp.zeros(profile.shape[-1], bool).at[
        jnp.asarray((_TACTIC_DEFEND_DEPTH_SCALE, _TACTIC_COUNTERPRESS_TICKS, _TACTIC_COUNTERPRESS_COVER))
    ].set(True)
    blended = start + intensity[:, None] * (target - start)
    return jnp.where(columns[None, :], blended, profile)


def _observed_aerial_reception(observation, config, contact_physics):
    """Policy-independent [N] arrival cost, [N, 2] contest target and cover reference point.

    Checks only nine bounded times and each player's reach/standing-height crossing times. A nominal ballistic
    approximation that reads no future state; there is no aerial pose or jump action.
    """
    scene = observation.scene
    count = scene.valid.shape[0]
    radius = jnp.float32(config.ball_radius_m)
    height = jnp.maximum(observation.ball_height - radius, 0.0)
    vertical = observation.ball_vertical_velocity
    gravity = jnp.maximum(jnp.float32(config.gravity_mps2), 1.e-3)
    horizon = jnp.float32(config.aerial_intercept_horizon_s)
    landing = jnp.clip((vertical + jnp.sqrt(vertical**2 + 2.0 * gravity * height)) / gravity, 0.0, horizon)
    grid = jnp.broadcast_to(jnp.linspace(0.0, 1.0, 9) * landing, (count, 9))
    levels = jnp.stack((observation.reach_height, observation.height), axis=-1)
    roots = (vertical + jnp.sqrt(jnp.maximum(vertical**2 + 2.0 * gravity * (height - levels), 0.0))) / gravity
    times = jnp.concatenate((grid, jnp.clip(roots, 0.0, landing)), axis=-1)
    points = scene.ball_position_team[:, None, :] + times[..., None] * scene.ball_velocity_team[:, None, :]
    ball_bottom = height + vertical * times - 0.5 * gravity * times**2
    distance = jnp.sqrt(jnp.sum((points - scene.position_team[:, None, :])**2, axis=-1) + 1.e-6)
    speed = jnp.maximum(_current_speed_cap(observation), 1.e-3)
    feasible = (
        (distance <= speed[:, None] * times + contact_physics.carry_radius_m + radius)
        & (ball_bottom <= observation.reach_height[:, None] + 1.e-5)
        & scene.valid[:, None]
        & scene.contact_ready[:, None]
    )
    effort = jnp.clip(
        (ball_bottom - observation.height[:, None])
        / jnp.maximum((observation.reach_height - observation.height)[:, None], 1.e-3), 0.0, 1.0,
    )
    costs = jnp.where(feasible, times + 0.03 * effort, 1.e6)
    best = jnp.argmin(costs, axis=-1)
    indices = jnp.arange(count)
    can_receive = jnp.any(feasible, axis=-1)
    fallback_point = scene.ball_position_team + landing * scene.ball_velocity_team
    fallback_cost = horizon + jnp.sqrt(jnp.sum((fallback_point - scene.position_team)**2, axis=-1) + 1.e-6) / speed
    own_cost = jnp.where(can_receive, costs[indices, best], fallback_cost)
    own_point = jnp.where(can_receive[:, None], points[indices, best], fallback_point)
    same_team = scene.team_id[:, None] == scene.team_id[None, :]
    own_pass = _own_pass_flight(
        scene, observation.possession_previous_team, observation.last_contact_actor,
        observation.last_contact_intent, observation.last_contact_kick_applied,
    )
    last_actor = jnp.clip(observation.last_contact_actor, 0, count - 1)
    is_last_actor = indices == last_actor
    alternate = jnp.any(same_team & (scene.valid & (~observation.is_goalkeeper) & (~is_last_actor))[None, :], axis=-1)
    candidate = scene.valid & can_receive & (~(own_pass & is_last_actor & alternate))
    team_costs = jnp.where(same_team & candidate[None, :], own_cost[None, :], 1.e6)
    opponent_costs = jnp.where(scene.opponent & candidate[None, :], own_cost[None, :], 1.e6)
    team_best = jnp.argmin(team_costs, axis=-1)
    opponent_best = jnp.argmin(opponent_costs, axis=-1)
    opponent_first = jnp.min(opponent_costs, axis=-1) + 0.05 < jnp.min(team_costs, axis=-1)
    winner = jnp.where(opponent_first, opponent_best, team_best)
    winner_point = own_point[winner].at[:, 0].multiply(scene.attack_direction[winner] * scene.attack_direction)
    has_winner = jnp.minimum(jnp.min(team_costs, axis=-1), jnp.min(opponent_costs, axis=-1)) < 1.e5
    contest_point = jnp.where(has_winner[:, None], winner_point, fallback_point)
    # When the opponent gets there first, contest goal-side of that contact point instead of the landing point.
    contain_point = contest_point + jnp.asarray((-0.8, 0.0), jnp.float32)
    target = jnp.where(opponent_first[:, None], contain_point, own_point)
    contain_cost = jnp.sqrt(jnp.sum((contain_point - scene.position_team)**2, axis=-1) + 1.e-6) / speed
    chase_cost = jnp.where(opponent_first, contain_cost, own_cost)
    aerial = observation.ball_height >= config.aerial_intercept_height_m
    return (
        jnp.where(aerial, chase_cost, 0.0),
        jnp.where(aerial, target, scene.ball_position_team),
        jnp.where(aerial, contest_point, scene.ball_position_team),
    )


def _observed_aerial_ball_target(observation, config):
    return _observed_aerial_reception(observation, config, ContactPhysics())[1]


def _restart_shape_target(
    scene: SharedScene,
    formation_anchor: jax.Array,
    is_goalkeeper: jax.Array,
    restart_kind: jax.Array,
    own_restart: jax.Array,
    config: RulePolicyConfig,
) -> tuple[jax.Array, jax.Array]:
    """Project the observed restart context onto the compressed team moments."""

    if scene.valid.shape[0] != STANDARD_PLAYER_SLOTS:
        return jnp.zeros_like(scene.position_team), jnp.zeros_like(scene.valid)

    kind = jnp.where(restart_kind == RK_OFFSIDE, RK_FREEKICK, restart_kind)
    side = jnp.where(own_restart, 0, 1).astype(jnp.int32)
    ball = scene.ball_position_team
    zone = jnp.where(ball[:, 0] < -17.5, 0, jnp.where(ball[:, 0] > 17.5, 2, 1))
    moment = _RESTART_SHAPE_MOMENTS[kind, side, zone]
    valid = _RESTART_SHAPE_VALID[kind, side, zone]

    same_team = scene.team_id[:, None] == scene.team_id[None, :]
    outfield = same_team & scene.valid[None, :] & (~is_goalkeeper[None, :])
    count = jnp.maximum(jnp.sum(outfield, axis=-1), 1)
    centre = (
        jnp.sum(
            jnp.where(outfield[..., None], formation_anchor[None, :, :], 0.0), axis=1
        )
        / count[:, None]
    )
    centred = formation_anchor[None, :, :] - centre[:, None, :]
    variance = (
        jnp.sum(jnp.where(outfield[..., None], centred * centred, 0.0), axis=1)
        / count[:, None]
    )
    scale = jnp.sqrt(jnp.maximum(variance, jnp.float32(1.0)))
    normalized = (formation_anchor - centre) / scale
    spread = jnp.stack(
        (
            jnp.maximum(moment[:, 2], jnp.float32(3.0)),
            jnp.maximum(moment[:, 3], jnp.float32(5.0)),
        ),
        axis=-1,
    )
    ball_side = jnp.where(ball[:, 1] < 0.0, -1.0, 1.0)
    target = jnp.stack(
        (
            moment[:, 0] + normalized[:, 0] * spread[:, 0],
            ball_side * moment[:, 1] + normalized[:, 1] * spread[:, 1],
        ),
        axis=-1,
    )
    limits = jnp.asarray(
        (
            _interior_limit_m(config.field_half_length_m, 1.0),
            _interior_limit_m(config.field_half_width_m, 1.0),
        ),
        dtype=jnp.float32,
    )
    target = jnp.clip(target, -limits, limits)
    standard_pitch = jnp.isclose(config.field_half_length_m, 52.5) & jnp.isclose(
        config.field_half_width_m, 34.0
    )
    valid = (
        valid
        & scene.valid
        & (~is_goalkeeper)
        & (count == 10)
        & standard_pitch
        & jnp.any(scene.restart_taker)
    )
    return target, valid


def _plan_in_mask(mask: int, plan: jax.Array) -> jax.Array:
    """Whether each tactical plan ID is enabled in a static bit mask."""

    return ((jnp.int32(mask) >> jnp.clip(plan, 0, 30)) & 1).astype(bool)


def _onside_limit_x(scene: SharedScene) -> jax.Array:
    """Law 11 onside limit x in each observer's team frame, from a single O(N²) reduction.

    The limit is the more advanced of the second-deepest opponent and the ball. Only the existing
    `relative_position` is reused, with no new pairwise tensor. Only the index of the deepest opponent is masked,
    so tied opponents are not excluded together.
    """

    count = scene.valid.shape[0]
    indices = jnp.arange(count, dtype=jnp.int32)
    opponent_x = jnp.where(
        scene.opponent & scene.valid[None, :],
        scene.position_team[:, 0:1] + scene.relative_position[..., 0],
        -jnp.inf,
    )
    deepest = jnp.argmax(opponent_x, axis=-1)
    second = jnp.max(
        jnp.where(indices[None, :] == deepest[:, None], -jnp.inf, opponent_x), axis=-1
    )
    second = jnp.where(jnp.isfinite(second), second, scene.ball_position_team[:, 0])
    return jnp.maximum(second, scene.ball_position_team[:, 0])


def _line_run_targets(
    scene: SharedScene,
    config: RulePolicyConfig,
    pass_actor: jax.Array,
    eligible: jax.Array,
    player_tactical_plan: jax.Array,
    same_team: jax.Array,
    carrier_pressed: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Off-ball runs on and behind the opponents' last line while a team-mate carries the ball.

    The `config.line_runners` (per plan: `line_run_plan_runners`) most advanced eligible team-mates level with or ahead of the carrier (by at most
    `line_run_behind_carrier_m` behind) and within `line_run_window_m` of the onside limit hold the shoulder of
    the line (`line_run_shoulder_m` onside) in a lane drawn toward the goal centre. Once a runner is onside and
    within `line_run_break_distance_m` of the limit while the carrier is free (not pressed, at least
    `line_run_from_x_m` deep), he breaks for a point `line_run_depth_m` beyond the limit (at most
    `line_run_goal_margin_m` from the goal line). A runner already past the limit returns to the shoulder, so
    the policy needs no run memory: through balls (pass lead, `through_ball_*`) meet the break while it is
    onside. Teammates share one team frame, so the carrier row of `position_team` serves every observer.
    """

    count = scene.valid.shape[0]
    run_x = scene.position_team[:, 0]
    run_y = scene.position_team[:, 1]
    carrier = scene.position_team[pass_actor]
    onside_x = _onside_limit_x(scene)
    goal_cap = jnp.float32(config.field_half_length_m - config.line_run_goal_margin_m)
    candidate = (
        eligible
        & _plan_in_mask(config.line_run_plan_mask, player_tactical_plan)
        & (run_x >= carrier[0] - jnp.float32(config.line_run_behind_carrier_m))
        & (run_x >= onside_x - jnp.float32(config.line_run_window_m))
        & (onside_x < goal_cap)
    )
    rank = jnp.sum(
        same_team & candidate[None, :]
        & ((run_x[None, :] > run_x[:, None])
           | ((run_x[None, :] == run_x[:, None])
              & (jnp.arange(count)[None, :] < jnp.arange(count)[:, None]))),
        axis=-1,
    )
    if config.line_run_plan_runners is None:
        runner_count = jnp.int32(config.line_runners)
    else:
        runner_count = jnp.asarray(config.line_run_plan_runners, jnp.int32)[player_tactical_plan]
    runner = candidate & (rank < runner_count)
    lane_y = jnp.clip(
        run_y * jnp.float32(1.0 - config.line_run_inside_share),
        -jnp.float32(config.penalty_area_half_width_m), jnp.float32(config.penalty_area_half_width_m),
    )
    free = (~carrier_pressed) & (carrier[0] >= jnp.float32(config.line_run_from_x_m))
    onside_now = run_x <= onside_x - jnp.float32(0.2)
    breaking = free & onside_now & (run_x >= onside_x - jnp.float32(config.line_run_break_distance_m))
    shoulder_x = jnp.minimum(onside_x - jnp.float32(config.line_run_shoulder_m), goal_cap)
    break_x = jnp.minimum(onside_x + jnp.float32(config.line_run_depth_m), goal_cap)
    target = jnp.stack((jnp.where(breaking, break_x, shoulder_x), lane_y), axis=-1)
    return runner, target


def _own_pass_flight(
    scene: SharedScene,
    previous_team: jax.Array,
    actor: jax.Array,
    intent: jax.Array,
    kick_applied: jax.Array,
) -> jax.Array:
    """Accept only an own-team pass flight that matches the valid last contact."""

    count = scene.valid.shape[0]
    valid_actor = (actor >= 0) & (actor < count)
    safe_actor = jnp.clip(actor, 0, count - 1)
    return (
        scene.ball_live
        & (~jnp.any(scene.possessor))
        & (scene.team_id == previous_team)
        & valid_actor
        & scene.valid[safe_actor]
        & (scene.team_id == scene.team_id[safe_actor])
        & (intent == INTENT_PASS)
        & kick_applied
    )


def _attack_shape_phase(
    scene: SharedScene,
    own_possession: jax.Array,
    own_pass_in_flight: jax.Array,
    restart_kind: jax.Array,
    config: RulePolicyConfig,
) -> jax.Array:
    """Hold attacking support positions only during real possession and a moving own-team pass."""

    speed_squared = jnp.sum(scene.ball_velocity_team**2, axis=-1)
    moving_pass = (
        own_pass_in_flight
        & scene.ball_live
        & (restart_kind == 0)
        & (jnp.sqrt(speed_squared) >= jnp.float32(config.attack_pass_flight_min_speed_mps))
        & (speed_squared > 0.0)
        & jnp.bool_(config.attack_pass_flight_support_enabled)
    )
    return own_possession | moving_pass


def _final_third_shape_target(
    scene: SharedScene,
    role: jax.Array,
    support_anchor: jax.Array,
    is_goalkeeper: jax.Array,
    own_possession: jax.Array,
    config: RulePolicyConfig,
) -> tuple[jax.Array, jax.Array]:
    """Observation-only final-third targets that form role-specific staggered lanes."""

    ball_x = scene.ball_position_team[:, 0]
    anchor_y = support_anchor[:, 1]
    x_offset = jnp.select(
        (
            role == ROLE_CENTRE_BACK,
            role == ROLE_FULL_BACK,
            role == ROLE_CENTRE_MIDFIELDER,
            role == ROLE_WIDE_MIDFIELDER,
            role == ROLE_CENTRE_FORWARD,
            role == ROLE_WIDE_FORWARD,
        ),
        (-25.0, -12.0, -4.0, 2.0, 8.0, 6.0),
        default=0.0,
    ).astype(jnp.float32)
    lateral_scale = jnp.select(
        (
            role == ROLE_CENTRE_BACK,
            role == ROLE_FULL_BACK,
            role == ROLE_CENTRE_MIDFIELDER,
            role == ROLE_WIDE_MIDFIELDER,
            role == ROLE_CENTRE_FORWARD,
            role == ROLE_WIDE_FORWARD,
        ),
        (0.75, 0.90, 0.55, 0.85, 0.20, 0.50),
        default=1.0,
    ).astype(jnp.float32)
    x_limit = _interior_limit_m(config.field_half_length_m, 8.0)
    y_limit = _interior_limit_m(config.field_half_width_m, 2.0)
    # Forwards advance to just behind the observable Law 11 limit instead of a fixed ball offset, so a deeper
    # defensive line opens a more advanced option. The maximum with the fixed offset can cross the line, so the
    # blended result is also capped below during real possession.
    target_x = ball_x + x_offset
    if config.offside_shoulder_enabled:
        forward_role = (role == ROLE_CENTRE_FORWARD) | (role == ROLE_WIDE_FORWARD)
        shoulder_x = _onside_limit_x(scene) - jnp.float32(
            config.offside_shoulder_margin_m
        )
        target_x = jnp.where(forward_role, jnp.maximum(target_x, shoulder_x), target_x)
    role_target = jnp.stack(
        (
            jnp.clip(
                target_x,
                -x_limit,
                x_limit,
            ),
            jnp.clip(
                lateral_scale * anchor_y,
                -y_limit,
                y_limit,
            ),
        ),
        axis=-1,
    )
    phase_start = jnp.select(
        (
            role == ROLE_CENTRE_BACK,
            role == ROLE_FULL_BACK,
            role == ROLE_CENTRE_MIDFIELDER,
            role == ROLE_WIDE_MIDFIELDER,
            role == ROLE_CENTRE_FORWARD,
            role == ROLE_WIDE_FORWARD,
        ),
        (8.0, 8.0, 10.0, 11.0, 12.0, 12.0),
        default=12.0,
    ).astype(jnp.float32)
    phase_end = jnp.select(
        (
            role == ROLE_CENTRE_BACK,
            role == ROLE_FULL_BACK,
            role == ROLE_CENTRE_MIDFIELDER,
            role == ROLE_WIDE_MIDFIELDER,
            role == ROLE_CENTRE_FORWARD,
            role == ROLE_WIDE_FORWARD,
        ),
        (22.0, 22.0, 24.0, 25.0, 26.0, 26.0),
        default=28.0,
    ).astype(jnp.float32)
    phase = jnp.clip(
        (ball_x - phase_start) / jnp.maximum(phase_end - phase_start, 1.0),
        0.0,
        1.0,
    )
    # Smoothstep keeps [0, 1] while softening abrupt velocity-direction changes near the threshold.
    phase = phase * phase * (jnp.float32(3.0) - jnp.float32(2.0) * phase)
    target = support_anchor + phase[:, None] * (role_target - support_anchor)
    if config.offside_shoulder_enabled:
        # Runners of an already released pass are legal beyond the current line, so they are not capped.
        # The original anchor can lie beyond the line, so the cap is applied after the blend, not before role_target.
        cap_forward = forward_role & jnp.any(scene.possessor)
        target = target.at[:, 0].set(
            jnp.where(
                cap_forward,
                jnp.minimum(target[:, 0], jnp.maximum(shoulder_x, 0.0)),
                target[:, 0],
            )
        )
    active = (
        own_possession
        & scene.ball_live
        & (phase > 0.0)
        & scene.valid
        & (~is_goalkeeper)
    )
    return target, active


def _reception_contest_factor(
    pass_distance: jax.Array,
    release_speed: jax.Array,
    receiver_space: jax.Array,
    marker_speed: jax.Array,
    config: RulePolicyConfig,
) -> jax.Array:
    """Completion factor for a ground pass whose receiver is marked.

    The marker contests the reception when it can close to contact reach of the receiver
    before the ball arrives: ball_eta = distance / (0.8 x release speed), marker_eta =
    (receiver-to-marker distance - reach) / marker max speed. Returns
    1 - w (1 - sigmoid(slope (marker_eta - ball_eta))).
    """

    ball_eta = pass_distance / jnp.maximum(jnp.float32(0.8) * release_speed, jnp.float32(1.0))
    marker_eta = jnp.maximum(
        receiver_space - jnp.float32(config.pass_reception_contest_reach_m), 0.0
    ) / jnp.maximum(marker_speed, jnp.float32(1.0e-3))
    contest = jax.nn.sigmoid(
        jnp.float32(config.pass_reception_contest_slope_per_s) * (marker_eta - ball_eta)
    )
    return 1.0 - jnp.float32(config.pass_reception_contest_weight) * (1.0 - contest)


STRIKE_INVERSE_LEVELS_PER_CALL = 4                # impact.strike bisection levels per call in the power inversion


def _strike_inverse_power(ball_velocity, player_velocity, aim, wanted_speed, contact_physics, ball_physics,
                          steps=12, levels_per_call=None):
    """Foot strike power whose exit (environment strike law, aim along the planar ``aim``)
    reaches ``wanted_speed`` horizontally; 1.0 when even full power falls short.

    The result is exactly that of a ``steps``-step bisection on [0, 1]. Each strike call evaluates every
    midpoint the bisection can visit in its next ``levels_per_call`` levels (2**levels - 1 powers, one
    vectorised call) and then walks those levels by table lookup, so the GPU runs steps / levels sequential
    strike evaluations instead of ``steps``.
    """

    levels = STRIKE_INVERSE_LEVELS_PER_CALL if levels_per_call is None else levels_per_call
    transfer, mass_ratio, segment_speed_max = segment_coefficients(
        contact_physics.impact, SEGMENT_FOOT, ball_physics.mass_kg,
        foot_speed_max_mps=contact_physics.kick_speed_max_mps,
    )
    aim3 = jnp.concatenate((jnp.asarray(aim, jnp.float32), jnp.zeros(1, jnp.float32)))
    cells = 2 ** steps

    def enough(index):                                    # grid indices k -> exit fast enough at power k / cells
        power = index.astype(jnp.float32) / cells
        shape = power.shape + (3,)
        exit_velocity = strike(
            jnp.broadcast_to(ball_velocity, shape), jnp.broadcast_to(player_velocity, shape),
            jnp.broadcast_to(aim3, shape), power,
            transfer=transfer, mass_ratio=mass_ratio, segment_speed_max=segment_speed_max,
            friction_coefficient=contact_physics.impact.friction_coefficient, levels_per_call=POLICY_STRIKE_LEVELS,
        )
        return jnp.sqrt(jnp.sum(exit_velocity[..., :2] ** 2, axis=-1) + 1.0e-9) >= wanted_speed

    low, high = jnp.int32(0), jnp.int32(cells)
    done = 0
    while done < steps:
        depth = min(levels, steps - done)
        span = (high - low) // (2 ** depth)               # the subtree's midpoints are low + j * span
        offsets = jnp.arange(1, 2 ** depth, dtype=jnp.int32)
        table = enough(low + offsets * span)              # [2**depth - 1], entry j - 1 for midpoint j
        lo, hi = jnp.int32(0), jnp.int32(2 ** depth)
        for _ in range(depth):
            middle = (lo + hi) // 2
            ok = table[middle - 1]
            lo, hi = jnp.where(ok, lo, middle), jnp.where(ok, middle, hi)
        low, high = low + lo * span, low + hi * span
        done += depth
    return high.astype(jnp.float32) / cells


def _cross_space_choice(offsets, passer, position, max_speed, opponent, max_eta_s, half_length):
    """Box point per player for a pass to a space (team frame of the passer).

    offsets: static ((metres from the goal line, metres toward the ball's side), ...); passer [2]; position [N,2]
    of every player in the passer's frame; max_speed [N]; opponent [N]. A player reaches a point at its distance
    over max speed (straight line). Returns the point where he beats the first opponent by the most among those he
    reaches within max_eta_s [N,2], whether he reaches any [N], and the nearest opponent's distance to it [N].
    """
    side = jnp.where(passer[1] >= 0.0, 1.0, -1.0)
    offsets = jnp.asarray(offsets, jnp.float32).reshape(-1, 2)
    points = jnp.stack((jnp.float32(half_length) - offsets[:, 0], side * offsets[:, 1]), -1)
    gap = jnp.linalg.norm(points[None, :, :] - position[:, None, :], axis=-1)
    eta = gap / jnp.maximum(max_speed, 0.1)[:, None]
    opponent_eta = jnp.min(jnp.where(opponent[:, None], eta, jnp.inf), axis=0)
    usable = eta <= jnp.float32(max_eta_s)
    choice = jnp.argmax(jnp.where(usable, opponent_eta[None, :] - eta, -jnp.inf), axis=-1)
    room = jnp.min(jnp.where(opponent[:, None], gap, jnp.inf), axis=0)
    return points[choice], jnp.any(usable, axis=-1), room[choice]


def _policy_from_scene(
    scene: SharedScene,
    prospective_offside: jax.Array,
    goalkeeper_claim: jax.Array,
    goalkeeper_holding: jax.Array,
    restart_retouch_blocked: jax.Array,
    config: RulePolicyConfig,
    *,
    ball_physics: BallPhysics,
    contact_physics: ContactPhysics,
    contest_physics: ContestPhysics,
    is_goalkeeper: jax.Array,
    max_speed: jax.Array,
    height: jax.Array,
    reach_height: jax.Array,
    ball_control: jax.Array,
    role: jax.Array,
    formation_anchor: jax.Array,
    restart_kind: jax.Array,
    restart_indirect: jax.Array,
    incoming_opponent_corner: jax.Array,
    ball_chase_target_team: jax.Array,
    aerial_intercept_time: jax.Array,
    aerial_contest_target: jax.Array,
    counterpress_active: jax.Array,
    possession_previous_team: jax.Array,
    last_contact_actor: jax.Array,
    last_contact_intent: jax.Array,
    last_contact_kick_applied: jax.Array,
    possession_control_ticks: jax.Array,
    possession_episode_ticks: jax.Array,
    pressure_owner: jax.Array,
    pressure_actor: jax.Array,
    pressure_seconds: jax.Array,
    tactical_plan: jax.Array,
    ball_height: jax.Array,
    ball_vertical_velocity: jax.Array,
    policy_key,
    include_diagnostics: bool,
    yellow_cards: jax.Array | None = None,
):
    count = scene.valid.shape[0]
    indices = jnp.arange(count, dtype=jnp.int32)
    player_tactical_plan = tactical_plan[scene.team_id]
    tactical_profile = _apply_press_intensity(
        _effective_tactical_profile(player_tactical_plan, scene.stamina_long),
        player_tactical_plan, config.plan_press_intensity,
    )
    lead_protection = _lead_protection_intensity(
        scene.score_for, scene.score_against, config
    )
    # Fullback advance per plan from the config (defaults are the designed profile).
    designed_fullback = _TACTICAL_PROFILE[player_tactical_plan, _TACTIC_FULLBACK_ADVANCE]
    tactical_profile = tactical_profile.at[:, _TACTIC_FULLBACK_ADVANCE].add(
        jnp.asarray(config.plan_fullback_advance_m, jnp.float32)[player_tactical_plan]
        - designed_fullback
    )
    if config.plan_pass_progress_bonus is not None:
        # Per-plan pass progression bonus from the config, as a shift of the designed value
        # (GEGENPRESSING's fatigue blend is kept).
        tactical_profile = tactical_profile.at[:, _TACTIC_PROGRESS_BONUS].add(
            jnp.asarray(config.plan_pass_progress_bonus, jnp.float32)[player_tactical_plan]
            - _TACTICAL_PROFILE[player_tactical_plan, _TACTIC_PROGRESS_BONUS]
        )
    tactical_profile = tactical_profile.at[:, _TACTIC_FULLBACK_ADVANCE].add(
        -lead_protection
        * jnp.asarray(config.lead_protection_fullback_retreat_m, jnp.float32)
    )
    same_team = scene.team_id[:, None] == scene.team_id[None, :]
    features = _policy_features(scene)
    availability = intent_availability(
        scene,
        goalkeeper_holding=goalkeeper_holding,
        restart_retouch_blocked=restart_retouch_blocked,
        contact=contact_physics,
        ball=BallGeometry(radius_m=config.ball_radius_m),
        envelope="legacy",
    )
    # Public availability is deliberately a conservative upper envelope based on
    # the largest configured contact radius.  The rule policy, however, knows the
    # intent it is about to submit and must not use goalkeeper/challenge reach as
    # ordinary foot/chest/head reach.  Otherwise a large goalkeeper radius opens
    # PASS/SHOOT for an outfield loose-ball actor even though the contact kernel
    # will reject that action at ``carry_radius_m``.
    ordinary_contact_reachable = (
        features.ball_distance_squared
        <= (
            jnp.asarray(contact_physics.carry_radius_m, jnp.float32)
            + jnp.asarray(config.ball_radius_m, jnp.float32)
        )
        ** 2
    )
    challenge_contact_reachable = (
        features.ball_distance_squared
        <= (
            jnp.asarray(contact_physics.challenge_radius_m, jnp.float32)
            + jnp.asarray(config.ball_radius_m, jnp.float32)
        )
        ** 2
    )
    open_play = scene.ball_live & (~jnp.any(scene.restart_taker))
    for ordinary_intent in (INTENT_PASS, INTENT_SHOOT):
        availability = availability.at[:, ordinary_intent].set(
            availability[:, ordinary_intent]
            & ((~open_play) | ordinary_contact_reachable)
        )
    # A goalkeeper's carrier challenge uses its legal hand reach, which the
    # environment applies as goalkeeper_radius_m, not the outfield challenge reach.
    goalkeeper_challenge_contact_reachable = (
        features.ball_distance_squared
        <= (
            jnp.asarray(contact_physics.goalkeeper_radius_m, jnp.float32)
            + jnp.asarray(config.ball_radius_m, jnp.float32)
        )
        ** 2
    )
    goalkeeper_challenge_available = availability[:, INTENT_CHALLENGE] & (
        (~open_play) | goalkeeper_challenge_contact_reachable
    )
    availability = availability.at[:, INTENT_CHALLENGE].set(
        availability[:, INTENT_CHALLENGE] & ((~open_play) | challenge_contact_reachable)
    )
    control_receive_reachable = features.ball_distance_squared <= config.receive_distance_m**2
    if config.possessor_control_contact_extension_enabled:
        # Keep the loose-ball reception gate; only the real possessor's low ball is allowed out to contact range.
        control_receive_reachable = control_receive_reachable | (
            open_play
            & scene.valid
            & scene.possessor
            & (~is_goalkeeper)
            & (~goalkeeper_holding)
            & scene.contact_ready
            & jnp.isfinite(ball_height)
            & jnp.isfinite(height)
            & (ball_height >= 0.0)
            & (ball_height <= height * contact_physics.pelvis_height_factor + config.ball_radius_m)
        )
    if config.loose_contact_arm_horizon_s > 0.0:
        # Arm CONTROL for a loose ball that will pass within carry reach (at a reachable height) within
        # the horizon, so an arriving player contests it during the frame instead of only when it is
        # already in reach at the frame start (the environment's loose-ball duels count only players who
        # requested a contact). Straight-line relative motion, ballistic height; the intent mask still
        # applies.
        arm_delta = scene.ball_relative_position[:, :2]
        arm_velocity = scene.ball_velocity_team - scene.velocity_team
        arm_time = jnp.clip(
            -jnp.sum(arm_delta * arm_velocity, axis=-1)
            / jnp.maximum(jnp.sum(arm_velocity**2, axis=-1), jnp.float32(1.0e-6)),
            0.0,
            jnp.float32(config.loose_contact_arm_horizon_s),
        )
        arm_offset = arm_delta + arm_time[:, None] * arm_velocity
        arm_height = (
            ball_height + ball_vertical_velocity * arm_time - 0.5 * jnp.float32(9.81) * arm_time**2
        )
        loose_arm = (
            open_play
            & scene.valid
            & (~jnp.any(scene.possessor))
            & (~is_goalkeeper)
            & scene.contact_ready
            & (jnp.sum(arm_offset**2, axis=-1)
               <= (jnp.float32(contact_physics.carry_radius_m) + jnp.float32(config.ball_radius_m)) ** 2)
            & (arm_height <= reach_height + jnp.float32(config.ball_radius_m))
        )
        if config.loose_contact_arm_aerial_only:
            loose_arm = loose_arm & (
                arm_height >= height * jnp.float32(contact_physics.pelvis_height_factor)
                - jnp.float32(config.ball_radius_m)
            )
        if config.loose_contact_arm_rival_distance_m > 0.0:
            # Only a contest: an opponent of the player is near the ball now.
            opponent_ball_distance_squared = jnp.where(
                scene.opponent & scene.valid[None, :],
                jnp.sum(scene.ball_relative_position[None, :, :2] ** 2, axis=-1),
                jnp.inf,
            )
            loose_arm = loose_arm & (
                jnp.min(opponent_ball_distance_squared, axis=-1)
                <= jnp.float32(config.loose_contact_arm_rival_distance_m) ** 2
            )
    else:
        loose_arm = jnp.zeros((count,), dtype=jnp.bool_)
    availability = availability.at[:, INTENT_CONTROL].set(
        availability[:, INTENT_CONTROL]
        & (
            control_receive_reachable
            & ordinary_contact_reachable
            | goalkeeper_claim
            | loose_arm
        )
    )
    # Keep the observation's lawful predictive claim, but fail closed with the same closest-point geometry when a
    # direct policy call passes custom ContactPhysics with a smaller keeper envelope. Intersecting with
    # current-frame availability would wrongly close the default contract of arming for a ball arriving in the
    # next control interval.
    claim_delta = scene.ball_relative_position[:, :2]
    claim_relative_velocity = scene.ball_velocity_team - scene.velocity_team
    claim_speed_squared = jnp.sum(claim_relative_velocity**2, axis=-1)
    claim_time = jnp.clip(
        -jnp.sum(claim_delta * claim_relative_velocity, axis=-1)
        / jnp.maximum(claim_speed_squared, jnp.float32(1.0e-6)),
        0.0,
        jnp.asarray(config.goalkeeper_claim_horizon_s, dtype=jnp.float32),
    )
    claim_closest_delta = claim_delta + claim_time[:, None] * claim_relative_velocity
    claim_contact_compatible = (
        jnp.sum(claim_closest_delta**2, axis=-1)
        <= (
            jnp.asarray(contact_physics.goalkeeper_radius_m, dtype=jnp.float32)
            + jnp.asarray(config.ball_radius_m, dtype=jnp.float32)
        )
        ** 2
    )
    # A predictive claim must satisfy this frame's legal availability as well as reach. In particular the final
    # keeper override must not reopen CONTROL through a restart taker's untouched second-touch lock.
    goalkeeper_claim_available = goalkeeper_claim
    goalkeeper_claim = (
        goalkeeper_claim & claim_contact_compatible & availability[:, INTENT_CONTROL]
    )
    pressure = (
        features.nearest_opponent_distance_squared <= config.pressure_distance_m**2
    )
    nearest_opponent = jnp.argmin(
        jnp.where(scene.opponent, scene.distance_squared, jnp.inf), axis=-1
    )
    observer_index = jnp.arange(count, dtype=jnp.int32)
    pass_actor_mask = scene.possessor | scene.restart_taker | goalkeeper_holding
    pass_actor = jnp.argmax(pass_actor_mask.astype(jnp.int32)).astype(jnp.int32)
    pass_actor_valid = jnp.any(pass_actor_mask)
    release_contest_clear = (
        pass_actor_valid & scene.possessor[pass_actor]
        & (restart_kind[pass_actor] == 0)
        & _pass_release_contest_clear(
            scene, pass_actor, max_speed, goalkeeper_claim_available, config, contact_physics,
            is_goalkeeper=is_goalkeeper,
        )
    )
    (
        goal_centre_vector,
        goal_distance_squared,
        goal_distance,
        centrality,
        opponent_goalkeeper,
        _goalkeeper_y,
        shot_quality,
        inside_attacking_box,
    ) = _shot_quality_context(
        scene, is_goalkeeper, config, contact_physics,
        carrier_release_clear=release_contest_clear,
    )
    nearest_opponent_relative = scene.relative_position[
        observer_index, nearest_opponent
    ]

    # Evaluate only the receiver row of the single real contact actor.
    pass_relative = scene.relative_position[pass_actor]
    pass_distance = jnp.sqrt(scene.distance_squared[pass_actor] + jnp.float32(1.0e-6))
    if config.cross_runner_lead_s > 0.0:
        # Cross to a runner: from a cross origin, a team-mate outside the box whose position after the lead
        # (current velocity, at least 2 m/s) is inside the box is evaluated, aimed and served at that point.
        lead_plan = ((jnp.int32(config.attack_style_plan_mask | config.cross_extra_plan_mask)
                      >> jnp.clip(player_tactical_plan[pass_actor], 0, 30)) & 1).astype(bool)
        lead_origin = (
            lead_plan & scene.ball_live[pass_actor] & (restart_kind[pass_actor] == 0)
            & (scene.position_team[pass_actor, 0]
               >= config.cross_min_depth_m + tactical_profile[pass_actor, _TACTIC_CROSS_DEPTH_DELTA])
            & (jnp.abs(scene.position_team[pass_actor, 1])
               >= config.cross_min_width_m + tactical_profile[pass_actor, _TACTIC_CROSS_WIDTH_DELTA])
        )
        box_x = jnp.float32(config.field_half_length_m - config.penalty_area_length_m)
        box_y = jnp.float32(config.penalty_area_half_width_m)
        led_position = scene.position_team + scene.velocity_team * jnp.float32(config.cross_runner_lead_s)
        led_in_box = (led_position[:, 0] >= box_x) & (jnp.abs(led_position[:, 1]) <= box_y)
        now_in_box = (scene.position_team[:, 0] >= box_x) & (jnp.abs(scene.position_team[:, 1]) <= box_y)
        cross_lead_receiver = (
            lead_origin & scene.teammate[pass_actor] & led_in_box & (~now_in_box)
            & (jnp.sum(scene.velocity_team**2, axis=-1) >= jnp.float32(4.0))
        )
        pass_relative = jnp.where(
            cross_lead_receiver[:, None], led_position - scene.position_team[pass_actor], pass_relative
        )
        pass_distance = jnp.where(
            cross_lead_receiver,
            jnp.sqrt(jnp.sum(pass_relative**2, axis=-1) + jnp.float32(1.0e-6)),
            pass_distance,
        )
    else:
        cross_lead_receiver = jnp.zeros((count,), dtype=bool)
    # Players in the passer's team frame (opponent rows of position_team are in their own frame).
    pass_frame_position = scene.position_team[pass_actor] + scene.relative_position[pass_actor]
    if config.cross_space_max_eta_s > 0.0:
        # Pass to a space: from a cross origin, a team-mate outside the box who can reach one of the box points
        # within cross_space_max_eta_s is offered a ball to the point where he beats the opponents by the most
        # (straight-line arrival at max speed). The candidate is aimed at the point; the aerial route still races
        # the player from where he is. Same PASS intent as any other pass.
        space_plan = ((jnp.int32(config.attack_style_plan_mask | config.cross_extra_plan_mask)
                       >> jnp.clip(player_tactical_plan[pass_actor], 0, 30)) & 1).astype(bool)
        space_origin = (
            space_plan & scene.ball_live[pass_actor] & (restart_kind[pass_actor] == 0)
            & scene.possessor[pass_actor]
            & (scene.position_team[pass_actor, 0]
               >= config.cross_min_depth_m + tactical_profile[pass_actor, _TACTIC_CROSS_DEPTH_DELTA])
            & (jnp.abs(scene.position_team[pass_actor, 1])
               >= config.cross_min_width_m + tactical_profile[pass_actor, _TACTIC_CROSS_WIDTH_DELTA])
        )
        space_target, space_reachable, space_opponent_room = _cross_space_choice(
            config.cross_space_points, scene.position_team[pass_actor], pass_frame_position, max_speed,
            scene.opponent[pass_actor], config.cross_space_max_eta_s, config.field_half_length_m,
        )
        space_box_x = jnp.float32(config.field_half_length_m - config.penalty_area_length_m)
        space_box_y = jnp.float32(config.penalty_area_half_width_m)
        space_in_box = (pass_frame_position[:, 0] >= space_box_x) & (
            jnp.abs(pass_frame_position[:, 1]) <= space_box_y
        )
        space_point_receiver = (
            space_origin & scene.teammate[pass_actor] & (jnp.arange(count) != pass_actor)
            & (~is_goalkeeper) & (~space_in_box) & (~cross_lead_receiver) & space_reachable
        )
        pass_relative = jnp.where(
            space_point_receiver[:, None], space_target - scene.position_team[pass_actor], pass_relative
        )
        pass_distance = jnp.where(
            space_point_receiver,
            jnp.sqrt(jnp.sum(pass_relative**2, axis=-1) + jnp.float32(1.0e-6)),
            pass_distance,
        )
    else:
        space_point_receiver = jnp.zeros((count,), dtype=bool)
        space_opponent_room = jnp.zeros((count,), dtype=jnp.float32)
    aim_point_receiver = cross_lead_receiver | space_point_receiver
    pass_actor_nearest_opponent_distance = jnp.sqrt(
        features.nearest_opponent_distance_squared[pass_actor] + jnp.float32(1.0e-6)
    )
    if config.release_space_ready_opponents_only:
        ready_opponent_distance_squared = jnp.min(
            jnp.where(
                scene.opponent[pass_actor] & scene.contact_ready & scene.valid,
                scene.distance_squared[pass_actor],
                jnp.float32(1.0e4),
            )
        )
        pass_actor_nearest_opponent_distance = jnp.sqrt(
            ready_opponent_distance_squared + jnp.float32(1.0e-6)
        )
    pass_release_value_scale, pass_release_ready = _pass_release_window(
        pass_actor_nearest_opponent_distance, config, contact_physics,
        contest_clear=release_contest_clear,
    )
    if config.wide_release_close_m > 0.0:
        # Wide release: in the wide final third a carrier still passes or crosses with a defender close (the
        # default window closes below about 2.2 m). The window there uses these distances.
        wide_release = (
            scene.possessor[pass_actor] & scene.ball_live[pass_actor] & (restart_kind[pass_actor] == 0)
            & (scene.position_team[pass_actor, 0] >= jnp.float32(config.wide_release_from_x_m))
            & (jnp.abs(scene.position_team[pass_actor, 1]) >= jnp.float32(config.cross_min_width_m))
        )
        wide_value_scale, wide_ready = _pass_release_window(
            pass_actor_nearest_opponent_distance, config, contact_physics,
            contest_clear=release_contest_clear,
            close_distance=config.wide_release_close_m,
            useful_distance=config.wide_release_useful_m,
        )
        pass_release_value_scale = jnp.where(wide_release, wide_value_scale, pass_release_value_scale)
        pass_release_ready = jnp.where(wide_release, wide_ready, pass_release_ready)
        wide_useful = jnp.float32(max(config.wide_release_useful_m, config.wide_release_close_m + 1.0e-3))
        wide_release_urgency = jnp.where(
            wide_release,
            1.0 - _smooth_release_space(pass_actor_nearest_opponent_distance, wide_useful, 2.0 * wide_useful),
            0.0,
        )
    else:
        wide_release_urgency = jnp.float32(0.0)
    # At restarts the opponents are outside the legal distance, and a held keeper release has its own safe-target
    # check; neither path is closed by the open-play carrier's kick-space gate.
    protected_pass_release = (
        scene.restart_taker[pass_actor] | goalkeeper_holding[pass_actor]
    )
    pass_release_value_scale = jnp.where(
        protected_pass_release, jnp.float32(1.0), pass_release_value_scale
    )
    pass_release_ready = protected_pass_release | pass_release_ready
    legal_receiver = scene.teammate[pass_actor] & (~prospective_offside)
    # The receiver is already at its observed position, so reading the full passer-receiver distance as travel
    # time would double-penalise distant forward receivers. The bounded lead required from the current position
    # is used, and any extra distance prior is left to configuration.
    receiver_eta = _receiver_arrival_eta(pass_distance, max_speed, config)
    nearest_defender_speed = max_speed[nearest_opponent]
    defender_eta = features.receiver_space / jnp.maximum(
        nearest_defender_speed, jnp.float32(1.0e-3)
    )
    reception_advantage = jax.nn.sigmoid(
        jnp.float32(2.0) * (defender_eta - receiver_eta)
    )
    # Adding forward distance in metres would exceed the maximum completion, letting distant players override
    # safety unconditionally. The existing receiver row is reused to bound progress by the pitch length, and only
    # positive forward value is added conditionally to completion. Backward recycling cost is a separate term.
    attacking_third_actor = scene.position_team[pass_actor, 0] >= jnp.asarray(
        config.field_half_length_m / 3.0, jnp.float32
    )
    progress_scale = jnp.where(
        attacking_third_actor,
        jnp.asarray(2.0 * config.field_half_length_m / 3.0, jnp.float32),
        jnp.asarray(config.field_half_length_m, jnp.float32),
    )
    signed_progress = jnp.clip(
        pass_relative[:, 0] / jnp.maximum(progress_scale, 1.0),
        -1.0,
        1.0,
    )
    backward_receiver = pass_relative[:, 0] < 0.0
    receiver_space_score = jnp.where(
        attacking_third_actor | backward_receiver,
        jnp.minimum(
            features.receiver_space,
            jnp.asarray(2.0 * config.pressure_distance_m, jnp.float32),
        ),
        features.receiver_space,
    )
    # The own goalkeeper is always open, with maximal completion and space, so it is used only as a last outlet.
    # A pass whose ray crosses the own goal mouth with a rolling overrun past the receiver reaching the goal line
    # turns one miscontrol into an own goal, so it is penalised heavily. Both terms use only the computed
    # receiver row, with no new pairwise tensor.
    # The own-goal ray starts at the ball, where contact actually happens, not at the passer's centre. The two
    # can differ by about 1 m even within the contact radius, which alone can flip the mouth-crossing test on a
    # backward release near the post.
    pass_release_position = scene.ball_position_team[pass_actor]
    pass_speed_max = jnp.where(
        scene.restart_taker[pass_actor] & (restart_kind[pass_actor] == RK_THROWIN),
        jnp.float32(contact_physics.throw_speed_max_mps),
        jnp.float32(config.kick_speed_max_mps),
    )
    # A low bounce or a descending ball can settle on the next control step.
    # These ordinary passes need the same sideline protection as a ball already
    # touching the turf; exact ground-height checks missed several direct outs.
    boundary_ground_likely = (
        (
            (ball_height <= config.ball_radius_m + jnp.float32(0.05))
            & (jnp.abs(ball_vertical_velocity) <= jnp.float32(0.75))
        )
        | (
            (ball_height <= jnp.float32(1.2))
            & (ball_vertical_velocity <= jnp.float32(-0.4))
        )
    ) & (restart_kind[pass_actor] == 0) & (~goalkeeper_holding[pass_actor])
    candidate_direction, candidate_power = _ground_pass_controls(
        pass_relative,
        scene.velocity_team - scene.velocity_team[pass_actor],
        config,
        ball_physics=ball_physics,
        passer_position=scene.position_team[pass_actor],
        release_speed_max_mps=pass_speed_max,
        boundary_safe_ground=boundary_ground_likely,
    )
    # Use the real expected release ray, the incoming velocity plus the requested impulse, as the foot actuator
    # does. The generated-speed cap only scales the whole velocity by a positive scalar, so the planar direction is
    # unaffected. After height compensation the ground launch angle equals the policy's ground angle, so the
    # horizontal impulse is the same too.
    ground_launch_angle = _ground_launch_angle(jnp.float32(-0.65), contact_physics)
    release_impulse_speed = (
        candidate_power
        * pass_speed_max
        * jnp.cos(ground_launch_angle)
    )
    expected_release_velocity = (
        scene.ball_velocity_team[pass_actor]
        + release_impulse_speed[:, None] * candidate_direction
    )
    expected_release_speed = jnp.sqrt(
        jnp.sum(expected_release_velocity * expected_release_velocity, axis=-1)
        + jnp.float32(1.0e-6)
    )
    ray_direction = expected_release_velocity / expected_release_speed[:, None]
    release_lane = ray_direction * pass_distance[:, None]
    ground_expected_z = (
        ball_vertical_velocity + candidate_power*pass_speed_max*jnp.sin(ground_launch_angle)
    )
    ground_release_norm = jnp.sqrt(expected_release_speed**2+ground_expected_z**2)
    incoming_norm = jnp.sqrt(jnp.sum(scene.ball_velocity_team[pass_actor]**2)+ball_vertical_velocity**2)
    ground_speed_cap = jnp.maximum(incoming_norm, jnp.float32(contact_physics.kick_speed_max_mps))
    ground_release_speed = expected_release_speed*jnp.minimum(1., ground_speed_cap/jnp.maximum(ground_release_norm, 1.e-6))
    ground_spin = scene.ball_spin_team[pass_actor]
    ground_surface = config.ball_radius_m*scene.attack_direction[pass_actor]*jnp.stack((-ground_spin[1], ground_spin[0]))
    ground_surface_along = jnp.sum(ray_direction*ground_surface, axis=-1)
    ground_surface_cross = ground_surface[0]*ray_direction[:, 1]-ground_surface[1]*ray_direction[:, 0]
    ground_model_valid = (
        (ball_height <= config.ball_radius_m+.02)
        & (jnp.abs(ball_vertical_velocity) <= .1)
        & (jnp.abs(ground_spin[2]) <= 1.)
        & (jnp.abs(ground_surface_cross) <= .5)
        & (~goalkeeper_holding[pass_actor])
        & (restart_kind[pass_actor] == 0)
    )
    fallback_arrival_speed = None
    if config.cross_spin_ground_eta_prior_enabled:
        fallback_arrival_speed = _cross_spin_ground_eta_prior(
            ground_release_speed, ground_surface_cross, ball_height,
            ball_vertical_velocity, ground_spin[2], goalkeeper_holding[pass_actor],
            restart_kind[pass_actor], config,
        )
    # The soft interception probability gives opponents near the passer origin zero reaction time, so a body
    # standing on the ray can still leave about 0.5 completion. On a held keeper's short distribution in
    # particular, a direction that hits a body within the first 1-2 m cannot be considered safe. Each candidate
    # uses the release ray from the real ball position including incoming velocity, and pressure-envelope
    # intrusions on the path from the ball to the receiver are hard-blocked.
    release_relative = pass_relative - (
        pass_release_position - scene.position_team[pass_actor]
    )
    release_receiver_distance = jnp.linalg.norm(release_relative, axis=-1)
    release_forward = jnp.sum(
        ray_direction[:, None, :] * release_relative[None, :, :], axis=-1
    )
    release_lateral = jnp.sqrt(
        jnp.sum(
            (
                release_relative[None, :, :]
                - release_forward[..., None] * ray_direction[:, None, :]
            )
            ** 2,
            axis=-1,
        )
        + jnp.float32(1.0e-6)
    )
    release_corridor_end = jnp.minimum(
        release_receiver_distance,
        jnp.asarray(config.pressure_distance_m, jnp.float32),
    )
    release_corridor_blocked = jnp.any(
        scene.opponent[pass_actor][None, :]
        & (release_forward > jnp.float32(0.0))
        & (release_forward <= release_corridor_end[:, None])
        & (
            release_lateral
            <= jnp.asarray(
                contact_physics.challenge_radius_m + config.ball_radius_m,
                jnp.float32,
            )
        ),
        axis=-1,
    )
    # Exclude a candidate when a same-team non-target crosses the ordinary contact envelope on its real expected
    # release ray before the target. The passer and the candidate itself are not corridor blockers.
    candidate_indices = jnp.arange(count, dtype=jnp.int32)
    non_target_teammate = (
        scene.teammate[pass_actor][None, :]
        & (candidate_indices[None, :] != candidate_indices[:, None])
        & (candidate_indices[None, :] != pass_actor)
    )
    teammate_release_corridor_blocked = jnp.any(
        non_target_teammate
        & (release_forward > jnp.float32(0.0))
        & (release_forward < release_receiver_distance[:, None])
        & (
            release_lateral
            <= jnp.asarray(
                contact_physics.carry_radius_m + config.ball_radius_m,
                jnp.float32,
            )
        ),
        axis=-1,
    )
    toward_own_goal = ray_direction[:, 0] < -1.0e-3
    own_goal_line_distance = (
        -jnp.asarray(config.field_half_length_m, jnp.float32) - pass_release_position[0]
    ) / jnp.where(toward_own_goal, ray_direction[:, 0], -1.0)
    own_goal_line_y = (
        pass_release_position[1] + own_goal_line_distance * ray_direction[:, 1]
    )
    # Right after ground contact, surface slip between the existing rolling spin and the planar velocity can cause
    # a sticking transition. The trajectory then bends between the initial release ray and the eventual rolling
    # ray, so checking only the initial ray misses backward passes that start outside the post and curve into the
    # mouth. The ball kernel's closed-form sticking delta is applied to each candidate's expected release and the
    # envelope of both rays is used.
    pass_spin = scene.ball_spin_team[pass_actor]
    pass_attack_direction = scene.attack_direction[pass_actor]
    rolling_surface_velocity = (
        jnp.asarray(config.ball_radius_m, jnp.float32)
        * pass_attack_direction
        * jnp.stack((-pass_spin[1], pass_spin[0]))
    )
    sticking_fraction = jnp.asarray(
        ball_physics.inertia_ratio / (1.0 + ball_physics.inertia_ratio),
        jnp.float32,
    )
    expected_rolling_velocity = expected_release_velocity - sticking_fraction * (
        expected_release_velocity + rolling_surface_velocity[None, :]
    )
    expected_rolling_speed = jnp.sqrt(
        jnp.sum(expected_rolling_velocity * expected_rolling_velocity, axis=-1)
        + jnp.float32(1.0e-6)
    )
    rolling_ray_direction = expected_rolling_velocity / expected_rolling_speed[:, None]
    rolling_toward_own_goal = rolling_ray_direction[:, 0] < -1.0e-3
    rolling_goal_line_distance = (
        -jnp.asarray(config.field_half_length_m, jnp.float32) - pass_release_position[0]
    ) / jnp.where(rolling_toward_own_goal, rolling_ray_direction[:, 0], -1.0)
    rolling_goal_line_y = (
        pass_release_position[1]
        + rolling_goal_line_distance * rolling_ray_direction[:, 1]
    )
    own_goal_mouth_half_width = jnp.asarray(
        0.5 * config.goal_width_m + config.own_goal_hazard_margin_m,
        jnp.float32,
    )
    # A receiver can collect a backward pass before its eventual trajectory reaches
    # the goal line.  Only veto a goal-mouth crossing within the receiver's expected
    # travel distance (plus the configured overrun allowance); the infinite ray beyond
    # a safely reachable receiver is not part of this pass.
    own_goal_before_receiver = (
        jnp.minimum(own_goal_line_distance, rolling_goal_line_distance)
        - pass_distance
        <= jnp.asarray(config.own_goal_hazard_overrun_m, jnp.float32)
    )
    curve_enters_own_goal_mouth = (
        toward_own_goal
        & rolling_toward_own_goal
        & own_goal_before_receiver
        & (
            jnp.minimum(own_goal_line_y, rolling_goal_line_y)
            <= own_goal_mouth_half_width
        )
        & (
            jnp.maximum(own_goal_line_y, rolling_goal_line_y)
            >= -own_goal_mouth_half_width
        )
    )
    own_goal_line_hazard = toward_own_goal & (
        own_goal_line_distance - pass_distance
        <= jnp.asarray(config.own_goal_hazard_overrun_m, jnp.float32)
    )
    own_goal_hazard = (
        toward_own_goal & own_goal_before_receiver
        & (jnp.abs(own_goal_line_y) <= own_goal_mouth_half_width)
    ) | curve_enters_own_goal_mouth
    # PASS is not a scoring action. With a lateral target right next to the goal line or a blocked-shot fallback,
    # incoming plus requested velocity can cross the opponent mouth first. Only candidates whose initial or
    # eventual rolling ray, or the curve envelope between them, passes the opponent goal aperture before the
    # receiver's approach are hard-vetoed. The infinite ray extension past the receiver does not forbid central
    # forward passes.
    toward_opponent_goal = ray_direction[:, 0] > 1.0e-3
    opponent_goal_line_distance = (
        jnp.asarray(config.field_half_length_m, jnp.float32) - pass_release_position[0]
    ) / jnp.where(toward_opponent_goal, ray_direction[:, 0], 1.0)
    opponent_goal_line_y = (
        pass_release_position[1] + opponent_goal_line_distance * ray_direction[:, 1]
    )
    rolling_toward_opponent_goal = rolling_ray_direction[:, 0] > 1.0e-3
    rolling_opponent_goal_line_distance = (
        jnp.asarray(config.field_half_length_m, jnp.float32) - pass_release_position[0]
    ) / jnp.where(rolling_toward_opponent_goal, rolling_ray_direction[:, 0], 1.0)
    rolling_opponent_goal_line_y = (
        pass_release_position[1]
        + rolling_opponent_goal_line_distance * rolling_ray_direction[:, 1]
    )
    opponent_goal_mouth_half_width = jnp.asarray(0.5 * config.goal_width_m, jnp.float32)
    receiver_from_ball = pass_relative - (pass_release_position - scene.position_team[pass_actor])
    receiver_velocity = scene.relative_velocity[pass_actor] + scene.velocity_team[pass_actor]
    release_speed_scale = ground_release_speed / jnp.maximum(expected_release_speed, 1.0e-6)

    def receiver_before_line(ball_velocity, line_distance, ray_speed, *, reach_scale=1.0):
        # Only the constant-velocity closest approach of initial/rolling ground balls, not a guaranteed reception.
        # Comparing only the current receiver distance would accept rays whose incoming velocity misses the
        # receiver, so a future approach within the contact envelope is also required.
        relative_velocity = ball_velocity - receiver_velocity
        approach_time = jnp.maximum(
            jnp.sum(receiver_from_ball * relative_velocity, axis=-1)
            / jnp.maximum(jnp.sum(relative_velocity**2, axis=-1), 1.0e-6), 0.0,
        )
        miss_squared = jnp.sum((receiver_from_ball - approach_time[:, None] * relative_velocity)**2, axis=-1)
        line_time = line_distance / jnp.maximum(ray_speed, 1.0e-6)
        return (
            legal_receiver & (ray_speed > 1.0e-6) & (line_distance > 0.0)
            & jnp.isfinite(approach_time) & jnp.isfinite(miss_squared) & jnp.isfinite(line_time)
            & (approach_time < line_time)
            & (miss_squared <= (
                reach_scale * (contact_physics.carry_radius_m + config.ball_radius_m)
            )**2)
        )

    initial_receiver_first = receiver_before_line(
        expected_release_velocity * release_speed_scale[:, None],
        opponent_goal_line_distance, ground_release_speed,
    )
    rolling_receiver_first = receiver_before_line(
        expected_rolling_velocity * release_speed_scale[:, None],
        rolling_opponent_goal_line_distance, expected_rolling_speed * release_speed_scale,
    )
    opponent_goal_hazard = (
        toward_opponent_goal
        & (opponent_goal_line_distance >= 0.0)
        & (~initial_receiver_first)
        & (jnp.abs(opponent_goal_line_y) <= opponent_goal_mouth_half_width)
    ) | (
        toward_opponent_goal
        & rolling_toward_opponent_goal
        & (opponent_goal_line_distance >= 0.0)
        & (rolling_opponent_goal_line_distance >= 0.0)
        & (~(initial_receiver_first & rolling_receiver_first))
        & (
            jnp.minimum(opponent_goal_line_y, rolling_opponent_goal_line_y)
            <= opponent_goal_mouth_half_width
        )
        & (
            jnp.maximum(opponent_goal_line_y, rolling_opponent_goal_line_y)
            >= -opponent_goal_mouth_half_width
        )
    )
    receiver_service_zone = (
        (scene.position_team[:, 0] >= config.field_half_length_m - config.penalty_area_length_m)
        & (jnp.abs(scene.position_team[:, 1]) <= config.penalty_area_half_width_m)
    ) | aim_point_receiver
    cross_origin = (
        scene.ball_live[pass_actor] & (restart_kind[pass_actor] == 0)
        & (scene.position_team[pass_actor, 0] >= config.cross_min_depth_m + tactical_profile[pass_actor, _TACTIC_CROSS_DEPTH_DELTA])
        & (jnp.abs(scene.position_team[pass_actor, 1]) >= config.cross_min_width_m + tactical_profile[pass_actor, _TACTIC_CROSS_WIDTH_DELTA])
    )
    corner_origin = scene.restart_taker[pass_actor] & (restart_kind[pass_actor] == RK_CORNER)
    aerial_cross_candidate = (cross_origin | corner_origin) & receiver_service_zone
    style_plan_active = (
        (jnp.int32(config.attack_style_plan_mask | config.cross_extra_plan_mask)
         >> jnp.clip(player_tactical_plan[pass_actor], 0, 30)) & 1
    ).astype(bool)
    effective_cross_launch = jnp.where(
        (config.attack_cross_launch > 0.0) & style_plan_active & cross_origin
        & (~corner_origin),
        jnp.float32(config.attack_cross_launch if config.attack_cross_launch > 0.0
                    else config.cross_launch),
        jnp.float32(config.cross_launch),
    )
    candidate_launch = jnp.where(aerial_cross_candidate, effective_cross_launch, 0.10)
    if config.long_aerial_launch is not None:
        long_aerial_candidate = (
            scene.ball_live[pass_actor] & (restart_kind[pass_actor] == 0)
            & scene.possessor[pass_actor] & (~aerial_cross_candidate)
            & (pass_distance >= jnp.float32(config.long_aerial_min_m))
            & (pass_relative[:, 0] >= jnp.float32(10.0))
        )
        candidate_launch = jnp.where(
            long_aerial_candidate, jnp.float32(config.long_aerial_launch), candidate_launch
        )
    else:
        long_aerial_candidate = jnp.zeros((count,), dtype=bool)
    candidate_loft_power = jnp.maximum(
        _lofted_release_power(pass_distance, candidate_launch, config, contact_physics),
        jnp.where(aerial_cross_candidate, config.cross_min_power, 0.0),
    )
    # Opponents are also converted to the passer's team frame. position_team is each player's own attacking
    # frame, so passing opponent rows unchanged to the route would flip left and right.
    route = aerial_route(
        origin=jnp.concatenate((pass_release_position, jnp.reshape(ball_height, (1,)))),
        incoming_velocity=jnp.concatenate((scene.ball_velocity_team[pass_actor], jnp.reshape(ball_vertical_velocity, (1,)))),
        incoming_spin=scene.ball_spin_team[pass_actor],
        position=jnp.where(
            space_point_receiver[:, None], pass_frame_position, scene.position_team[pass_actor] + pass_relative
        ),
        height=height, reach_height=reach_height, max_speed=max_speed,
        opponent=scene.opponent[pass_actor],
        eligible=legal_receiver & pass_actor_valid & (aerial_cross_candidate | long_aerial_candidate),
        power=candidate_loft_power,
        launch_angle=_ground_launch_angle(candidate_launch, contact_physics),
        intended_direction=candidate_direction,
        ball_physics=ball_physics, contact_physics=contact_physics,
        ball_geometry=BallGeometry(radius_m=config.ball_radius_m),
        field_half_extent=(config.field_half_length_m, config.field_half_width_m),
        goalkeeper=is_goalkeeper,
        opponent_penalty_x_min=config.field_half_length_m - config.penalty_area_length_m,
        penalty_half_width=config.penalty_area_half_width_m,
        nonreceiver_teammate=scene.teammate[pass_actor] & (indices != pass_actor),
        # Team slots are symmetric (validate_player_capacity): receivers, legal or not, are the passer's
        # team-mates and interceptors the other team, count // 2 each (a quarter of the pairwise work).
        receiver_index=jnp.nonzero(scene.team_id == scene.team_id[pass_actor], size=count // 2, fill_value=0)[0],
        interceptor_index=jnp.nonzero(scene.team_id != scene.team_id[pass_actor], size=count // 2, fill_value=0)[0],
    )
    use_aerial_route = route.viable & (
        route.score
        >= jnp.where(
            corner_origin | (~style_plan_active),
            jnp.float32(0.65),
            jnp.float32(min(config.cross_route_min_score, 0.65)),
        )
    )
    # The opponent lane score does not say whether our own receiver can reach
    # the ball. Reject a ground pass that is likely to reach a nearby touchline
    # first, including the initial and post-sticking directions.
    initial_sideward = jnp.abs(ray_direction[:, 1]) > jnp.float32(1.0e-3)
    initial_side_distance = (
        jnp.sign(ray_direction[:, 1])
        * jnp.asarray(config.field_half_width_m, jnp.float32)
        - pass_release_position[1]
    ) / jnp.where(initial_sideward, ray_direction[:, 1], jnp.float32(1.0))
    rolling_sideward = jnp.abs(rolling_ray_direction[:, 1]) > jnp.float32(1.0e-3)
    rolling_side_distance = (
        jnp.sign(rolling_ray_direction[:, 1])
        * jnp.asarray(config.field_half_width_m, jnp.float32)
        - pass_release_position[1]
    ) / jnp.where(rolling_sideward, rolling_ray_direction[:, 1], jnp.float32(1.0))
    ground_boundary_candidate = boundary_ground_likely
    # The ball can travel far beyond the intended receiver. A short pass that
    # misses by a metre can therefore still leave the pitch twenty metres later.
    # Check the whole reachable ground trajectory rather than receiver distance
    # plus a fixed allowance. A smaller reception envelope reserves room for
    # the receiver changing course while the ball is in flight.
    lane_completion, side_arrival = _pass_lane_completion(
        release_lane,
        pass_relative,
        scene.opponent[pass_actor],
        config,
        release_speed=ground_release_speed,
        surface_velocity=ground_surface_along,
        ground_valid=ground_model_valid,
        opponent_velocity=scene.relative_velocity[pass_actor]+scene.velocity_team[pass_actor],
        opponent_max_speed=max_speed,
        release_origin_offset=pass_release_position-scene.position_team[pass_actor],
        receiver_distance=jnp.linalg.norm(
            pass_relative-(pass_release_position-scene.position_team[pass_actor]), axis=-1,
        ),
        fallback_arrival_speed=fallback_arrival_speed,
        extra_ground_distances=jnp.stack(
            (initial_side_distance, rolling_side_distance), axis=-1
        ),
        ball_physics=ball_physics,
        opponent_index=jnp.nonzero(scene.team_id != scene.team_id[pass_actor], size=count // 2, fill_value=0)[0],
    )
    side_reachable = jnp.isfinite(side_arrival)
    sideline_hazard = ground_boundary_candidate & (~use_aerial_route) & (
        (
            initial_sideward
            & (initial_side_distance > 0.0)
            & side_reachable[:, 0]
            & (~receiver_before_line(
                expected_release_velocity * release_speed_scale[:, None],
                initial_side_distance,
                ground_release_speed,
                reach_scale=0.30,
            ))
        )
        | (
            rolling_sideward
            & (rolling_side_distance > 0.0)
            & side_reachable[:, 1]
            & (~receiver_before_line(
                expected_rolling_velocity * release_speed_scale[:, None],
                rolling_side_distance,
                expected_rolling_speed * release_speed_scale,
                reach_scale=0.30,
            ))
        )
    )
    # At corners a heading contest with opponents is a service candidate regardless of tactics. Only contests
    # within one sample (0.10 s) of the arrival time of the 17-step route approximation are allowed; body contact,
    # boundary and input errors are still hard-vetoed by delivery_feasible. The open-play gate is unchanged.
    corner_contested_route = (
        corner_origin & route.delivery_feasible
        & (route.opponent_time_s + jnp.float32(0.10) >= route.receiver_time_s)
    )
    aerial_quality = jnp.where(use_aerial_route, route.score, 0.0)
    # The loft's arrival-margin score is not a probability. A route without a predicted block gets clear-lane
    # grade 1, and the arrival margin is reflected separately in reception and ranking.
    lane_completion = jnp.where(use_aerial_route, 1.0, lane_completion)
    reception_advantage = jnp.where(use_aerial_route, route.score, reception_advantage)
    if config.cross_contested_margin_s > 0.0:
        # Real open-play crosses are usually contested. Allow a
        # deliverable cross into the box when an opponent wins the ball by at most the
        # margin, and rank it as a contested (not clear-lane) service.
        contested_cross = (
            (~use_aerial_route)
            & style_plan_active
            & cross_origin
            & aerial_cross_candidate
            & route.delivery_feasible
            & legal_receiver
            & (route.opponent_time_s + jnp.float32(config.cross_contested_margin_s)
               >= route.receiver_time_s)
        )
        aerial_quality = jnp.where(
            contested_cross, jnp.float32(config.cross_contested_quality), aerial_quality
        )
        lane_completion = jnp.where(
            contested_cross, jnp.float32(config.cross_contested_completion), lane_completion
        )
        reception_advantage = jnp.where(
            contested_cross, jnp.float32(config.cross_contested_quality), reception_advantage
        )
        use_aerial_route = use_aerial_route | contested_cross
    if config.long_aerial_launch is not None and config.long_aerial_contested_margin_s > 0.0:
        # A long ball is a contest more often than not; offer it when an opponent reaches
        # the ball at most the margin before the receiver, at a contested completion.
        contested_long = (
            (~use_aerial_route)
            & long_aerial_candidate
            & route.delivery_feasible
            & legal_receiver
            & (route.opponent_time_s + jnp.float32(config.long_aerial_contested_margin_s)
               >= route.receiver_time_s)
        )
        contested_completion = jnp.float32(config.long_aerial_contested_completion)
        aerial_quality = jnp.where(contested_long, contested_completion, aerial_quality)
        lane_completion = jnp.where(contested_long, contested_completion, lane_completion)
        reception_advantage = jnp.where(contested_long, contested_completion, reception_advantage)
        use_aerial_route = use_aerial_route | contested_long
    if config.pass_reception_contest_weight > 0.0:
        lane_completion = jnp.where(
            use_aerial_route,
            lane_completion,
            lane_completion * _reception_contest_factor(
                pass_distance, ground_release_speed, features.receiver_space,
                nearest_defender_speed, config,
            ),
        )
    if config.cross_space_max_eta_s > 0.0:
        receiver_space_score = jnp.where(
            space_point_receiver,
            jnp.minimum(space_opponent_room, jnp.float32(2.0 * config.pressure_distance_m)),
            receiver_space_score,
        )
    pass_score = (
        +0.25 * receiver_space_score
        - config.pass_distance_penalty_per_m * pass_distance
        + config.pass_completion_gain * lane_completion
        + config.pass_reception_gain * reception_advantage
        + config.progressive_pass_value_gain
        * lane_completion
        * jnp.maximum(signed_progress, 0.0)
        - config.backward_pass_penalty
        * jnp.maximum(-pass_relative[:, 0], 0.0)
        / jnp.maximum(
            jnp.asarray(config.pressure_distance_m, jnp.float32),
            jnp.float32(1.0e-3),
        )
        - jnp.where(
            is_goalkeeper,
            jnp.asarray(config.goalkeeper_receiver_penalty, jnp.float32),
            jnp.float32(0.0),
        )
        - jnp.where(
            own_goal_hazard,
            jnp.asarray(config.own_goal_hazard_penalty, jnp.float32),
            jnp.float32(0.0),
        )
        - jnp.where(
            own_goal_line_hazard,
            jnp.asarray(config.own_goal_line_hazard_penalty, jnp.float32),
            jnp.float32(0.0),
        )
        + _narrow_block_switch_bonus(
            pass_relative,
            lane_completion,
            scene.opponent[pass_actor],
            scene.position_team[:, 1],
            player_tactical_plan[pass_actor],
            config.field_half_width_m,
        )
    )
    pass_score = pass_score + jnp.where(
        aerial_cross_candidate & (aerial_quality >= 0.40),
        4.0 * (aerial_quality - 0.5), 0.0,
    )
    # Attack-style preferences: cross, through ball and long pass. Each is
    # a bounded additive receiver preference; all gains default to zero.
    style_open_play = scene.ball_live[pass_actor] & (restart_kind[pass_actor] == 0)
    if config.attack_style_plan_mask != 0b1111:
        style_open_play = style_open_play & (
            (jnp.int32(config.attack_style_plan_mask)
             >> jnp.clip(player_tactical_plan[pass_actor], 0, 30)) & 1
        ).astype(bool)
    cross_open_play = style_open_play
    if config.cross_extra_plan_mask:
        # Plans that get the open-play cross options without the other attack styles.
        cross_open_play = style_open_play | (
            scene.ball_live[pass_actor] & (restart_kind[pass_actor] == 0)
            & ((jnp.int32(config.cross_extra_plan_mask)
                >> jnp.clip(player_tactical_plan[pass_actor], 0, 30)) & 1).astype(bool)
        )
    style_cross = cross_open_play & aerial_cross_candidate & (aerial_quality >= 0.40)
    through_open_play = style_open_play
    if config.through_ball_extra_plan_mask:
        through_open_play = style_open_play | (
            scene.ball_live[pass_actor] & (restart_kind[pass_actor] == 0)
            & ((jnp.int32(config.through_ball_extra_plan_mask)
                >> jnp.clip(player_tactical_plan[pass_actor], 0, 30)) & 1).astype(bool)
        )
    style_onside_x = _onside_limit_x(scene)[pass_actor]
    style_receiver_vx = scene.velocity_team[:, 0]
    style_led_x = scene.position_team[:, 0] + jnp.maximum(
        style_receiver_vx, 0.0
    ) * jnp.float32(config.through_ball_lead_s)
    style_through = (
        through_open_play
        & legal_receiver
        & (pass_relative[:, 0] >= 5.0)
        & (style_receiver_vx >= jnp.float32(config.through_ball_min_run_speed_mps))
        & (style_led_x >= style_onside_x + 1.0)
        & (lane_completion >= jnp.float32(config.through_ball_min_completion))
    )
    style_long = (
        style_open_play
        & (pass_distance >= jnp.float32(config.long_pass_min_m))
        & (pass_relative[:, 0] >= 10.0)
        & (lane_completion >= jnp.float32(config.long_pass_min_completion))
    )
    style_wing = (
        style_open_play
        & legal_receiver
        & (scene.position_team[:, 0] >= jnp.float32(config.wing_outlet_min_x_m))
        & (jnp.abs(scene.position_team[:, 1]) >= jnp.float32(config.cross_min_width_m - 1.0))
        & (pass_relative[:, 0] >= 0.0)
        & (jnp.abs(scene.position_team[pass_actor, 1])
           < jnp.float32(config.cross_min_width_m - 1.0))
        & (lane_completion >= jnp.float32(0.6))
    )
    style_preference = (
        jnp.float32(config.wing_outlet_gain) * jnp.where(style_wing, lane_completion, 0.0)
        + jnp.float32(config.cross_preference_gain) * jnp.where(style_cross, aerial_quality, 0.0)
        + jnp.float32(config.through_ball_gain) * jnp.where(style_through, lane_completion, 0.0)
        + jnp.float32(config.long_pass_gain) * jnp.where(style_long, lane_completion, 0.0)
    )
    pass_score = pass_score + style_preference
    if config.line_run_pass_gain > 0.0 or config.line_run_macro_bonus > 0.0:
        run_vx = scene.velocity_team[:, 0]
        line_run_receiver = (
            scene.ball_live[pass_actor] & (restart_kind[pass_actor] == 0)
            & _plan_in_mask(config.line_run_plan_mask, player_tactical_plan[pass_actor])
            & legal_receiver & (pass_relative[:, 0] >= 3.0)
            & (run_vx >= jnp.float32(config.line_run_pass_min_speed_mps))
            & (scene.position_team[:, 0] + run_vx * jnp.float32(config.through_ball_lead_s)
               >= style_onside_x + 1.0)
            & (lane_completion >= jnp.float32(config.pass_completion_threshold))
        )
        pass_score = pass_score + jnp.where(
            line_run_receiver, jnp.float32(config.line_run_pass_gain) * lane_completion, 0.0,
        )
    else:
        line_run_receiver = jnp.zeros_like(legal_receiver)
    if config.box_receiver_pass_gain > 0.0 or config.box_receiver_macro_bonus > 0.0:
        goal_offset = scene.position_team - jnp.asarray((config.field_half_length_m, 0.0), jnp.float32)
        receiver_goal_distance = jnp.sqrt(jnp.sum(goal_offset * goal_offset, axis=-1) + 1.0e-6)
        box_receiver_candidate = (
            scene.ball_live[pass_actor] & (restart_kind[pass_actor] == 0)
            & legal_receiver & inside_attacking_box
            & (receiver_goal_distance
               <= receiver_goal_distance[pass_actor] - jnp.float32(config.box_receiver_min_gain_m))
            & (lane_completion >= jnp.float32(config.pass_completion_threshold))
        )
        pass_score = pass_score + jnp.where(
            box_receiver_candidate,
            jnp.float32(config.box_receiver_pass_gain) * lane_completion, 0.0,
        )
    else:
        box_receiver_candidate = jnp.zeros_like(legal_receiver)
    if config.cross_force_depth_m > 0.0:
        cross_force = (
            cross_open_play
            & cross_origin
            & jnp.any(style_cross)
            & (
                (scene.position_team[pass_actor, 0] >= jnp.float32(config.cross_force_depth_m))
                | pressure[pass_actor]
            )
        )
        pass_score = pass_score + jnp.where(cross_force & style_cross, 50.0, 0.0)
    else:
        cross_force = jnp.bool_(False)
    style_receiver = (
        style_cross | style_through | style_long | style_wing
    ) & (style_preference > 0.0)
    specialist_preference = _specialist_pass_bonus(
        player_tactical_plan[pass_actor], pass_distance, pass_relative[:, 0],
        lane_completion, reception_advantage,
        scene.ball_live[pass_actor] & (restart_kind[pass_actor] == 0),
        short_gain=config.plan_short_pass_gain, direct_gain=config.plan_direct_pass_gain,
        own_third=scene.position_team[pass_actor, 0] < -jnp.float32(config.field_half_length_m / 3.0),
        own_third_floor=config.plan_own_third_short_completion,
    )
    specialist_preference = specialist_preference + _possession_pressure_escape_bonus(
        scene, pass_actor, player_tactical_plan[pass_actor], pass_relative,
        lane_completion, reception_advantage, features.receiver_space,
        legal_receiver, jnp.float32(config.pressure_distance_m),
        scene.ball_live[pass_actor] & (restart_kind[pass_actor] == 0),
        plan_mask=config.pressure_escape_plan_mask,
    )
    specialist_preference = specialist_preference + _possession_midfield_outlet_bonus(
        scene, pass_actor, player_tactical_plan[pass_actor], pass_relative,
        lane_completion, reception_advantage, features.receiver_space,
        legal_receiver, scene.ball_live[pass_actor] & (restart_kind[pass_actor] == 0),
        jnp.float32(config.pressure_distance_m),
    )
    specialist_preference = specialist_preference + _possession_halfspace_entry_bonus(
        scene, pass_actor, player_tactical_plan[pass_actor], pass_relative,
        lane_completion, reception_advantage, features.receiver_space,
        legal_receiver, scene.ball_live[pass_actor] & (restart_kind[pass_actor] == 0),
        jnp.float32(config.pressure_distance_m),
    )
    specialist_preference = specialist_preference + _tiki_chain_bonus(
        scene, pass_actor, player_tactical_plan[pass_actor], pass_relative,
        lane_completion, reception_advantage, features.receiver_space,
        legal_receiver, prospective_offside,
        scene.ball_live[pass_actor] & (restart_kind[pass_actor] == 0),
        jnp.float32(config.pressure_distance_m),
        min_passer_x=config.tiki_chain_min_passer_x,
    )
    specialist_preference = specialist_preference + _tiki_press_break_bonus(
        scene, pass_actor, player_tactical_plan[pass_actor], pass_relative,
        lane_completion, reception_advantage, features.receiver_space,
        legal_receiver, scene.ball_live[pass_actor] & (restart_kind[pass_actor] == 0),
        jnp.float32(config.pressure_distance_m),
    )
    # A pass toward the own goal mouth is a safety constraint, not a soft preference.
    box_receiver_bonus = _inside_box_receiver_score_bonus(
        shot_quality[pass_actor],
        shot_quality,
        lane_completion,
        inside_attacking_box,
        inside_attacking_box[pass_actor],
        config,
    )
    # Match the units of the macro's [0, 1] value and the receiver ranking's completion score.
    pass_score = pass_score + config.pass_completion_gain * box_receiver_bonus
    # A penalty alone would let a dangerous receiver win the argmax again when every other outlet scores lower,
    # and a long backward pass would roll on into the own goal.
    goalkeeper_corridor_safe = (~goalkeeper_holding[pass_actor]) | (
        ~release_corridor_blocked
    )
    kickoff_receiver_far_enough = (restart_kind[pass_actor] != RK_KICKOFF) | (
        pass_distance
        >= jnp.asarray(config.kickoff_min_receiver_distance_m, jnp.float32)
    )
    safe_receiver = (
        legal_receiver
        & (~own_goal_hazard)
        & (~opponent_goal_hazard)
        & (~sideline_hazard)
        & goalkeeper_corridor_safe
        & ((~teammate_release_corridor_blocked) | use_aerial_route)
        & kickoff_receiver_far_enough
        & ((~space_point_receiver) | use_aerial_route)  # a space is only served in the air
    )
    # Short-recycling or long-ball preferences must not hide a safe box-entry opportunity found by the base.
    pass_score, target_scalar, has_target_scalar = _select_receiver(
        pass_score, safe_receiver, box_receiver_bonus, lane_completion,
        receiver_space_score, specialist_preference, pass_actor_valid,
        scene, restart_kind, pass_actor, config,
    )
    # The selected ETA is kept as a tiny tie-break to avoid a JAX 0.10.2 GPU dynamic-slice/reduce fusion error.
    # The meaning and thresholds of the receiver score are preserved.
    target_completion = lane_completion[target_scalar] * (
        jnp.float32(0.999) + jnp.float32(0.001) * reception_advantage[target_scalar]
    )
    target_progress = pass_relative[target_scalar, 0]
    target_position = scene.position_team[target_scalar]
    target_position = jnp.where(
        aim_point_receiver[target_scalar],
        scene.position_team[pass_actor] + pass_relative[target_scalar],
        target_position,
    )
    target_in_service_zone = (
        target_position[0]
        >= jnp.asarray(
            config.field_half_length_m - config.penalty_area_length_m, jnp.float32
        )
    ) & (
        jnp.abs(target_position[1])
        <= jnp.asarray(config.penalty_area_half_width_m, jnp.float32)
    )
    target_relative = pass_relative[target_scalar]
    pass_direction_scalar = candidate_direction[target_scalar][None, :]
    pass_power_scalar = candidate_power[target_scalar][None]
    if config.pass_power_strike_inverse:
        ball3 = jnp.concatenate((scene.ball_velocity_team[pass_actor],
                                 jnp.reshape(jnp.asarray(ball_vertical_velocity), (-1,))[:1]))
        player3 = jnp.concatenate((scene.velocity_team[pass_actor], jnp.zeros(1, jnp.float32)))
        high = _strike_inverse_power(
            ball3, player3, pass_direction_scalar[0], pass_power_scalar[0] * pass_speed_max,
            contact_physics, ball_physics,
        )
        ground_strike = (
            (~use_aerial_route[target_scalar])
            & (jnp.reshape(jnp.asarray(ball_height), (-1,))[0] <= jnp.float32(0.5))
            & (~(scene.restart_taker[pass_actor] & (restart_kind[pass_actor] == RK_THROWIN)))
            & (~goalkeeper_holding[pass_actor])
        )
        pass_power_scalar = jnp.where(
            ground_strike, jnp.clip(high, 0.05, 1.0)[None], pass_power_scalar
        )
    pass_direction = jnp.broadcast_to(pass_direction_scalar, (count, 2))
    pass_power = jnp.broadcast_to(pass_power_scalar, (count,))
    target = jnp.full((count,), target_scalar, dtype=jnp.int32)
    has_target = pass_actor_mask & has_target_scalar
    goalkeeper_safe_distribution = (
        goalkeeper_holding
        & has_target
        & (target_completion >= config.pass_completion_threshold)
        # A held ball is usually released near the own goal line. A lateral/backward target can cross the line
        # within the contact interval with only a small residual own-goal velocity, so a forward team-frame
        # component is required for safety.
        & (pass_direction_scalar[0, 0] >= jnp.float32(0.1))
    )
    goalkeeper_long_distribution = goalkeeper_holding & (~goalkeeper_safe_distribution)

    goalkeeper_index = jnp.argmax(opponent_goalkeeper, axis=-1)
    goalkeeper_position = (
        scene.position_team + scene.relative_position[observer_index, goalkeeper_index]
    )
    goalkeeper_velocity = (
        scene.velocity_team + scene.relative_velocity[observer_index, goalkeeper_index]
    )
    shot_compensation_eligible = _shot_compensation_eligible(
        scene.ball_position_team, ball_height, height, config, contact_physics
    )
    # Lane and value are judged on the intended target; the stochastic error below applies only to the real
    # release. Mixing them would make an inaccurate player give up the shot instead of missing, and a knob that
    # calibrates execution accuracy would change shot volume non-monotonically.
    nominal_shot_target_y = _nominal_shot_target_y(
        scene.position_team,
        goalkeeper_position,
        goalkeeper_velocity,
        jnp.any(opponent_goalkeeper, axis=-1),
        config,
        contact_physics,
        ball_position=scene.ball_position_team,
        incoming_velocity=scene.ball_velocity_team,
        incoming_vertical_velocity=ball_vertical_velocity,
        compensation_eligible=shot_compensation_eligible,
    )
    shot_target_y = nominal_shot_target_y
    if config.shot_aim_noise_fraction > 0.0:
        aim_key = event_random_key(policy_key, RandomEvent.POLICY_SHOT_DIRECTION)
        aim_noise_scale = _shot_aim_noise_scale(
            goal_centre_vector,
            scene.body_forward_team,
            features.nearest_opponent_distance_squared,
            scene.stamina_short,
            config,
        )
        shot_target_y = shot_target_y + jax.random.normal(
            aim_key, (count,), dtype=jnp.float32
        ) * (jnp.float32(0.5 * config.goal_width_m) * aim_noise_scale)
    shot_origin = scene.position_team
    if config.shot_residual_velocity_compensation:
        shot_origin = jnp.where(shot_compensation_eligible[:, None], scene.ball_position_team, scene.position_team)
    goal_vector = jnp.stack(
        (
            config.field_half_length_m - shot_origin[:, 0],
            shot_target_y - shot_origin[:, 1],
        ),
        axis=-1,
    )
    # The lane is computed on each real SHOOT candidate's own observer row. A first-time shot without possession
    # has no pass actor, and the argmax fallback slot 0 would flip the blocker test.
    decision_goal_vector = jnp.stack(
        (
            config.field_half_length_m - shot_origin[:, 0],
            nominal_shot_target_y - shot_origin[:, 1],
        ),
        axis=-1,
    )
    shot_lane_open = _shot_lane_open(
        scene, decision_goal_vector, is_goalkeeper, height, reach_height,
        ball_height, ball_vertical_velocity, config, contact_physics,
    )
    pass_alignment = jnp.sum(
        _unit(target_relative[None, :])[0] * scene.body_forward_team[pass_actor]
    )
    quick_relay = _contextual_quick_relay(
        possession_episode_ticks,
        target_completion,
        pressure[pass_actor],
        pass_alignment,
        reception_advantage[target_scalar],
        target_progress,
        config,
    )
    pass_opportunity = (target_completion >= config.pass_completion_threshold) & (
        (target_progress >= config.progressive_pass_min_m) | pressure[pass_actor]
    )
    # A minimum possession-episode age keeps a player from releasing again right after receiving. The observable
    # quick-relay condition is an exception that allows an immediate release. The possession episode does not
    # reset on repeated touches by the same player, so this minimum really binds.
    pass_dwell_met = possession_episode_ticks >= jnp.int32(
        config.pass_min_episode_ticks
    )
    if config.progressive_carry_min_ticks > 0:
        carry_commit_met = possession_episode_ticks >= jnp.int32(
            config.progressive_carry_min_ticks
        )
        decisive_progressive_release = (
            target_completion
            >= jnp.asarray(config.progressive_carry_release_completion, jnp.float32)
        ) & (
            target_progress
            >= jnp.asarray(config.progressive_carry_release_m, jnp.float32)
        )
        carry_release = (
            carry_commit_met
            | pressure[pass_actor]
            | quick_relay
            | decisive_progressive_release
        )
    else:
        carry_release = jnp.bool_(True)
    pass_ready = (
        has_target
        & availability[:, INTENT_PASS]
        & pass_opportunity
        & (pass_dwell_met | quick_relay)
        & carry_release
        & pass_release_ready
    )
    regular_shot_quality_threshold = _regular_shot_quality_threshold(
        inside_attacking_box, config
    )
    # Keep stable high-quality chances right after reception. A fast ball, a ball drifting away or a reception
    # that requires turning keeps the normal dwell. Lane and legality are applied below.
    shot_alignment = jnp.sum(
        _unit(decision_goal_vector) * scene.body_forward_team, axis=-1
    )
    shot_relative_speed_squared = jnp.sum(
        (scene.ball_velocity_team - scene.velocity_team) ** 2, axis=-1
    )
    settled_clear_chance = (
        (shot_quality >= jnp.asarray(config.first_time_shot_quality_threshold, jnp.float32))
        & (features.ball_distance_squared <= jnp.float32(config.receive_distance_m**2))
        & (shot_relative_speed_squared <= jnp.float32(config.pass_arrival_speed_mps**2))
        & (shot_alignment >= jnp.float32(0.8))
    )
    shot_dwell_met = (
        (~scene.possessor)
        | (possession_episode_ticks >= jnp.int32(config.shot_min_episode_ticks))
        | settled_clear_chance
    )
    lane_clear = (
        shot_lane_open
        if config.shot_requires_open_lane
        else ((~pass_actor_valid) | shot_lane_open)
    )
    # A cross met in the air inside the box is a header chance: the attacker
    # cannot settle it first, so accept a slightly lower shot quality (default 0).
    aerial_shot_relief = jnp.where(
        (~scene.possessor)
        & inside_attacking_box
        & (ball_height >= jnp.float32(config.aerial_intercept_height_m)),
        jnp.float32(config.aerial_shot_quality_relief),
        jnp.float32(0.0),
    )
    regular_shot_quality_threshold = regular_shot_quality_threshold - aerial_shot_relief
    if config.shot_blocked_lane_value_scale > 0.0:
        # A defender in the lane does not rule the shot out; it only lowers
        # its macro value below (real shots from distance are often blocked).
        lane_clear = lane_clear | scene.possessor
    shot_ready = (
        shot_dwell_met
        & ((goal_distance_squared <= config.shoot_distance_m**2) | inside_attacking_box)
        & lane_clear
        & (shot_quality >= regular_shot_quality_threshold)
        & availability[:, INTENT_SHOOT]
    )
    # Beyond shoot_distance_m a long shot is accepted when the lane is clear, unpressed and central.
    long_shot_ready = (
        shot_dwell_met
        & (goal_distance_squared > config.shoot_distance_m**2)
        & (goal_distance_squared <= config.long_shot_distance_m**2)
        & (~inside_attacking_box)
        & shot_lane_open
        & (~pressure)
        & (centrality >= jnp.asarray(config.long_shot_centrality_min, jnp.float32))
        & availability[:, INTENT_SHOOT]
    )
    shot_ready = shot_ready | long_shot_ready
    forced_close_shot = goal_distance <= jnp.float32(
        config.shot_forced_distance_fraction * config.shoot_distance_m
    )
    valid_last_actor = (last_contact_actor >= 0) & (last_contact_actor < count)
    safe_last_actor = jnp.clip(last_contact_actor, 0, count - 1)
    # A keeper hand parry and a passive save leave the last-contact intent as CONTROL and MOVE respectively. A gate
    # that treated only SHOOT as a rebound would misclassify these causal paths as ordinary first-time shots.
    # Non-kick contacts by the opponent keeper share the same rebound threshold; deliberate distribution does not.
    opponent_goalkeeper_rebound = (
        valid_last_actor
        & scene.opponent[indices, safe_last_actor]
        & is_goalkeeper[safe_last_actor]
        & (~last_contact_kick_applied)
    )
    rebound_first_time = (~scene.possessor) & (
        (last_contact_intent == INTENT_SHOOT) | opponent_goalkeeper_rebound
    )
    first_time_threshold = jnp.where(
        rebound_first_time,
        jnp.asarray(config.rebound_shot_quality_threshold, jnp.float32),
        jnp.asarray(config.first_time_shot_quality_threshold, jnp.float32),
    )
    first_time_threshold = first_time_threshold - aerial_shot_relief
    first_time_shot_allowed = (shot_quality >= first_time_threshold) | (
        forced_close_shot & (~rebound_first_time)
    )
    shot_ready = shot_ready & (scene.possessor | first_time_shot_allowed)
    previous_teammate = (
        valid_last_actor & same_team[:, safe_last_actor] & (indices != safe_last_actor)
    )
    fresh_unlinked_possession = (
        scene.possessor
        & (~previous_teammate)
        & (possession_episode_ticks < jnp.int32(config.turnover_shot_settle_ticks))
        & (
            shot_quality
            < jnp.asarray(config.first_time_shot_quality_threshold, jnp.float32)
        )
    )
    settled_fraction = jnp.clip(
        possession_episode_ticks.astype(jnp.float32)
        / jnp.maximum(
            jnp.asarray(config.turnover_shot_settle_ticks, jnp.float32),
            jnp.float32(1.0),
        ),
        0.0,
        1.0,
    )
    transition_shot_scale = (
        jnp.asarray(config.turnover_shot_value_scale, jnp.float32)
        + (
            jnp.float32(1.0)
            - jnp.asarray(config.turnover_shot_value_scale, jnp.float32)
        )
        * settled_fraction
    )
    pitch_progress = jnp.clip(
        (scene.position_team[:, 0] + config.field_half_length_m)
        / jnp.maximum(jnp.float32(2.0 * config.field_half_length_m), 1.0),
        0.0,
        1.0,
    )
    pass_progress = jnp.clip(
        target_progress / jnp.maximum(jnp.float32(config.field_half_length_m), 1.0),
        -1.0,
        1.0,
    )
    receiver_openness = jnp.clip(
        receiver_space_score[target_scalar]
        / jnp.maximum(jnp.float32(2.0 * config.pressure_distance_m), 1.0),
        0.0,
        1.0,
    )
    space_distance_squared = features.nearest_opponent_distance_squared
    if config.carrier_space_trailing_exempt_m > 0.0:
        # Opponents chasing from more than the margin behind do not take his space.
        not_trailing = scene.relative_position[..., 0] >= -jnp.float32(
            config.carrier_space_trailing_exempt_m
        )
        space_distance_squared = jnp.min(
            jnp.where(scene.opponent & not_trailing, scene.distance_squared, jnp.inf),
            axis=-1,
        )
    carrier_space = jnp.clip(
        space_distance_squared
        / jnp.maximum(jnp.float32(config.pressure_distance_m**2), 1.0),
        0.0,
        1.0,
    )
    pass_macro_value = jnp.clip(
        jnp.float32(0.68) * target_completion
        + jnp.float32(0.20) * jnp.maximum(pass_progress, 0.0)
        + jnp.float32(0.12) * receiver_openness,
        0.0,
        1.0,
    )
    pass_macro_value = jnp.clip(
        pass_macro_value + jnp.where(quick_relay, config.quick_relay_value_bonus, 0.0),
        0.0,
        1.0,
    )
    # The base scale lowers pass cadence and is restored smoothly toward the upper scale only when the
    # progressive service quality, defined by completion⁴ and a minimum forward distance, is high.
    # Defaults of 1.0/1.0 disable the effect.
    progressive_service_quality = (
        target_completion
        * target_completion
        * target_completion
        * target_completion
        * jnp.clip(
            target_progress
            / jnp.maximum(
                jnp.asarray(config.progressive_pass_min_m, jnp.float32), 1.0e-3
            ),
            0.0,
            1.0,
        )
    )
    pass_macro_value = pass_macro_value * (
        jnp.asarray(config.pass_macro_value_scale, jnp.float32)
        + jnp.asarray(
            config.progressive_pass_macro_scale - config.pass_macro_value_scale,
            jnp.float32,
        )
        * progressive_service_quality
    )
    pass_macro_value = pass_macro_value * (
        tactical_profile[:, _TACTIC_PASS_SCALE]
        + tactical_profile[:, _TACTIC_PROGRESS_BONUS] * jnp.maximum(pass_progress, 0.0)
    )
    pass_macro_value = pass_macro_value * pass_release_value_scale
    # Reflect the shot improvement of a safe box entry in the macro competition, not only in receiver selection.
    # There is no bonus when the current shot is better or for low-completion speculative service.
    box_entry_value = _inside_box_receiver_score_bonus(
        shot_quality[pass_actor], shot_quality[target_scalar], target_completion,
        target_in_service_zone, inside_attacking_box[pass_actor], config,
    )
    pass_macro_value = jnp.minimum(
        1.0,
        pass_macro_value + jnp.where(
            ~inside_attacking_box[pass_actor], box_entry_value * pass_release_value_scale, 0.0
        ),
    )
    if config.cross_force_depth_m > 0.0:
        pass_macro_value = jnp.where(
            cross_force & style_cross[target_scalar], jnp.float32(1.0), pass_macro_value
        )
    if config.attack_style_macro_bonus > 0.0:
        # The selected receiver is a cross/through/long-ball opportunity: let it
        # compete with CONTROL instead of waiting for a later safe recycle.
        pass_macro_value = jnp.minimum(
            1.0,
            pass_macro_value + jnp.where(
                style_receiver[target_scalar],
                jnp.float32(config.attack_style_macro_bonus)
                * target_completion * pass_release_value_scale,
                0.0,
            ),
        )
    if config.line_run_macro_bonus > 0.0:
        pass_macro_value = jnp.minimum(
            1.0,
            pass_macro_value + jnp.where(
                line_run_receiver[target_scalar],
                jnp.float32(config.line_run_macro_bonus) * target_completion, 0.0,
            ),
        )
    if config.box_receiver_macro_bonus > 0.0:
        pass_macro_value = jnp.minimum(
            1.0,
            pass_macro_value + jnp.where(
                box_receiver_candidate[target_scalar],
                jnp.float32(config.box_receiver_macro_bonus) * target_completion, 0.0,
            ),
        )
    control_macro_value = jnp.clip(
        jnp.float32(0.45) * carrier_space
        + jnp.float32(0.35) * pitch_progress
        + jnp.float32(0.20) * scene.stamina_short,
        0.0,
        1.0,
    )
    # Lawful/physical shot eligibility is kept separate from tactical pass preference. The trade-off is applied
    # to the pass ranking only when a shot is a real candidate.
    pass_macro_value = jnp.where(
        shot_ready,
        pass_macro_value * jnp.asarray(config.shot_pass_tradeoff, jnp.float32),
        pass_macro_value,
    )
    pass_macro_value, control_macro_value = _box_possession_macro_values(
        pass_macro_value,
        control_macro_value,
        shot_quality,
        shot_quality[target_scalar],
        target_completion,
        inside_attacking_box,
        target_in_service_zone,
        config,
    )
    # Cutting forward service and pressure escapes with the completion threshold would sharply reduce
    # attacking-third progression, so only low-completion recycling that is neither pressured nor progressive
    # is kept from competing with CONTROL.
    macro_pass_viable = (
        (target_completion >= config.pass_completion_threshold)
        | (target_progress >= config.progressive_pass_min_m)
        | pressure[pass_actor]
    ) & pass_release_ready
    macro_pass_candidate = (
        has_target
        & availability[:, INTENT_PASS]
        & macro_pass_viable
        & (pass_dwell_met | quick_relay)
        & carry_release
    )
    viable_release = shot_ready | macro_pass_candidate
    control_macro_value = control_macro_value * _release_urgency_control_scale(
        possession_episode_ticks, viable_release, config
    )
    escape_pressure = pressure[pass_actor]
    if config.pressure_escape_trailing_exempt_m > 0.0:
        # A presser chasing from behind does not block the carrier: only opponents
        # within pressure distance and no more than the margin behind him count.
        carrier_offset = scene.relative_position[pass_actor]
        escape_pressure = jnp.any(
            scene.opponent[pass_actor]
            & (scene.distance_squared[pass_actor] <= jnp.float32(config.pressure_distance_m**2))
            & (carrier_offset[:, 0] >= -jnp.float32(config.pressure_escape_trailing_exempt_m))
        )
    pressure_escape_release = (
        escape_pressure
        & has_target
        & availability[:, INTENT_PASS]
        & macro_pass_viable
        & (possession_episode_ticks >= jnp.int32(config.pressure_escape_min_ticks))
        & (
            target_completion
            >= jnp.asarray(config.pressure_escape_completion_floor, jnp.float32)
        )
    )
    if config.early_release_distance_m > 0.0:
        # Early release: an opponent closing within early_release_distance_m with a safe pass on (completion at
        # least early_release_completion) takes the dribble out of the macro choice, so the carrier passes
        # before the pressure arrives instead of after 2 s of it (pressure_escape_*).
        early_release = (
            _plan_in_mask(config.early_release_plan_mask, player_tactical_plan)
            & scene.possessor & scene.ball_live & (restart_kind == 0) & (~is_goalkeeper)
            & (features.nearest_opponent_distance_squared
               <= jnp.float32(config.early_release_distance_m) ** 2)
            & has_target & availability[:, INTENT_PASS] & macro_pass_viable
            & (possession_episode_ticks >= jnp.int32(config.early_release_min_ticks))
            & (target_completion >= jnp.float32(config.early_release_completion))
            & (scene.position_team[:, 0] < jnp.float32(config.early_release_max_x_m))
        )
        pressure_escape_release = pressure_escape_release | early_release
    else:
        early_release = jnp.zeros((count,), bool)
    shot_macro_value = _shot_macro_ranking_value(
        shot_quality,
        inside_attacking_box,
        fresh_unlinked_possession,
        transition_shot_scale,
        config,
        goal_distance=goal_distance,
    )
    if config.shot_blocked_lane_value_scale > 0.0:
        shot_macro_value = shot_macro_value * jnp.where(
            shot_lane_open, jnp.float32(1.0), jnp.float32(config.shot_blocked_lane_value_scale)
        )
    if config.carry_shot_opportunity_cost > 0.0:
        control_macro_value = control_macro_value * (
            jnp.float32(1.0)
            - jnp.float32(config.carry_shot_opportunity_cost)
            * jnp.where(shot_ready, jnp.clip(shot_macro_value, 0.0, 1.0), 0.0)
        )
    if config.carry_pass_opportunity_cost > 0.0:
        control_macro_value = control_macro_value * (
            jnp.float32(1.0)
            - jnp.float32(config.carry_pass_opportunity_cost)
            * jnp.where(macro_pass_candidate, progressive_service_quality, 0.0)
        )
    if config.wide_release_control_cut > 0.0:
        # Wide release: a pressed carrier in the wide final third values dribbling on less.
        control_macro_value = control_macro_value * (
            1.0 - jnp.float32(config.wide_release_control_cut) * wide_release_urgency
        )
    if config.wide_hold_control_value > 0.0:
        # Wide hold: a carrier in the deep wide zone, not pressed, whose selected pass is not a cross keeps
        # dribbling (toward the byline) for up to wide_hold_max_ticks while the box runners arrive. A forced
        # cross (pass value 1.0, cross_force) still wins.
        hold_plan = ((jnp.int32(config.attack_style_plan_mask | config.cross_extra_plan_mask)
                      >> jnp.clip(player_tactical_plan[pass_actor], 0, 30)) & 1).astype(bool)
        wide_hold = (
            hold_plan
            & scene.possessor[pass_actor] & scene.ball_live[pass_actor] & (restart_kind[pass_actor] == 0)
            & (scene.position_team[pass_actor, 0] >= jnp.float32(config.wide_hold_from_x_m))
            & (jnp.abs(scene.position_team[pass_actor, 1]) >= jnp.float32(config.cross_min_width_m))
            & (~pressure[pass_actor])
            & (jnp.asarray(possession_control_ticks, jnp.int32) < jnp.int32(config.wide_hold_max_ticks))
            & (~style_cross[target_scalar])
        )
        control_macro_value = jnp.where(
            wide_hold & scene.possessor,
            jnp.maximum(control_macro_value, jnp.float32(config.wide_hold_control_value)),
            control_macro_value,
        )
    macro_available, macro_intent = _select_possession_macro(
        shot_ready, shot_macro_value, has_target, availability, macro_pass_viable,
        pass_dwell_met, quick_relay, carry_release, pass_macro_value,
        pressure_escape_release, control_macro_value, forced_close_shot,
    )
    cross_ready = (
        has_target
        & availability[:, INTENT_PASS]
        & (
            scene.position_team[:, 0]
            >= config.cross_min_depth_m + tactical_profile[:, _TACTIC_CROSS_DEPTH_DELTA]
        )
        & (
            jnp.abs(scene.position_team[:, 1])
            >= config.cross_min_width_m + tactical_profile[:, _TACTIC_CROSS_WIDTH_DELTA]
        )
        & target_in_service_zone
    )
    # An open-play cross is used as a launch modifier only when the PASS macro actually won the competition.
    # Otherwise the final PASS override below would overwrite a SHOT chosen at the wide box edge and a
    # forced-close SHOT.
    cross_ready = (
        cross_ready
        & (aerial_quality[target_scalar] >= 0.40)
        & scene.possessor
        & ((~shot_ready) | (macro_available & (macro_intent == INTENT_PASS)))
    )
    restart_corner = (
        scene.restart_taker & (restart_kind == RK_CORNER) & availability[:, INTENT_PASS]
    )
    cross_ready = cross_ready | (
        restart_corner & (
            (~has_target)
            | (target_in_service_zone & (
                (aerial_quality[target_scalar] >= 0.40)
                | corner_contested_route[target_scalar]
            ))
        )
    )
    clearance_ready = (
        pass_actor_mask
        & availability[:, INTENT_SHOOT]
        & pressure
        & (scene.position_team[:, 0] <= config.clearance_depth_m)
    )
    if config.clearance_requires_release_contest:
        controlled_open_play = (
            scene.possessor & (possession_episode_ticks > 0)
            & scene.ball_live & (~is_goalkeeper) & (~goalkeeper_holding)
            & (restart_kind == 0)
        )
        clearance_ready = clearance_ready & (~(controlled_open_play & release_contest_clear))
    if config.clearance_respects_safe_pass:
        safe_possession_pass = (
            scene.possessor & (possession_episode_ticks > 0)
            & (~goalkeeper_holding) & (restart_kind == 0)
            & has_target & pass_release_ready
            & (target_completion >= config.pass_completion_threshold)
            & macro_available & (macro_intent == INTENT_PASS)
        )
        clearance_ready = clearance_ready & (~safe_possession_pass)
    aerial_clearance_ready = (
        (~jnp.any(scene.possessor))
        & (ball_height >= config.aerial_intercept_height_m)
        & (features.ball_distance_squared <= jnp.float32(config.receive_distance_m**2))
        & availability[:, INTENT_SHOOT]
        & (
            pressure
            | (
                (scene.position_team[:, 0] <= -config.field_half_length_m + config.penalty_area_length_m)
                & (scene.ball_velocity_team[:, 0] < 0.0)
            )
        )
        & (scene.position_team[:, 0] <= config.clearance_depth_m)
    )
    clearance_ready = clearance_ready | aerial_clearance_ready
    control_ready = availability[:, INTENT_CONTROL]
    challenge_favourability = _challenge_success_favourability(
        scene,
        features,
        pass_actor,
        ball_control,
        max_speed,
        contact_physics,
        config,
    )
    pressure_actor_mask = (
        scene.ball_live
        & scene.possessor[pass_actor]
        & scene.opponent[observer_index, pass_actor]
        & (pressure_owner == pass_actor)
        & (pressure_actor == observer_index)
    )
    pressure_fraction = jnp.clip(
        pressure_seconds / jnp.float32(contest_physics.sustained_pressure_full_effect_s),
        0.0,
        1.0,
    )
    pressure_logit_bonus = jnp.where(
        pressure_actor_mask,
        pressure_fraction
        * jnp.float32(contest_physics.sustained_pressure_max_clean_win_logit_bonus),
        0.0,
    )
    # The contest kernel adds this bonus to clean-win log odds. Convert it to
    # the equivalent geometry score only for the existing challenge gate.
    if contest_physics.tackle_success_context_logit_limit > 0.0:
        challenge_favourability = challenge_favourability + (
            pressure_logit_bonus
            / jnp.float32(2.0 * contest_physics.tackle_success_context_logit_limit)
        )
    carrier_position_for_challenge = (
        scene.position_team + scene.relative_position[observer_index, pass_actor]
    )
    own_goal_for_challenge = jnp.stack(
        (
            -jnp.full(count, config.field_half_length_m, dtype=jnp.float32),
            jnp.zeros(count, dtype=jnp.float32),
        ),
        axis=-1,
    )
    carrier_goal_distance = jnp.sqrt(
        jnp.sum((carrier_position_for_challenge - own_goal_for_challenge) ** 2, axis=-1)
        + jnp.float32(1.0e-6)
    )
    challenge_position_ready = (
        challenge_favourability
        >= jnp.asarray(config.challenge_success_favourability_floor, jnp.float32)
    ) | (
        carrier_goal_distance
        <= jnp.asarray(config.challenge_emergency_goal_distance_m, jnp.float32)
    )
    challenge_ready = (
        availability[:, INTENT_CHALLENGE]
        & (features.ball_distance_squared <= config.challenge_distance_m**2)
        & challenge_position_ready
    )
    if config.challenge_turnover_grace_ticks > 0:
        just_lost = (
            (scene.team_id == possession_previous_team)
            & (possession_episode_ticks < jnp.int32(config.challenge_turnover_grace_ticks))
            & (carrier_goal_distance
               > jnp.asarray(config.challenge_emergency_goal_distance_m, jnp.float32))
        )
        challenge_ready = challenge_ready & (~just_lost)
    if config.challenge_stochastic:
        # Always committing within range would make fouls independent of context. A Bernoulli draw adjusted by
        # observed context expresses both cadence and foul avoidance.
        challenge_key = event_random_key(policy_key, RandomEvent.POLICY_CHALLENGE)
        challenge_probability = _challenge_attempt_probability(
            scene,
            features,
            nearest_opponent_relative,
            config,
        )
        if yellow_cards is not None and config.booked_challenge_probability_scale < 1.0:
            challenge_probability = jnp.where(
                yellow_cards > 0,
                challenge_probability * jnp.float32(config.booked_challenge_probability_scale),
                challenge_probability,
            )
        challenge_ready = challenge_ready & (
            jax.random.uniform(challenge_key, (count,)) < challenge_probability
        )

    # Fix the priority of the restart taker and the ball owner with a scalar select chain.
    intent = jnp.full((count,), INTENT_MOVE, dtype=jnp.int32)
    intent = jnp.where(control_ready, INTENT_CONTROL, intent)
    intent = jnp.where(pass_ready, INTENT_PASS, intent)
    intent = jnp.where(shot_ready, INTENT_SHOOT, intent)
    intent = jnp.where(
        scene.possessor & macro_available,
        macro_intent,
        intent,
    )
    intent = jnp.where(cross_ready, INTENT_PASS, intent)
    intent = jnp.where(clearance_ready, INTENT_SHOOT, intent)
    intent = jnp.where(challenge_ready, INTENT_CHALLENGE, intent)
    restart_contact = scene.restart_taker & (
        availability[:, INTENT_PASS] | availability[:, INTENT_SHOOT]
    )
    restart_shoot = restart_contact & (
        (restart_kind == RK_PENALTY)
        | ((restart_kind == RK_KICKOFF) & (~has_target))
        | ((restart_kind == RK_FREEKICK) & (~restart_indirect) & shot_ready)
    )
    restart_intent = jnp.where(restart_shoot, INTENT_SHOOT, INTENT_PASS)
    intent = jnp.where(restart_contact, restart_intent, intent)
    intent = jnp.where(goalkeeper_claim, INTENT_CONTROL, intent)
    held_intent = jnp.where(goalkeeper_safe_distribution, INTENT_PASS, INTENT_SHOOT)
    goalkeeper_hold_under_pressure = jnp.zeros((count,), dtype=jnp.bool_)
    if config.goalkeeper_hold_pressure_distance_m > 0.0:
        # A release next to an opponent is touched straight back. While the ball is
        # held it is dead, so keep holding until the opponent leaves or time runs low.
        hold_under_pressure = (
            (
                features.nearest_opponent_distance_squared
                <= jnp.float32(config.goalkeeper_hold_pressure_distance_m) ** 2
            )
            & (
                jnp.asarray(possession_control_ticks, jnp.int32)
                < jnp.int32(config.goalkeeper_hold_max_control_ticks)
            )
        )
        held_intent = jnp.where(hold_under_pressure, INTENT_MOVE, held_intent)
        goalkeeper_hold_under_pressure = goalkeeper_holding & hold_under_pressure
    intent = jnp.where(goalkeeper_holding, held_intent, intent)
    goalkeeper_standing_wait = jnp.zeros((count,), dtype=jnp.bool_)
    if config.goalkeeper_carrier_hand_challenge_enabled:
        keeper_to_carrier = scene.relative_position[observer_index, pass_actor]
        keeper_closing_speed = jnp.maximum(
            -jnp.sum(
                scene.relative_velocity[observer_index, pass_actor]
                * _unit(keeper_to_carrier),
                axis=-1,
            ),
            0.0,
        )
        keeper_approach_risk = jnp.clip(keeper_closing_speed / 6.0, 0.0, 1.0)
        keeper_safe_approach = (
            keeper_approach_risk
            <= jnp.asarray(config.goalkeeper_carrier_foul_avoidance_threshold, jnp.float32)
        ) | (
            carrier_goal_distance
            <= jnp.asarray(config.challenge_emergency_goal_distance_m, jnp.float32)
        )
        keeper_challenge_available = (
            goalkeeper_challenge_available
            if config.goalkeeper_challenge_hand_reach
            else availability[:, INTENT_CHALLENGE]
        )
        keeper_carrier_challenge = (
            is_goalkeeper
            & _plan_in_mask(
                config.goalkeeper_carrier_challenge_plan_mask, player_tactical_plan
            )
            & goalkeeper_claim_available
            & scene.possessor[pass_actor]
            & scene.opponent[observer_index, pass_actor]
            & keeper_challenge_available
            & keeper_safe_approach
        )
        intent = jnp.where(keeper_carrier_challenge, INTENT_CHALLENGE, intent)
        if config.goalkeeper_standing_challenge_horizon_s > 0.0:
            # Beyond standing reach the hand challenge is a dive: it loses more often
            # and adds dive recovery. If the gap to an approaching carrier's ball is
            # predicted to fall to standing reach within the horizon, close in now
            # and challenge from standing reach. Never wait on a ball that would
            # reach the goal line within the horizon.
            horizon = jnp.float32(config.goalkeeper_standing_challenge_horizon_s)
            standing_reach = jnp.float32(
                contact_physics.goalkeeper_standing_radius_m + config.ball_radius_m
            )
            wait_delta = scene.ball_relative_position[:, :2]
            wait_relative_velocity = scene.ball_velocity_team - scene.velocity_team
            wait_approach = jnp.float32(config.goalkeeper_standing_challenge_approach_mps)

            def predicted_gap(t):
                offset = wait_delta + t[:, None] * wait_relative_velocity
                return jnp.sqrt(jnp.sum(offset * offset, axis=-1) + 1.0e-6) - wait_approach * t

            wait_speed_squared = jnp.sum(wait_relative_velocity**2, axis=-1)
            closest_time = jnp.clip(
                -jnp.sum(wait_delta * wait_relative_velocity, axis=-1)
                / jnp.maximum(wait_speed_squared, jnp.float32(1.0e-6)),
                0.0,
                horizon,
            )
            reachable_standing = (
                jnp.minimum(
                    predicted_gap(closest_time),
                    predicted_gap(jnp.full((count,), horizon, jnp.float32)),
                )
                <= standing_reach
            )
            ball_line_x = (
                scene.ball_position_team[:, 0] + horizon * scene.ball_velocity_team[:, 0]
            )
            ball_stays_in_play = ball_line_x > -jnp.float32(
                config.field_half_length_m - 0.5
            )
            goalkeeper_standing_wait = (
                keeper_carrier_challenge
                & (features.ball_distance_squared > standing_reach**2)
                & reachable_standing
                & ball_stays_in_play
            )
            intent = jnp.where(goalkeeper_standing_wait, INTENT_MOVE, intent)
    intent = jnp.where(scene.valid, intent, INTENT_MOVE)

    ball_direction = _unit(scene.ball_relative_position)
    ball_position = scene.ball_position_team
    ball_velocity = scene.ball_velocity_team
    near_x_boundary = (
        jnp.abs(ball_position[:, 0])
        >= config.field_half_length_m - config.boundary_control_margin_m
    )
    near_y_boundary = (
        jnp.abs(ball_position[:, 1])
        >= config.field_half_width_m - config.boundary_control_margin_m
    )
    outward_x = near_x_boundary & (ball_position[:, 0] * ball_velocity[:, 0] > 0.0)
    outward_y = near_y_boundary & (ball_position[:, 1] * ball_velocity[:, 1] > 0.0)
    boundary_control = outward_x | outward_y
    boundary_control_direction = _unit(
        jnp.stack(
            (
                jnp.where(outward_x, -jnp.sign(ball_position[:, 0]), 0.0),
                jnp.where(outward_y, -jnp.sign(ball_position[:, 1]), 0.0),
            ),
            axis=-1,
        )
    )
    field_scale = jnp.asarray(
        (config.field_half_length_m / 52.5, config.field_half_width_m / 34.0),
        dtype=jnp.float32,
    )
    one_m_x_limit = _interior_limit_m(config.field_half_length_m, 1.0)
    one_m_y_limit = _interior_limit_m(config.field_half_width_m, 1.0)
    support_x_limit = _interior_limit_m(config.field_half_length_m, 8.0)
    defensive_anchor = formation_anchor * field_scale
    lateral_anchor = defensive_anchor[:, 1]
    # +1 when the lateral side of the player's own anchor matches the ball's, -1 when opposite. Two players on
    # the same line have different anchor y, so their coefficients diverge.
    width_reference = jnp.maximum(jnp.float32(config.field_half_width_m), 1.0)
    anchor_side = jnp.tanh(lateral_anchor / width_reference)
    ball_side = jnp.tanh(scene.ball_position_team[:, 1] / width_reference)
    side_gain = (
        1.0
        + jnp.asarray(config.ball_side_follow_asymmetry, jnp.float32)
        * anchor_side
        * ball_side
    )
    defending_anchor = jnp.stack(
        (
            tactical_profile[:, _TACTIC_DEFEND_DEPTH_SCALE] * defensive_anchor[:, 0]
            + jnp.float32(config.defend_ball_follow_x) * scene.ball_position_team[:, 0],
            jnp.float32(config.defend_width_scale)
            * tactical_profile[:, _TACTIC_DEFEND_WIDTH]
            * lateral_anchor
            + jnp.float32(config.defend_ball_follow_y)
            * side_gain
            * scene.ball_position_team[:, 1],
        ),
        axis=-1,
    )
    # The closer the ball is to the own goal, the more the anchors contract around it. Spacing shrinks while the
    # relative order is kept, so players do not overlap at one point. A single lerp adds no pairwise work.
    own_goal_offset = jnp.stack(
        (
            scene.ball_position_team[:, 0] + jnp.float32(config.field_half_length_m),
            scene.ball_position_team[:, 1],
        ),
        axis=-1,
    )
    ball_goal_distance = jnp.sqrt(
        jnp.sum(own_goal_offset * own_goal_offset, axis=-1) + 1.0e-6
    )
    threat = jnp.clip(
        1.0
        - ball_goal_distance
        / jnp.maximum(jnp.float32(config.box_threat_distance_m), 1.0e-3),
        0.0,
        1.0,
    )
    compression = 1.0 - threat * (
        1.0 - jnp.asarray(config.box_collapse_compression, jnp.float32)
    )
    defending_anchor = scene.ball_position_team + compression[:, None] * (
        defending_anchor - scene.ball_position_team
    )
    # The number of rearmost defenders differs by formation, but the minimum box-defence duty must not. Pick the
    # outfield line whose x-depth rank in each team's formation anchors is below 5; under own-box threat these
    # players hold between their lateral lane and the ball-side shift instead of all collapsing onto the
    # carrier. Lines at equal depth hold together to keep left/right symmetry, and the same rank rule applies to
    # every formation instead of per-formation handicaps.
    box_outfield = scene.valid & (~is_goalkeeper)
    deeper_teammate = (
        same_team
        & box_outfield[None, :]
        & (formation_anchor[None, :, 0] < formation_anchor[:, None, 0])
    )
    defensive_depth_rank = jnp.sum(deeper_teammate, axis=-1)
    box_guard = box_outfield & (defensive_depth_rank < 5) & (threat > 0.0)
    box_lane_y = jnp.float32(0.72) * defending_anchor[:, 1] + jnp.float32(
        0.28
    ) * jnp.clip(
        scene.ball_position_team[:, 1],
        -jnp.float32(0.5 * config.penalty_area_half_width_m),
        jnp.float32(0.5 * config.penalty_area_half_width_m),
    )
    box_goal_side_x = jnp.minimum(
        defending_anchor[:, 0], scene.ball_position_team[:, 0] - jnp.float32(2.0)
    )
    box_guard_target = jnp.stack((box_goal_side_x, box_lane_y), axis=-1)
    defending_anchor = jnp.where(
        box_guard[:, None],
        defending_anchor
        + (threat * jnp.asarray(config.box_lane_guard_strength, jnp.float32))[:, None]
        * (box_guard_target - defending_anchor),
        defending_anchor,
    )
    defending_anchor = jnp.clip(
        defending_anchor,
        jnp.asarray((-one_m_x_limit, -one_m_y_limit), jnp.float32),
        jnp.asarray((one_m_x_limit, one_m_y_limit), jnp.float32),
    )
    # In the team frame the own goal is always at (-half_length, 0). Moving to a bounded depth on the ball-goal
    # segment narrows the angle of a wide attack. Only the observed ball position is reused, with no pairwise
    # geometry or sqrt.
    goalkeeper_position_speed_squared = jnp.sum(
        scene.ball_velocity_team * scene.ball_velocity_team, axis=-1
    )
    goalkeeper_position_lead = (
        goalkeeper_position_speed_squared
        <= jnp.float32(config.goalkeeper_intercept_max_ball_speed_mps**2)
    ).astype(jnp.float32) * jnp.asarray(
        config.goalkeeper_position_ball_lead_s, jnp.float32
    )
    goalkeeper_reference_ball = (
        scene.ball_position_team
        + goalkeeper_position_lead[:, None] * scene.ball_velocity_team
    )
    ball_from_goal = jnp.maximum(
        goalkeeper_reference_ball[:, 0] + config.field_half_length_m,
        jnp.float32(1.0),
    )
    goalkeeper_depth_capacity = 2.0 * config.field_half_length_m
    goalkeeper_max_depth = min(_GOALKEEPER_MAX_DEPTH_M, goalkeeper_depth_capacity)
    goalkeeper_min_depth = min(_GOALKEEPER_MIN_DEPTH_M, goalkeeper_max_depth)
    goalkeeper_depth = jnp.clip(
        jnp.float32(0.12) * ball_from_goal,
        goalkeeper_min_depth,
        goalkeeper_max_depth,
    )
    balance_plan = player_tactical_plan == int(RuleTacticalPlan.BALANCE)
    balance_carrier_defense = (
        balance_plan
        & scene.ball_live
        & scene.possessor[pass_actor]
        & scene.opponent[indices, pass_actor]
        & (possession_episode_ticks >= jnp.int32(config.balance_carrier_min_episode_ticks))
        & (carrier_goal_distance <= jnp.float32(config.balance_carrier_defense_distance_m))
        & (jnp.abs(carrier_position_for_challenge[:, 1])
           <= jnp.float32(0.5 * config.goal_width_m + 1.5))
        & (ball_height <= jnp.float32(config.aerial_intercept_height_m))
    )
    goal_line_guard_depth = jnp.where(
        balance_plan,
        jnp.maximum(
            jnp.float32(config.goalkeeper_goal_line_guard_depth_m),
            jnp.float32(config.balance_goalkeeper_goal_line_guard_depth_m),
        ),
        jnp.float32(config.goalkeeper_goal_line_guard_depth_m),
    )
    if (config.goalkeeper_goal_line_guard_depth_m > 0.0
            or config.balance_goalkeeper_goal_line_guard_depth_m > 0.0):
        guard = (
            scene.ball_live
            & (goal_line_guard_depth > 0.0)
            & (scene.ball_position_team[:, 0] + config.field_half_length_m <= 12.0)
            & (jnp.abs(scene.ball_position_team[:, 1])
               <= jnp.float32(0.5 * config.goal_width_m + 3.0))
        )
        goalkeeper_depth = jnp.where(
            guard,
            goal_line_guard_depth,
            goalkeeper_depth,
        )
    if config.goalkeeper_byline_guard_distance_m > 0.0:
        # The fixed 3 m minimum depth leaves an open corridor along the goal line.
        # A ball close to the line is guarded from (almost) on the line instead.
        ball_to_line = scene.ball_position_team[:, 0] + config.field_half_length_m
        byline_guard = (
            scene.ball_live
            & _plan_in_mask(config.solo_defense_plan_mask, player_tactical_plan)
            & (ball_to_line <= jnp.float32(config.goalkeeper_byline_guard_distance_m))
            & (jnp.abs(scene.ball_position_team[:, 1])
               <= jnp.float32(config.penalty_area_half_width_m))
            & (jnp.abs(scene.ball_position_team[:, 1])
               >= jnp.float32(config.goalkeeper_byline_guard_min_abs_y_m))
            & (ball_height <= jnp.float32(config.aerial_intercept_height_m))
        )
        byline_depth = jnp.clip(
            jnp.float32(0.3) * ball_to_line,
            jnp.float32(config.goalkeeper_byline_guard_min_depth_m),
            goalkeeper_depth,
        )
        goalkeeper_depth = jnp.where(byline_guard, byline_depth, goalkeeper_depth)
    goalkeeper_lateral_limit = jnp.maximum(
        jnp.float32(0.5 * config.goal_width_m - _GOALKEEPER_POST_MARGIN_M),
        jnp.float32(0.0),
    )
    if config.balance_goalkeeper_wide_carrier_distance_m > 0.0:
        wide_carrier = (
            balance_plan
            & scene.ball_live
            & scene.possessor[pass_actor]
            & scene.opponent[indices, pass_actor]
            & (ball_height <= jnp.float32(config.aerial_intercept_height_m))
            & (carrier_goal_distance
               <= jnp.float32(config.balance_goalkeeper_wide_carrier_distance_m))
            & (jnp.abs(carrier_position_for_challenge[:, 1])
               >= jnp.float32(0.5 * config.goal_width_m + 1.0))
        )
        goalkeeper_lateral_limit = jnp.where(
            wide_carrier,
            jnp.maximum(
                goalkeeper_lateral_limit,
                jnp.float32(config.balance_goalkeeper_wide_lateral_limit_m),
            ),
            goalkeeper_lateral_limit,
        )
    goalkeeper_anchor = jnp.stack(
        (
            -config.field_half_length_m + goalkeeper_depth,
            jnp.clip(
                goalkeeper_reference_ball[:, 1] * goalkeeper_depth / ball_from_goal,
                -goalkeeper_lateral_limit,
                goalkeeper_lateral_limit,
            ),
        ),
        axis=-1,
    )
    if config.balance_carrier_goalkeeper_distance_m > 0.0:
        close_carrier = balance_carrier_defense & (
            carrier_goal_distance
            <= jnp.float32(config.balance_carrier_goalkeeper_distance_m)
        )
        carrier_keeper_target = jnp.stack(
            (
                jnp.full(
                    (count,),
                    -config.field_half_length_m + config.balance_carrier_goalkeeper_depth_m,
                    dtype=jnp.float32,
                ),
                jnp.clip(
                    carrier_position_for_challenge[:, 1],
                    -goalkeeper_lateral_limit,
                    goalkeeper_lateral_limit,
                ),
            ),
            axis=-1,
        )
        goalkeeper_anchor = jnp.where(
            close_carrier[:, None], carrier_keeper_target, goalkeeper_anchor
        )
    outfield = scene.valid & (~is_goalkeeper)
    outfield_teammate = same_team & outfield[None, :]
    # For a ground ball, head to the intercept point on its rolling path, not its current position. A receiver
    # ahead of the ball becomes the chaser; a player chasing from behind the ball is pushed down the order.
    aerial_ball = ball_height >= jnp.asarray(
        config.aerial_intercept_height_m, jnp.float32
    )
    ground_intercept_time, ground_intercept_point = _ground_path_intercept(
        scene.ball_position_team,
        scene.ball_velocity_team,
        scene.position_team,
        max_speed,
        config,
    )
    chase_time_squared = jnp.where(
        aerial_ball,
        aerial_intercept_time * aerial_intercept_time,
        ground_intercept_time * ground_intercept_time,
    )
    ball_chase_target_team = jnp.where(
        aerial_ball, ball_chase_target_team, ground_intercept_point
    )
    valid_last_actor = (last_contact_actor >= 0) & (last_contact_actor < count)
    safe_last_actor = jnp.clip(last_contact_actor, 0, count - 1)
    own_pass_in_flight = _own_pass_flight(
        scene,
        possession_previous_team,
        last_contact_actor,
        last_contact_intent,
        last_contact_kick_applied,
    )
    alternate_chaser = outfield_teammate & (indices[None, :] != safe_last_actor)
    has_alternate_chaser = jnp.any(alternate_chaser, axis=-1)
    chaser_candidate = jnp.where(
        (own_pass_in_flight & has_alternate_chaser)[:, None],
        alternate_chaser,
        outfield_teammate,
    )
    chase_selection = chase_time_squared
    cover_selection = features.ball_distance_squared
    if config.role_selection_lead_s is not None:
        # Pick the chaser and the cover by where players will be after this lead time (own velocity
        # and ball velocity), not where they are now: the one already running in keeps the job, and
        # two defenders at similar distance do not swap it every few frames.
        lead = jnp.float32(config.role_selection_lead_s)
        ball_now = jnp.sqrt(features.ball_distance_squared + 1.0e-6)
        ahead = (scene.ball_position_team + lead * scene.ball_velocity_team) - (
            scene.position_team + lead * scene.velocity_team)
        ball_ahead_squared = jnp.sum(ahead * ahead, axis=-1)
        gain_time = (jnp.sqrt(ball_ahead_squared + 1.0e-6) - ball_now) / jnp.maximum(max_speed, 1.0e-3)
        chase_time = jnp.maximum(jnp.sqrt(chase_time_squared) + gain_time, 0.0)
        chase_selection = chase_time * chase_time
        cover_selection = ball_ahead_squared
    chaser = jnp.argmin(
        jnp.where(
            chaser_candidate,
            chase_selection[None, :],
            jnp.inf,
        ),
        axis=-1,
    )
    has_outfield = jnp.any(outfield_teammate, axis=-1)
    chaser = jnp.where(has_outfield, chaser, jnp.arange(count, dtype=jnp.int32))
    is_chaser = jnp.arange(count, dtype=jnp.int32) == chaser
    cover_candidates = outfield_teammate & (indices[None, :] != chaser[:, None])
    cover = jnp.argmin(
        jnp.where(
            cover_candidates,
            cover_selection[None, :],
            jnp.inf,
        ),
        axis=-1,
    )
    has_cover = jnp.any(cover_candidates, axis=-1)
    is_cover = has_cover & (indices == cover)
    # Possession as the movement roles see it. Between a dribbler's touches nobody possesses the
    # ball (the env flag changes ~55 times per live minute); with possession_dribble_hold_m the
    # last toucher keeps it while the ball stays that close to him, so team shapes, jockeys and
    # markers do not flip back and forth every few frames. The chaser rule keeps the raw loose
    # ball, so the dribbler still runs onto his touch.
    move_actor = pass_actor
    team_possessor = scene.possessor
    if config.possession_dribble_hold_m is not None:
        dribble_hold = (
            jnp.any(scene.ball_live) & (~jnp.any(scene.possessor)) & (restart_kind == 0)
            & valid_last_actor
            & (scene.team_id[safe_last_actor] == possession_previous_team)
            & (features.ball_distance_squared[safe_last_actor]
               <= jnp.float32(config.possession_dribble_hold_m) ** 2)
        )
        team_possessor = scene.possessor | (dribble_hold & (indices == safe_last_actor))
        move_actor = jnp.where(dribble_hold, safe_last_actor, pass_actor).astype(jnp.int32)
        carrier_position_for_challenge = (
            scene.position_team + scene.relative_position[observer_index, move_actor]
        )
    own_possession = jnp.any(same_team & team_possessor[None, :], axis=-1)
    attacking_shape = _attack_shape_phase(
        scene, own_possession, own_pass_in_flight, restart_kind, config
    )
    if config.attack_shape_on_loose_last_touch:
        loose_live = scene.ball_live & (~jnp.any(scene.possessor)) & (restart_kind == 0)
        last_touch_own = valid_last_actor & (scene.team_id == scene.team_id[safe_last_actor])
        attacking_shape = attacking_shape | (loose_live & last_touch_own)
    opponent_possession = jnp.any(scene.opponent & team_possessor[None, :], axis=-1)
    own_goalkeeper_recovering = jnp.any(
        same_team & is_goalkeeper[None, :] & (~scene.contact_ready[None, :]),
        axis=-1,
    )
    goalkeeper_recovery_loose_ball = (
        scene.ball_live
        & (~jnp.any(scene.possessor))
        & own_goalkeeper_recovering
        & (threat > 0.0)
    )
    defensive_box_phase = opponent_possession | goalkeeper_recovery_loose_ball
    wingback_advance = _topology_wingback_advance(
        role,
        same_team,
        lateral_anchor,
        scene.ball_position_team[:, 1],
        config,
    )
    support_anchor = jnp.stack(
        (
            jnp.clip(
                tactical_profile[:, _TACTIC_ATTACK_DEPTH_SCALE] * defensive_anchor[:, 0]
                + jnp.float32(config.attack_ball_follow_x)
                * scene.ball_position_team[:, 0]
                - lead_protection
                * jnp.asarray(
                    config.lead_protection_attack_depth_retreat_m, jnp.float32
                )
                + jnp.where(
                    role == ROLE_FULL_BACK,
                    tactical_profile[:, _TACTIC_FULLBACK_ADVANCE],
                    0.0,
                )
                + wingback_advance,
                -support_x_limit,
                support_x_limit,
            ),
            jnp.float32(config.attack_width_scale)
            * tactical_profile[:, _TACTIC_ATTACK_WIDTH]
            * defensive_anchor[:, 1]
            + jnp.float32(config.attack_ball_follow_y)
            * side_gain
            * scene.ball_position_team[:, 1],
        ),
        axis=-1,
    )
    support_anchor = support_anchor + _specialist_support_offset(
        role,
        lateral_anchor,
        scene.ball_position_team[:, 1],
        player_tactical_plan,
        config.plan_close_support,
    )
    support_anchor = _compress_longitudinal_team_shape(
        support_anchor,
        same_team,
        outfield,
        jnp.asarray(config.attack_longitudinal_compression, jnp.float32),
    )
    defending_anchor = defending_anchor.at[:, 0].add(
        jnp.where(
            outfield,
            # GEGENPRESSING's 2 m line shift, given to each plan by its intensity.
            _TACTIC_DEFENSIVE_LINE_SHIFT[int(RuleTacticalPlan.GEGENPRESSING)]
            * jnp.asarray(config.plan_press_intensity, jnp.float32)[player_tactical_plan],
            0.0,
        )
    )
    defending_anchor = _compress_longitudinal_team_shape(
        defending_anchor,
        same_team,
        outfield,
        jnp.asarray(config.defend_longitudinal_compression, jnp.float32),
    )
    final_third_target, final_third_active = _final_third_shape_target(
        scene,
        role,
        support_anchor,
        is_goalkeeper,
        attacking_shape,
        config,
    )
    support_anchor = jnp.where(
        final_third_active[:, None], final_third_target, support_anchor
    )
    # Tiki-Taka midfielders arrive behind the front line as the ball enters
    # the final third, keeping a short forward service available near the box.
    ball_x = scene.ball_position_team[:, 0]
    arrival_phase = jnp.clip((ball_x - 10.0) / 12.0, 0.0, 1.0) * jnp.clip(
        (42.0 - ball_x) / 12.0, 0.0, 1.0
    )
    arrival_role = jnp.where(
        role == ROLE_CENTRE_MIDFIELDER, 4.0,
        jnp.where(role == ROLE_WIDE_MIDFIELDER, 2.0, 0.0),
    )
    tiki_arrival = (
        (player_tactical_plan == int(RuleTacticalPlan.TIKI_TAKA))
        & attacking_shape & scene.ball_live & (arrival_role > 0.0)
    )
    onside_x = _onside_limit_x(scene) - jnp.float32(config.offside_shoulder_margin_m)
    arrival_x = jnp.minimum(
        support_anchor[:, 0] + arrival_phase * arrival_role,
        jnp.maximum(onside_x, 0.0),
    )
    support_anchor = support_anchor.at[:, 0].set(jnp.where(
        tiki_arrival, arrival_x, support_anchor[:, 0]
    ))
    # Keep the near-side width while one weak-side attacker reaches the box.
    has_wide_forward = jnp.any(
        same_team & (role[None, :] == ROLE_WIDE_FORWARD), axis=-1
    )
    weak_side_role = jnp.where(
        has_wide_forward,
        role == ROLE_WIDE_FORWARD,
        role == ROLE_WIDE_MIDFIELDER,
    )
    # Against a compact press, one far-side attacker offers an onside outlet
    # beyond the press while the midfield short passing options stay in place.
    compact_pressers = jnp.sum(
        scene.opponent[pass_actor]
        & (scene.distance_squared[pass_actor] <= jnp.float32(12.0**2)),
        dtype=jnp.int32,
    )
    tiki_press_runner = (
        (player_tactical_plan == int(RuleTacticalPlan.TIKI_TAKA))
        & own_possession & attacking_shape & scene.ball_live
        & (compact_pressers >= 2)
        & (ball_x >= -5.0) & (ball_x <= 22.0)
        & (jnp.abs(scene.ball_position_team[:, 1]) >= 8.0)
        & (lateral_anchor * scene.ball_position_team[:, 1] < 0.0)
        & weak_side_role
    )
    tiki_press_runner_target = jnp.stack((
        jnp.minimum(
            jnp.maximum(support_anchor[:, 0], ball_x + 14.0),
            jnp.maximum(onside_x, 0.0),
        ),
        jnp.sign(lateral_anchor) * jnp.minimum(
            jnp.abs(support_anchor[:, 1]),
            jnp.float32(0.65 * config.penalty_area_half_width_m),
        ),
    ), axis=-1)
    support_anchor = jnp.where(
        tiki_press_runner[:, None], tiki_press_runner_target, support_anchor
    )
    weak_side_run = (
        (player_tactical_plan == int(RuleTacticalPlan.POSSESSION))
        & attacking_shape & scene.ball_live
        & (ball_x >= 18.0) & (ball_x <= 40.0)
        & (jnp.abs(scene.ball_position_team[:, 1]) >= 10.0)
        & (lateral_anchor * scene.ball_position_team[:, 1] < 0.0)
        & weak_side_role
    )
    weak_side_x = jnp.minimum(
        jnp.maximum(support_anchor[:, 0], ball_x + 10.0),
        jnp.maximum(onside_x, 0.0),
    )
    weak_side_y = jnp.sign(lateral_anchor) * jnp.minimum(
        jnp.abs(support_anchor[:, 1]),
        jnp.float32(0.65 * config.penalty_area_half_width_m),
    )
    support_anchor = jnp.where(
        weak_side_run[:, None],
        jnp.stack((weak_side_x, weak_side_y), axis=-1),
        support_anchor,
    )
    if config.attack_forward_line_hold_from_x_m is not None:
        # Forwards stretch the defence: they stand on the onside limit (the second-last
        # opponent or the ball) whenever the team has the ball beyond the given x.
        line_hold = (
            ((role == ROLE_CENTRE_FORWARD) | (role == ROLE_WIDE_FORWARD))
            & own_possession & attacking_shape & scene.ball_live & outfield
            & (~scene.possessor)
            & (ball_x >= jnp.float32(config.attack_forward_line_hold_from_x_m))
        )
        support_anchor = support_anchor.at[:, 0].set(jnp.where(
            line_hold,
            jnp.clip(onside_x, -support_x_limit, support_x_limit),
            support_anchor[:, 0],
        ))
    if config.attack_ball_relative_floor_m is not None:
        # Midfield and full backs move up with the ball: no deeper than ball x + role offset,
        # but never past the onside limit (a role already beyond it keeps its anchor).
        floor_fb, floor_cm, floor_wm = (jnp.float32(v) for v in config.attack_ball_relative_floor_m)
        floor_offset = jnp.where(
            role == ROLE_FULL_BACK, floor_fb,
            jnp.where(role == ROLE_CENTRE_MIDFIELDER, floor_cm,
                      jnp.where(role == ROLE_WIDE_MIDFIELDER, floor_wm, jnp.nan)))
        floor_active = (
            jnp.isfinite(floor_offset)
            & own_possession & attacking_shape & scene.ball_live & outfield
            & (~scene.possessor)
            & (ball_x >= jnp.float32(config.attack_ball_relative_from_x_m))
        )
        floored_x = jnp.minimum(
            jnp.maximum(support_anchor[:, 0], ball_x + jnp.nan_to_num(floor_offset)),
            jnp.maximum(onside_x, support_anchor[:, 0]),
        )
        support_anchor = support_anchor.at[:, 0].set(jnp.where(
            floor_active,
            jnp.clip(floored_x, -support_x_limit, support_x_limit),
            support_anchor[:, 0],
        ))
    live_target = jnp.where(attacking_shape[:, None], support_anchor, defending_anchor)
    planned_receiver = (
        own_possession
        & has_target_scalar
        & (indices == target_scalar)
        & (~scene.possessor)
        & (~prospective_offside)
    )
    receiver_run_target = (
        scene.position_team
        + jnp.asarray(config.planned_receiver_velocity_lead_s, jnp.float32)
        * scene.velocity_team
        + jnp.stack(
            (
                jnp.full(
                    count, config.planned_receiver_forward_lead_m, dtype=jnp.float32
                ),
                jnp.zeros(count, dtype=jnp.float32),
            ),
            axis=-1,
        )
    )
    receiver_run_target = jnp.stack(
        (
            jnp.clip(
                receiver_run_target[:, 0],
                -one_m_x_limit,
                one_m_x_limit,
            ),
            jnp.clip(
                receiver_run_target[:, 1],
                -one_m_y_limit,
                one_m_y_limit,
            ),
        ),
        axis=-1,
    )
    if config.offside_shoulder_enabled:
        receiver_onside_x = jnp.maximum(
            _onside_limit_x(scene) - jnp.float32(config.offside_shoulder_margin_m),
            0.0,
        )
        receiver_run_target = receiver_run_target.at[:, 0].set(
            jnp.where(
                (restart_kind == 0) & (~is_goalkeeper),
                jnp.minimum(receiver_run_target[:, 0], receiver_onside_x),
                receiver_run_target[:, 0],
            )
        )
    live_target = jnp.where(planned_receiver[:, None], receiver_run_target, live_target)
    if config.cross_box_run_enabled or config.through_run_enabled or config.line_runners > 0:
        # Off-ball attacking runs. Teammates share one team frame, so the
        # carrier row of position_team is valid for every teammate observer.
        run_carrier = scene.position_team[pass_actor]
        run_eligible = (
            own_possession & outfield & (~scene.possessor) & scene.ball_live
            & (restart_kind == 0) & (~planned_receiver) & scene.possessor[pass_actor]
        )
        run_eligible_every_plan = run_eligible
        if config.attack_style_plan_mask != 0b1111:
            run_eligible = run_eligible & (
                (jnp.int32(config.attack_style_plan_mask)
                 >> jnp.clip(player_tactical_plan, 0, 30)) & 1
            ).astype(bool)
        run_x = scene.position_team[:, 0]
        run_rank = jnp.sum(
            same_team & run_eligible[None, :] & (run_x[None, :] > run_x[:, None]),
            axis=-1,
        )
        run_onside_x = _onside_limit_x(scene) - jnp.float32(0.5)
        live_target_before_runs = live_target
        if config.cross_box_run_enabled:
            carrier_side = jnp.where(run_carrier[1] >= 0.0, 1.0, -1.0)
            cross_phase = (
                (run_carrier[0] >= jnp.float32(
                    config.cross_box_run_from_x_m if config.cross_box_run_from_x_m > 0.0
                    else max(config.cross_min_depth_m, config.cross_box_run_min_depth_m)))
                & (jnp.abs(run_carrier[1]) >= jnp.float32(config.cross_min_width_m - 1.0))
            )
            goal_x = jnp.float32(config.field_half_length_m)
            slot_x = jnp.stack((goal_x - 5.5, goal_x - 7.5, goal_x - 11.0))
            slot_y = jnp.stack((carrier_side * 2.0, -carrier_side * 3.5, -carrier_side * 1.0))
            safe_rank = jnp.clip(run_rank, 0, 2)
            box_slot = jnp.stack(
                (jnp.minimum(slot_x[safe_rank], jnp.maximum(run_onside_x, 0.0)), slot_y[safe_rank]),
                axis=-1,
            )
            cross_run_eligible = run_eligible
            if config.cross_extra_plan_mask:
                cross_run_eligible = run_eligible | (
                    run_eligible_every_plan
                    & ((jnp.int32(config.cross_extra_plan_mask)
                        >> jnp.clip(player_tactical_plan, 0, 30)) & 1).astype(bool)
                )
                run_rank = jnp.sum(
                    same_team & cross_run_eligible[None, :] & (run_x[None, :] > run_x[:, None]),
                    axis=-1,
                )
                safe_rank = jnp.clip(run_rank, 0, 2)
                box_slot = jnp.stack(
                    (jnp.minimum(slot_x[safe_rank], jnp.maximum(run_onside_x, 0.0)), slot_y[safe_rank]),
                    axis=-1,
                )
            box_runner = (
                cross_run_eligible & cross_phase
                & (run_rank < jnp.int32(min(max(config.cross_box_runners, 0), 3)))
                & (run_x >= 0.0)
            )
            live_target = jnp.where(box_runner[:, None], box_slot, live_target)
        else:
            cross_phase = jnp.bool_(False)
            box_runner = jnp.zeros((count,), bool)
        if config.central_box_runners > 0:
            # Central runs into the 6-11 m zone while the carrier is in the final third but not wide.
            ball_side = jnp.where(run_carrier[1] >= 0.0, 1.0, -1.0)
            central_x = run_x
            central_rank = jnp.sum(
                same_team & run_eligible_every_plan[None, :] & (central_x[None, :] > central_x[:, None]),
                axis=-1,
            )
            central_phase = (~cross_phase) & (
                run_carrier[0] >= jnp.float32(config.central_box_run_from_x_m)
            )
            goal_x = jnp.float32(config.field_half_length_m)
            central_slot_x = jnp.minimum(
                goal_x - jnp.float32(config.central_box_run_slot_m), jnp.maximum(run_onside_x, 0.0)
            )
            central_slot_y = jnp.where(central_rank == 0, -ball_side * 1.5, ball_side * 4.0)
            central_runner = (
                run_eligible_every_plan & central_phase & (~box_runner)
                & (central_rank < jnp.int32(config.central_box_runners)) & (run_x >= 0.0)
            )
            live_target = jnp.where(
                central_runner[:, None],
                jnp.stack((jnp.broadcast_to(central_slot_x, (count,)), central_slot_y), axis=-1),
                live_target,
            )
            box_runner = box_runner | central_runner
        if config.through_run_enabled:
            carrier_pressed = pressure[pass_actor]
            through_phase = (
                (~cross_phase) & (~carrier_pressed)
                & (run_carrier[0] >= -20.0) & (run_carrier[0] <= 35.0)
            )
            onside_now = run_x <= _onside_limit_x(scene) - jnp.float32(0.2)
            near_line = run_x >= _onside_limit_x(scene) - jnp.float32(8.0)
            through_runner = (
                run_eligible & (~box_runner) & through_phase & (run_rank == 0)
                & onside_now & near_line & (run_x > run_carrier[0])
            )
            run_y = jnp.clip(
                scene.position_team[:, 1], -config.penalty_area_half_width_m,
                config.penalty_area_half_width_m,
            )
            through_target = jnp.stack(
                (
                    jnp.minimum(
                        _onside_limit_x(scene) + jnp.float32(config.through_run_depth_m),
                        jnp.float32(config.field_half_length_m - 6.0),
                    ),
                    run_y,
                ),
                axis=-1,
            )
            live_target = jnp.where(through_runner[:, None], through_target, live_target)
        if config.line_runners > 0:
            line_runner, line_target = _line_run_targets(
                scene, config, pass_actor, run_eligible_every_plan & (~box_runner)
                & (~(through_runner if config.through_run_enabled else jnp.zeros((count,), bool))),
                player_tactical_plan, same_team,
                (features.nearest_opponent_distance_squared[pass_actor]
                 < jnp.float32(config.line_run_free_distance_m) ** 2)
                if config.line_run_free_distance_m > 0.0 else pressure[pass_actor],
            )
            live_target = jnp.where(line_runner[:, None], line_target, live_target)
            through_runner = (
                through_runner | line_runner if config.through_run_enabled else line_runner
            )
        live_target = jnp.where(scene.valid[:, None], live_target, live_target_before_runs)
    cover_distance = jnp.where(
        counterpress_active,
        jnp.asarray(config.counterpress_cover_distance_m, dtype=jnp.float32)
        * tactical_profile[:, _TACTIC_COUNTERPRESS_COVER],
        jnp.asarray(config.pressure_cover_distance_m, dtype=jnp.float32),
    )
    if config.pressure_cover_per_goal_m > 0.0:
        # Settled opponent possession: the cover drops off with the ball's distance from our goal.
        ball_goal_distance = jnp.sqrt(
            (scene.ball_position_team[:, 0] + jnp.float32(config.field_half_length_m)) ** 2
            + scene.ball_position_team[:, 1] ** 2
        )
        zone_cover = jnp.clip(
            jnp.float32(config.pressure_cover_per_goal_m) * ball_goal_distance,
            jnp.float32(config.pressure_cover_distance_m),
            jnp.float32(config.pressure_cover_max_m),
        )
        settled_press = opponent_possession & ~(
            counterpress_active
            | _fresh_receiver_pressure(
                scene, player_tactical_plan, restart_kind, possession_episode_ticks, config,
            )
        )
        cover_distance = jnp.where(settled_press, zone_cover, cover_distance)
    cover_target = scene.ball_position_team + jnp.stack(
        (-cover_distance, jnp.zeros_like(cover_distance)), axis=-1
    )
    cover_target = (
        cover_target
        + jnp.asarray(config.pressure_cover_ball_lead_s, dtype=jnp.float32)
        * scene.ball_velocity_team
    )
    cover_target = jnp.where(
        (jnp.broadcast_to(aerial_ball, (count,)) & (~jnp.any(scene.possessor)))[:, None],
        aerial_contest_target + jnp.stack((-cover_distance, jnp.zeros_like(cover_distance)), axis=-1),
        cover_target,
    )
    if (config.goalkeeper_goal_line_guard_depth_m > 0.0
            or config.balance_goalkeeper_goal_line_guard_depth_m > 0.0):
        cover_target = cover_target.at[:, 0].set(jnp.where(
            goal_line_guard_depth > 0.0,
            jnp.maximum(cover_target[:, 0],
                        -jnp.float32(config.field_half_length_m - 1.5)),
            cover_target[:, 0],
        ))
    if config.balance_carrier_cover_enabled and config.balance_carrier_defense_distance_m > 0.0:
        carrier_goalward = _unit(
            own_goal_for_challenge - carrier_position_for_challenge
        )
        cover_gap = jnp.clip(
            jnp.float32(0.35) * carrier_goal_distance,
            jnp.float32(1.1),
            jnp.float32(2.0),
        )
        carrier_cover_target = (
            carrier_position_for_challenge + cover_gap[:, None] * carrier_goalward
        )
        carrier_cover_target = carrier_cover_target.at[:, 0].set(jnp.maximum(
            carrier_cover_target[:, 0],
            -jnp.float32(config.field_half_length_m - 0.8),
        ))
        if config.balance_carrier_cover_ramp_m > 0.0:
            cover_phase = jnp.clip(
                (jnp.float32(config.balance_carrier_defense_distance_m) - carrier_goal_distance)
                / jnp.float32(config.balance_carrier_cover_ramp_m),
                0.0,
                1.0,
            )
        else:
            cover_phase = jnp.ones_like(carrier_goal_distance)
        cover_blend = (
            jnp.float32(config.balance_carrier_cover_blend) * cover_phase
        )
        cover_target = jnp.where(
            balance_carrier_defense[:, None],
            cover_target + cover_blend[:, None] * (carrier_cover_target - cover_target),
            cover_target,
        )
    if config.balance_wide_cover_distance_m > 0.0:
        wide_cover_active = (
            balance_plan
            & scene.ball_live
            & opponent_possession
            & (possession_episode_ticks >= jnp.int32(5))
            & (carrier_goal_distance
               <= jnp.float32(config.balance_wide_cover_distance_m))
            & (jnp.abs(carrier_position_for_challenge[:, 1])
               >= jnp.float32(0.5 * config.goal_width_m + 1.0))
            & (scene.ball_velocity_team[:, 0] <= -jnp.float32(0.75))
            & (-jnp.sign(carrier_position_for_challenge[:, 1])
               * scene.ball_velocity_team[:, 1] >= jnp.float32(1.5))
            & (ball_height <= jnp.float32(config.aerial_intercept_height_m))
        )
        wide_cover_y = jnp.sign(carrier_position_for_challenge[:, 1]) * jnp.clip(
            jnp.abs(carrier_position_for_challenge[:, 1]) - jnp.float32(3.5),
            jnp.float32(0.5 * config.goal_width_m + 0.5),
            jnp.float32(7.0),
        )
        wide_cover_x = jnp.maximum(
            carrier_position_for_challenge[:, 0]
            - jnp.clip(jnp.float32(0.35) * carrier_goal_distance, 1.0, 2.5),
            -jnp.float32(config.field_half_length_m - 0.8),
        )
        wide_cover_target = jnp.stack((wide_cover_x, wide_cover_y), axis=-1)
        cover_target = jnp.where(
            wide_cover_active[:, None],
            cover_target + jnp.float32(config.balance_wide_cover_blend)
            * (wide_cover_target - cover_target),
            cover_target,
        )
    live_target = jnp.where(
        ((~own_possession) & is_cover)[:, None], cover_target, live_target
    )
    # A ball-side midfielder screens the central short-pass lane before the
    # opponent reaches the box; the other midfielders keep their shape.
    possession_lane_screen = (
        (player_tactical_plan == int(RuleTacticalPlan.POSSESSION))
        & opponent_possession & outfield
        & (~is_chaser) & (~is_cover)
        & (role == ROLE_CENTRE_MIDFIELDER)
        & (lateral_anchor * scene.ball_position_team[:, 1] > 0.0)
        & (scene.ball_position_team[:, 0] >= -25.0)
        & (scene.ball_position_team[:, 0] <= 15.0)
    )
    lane_screen_target = jnp.stack((
        scene.ball_position_team[:, 0] - 6.0,
        jnp.float32(0.55) * scene.ball_position_team[:, 1],
    ), axis=-1)
    live_target = jnp.where(
        possession_lane_screen[:, None], lane_screen_target, live_target
    )
    nearest_opponent_position = scene.position_team + nearest_opponent_relative
    nearest_opponent_velocity = (
        scene.relative_velocity[observer_index, nearest_opponent] + scene.velocity_team
    )
    # To keep several defenders from converging on the same opponent, only the closest same-team primary marker
    # is allowed per opponent chosen by an observer. This only gathers/reduces the existing [N, N] distance
    # matrix; no new geometry is built.
    distance_to_selected_opponent = scene.distance_squared[:, nearest_opponent].T
    primary_marker = jnp.argmin(
        jnp.where(
            same_team & scene.valid[None, :],
            distance_to_selected_opponent,
            jnp.inf,
        ),
        axis=-1,
    )
    is_primary_marker = indices == primary_marker
    predicted_marking_position = (
        nearest_opponent_position
        + jnp.asarray(config.marking_lead_s, jnp.float32) * nearest_opponent_velocity
    )
    marking_gap = jnp.full(count, config.marking_goal_side_m, dtype=jnp.float32)
    if config.marking_goal_side_per_ball_m > 0.0:
        opponent_ball_distance = jnp.linalg.norm(
            nearest_opponent_position - scene.ball_position_team, axis=-1
        )
        marking_gap = jnp.minimum(
            marking_gap
            + jnp.float32(config.marking_goal_side_per_ball_m) * opponent_ball_distance,
            jnp.maximum(jnp.float32(config.marking_goal_side_max_m), marking_gap),
        )
    marking_target = predicted_marking_position + jnp.stack(
        (-marking_gap, jnp.zeros(count, dtype=jnp.float32)),
        axis=-1,
    )
    marking = (
        opponent_possession
        & outfield
        & (~is_chaser)
        & (~is_cover)
        & is_primary_marker
        & (
            features.nearest_opponent_distance_squared
            <= (
                jnp.asarray(config.marking_activation_distance_m, jnp.float32)
            )
            ** 2
        )
    )
    live_target = jnp.where(marking[:, None], marking_target, live_target)
    live_target = _specialist_defensive_target(
        live_target, defending_anchor, scene.ball_position_team, role, player_tactical_plan,
        (counterpress_active | _fresh_receiver_pressure(
            scene, player_tactical_plan, restart_kind, possession_episode_ticks, config,
        )) & ~marking,
        opponent_possession & outfield & (~is_chaser) & (~is_cover),
        position=scene.position_team,
        press_intensity=config.plan_press_intensity,
    )
    # The 12 m activation gate of ordinary marking drops trailing runners too early in the own box. The computed
    # primary marker is reused to track them to the end inside the goal-mouth threat zone.
    ranked_opponent_position = nearest_opponent_position
    box_runner_marking = _box_runner_tracking_mask(
        ranked_opponent_position,
        defensive_box_phase,
        box_guard,
        is_chaser,
        is_cover,
        is_primary_marker,
        config,
    )
    own_goal_centre = jnp.stack(
        (
            -jnp.full(count, config.field_half_length_m, dtype=jnp.float32),
            jnp.zeros(count, dtype=jnp.float32),
        ),
        axis=-1,
    )
    # Goal-side is not simply team-frame -x. Applying only -x to a wide runner leaves the marker at the runner's
    # y and opens the diagonal shot lane toward the goal centre.
    box_runner_goalward = _unit(own_goal_centre - ranked_opponent_position)
    box_runner_target = ranked_opponent_position + (
        jnp.asarray(config.marking_goal_side_m, jnp.float32) * box_runner_goalward
    )
    runner_strength = jnp.asarray(config.box_runner_tracking_strength, jnp.float32)
    box_runner_target = live_target + runner_strength * (
        box_runner_target - live_target
    )
    live_target = jnp.where(box_runner_marking[:, None], box_runner_target, live_target)
    goal_side_recovering = jnp.zeros(count, dtype=jnp.bool_)
    if config.defend_goal_side_rank > 0:
        # The deepest outfield players of the formation stay nearer our goal centre
        # than the carrier. A target farther out is pulled radially toward the
        # goal centre, so each player keeps his angle (lane) and the block drops
        # behind the ball instead of holding a ball-follow depth upfield.
        # Between a dribbler's touches nobody possesses the ball; the block holds
        # while the opponent touched it last (reference: the ball), so the targets
        # do not flip back to marking every few frames.
        opponent_loose_ball = (
            scene.ball_live
            & (~jnp.any(scene.possessor))
            & (possession_previous_team >= 0)
            & (scene.team_id != possession_previous_team)
        )
        goal_side_reference = jnp.where(
            opponent_possession[:, None], carrier_position_for_challenge, scene.ball_position_team
        )
        goal_side_offset = goal_side_reference - own_goal_centre
        goal_side_distance = jnp.sqrt(
            jnp.sum(goal_side_offset * goal_side_offset, axis=-1) + 1.0e-6
        )
        goal_side_active = (
            scene.ball_live
            & (opponent_possession | opponent_loose_ball)
            & (goal_side_distance <= jnp.float32(config.defend_goal_side_distance_m))
        )
        goal_side_player = (
            goal_side_active & outfield & (~is_chaser) & (~is_cover)
            & (defensive_depth_rank < jnp.int32(config.defend_goal_side_rank))
        )
        target_from_goal = live_target - own_goal_centre
        target_goal_distance = jnp.sqrt(
            jnp.sum(target_from_goal * target_from_goal, axis=-1) + 1.0e-6
        )
        goal_side_radius = jnp.maximum(
            goal_side_distance - jnp.float32(config.defend_goal_side_margin_m),
            jnp.float32(1.0),
        )
        goal_side_target = own_goal_centre + target_from_goal * (
            jnp.minimum(goal_side_radius / target_goal_distance, 1.0)
        )[:, None]
        if config.defend_goal_side_lane_pull > 0.0:
            # Narrow the block toward the ball's angle from our goal centre (the
            # shot cone), keeping the pulled radius. Points on the pitch are in
            # front of our goal, so both angles lie in (-pi/2, pi/2).
            pulled = goal_side_target - own_goal_centre
            radius = jnp.sqrt(jnp.sum(pulled * pulled, axis=-1) + 1.0e-6)
            target_angle = jnp.arctan2(pulled[:, 1], jnp.maximum(pulled[:, 0], 1.0e-3))
            ball_angle = jnp.arctan2(
                goal_side_offset[:, 1], jnp.maximum(goal_side_offset[:, 0], 1.0e-3)
            )
            angle = target_angle + jnp.float32(config.defend_goal_side_lane_pull) * (
                ball_angle - target_angle
            )
            goal_side_target = own_goal_centre + radius[:, None] * jnp.stack(
                (jnp.cos(angle), jnp.sin(angle)), axis=-1
            )
        live_target = jnp.where(goal_side_player[:, None], goal_side_target, live_target)
        position_from_goal = scene.position_team - own_goal_centre
        goal_side_recovering = goal_side_player & (
            jnp.sum(position_from_goal * position_from_goal, axis=-1)
            > goal_side_radius * goal_side_radius
        )
        if config.defend_goal_side_mouth_count > 0:
            # The deepest goal-side players (formation depth, index breaks ties) stand
            # in the goal mouth on the ball-goal line; with two, each takes the side
            # he is already on, so they do not cross.
            mouth_key = defensive_depth_rank * count + indices
            mouth_order = jnp.sum(
                same_team & goal_side_player[None, :] & (mouth_key[None, :] < mouth_key[:, None]),
                axis=-1,
            )
            mouth_player = (
                goal_side_player
                & (mouth_order < jnp.int32(config.defend_goal_side_mouth_count))
                & (goal_side_distance <= jnp.float32(config.defend_goal_side_mouth_distance_m))
            )
            mouth_direction = goal_side_offset / goal_side_distance[:, None]
            mouth_normal = jnp.stack((-mouth_direction[:, 1], mouth_direction[:, 0]), axis=-1)
            mouth_lateral = jnp.sum(position_from_goal * mouth_normal, axis=-1)
            if config.defend_goal_side_mouth_count == 2:
                partner = same_team & mouth_player[None, :] & (indices[None, :] != indices[:, None])
                partner_lateral = jnp.sum(jnp.where(partner, mouth_lateral[None, :], 0.0), axis=-1)
                has_partner = jnp.any(partner, axis=-1)
                mouth_side = jnp.where(
                    (mouth_lateral > partner_lateral)
                    | ((mouth_lateral == partner_lateral) & (mouth_order > 0)),
                    jnp.float32(1.0), jnp.float32(-1.0),
                )
                mouth_side = jnp.where(has_partner, mouth_side, 0.0)
            else:
                mouth_side = jnp.zeros(count, jnp.float32)
            mouth_depth = jnp.minimum(
                jnp.float32(config.defend_goal_side_mouth_depth_m), 0.5 * goal_side_distance
            )
            mouth_target = (
                own_goal_centre
                + mouth_direction * mouth_depth[:, None]
                + mouth_normal * (0.5 * config.defend_goal_side_mouth_spacing_m * mouth_side)[:, None]
            )
            live_target = jnp.where(mouth_player[:, None], mouth_target, live_target)
            goal_side_recovering = goal_side_recovering | (
                mouth_player
                & (jnp.sum(position_from_goal * position_from_goal, axis=-1)
                   > (mouth_depth + 2.0) ** 2)
            )
    chase_due = is_chaser & ((~jnp.any(scene.possessor)) | opponent_possession)
    live_target = jnp.where(chase_due[:, None], ball_chase_target_team, live_target)
    if config.pass_flight_concede_margin_s is not None:
        # An opponent's ground pass the receiver wins comfortably: stand off goal-side of the
        # reception point instead of arriving on the receiver's first touch.
        opponent_pass_in_flight = (
            scene.ball_live
            & (~jnp.any(scene.possessor))
            & valid_last_actor
            & scene.valid[safe_last_actor]
            & (scene.team_id != scene.team_id[safe_last_actor])
            & (last_contact_intent == INTENT_PASS)
            & last_contact_kick_applied
            & (~aerial_ball)
        )
        opponent_outfield = scene.opponent & outfield[None, :]
        opponent_intercept_time = jnp.min(
            jnp.where(opponent_outfield, ground_intercept_time[None, :], jnp.inf), axis=-1
        )
        reception_time = jnp.clip(
            jnp.where(jnp.isfinite(opponent_intercept_time), opponent_intercept_time, 0.0),
            0.0,
            jnp.asarray(config.ground_intercept_horizon_s, jnp.float32),
        )
        reception_point = scene.ball_position_team + scene.ball_velocity_team * (
            jnp.asarray(config.ground_intercept_velocity_factor, jnp.float32)
            * reception_time
        )[:, None]
        concede_target = reception_point + jnp.float32(
            config.pass_flight_concede_standoff_m
        ) * _unit(own_goal_centre - reception_point)
        concede = (
            is_chaser
            & opponent_pass_in_flight
            & jnp.any(opponent_outfield, axis=-1)
            & (
                ground_intercept_time
                > opponent_intercept_time + jnp.float32(config.pass_flight_concede_margin_s)
            )
        )
        live_target = jnp.where(concede[:, None], concede_target, live_target)
    if config.defend_goal_side_press_standoff_m > 0.0:
        # Near our goal the presser closes the carrier from the goal side, on the
        # carrier-goal line, so he stands in the shot cone while he engages.
        press_goalward = _unit(own_goal_centre - carrier_position_for_challenge)
        press_target = carrier_position_for_challenge + jnp.float32(
            config.defend_goal_side_press_standoff_m
        ) * press_goalward
        goal_side_press = (
            is_chaser & scene.ball_live & opponent_possession & outfield
            & (carrier_goal_distance <= jnp.float32(config.defend_goal_side_distance_m))
        )
        live_target = jnp.where(goal_side_press[:, None], press_target, live_target)
    if config.press_jockey_standoff_m > 0.0:
        jockey_goalward = _unit(own_goal_centre - carrier_position_for_challenge)
        jockey_standoff = jnp.full((count,), config.press_jockey_standoff_m, jnp.float32)
        if config.press_zone_standoff_per_goal_m > 0.0:
            # Mid-block: away from our goal the chaser stands off and closes the angle instead
            # of the man, except in the team's pressing windows (counterpress, fresh receiver).
            zone_standoff = jnp.clip(
                jnp.float32(config.press_zone_standoff_per_goal_m) * carrier_goal_distance,
                jnp.float32(config.press_jockey_standoff_m),
                jnp.float32(config.press_zone_standoff_max_m),
            )
            pressing_window = counterpress_active | (
                _fresh_receiver_pressure(
                    scene, player_tactical_plan, restart_kind, possession_episode_ticks, config,
                )
                & _plan_in_mask(config.press_zone_fresh_receiver_plan_mask, player_tactical_plan)
            )
            jockey_standoff = jnp.where(pressing_window, jockey_standoff, zone_standoff)
        jockey_target = carrier_position_for_challenge + jockey_standoff[:, None] * jockey_goalward
        jockey = is_chaser & scene.ball_live & opponent_possession & outfield
        if config.defend_goal_side_press_standoff_m > 0.0:
            jockey = jockey & (~goal_side_press)
        live_target = jnp.where(jockey[:, None], jockey_target, live_target)
    # scene.challenge_ready exposes the environment's challenge recovery lock directly. Rushing the ball during
    # recovery would get CHALLENGE rejected and the pressure would vanish, so it becomes containment instead.
    retry_press = (
        opponent_possession
        & outfield
        & (~scene.challenge_ready)
        & (
            features.ball_distance_squared
            <= jnp.asarray(config.challenge_contain_distance_m, jnp.float32) ** 2
        )
    )
    contain = (
        opponent_possession
        & outfield
        & (
            (~scene.challenge_ready)
            | (availability[:, INTENT_CHALLENGE] & (~challenge_ready))
        )
        & (
            features.ball_distance_squared
            <= jnp.asarray(config.challenge_contain_distance_m, jnp.float32) ** 2
        )
    )
    carrier_position = (
        scene.position_team + scene.relative_position[observer_index, move_actor]
    )
    carrier_velocity = (
        scene.velocity_team + scene.relative_velocity[observer_index, move_actor]
    )
    contain_reference = jnp.where(
        retry_press[:, None],
        carrier_position
        + jnp.asarray(config.challenge_retry_lead_s, jnp.float32) * carrier_velocity,
        carrier_position,
    )
    # A declined or locked challenge must also guard the carrier-to-own-goal segment, not the carrier's rear x
    # axis, to actually close the wide-angle shot lane.
    contain_goalward = _unit(own_goal_centre - contain_reference)
    contain_target = contain_reference + (
        jnp.asarray(config.challenge_contain_standoff_m, jnp.float32) * contain_goalward
    )
    live_target = jnp.where(contain[:, None], contain_target, live_target)
    if config.carrier_cutoff_lead_s > 0.0 or config.byline_mouth_defender_enabled:
        cutoff_goal_vector = own_goal_centre - carrier_position
        cutoff_goal_distance = jnp.sqrt(
            jnp.sum(cutoff_goal_vector * cutoff_goal_vector, axis=-1) + 1.0e-6
        )
        carrier_threat = (
            scene.ball_live & opponent_possession
            & _plan_in_mask(config.solo_defense_plan_mask, player_tactical_plan)
            & (ball_height <= jnp.float32(config.aerial_intercept_height_m))
            & (cutoff_goal_distance <= jnp.float32(config.carrier_cutoff_goal_distance_m))
        )
    if config.carrier_cutoff_lead_s > 0.0:
        # A presser who is not goal-side cannot catch a fast dribbler from behind.
        # Run to the carrier's projected position, shifted toward our goal, so the
        # defender meets the carrier in front instead of trailing it to the line.
        defender_goal_side = scene.position_team[:, 0] < carrier_position[:, 0] - 0.5
        trailing = (
            carrier_threat & outfield & (is_chaser | is_cover | contain)
            & (~defender_goal_side)
            & (features.ball_distance_squared
               > jnp.float32(config.challenge_distance_m) ** 2)
        )
        projected_carrier = carrier_position + jnp.float32(
            config.carrier_cutoff_lead_s
        ) * carrier_velocity
        projected_goal_dir = _unit(own_goal_centre - projected_carrier)
        cutoff_target = projected_carrier + jnp.float32(1.5) * projected_goal_dir
        cutoff_target = jnp.stack(
            (
                jnp.maximum(cutoff_target[:, 0], -jnp.float32(config.field_half_length_m - 0.5)),
                cutoff_target[:, 1],
            ),
            axis=-1,
        )
        live_target = jnp.where(trailing[:, None], cutoff_target, live_target)
    if config.byline_mouth_defender_enabled:
        # Carrier in the byline channel: wide of the posts and close to our line.
        byline_channel = (
            carrier_threat
            & (carrier_position[:, 0] + config.field_half_length_m <= 12.0)
            & (jnp.abs(carrier_position[:, 1]) > jnp.float32(0.5 * config.goal_width_m))
            & (jnp.abs(carrier_position[:, 1]) <= jnp.float32(config.penalty_area_half_width_m))
        )
        mouth_point = jnp.stack(
            (
                jnp.full((count,), -config.field_half_length_m + 1.2, jnp.float32),
                -jnp.sign(carrier_position[:, 1]) * jnp.float32(0.5),
            ),
            axis=-1,
        )
        mouth_distance = jnp.sum((scene.position_team - mouth_point) ** 2, axis=-1)
        mouth_candidates = same_team & (outfield & (~is_chaser))[None, :]
        mouth_selected = jnp.argmin(
            jnp.where(mouth_candidates, mouth_distance[None, :], jnp.inf), axis=-1
        )
        mouth_assigned = byline_channel & (indices == mouth_selected)
        live_target = jnp.where(mouth_assigned[:, None], mouth_point, live_target)
    if config.rest_defense_depth_m > 0.0:
        rest_goal_distance = jnp.sqrt(
            jnp.sum((own_goal_centre - carrier_position) ** 2, axis=-1) + 1.0e-6
        )
        rest_active = (
            scene.ball_live & opponent_possession
            & (rest_goal_distance <= jnp.float32(config.rest_defense_goal_distance_m))
        )
        own_x = scene.position_team[:, 0]
        deeper_outfield = jnp.sum(
            same_team & outfield[None, :] & (own_x[None, :] < own_x[:, None]), axis=-1
        )
        rest_defender = (
            rest_active & outfield & (deeper_outfield < 2) & (~is_chaser)
            & (features.ball_distance_squared
               > jnp.float32(config.challenge_distance_m) ** 2)
        )
        rest_x = jnp.maximum(
            jnp.minimum(
                live_target[:, 0],
                carrier_position[:, 0] - jnp.float32(config.rest_defense_depth_m),
            ),
            -jnp.float32(config.field_half_length_m - 1.0),
        )
        # Stay on the carrier-goal side: pull the lateral position toward the line
        # between carrier and goal centre without abandoning the defender's lane.
        rest_lane_y = carrier_position[:, 1] * jnp.clip(
            (rest_x + config.field_half_length_m)
            / jnp.maximum(carrier_position[:, 0] + config.field_half_length_m, 1.0),
            0.0, 1.0,
        )
        rest_y = jnp.float32(0.5) * live_target[:, 1] + jnp.float32(0.5) * rest_lane_y
        live_target = jnp.where(
            rest_defender[:, None], jnp.stack((rest_x, rest_y), axis=-1), live_target
        )
    screen_depth = jnp.where(
        balance_plan,
        jnp.maximum(
            jnp.float32(config.goal_mouth_screen_depth_m),
            jnp.float32(config.balance_goal_mouth_screen_depth_m),
        ),
        jnp.float32(config.goal_mouth_screen_depth_m),
    )
    if (config.goal_mouth_screen_depth_m > 0.0
            or config.balance_goal_mouth_screen_depth_m > 0.0):
        # Assign two different non-pressing defenders after the carrier has
        # held the ball long enough since the most recent control touch.
        screen_active = (
            scene.ball_live
            & opponent_possession
            & (screen_depth > 0.0)
            & ((~balance_carrier_defense) | (not config.balance_carrier_lane_enabled))
            & (possession_control_ticks >= jnp.where(
                balance_plan,
                jnp.int32(config.balance_goal_mouth_screen_min_control_ticks),
                jnp.int32(0),
            ))
            & (scene.ball_position_team[:, 0]
               <= jnp.float32(-config.field_half_length_m + 22.0))
            & (jnp.abs(scene.ball_position_team[:, 1]) <= jnp.float32(9.0))
        )
        screen_candidates = same_team & (outfield & (~is_chaser) & (~is_cover))[None, :]
        for side in (-1.0, 1.0):
            screen_target = jnp.stack((
                jnp.full((count,), -config.field_half_length_m, jnp.float32)
                + screen_depth,
                jnp.full((count,), side * 1.8, jnp.float32),
            ), axis=-1)
            screen_distance = jnp.sum(
                (scene.position_team - screen_target) ** 2, axis=-1
            )
            selected = jnp.argmin(
                jnp.where(screen_candidates, screen_distance[None, :], jnp.inf),
                axis=-1,
            )
            assigned = screen_active & jnp.any(screen_candidates, axis=-1)
            live_target = jnp.where(
                (assigned & (indices == selected))[:, None],
                screen_target,
                live_target,
            )
            screen_candidates = screen_candidates & (indices[None, :] != selected[:, None])
    if config.shot_lane_block_distance_m > 0.0:
        # One free defender (not the presser or the cover) stands in the shot lane,
        # on the carrier-goal line a few metres goal-side of the ball.
        to_goal = jnp.stack((
            -config.field_half_length_m - carrier_position[:, 0], -carrier_position[:, 1],
        ), axis=-1)
        carrier_goal_distance = jnp.sqrt(jnp.sum(to_goal * to_goal, axis=-1) + 1.0e-6)
        block_active = (
            scene.ball_live
            & opponent_possession
            & (carrier_goal_distance <= jnp.float32(config.shot_lane_block_distance_m))
        )
        block_step = jnp.minimum(
            jnp.float32(config.shot_lane_block_offset_m), 0.5 * carrier_goal_distance
        )
        block_target = carrier_position + to_goal / carrier_goal_distance[:, None] * block_step[:, None]
        block_candidates = same_team & (outfield & (~is_chaser) & (~is_cover))[None, :]
        # [row, candidate]: team-mates share the row's team frame.
        block_distance = jnp.sum(
            (scene.position_team[None, :, :] - block_target[:, None, :]) ** 2, axis=-1
        )
        block_selected = jnp.argmin(
            jnp.where(block_candidates, block_distance, jnp.inf), axis=-1
        )
        block_assigned = block_active & jnp.any(block_candidates, axis=-1)
        live_target = jnp.where(
            (block_assigned & (indices == block_selected))[:, None], block_target, live_target
        )
    if config.balance_wide_screen_distance_m > 0.0:
        wide_screen_active = (
            balance_plan
            & scene.ball_live
            & opponent_possession
            & (possession_episode_ticks
               >= jnp.int32(config.balance_wide_screen_min_episode_ticks))
            & (carrier_goal_distance
               <= jnp.float32(config.balance_wide_screen_distance_m))
            & (jnp.abs(carrier_position[:, 1])
               >= jnp.float32(0.5 * config.goal_width_m + 1.0))
            & (ball_height <= jnp.float32(config.aerial_intercept_height_m))
        )
        if config.balance_wide_screen_min_goalward_speed_mps > 0.0:
            wide_screen_active = wide_screen_active & (
                scene.ball_velocity_team[:, 0]
                <= -jnp.float32(config.balance_wide_screen_min_goalward_speed_mps)
            )
        if config.balance_wide_screen_min_inward_speed_mps > 0.0:
            wide_screen_active = wide_screen_active & (
                -jnp.sign(carrier_position[:, 1]) * scene.ball_velocity_team[:, 1]
                >= jnp.float32(config.balance_wide_screen_min_inward_speed_mps)
            )
        wide_screen_y = jnp.sign(carrier_position[:, 1]) * jnp.clip(
            jnp.abs(carrier_position[:, 1]) - jnp.float32(3.5),
            jnp.float32(0.5 * config.goal_width_m + 0.5),
            jnp.float32(7.0),
        )
        wide_screen_x = jnp.maximum(
            carrier_position[:, 0]
            - jnp.clip(jnp.float32(0.35) * carrier_goal_distance, 1.0, 2.5),
            -jnp.float32(config.field_half_length_m - 0.8),
        )
        wide_screen_target = jnp.stack((wide_screen_x, wide_screen_y), axis=-1)
        wide_screen_candidates = same_team & (
            outfield & (~is_chaser) & (~is_cover) & (~box_runner_marking)
        )[None, :]
        wide_screen_distance = jnp.sum(
            (scene.position_team - wide_screen_target) ** 2, axis=-1
        )
        wide_screen_defender = jnp.argmin(
            jnp.where(wide_screen_candidates, wide_screen_distance[None, :], jnp.inf),
            axis=-1,
        )
        wide_screen_assigned = wide_screen_active & jnp.any(
            wide_screen_candidates, axis=-1
        )
        live_target = jnp.where(
            (wide_screen_assigned & (indices == wide_screen_defender))[:, None],
            wide_screen_target,
            live_target,
        )
    if config.balance_carrier_lane_enabled and config.balance_carrier_defense_distance_m > 0.0:
        # One free defender blocks the carrier-to-goal lane; the chaser and
        # covering defender retain their distinct jobs.
        carrier_from_goal = carrier_position - own_goal_centre
        lane_depth = jnp.clip(
            jnp.float32(0.3) * carrier_goal_distance,
            jnp.float32(1.0),
            jnp.float32(3.5),
        )
        carrier_lane_target = own_goal_centre + (
            lane_depth / jnp.maximum(carrier_goal_distance, jnp.float32(1.0e-3))
        )[:, None] * carrier_from_goal
        carrier_lane_target = carrier_lane_target.at[:, 0].set(jnp.maximum(
            carrier_lane_target[:, 0],
            -jnp.float32(config.field_half_length_m - 0.8),
        ))
        lane_candidates = same_team & (
            outfield & (~is_chaser) & (~is_cover) & (~box_runner_marking)
        )[None, :]
        lane_distance = jnp.sum(
            (scene.position_team - carrier_lane_target) ** 2, axis=-1
        )
        lane_defender = jnp.argmin(
            jnp.where(lane_candidates, lane_distance[None, :], jnp.inf), axis=-1
        )
        lane_assigned = balance_carrier_defense & jnp.any(lane_candidates, axis=-1)
        live_target = jnp.where(
            (lane_assigned & (indices == lane_defender))[:, None],
            carrier_lane_target,
            live_target,
        )
    live_target = jnp.where(
        scene.possessor[:, None],
        jnp.stack(
            (
                jnp.full((count,), config.field_half_length_m, dtype=jnp.float32),
                jnp.zeros((count,), dtype=jnp.float32),
            ),
            axis=-1,
        ),
        live_target,
    )
    if config.dribble_space_radius_m > 0.0:
        # Reduce the existing SharedScene [N, N] distances and relative positions directly. Without a candidate-
        # direction K axis or a new pairwise tensor, a decision that looked at one defender's side now turns
        # toward the direction where all nearby defenders are less dense.
        opponent_distance = jnp.sqrt(scene.distance_squared + jnp.float32(1.0e-6))
        space_weight = jnp.where(
            scene.opponent,
            jnp.square(
                jnp.clip(
                    1.0
                    - opponent_distance
                    / jnp.asarray(config.dribble_space_radius_m, jnp.float32),
                    0.0,
                    1.0,
                )
            ),
            0.0,
        )
        opponent_direction = scene.relative_position / jnp.maximum(
            opponent_distance[..., None], jnp.float32(1.0e-3)
        )
        dribble_evasion = -jnp.sum(
            space_weight[..., None] * opponent_direction, axis=1
        ) / jnp.maximum(jnp.sum(space_weight, axis=1, keepdims=True), 1.0)
        dribble_evasion = dribble_evasion * jnp.asarray(
            config.dribble_evasion_gain, dtype=jnp.float32
        )
    else:
        dribble_evasion = jnp.stack(
            (
                jnp.zeros(count, dtype=jnp.float32),
                -jnp.sign(nearest_opponent_relative[:, 1])
                * jnp.asarray(config.dribble_evasion_gain, dtype=jnp.float32),
            ),
            axis=-1,
        )
    dribble_vector = _unit(goal_centre_vector) + dribble_evasion
    # The CONTROL power itself must not drop when the longitudinal component of space avoidance partly cancels the
    # forward vector. A lateral-only evasion has norm >= 1, so its result is identical.
    dribble_direction = dribble_vector / jnp.sqrt(
        jnp.sum(dribble_vector * dribble_vector, axis=-1, keepdims=True) + 1.0e-6
    )
    dribble_target = scene.position_team + dribble_direction * jnp.float32(6.0)
    live_target = jnp.where(
        (scene.possessor & pressure)[:, None], dribble_target, live_target
    )
    live_target = jnp.where(is_goalkeeper[:, None], goalkeeper_anchor, live_target)
    # Close down a controlled central run before the carrier reaches the goal
    # line. Stay inside the penalty area and keep a route back to the mouth.
    if config.goalkeeper_carrier_rush_distance_m > 0.0:
        carrier_rush = (
            is_goalkeeper
            & scene.ball_live
            & scene.possessor[pass_actor]
            & scene.opponent[observer_index, pass_actor]
            & (carrier_goal_distance <= jnp.float32(config.goalkeeper_carrier_rush_distance_m))
            & (jnp.abs(carrier_position_for_challenge[:, 1])
               <= jnp.float32(0.5 * config.goal_width_m + 5.0))
            & (ball_height <= jnp.float32(config.aerial_intercept_height_m))
        )
        rush_goalward = _unit(own_goal_for_challenge - carrier_position_for_challenge)
        rush_target = (
            carrier_position_for_challenge
            + jnp.float32(config.goalkeeper_carrier_rush_standoff_m) * rush_goalward
        )
        rush_target = jnp.stack(
            (
                jnp.clip(
                    rush_target[:, 0],
                    -jnp.float32(config.field_half_length_m - 1.0),
                    -jnp.float32(config.field_half_length_m - config.penalty_area_length_m + 0.5),
                ),
                jnp.clip(
                    rush_target[:, 1],
                    -jnp.float32(0.5 * config.goal_width_m + 1.0),
                    jnp.float32(0.5 * config.goal_width_m + 1.0),
                ),
            ),
            axis=-1,
        )
        live_target = jnp.where(carrier_rush[:, None], rush_target, live_target)
    # When a loose ball rolls toward the own goal mouth, the keeper moves to the closest-approach point on the
    # observed ball ray instead of the anchor on the ball-goal-centre segment. A back-pass forbids a hand claim,
    # so the foot-control position must be taken early, and an opponent shot must be stopped on its line. An O(1)
    # computation that reuses only ball position and velocity.
    ball_speed_squared = jnp.sum(ball_velocity * ball_velocity, axis=-1)
    ball_toward_own_goal = ball_velocity[:, 0] < -1.0e-3
    ball_goal_line_time = (
        -jnp.asarray(config.field_half_length_m, jnp.float32) - ball_position[:, 0]
    ) / jnp.where(ball_toward_own_goal, ball_velocity[:, 0], -1.0)
    ball_goal_line_y = ball_position[:, 1] + ball_goal_line_time * ball_velocity[:, 1]
    ball_into_own_mouth = ball_toward_own_goal & (
        jnp.abs(ball_goal_line_y)
        <= jnp.asarray(
            0.5 * config.goal_width_m + config.own_goal_hazard_margin_m, jnp.float32
        )
    )
    intercept_delta = ball_position - scene.position_team
    intercept_time = jnp.clip(
        -jnp.sum(intercept_delta * ball_velocity, axis=-1)
        / jnp.maximum(ball_speed_squared, jnp.float32(1.0e-6)),
        0.0,
        jnp.asarray(config.goalkeeper_intercept_horizon_s, jnp.float32),
    )
    intercept_point = ball_position + intercept_time[:, None] * ball_velocity
    # The keeper does not retreat behind the goal line to receive the ball. A ray point beyond the goal line is
    # clipped to 1 m in front of it.
    intercept_point = intercept_point.at[:, 0].set(
        jnp.maximum(
            intercept_point[:, 0],
            -jnp.float32(_interior_limit_m(config.field_half_length_m, 1.0)),
        )
    )
    intercept_offset = intercept_point - scene.position_team
    # Only for slowly rolling balls. Following fast shots along the ray would let the keeper pre-occupy every shot
    # line and make saves unrealistically frequent. Real shot stopping is left to hand claims and contact geometry.
    goalkeeper_intercept = (
        is_goalkeeper
        & scene.ball_live
        & (~jnp.any(scene.possessor))
        & ball_into_own_mouth
        & (
            ball_speed_squared
            <= jnp.float32(config.goalkeeper_intercept_max_ball_speed_mps**2)
        )
        & (
            jnp.sum(intercept_offset * intercept_offset, axis=-1)
            <= jnp.float32(config.goalkeeper_intercept_radius_m**2)
        )
    )
    live_target = jnp.where(goalkeeper_intercept[:, None], intercept_point, live_target)
    live_target = jnp.where(
        (goalkeeper_claim | goalkeeper_holding | goalkeeper_standing_wait)[:, None],
        scene.ball_position_team,
        live_target,
    )
    restart_present = jnp.any(scene.restart_taker)
    restart_owner_team = jnp.sum(
        jnp.where(scene.restart_taker, scene.team_id, jnp.int32(0)),
        dtype=jnp.int32,
    )
    own_restart = restart_present & (scene.team_id == restart_owner_team)
    dead_ball_target = jnp.where(own_restart[:, None], support_anchor, defending_anchor)
    restart_shape_target, restart_shape_valid = _restart_shape_target(
        scene,
        formation_anchor,
        is_goalkeeper,
        restart_kind,
        own_restart,
        config,
    )
    dead_ball_target = jnp.where(
        restart_shape_valid[:, None], restart_shape_target, dead_ball_target
    )
    # Sending the taker to the team-shape target during restart preparation can move it away from the ball and
    # lose contact availability for good. The taker holds the ball position until the layout is complete; only
    # the other players form the restart shape.
    dead_ball_target = jnp.where(
        scene.restart_taker[:, None], scene.ball_position_team, dead_ball_target
    )
    dead_ball_from_ball = dead_ball_target - scene.ball_position_team
    dead_ball_distance_squared = jnp.sum(
        dead_ball_from_ball * dead_ball_from_ball, axis=-1
    )
    restart_clearance = jnp.where(
        restart_kind == RK_THROWIN, jnp.float32(2.0), jnp.float32(9.15)
    )
    opponent_restart = (~own_restart) & restart_present
    dead_ball_inverse_distance = jax.lax.rsqrt(
        jnp.maximum(dead_ball_distance_squared, jnp.float32(1.0e-6))
    )
    dead_ball_target = jnp.where(
        (
            opponent_restart
            & (dead_ball_distance_squared < restart_clearance * restart_clearance)
        )[:, None],
        scene.ball_position_team
        + restart_clearance[:, None]
        * dead_ball_from_ball
        * dead_ball_inverse_distance[:, None],
        dead_ball_target,
    )
    anchor_direction = _unit(dead_ball_target - scene.position_team)
    live_direction = _unit(live_target - scene.position_team)
    move = jnp.where(scene.ball_live[:, None], live_direction, anchor_direction)
    # Reduce role/stamina power only for players neither chasing nor holding the ball. Chasers and possessors are
    # untouched, since their arrival is what moves the play on. Cover keeps a separate minimum power even at low
    # stamina.
    off_ball = ~(scene.possessor | chase_due | retry_press | goalkeeper_standing_wait)
    role_power = jnp.asarray(config.role_offball_power, jnp.float32)[
        jnp.clip(role.astype(jnp.int32), 0, 6)
    ]
    fatigue_power = _stamina_offball_power(role, scene.stamina_long, is_cover, config, scene.control_tick)
    if config.attack_support_catchup_m > 0.0:
        # Attack support catch-up: with the ball in the final third, a team-mate of the carrier whose live target
        # is at least this far ahead of him (team frame x) runs up without the long-stamina role floor, the speed
        # smoothing or the off-ball short-stamina pacing floor (the chaser's floor instead), so shape players do
        # not trail far behind the ball when it is wide in the final third.
        support_catchup = (
            own_possession & attacking_shape & scene.ball_live & (restart_kind == 0)
            & (~scene.possessor) & (~is_goalkeeper) & scene.valid
            & (scene.ball_position_team[:, 0] >= jnp.float32(config.attack_support_from_x_m))
            & (live_target[:, 0] - scene.position_team[:, 0] >= jnp.float32(config.attack_support_catchup_m))
        )
        fatigue_power = jnp.where(support_catchup, jnp.float32(1.0), fatigue_power)
    else:
        support_catchup = jnp.zeros((count,), bool)
    move_power = role_power * fatigue_power
    if config.offball_arrival_time_s is not None:
        target_offset = jnp.where(
            scene.ball_live[:, None], live_target, dead_ball_target
        ) - scene.position_team
        target_distance = jnp.sqrt(jnp.sum(target_offset * target_offset, axis=-1) + 1.0e-6)
        arrival_time = jnp.full((count,), config.offball_arrival_time_s, jnp.float32)
        if config.offball_arrival_attack_time_s is not None:
            arrival_time = jnp.where(
                own_possession & attacking_shape & scene.ball_live,
                jnp.float32(config.offball_arrival_attack_time_s),
                arrival_time,
            )
        arrival_speed_scale = jnp.maximum(max_speed, 1.0e-3)
        if config.offball_arrival_full_speed_scale:
            # power is decoded against the roster max speed: arrive in arrival_time at any fatigue
            arrival_speed_scale = arrival_speed_scale / jnp.clip(scene.speed_limit_fraction, 1.0e-3, 1.0)
        arrival_power = jnp.clip(
            target_distance / (arrival_speed_scale * arrival_time),
            jnp.float32(config.offball_arrival_power_floor),
            1.0,
        )
        if config.offball_arrival_defending_ball_distance_m is not None:
            defending = ~own_possession
            if config.offball_arrival_defending_needs_opponent_touch:
                own_loose_touch = (
                    (~jnp.any(scene.possessor)) & valid_last_actor
                    & (scene.team_id == scene.team_id[safe_last_actor])
                )
                defending = defending & (~own_loose_touch)
            defending_near_ball = defending & (
                features.ball_distance_squared
                <= jnp.float32(config.offball_arrival_defending_ball_distance_m) ** 2
            )
            arrival_power = jnp.where(defending_near_ball, 1.0, arrival_power)
        if config.offball_arrival_stop_decel_mps2 is not None:
            # Approach at a constant deceleration a: d / T alone slows at v / T (6 m/s^2 at 6 m/s
            # for T = 1 s). Below d = a T^2 keep d / T; beyond it the tangent curve
            # v^2 = 2 a d - a^2 T^2 (never above d / T); full-power defenders use v^2 = 2 a d.
            decel = jnp.float32(config.offball_arrival_stop_decel_mps2)
            full_power = arrival_power >= 1.0
            knee = decel * arrival_time * arrival_time
            stop_speed = jnp.where(
                target_distance <= knee,
                target_distance / arrival_time,
                jnp.sqrt(jnp.maximum(2.0 * decel * target_distance - decel * knee, 0.0)),
            )
            stop_speed = jnp.where(full_power, jnp.sqrt(2.0 * decel * target_distance), stop_speed)
            # power is decoded against the roster max speed (max_speed is the fatigued cap)
            roster_speed = jnp.maximum(max_speed, 1.0e-3) / jnp.clip(scene.speed_limit_fraction, 1.0e-3, 1.0)
            arrival_power = jnp.minimum(arrival_power, stop_speed / roster_speed)
        move_power = move_power * arrival_power
    if config.defend_goal_side_recovery_power > 0.0:
        move_power = jnp.where(
            goal_side_recovering,
            jnp.maximum(move_power, jnp.float32(config.defend_goal_side_recovery_power)),
            move_power,
        )
    move = jnp.where(off_ball[:, None], move * move_power[:, None], move)
    if config.press_jockey_arrival_s is not None and config.press_jockey_standoff_m > 0.0:
        # Jockey: hold the standoff by moving with the carrier and closing the remaining gap
        # over press_jockey_arrival_s, so the chaser brakes at his point instead of sprinting
        # through it onto the carrier.
        jockey_holding = (
            jockey
            & jnp.all(live_target == jockey_target, axis=-1)
            & (~retry_press)
        )
        carrier_velocity = (
            scene.velocity_team + scene.relative_velocity[observer_index, move_actor]
        )
        closing_velocity = (jockey_target - scene.position_team) / jnp.float32(
            config.press_jockey_arrival_s
        )
        if config.press_jockey_close_speed_mps is not None:
            closing_speed = jnp.sqrt(jnp.sum(closing_velocity * closing_velocity, axis=-1) + 1.0e-12)
            closing_velocity = closing_velocity * jnp.minimum(
                1.0, jnp.float32(config.press_jockey_close_speed_mps) / closing_speed
            )[:, None]
        jockey_velocity = carrier_velocity + closing_velocity
        jockey_move = jockey_velocity / jnp.maximum(max_speed, 1.0e-3)[:, None]
        jockey_norm = jnp.sqrt(jnp.sum(jockey_move * jockey_move, axis=-1) + 1.0e-12)
        jockey_move = jockey_move * jnp.minimum(1.0, 1.0 / jockey_norm)[:, None]
        move = jnp.where(jockey_holding[:, None], jockey_move, move)
    paced_carrier = scene.possessor
    if config.carrier_pace_between_touches_m is not None:
        # The dribbler between his touches (nobody possesses the ball; his CONTROL touch was the last
        # contact and the ball is still this close) keeps the carrier pace instead of chasing the ball
        # at full power; the touch then leaves at the slower pace too.
        between_touches = (
            valid_last_actor & (indices == safe_last_actor)
            & (last_contact_intent == INTENT_CONTROL)
            & (~jnp.any(scene.possessor)) & (restart_kind == 0)
            & (features.ball_distance_squared
               <= jnp.float32(config.carrier_pace_between_touches_m) ** 2)
        )
        paced_carrier = paced_carrier | between_touches
    if config.carrier_free_move_power is not None:
        free_carrier = paced_carrier & (~pressure) & scene.ball_live & (~is_goalkeeper)
        move = jnp.where(
            free_carrier[:, None], move * jnp.float32(config.carrier_free_move_power), move
        )
    if config.carrier_pressed_move_power is not None:
        pressed_carrier = paced_carrier & pressure & scene.ball_live & (~is_goalkeeper)
        move = jnp.where(
            pressed_carrier[:, None], move * jnp.float32(config.carrier_pressed_move_power), move
        )
    if config.carrier_unsupported_move_power is not None:
        # Unsupported carrier in the attacking zone: wait for the support instead of outrunning it.
        ball_x_team = scene.ball_position_team[:, 0]
        mates_ahead = jnp.sum(
            scene.teammate & (~is_goalkeeper)[None, :]
            & (scene.position_team[None, :, 0] > ball_x_team[:, None]),
            axis=-1,
        )
        unsupported = (
            scene.possessor & scene.ball_live & (restart_kind == 0) & (~is_goalkeeper)
            & (ball_x_team >= jnp.float32(config.carrier_unsupported_from_x_m))
            & (mates_ahead <= jnp.int32(config.carrier_unsupported_max_ahead))
        )
        carrier_request = jnp.sqrt(jnp.sum(move * move, axis=-1) + 1.0e-12)
        move = jnp.where(
            unsupported[:, None],
            move * jnp.minimum(1.0, jnp.float32(config.carrier_unsupported_move_power) / carrier_request)[:, None],
            move,
        )
    if config.offball_accel_limit_mps2 is not None or config.offball_decel_limit_mps2 is not None:
        # Non-urgent movement changes speed gently: ask for at most the current speed plus the
        # acceleration limit, and at least the current speed minus the deceleration limit, over one
        # control frame (the motor would otherwise push and brake at full force).
        if config.offball_urgent_plan_ball_distance_m is None:
            urgent_radius = jnp.float32(config.offball_urgent_ball_distance_m)
        else:
            urgent_radius = jnp.asarray(config.offball_urgent_plan_ball_distance_m, jnp.float32)[
                jnp.clip(player_tactical_plan, 0, 3)
            ]
        near_ball = features.ball_distance_squared <= urgent_radius ** 2
        if config.offball_urgent_defending_only:
            # only defenders near the ball react at full force; the attacking team's shape stays smooth
            attack_exempt = (
                _plan_in_mask(config.offball_urgent_attack_plan_mask, player_tactical_plan)
                if config.offball_urgent_attack_plan_mask else jnp.zeros_like(own_possession)
            )
            near_ball = near_ball & ((~own_possession) | attack_exempt)
        calm = (
            (~is_goalkeeper) & (~scene.possessor) & (~(chase_due | retry_press))
            & scene.ball_live & (restart_kind == 0)
        )
        if config.offball_smoothing_role_mask is not None:
            # only the listed movement roles are smoothed (duel roles such as the jockey and the
            # cover keep full force wherever they are)
            smoothing_role = _move_role_code(dict(locals()), count)
            calm = calm & (((jnp.int32(config.offball_smoothing_role_mask) >> smoothing_role) & 1) == 1)
        if config.offball_support_catchup_m > 0.0:
            # support catch-up: a team-mate whose target is ahead of the ball and far ahead of him runs
            catchup = (
                own_possession & (~scene.possessor)
                & (live_target[:, 0] > scene.ball_position_team[:, 0])
                & (live_target[:, 0] - scene.position_team[:, 0] >= jnp.float32(config.offball_support_catchup_m))
            )
            calm = calm & (~catchup)
        calm = calm & (~support_catchup)
        if config.offball_urgent_limit_scale is None:
            # players near the ball react to the play at full force (duels, marking, support runs)
            calm = calm & (~near_ball)
            limit_scale = jnp.ones_like(features.ball_distance_squared)
        else:
            # players near the ball keep the smoothing with limits this many times wider
            limit_scale = jnp.where(near_ball, jnp.float32(config.offball_urgent_limit_scale), 1.0)
        current_speed = jnp.sqrt(jnp.sum(scene.velocity_team * scene.velocity_team, axis=-1))
        # move power is decoded against the roster max speed; max_speed here is the fatigued cap
        speed_scale = jnp.maximum(max_speed, 1.0e-3) / jnp.clip(scene.speed_limit_fraction, 1.0e-3, 1.0)
        requested = jnp.sqrt(jnp.sum(move * move, axis=-1) + 1.0e-12)
        limited = requested
        if config.offball_speed_deadband_mps > 0.0:
            limited = jnp.where(
                (~near_ball)
                & (jnp.abs(requested * speed_scale - current_speed)
                   < jnp.float32(config.offball_speed_deadband_mps)),
                current_speed / speed_scale,
                limited,
            )
        if config.offball_accel_limit_mps2 is not None:
            limited = jnp.minimum(limited, (
                current_speed
                + jnp.float32(config.offball_accel_limit_mps2 * DEFAULT_TIMEBASE.control_dt) * limit_scale
            ) / speed_scale)
        if config.offball_decel_limit_mps2 is not None:
            limited = jnp.maximum(limited, jnp.minimum(1.0, (
                current_speed
                - jnp.float32(config.offball_decel_limit_mps2 * DEFAULT_TIMEBASE.control_dt) * limit_scale
            ) / speed_scale))
        # a request to stand still keeps the current heading while slowing down
        heading = jnp.where(
            (requested > 1.0e-3)[:, None], move / requested[:, None], _unit(scene.velocity_team)
        )
        if config.offball_turn_limit_deg is not None:
            # Curve round instead of reversing: rotate the velocity heading toward the requested one by at
            # most the limit.
            velocity_heading = _unit(scene.velocity_team)
            cosine = jnp.clip(jnp.sum(heading * velocity_heading, axis=-1), -1.0, 1.0)
            cross = velocity_heading[:, 0] * heading[:, 1] - velocity_heading[:, 1] * heading[:, 0]
            angle = jnp.arccos(cosine)
            limit = jnp.minimum(jnp.float32(np.deg2rad(config.offball_turn_limit_deg)) * limit_scale, jnp.float32(np.pi))
            turned = jnp.where(cross >= 0.0, 1.0, -1.0) * jnp.minimum(angle, limit)
            rotated = jnp.stack(
                (
                    velocity_heading[:, 0] * jnp.cos(turned) - velocity_heading[:, 1] * jnp.sin(turned),
                    velocity_heading[:, 0] * jnp.sin(turned) + velocity_heading[:, 1] * jnp.cos(turned),
                ),
                axis=-1,
            )
            sharp_turn = (current_speed > 1.0) & (angle > limit)
            heading = jnp.where(sharp_turn[:, None], rotated, heading)
            if config.offball_decel_limit_mps2 is not None:
                # slow down through a sharp turn (pivot once below 1 m/s) instead of orbiting the target
                limited = jnp.where(
                    sharp_turn,
                    jnp.minimum(limited, jnp.maximum(
                        current_speed
                        - jnp.float32(config.offball_decel_limit_mps2 * DEFAULT_TIMEBASE.control_dt) * limit_scale,
                        0.0,
                    ) / speed_scale),
                    limited,
                )
        move = jnp.where(calm[:, None], heading * limited[:, None], move)
    if config.stamina_pace_short_high is not None:
        # Applied after the speed smoothing, so a braking limit never keeps a tired player fast.
        # Pace by the anaerobic reserve: full power with a full short-stamina reserve, down to a
        # per-situation floor as it nears the speed-cap knee, so the player recovers at a jog
        # instead of running on an empty reserve.
        low = jnp.float32(config.stamina_pace_short_low)
        reserve = jnp.clip(
            (jnp.asarray(scene.stamina_short, jnp.float32) - low)
            / (jnp.float32(config.stamina_pace_short_high) - low),
            0.0, 1.0,
        )
        reserve = reserve * reserve * (jnp.float32(3.0) - jnp.float32(2.0) * reserve)
        pace_floor = jnp.where(
            scene.possessor,
            jnp.float32(config.stamina_pace_carrier_floor),
            jnp.where(
                chase_due | retry_press | support_catchup
                | (features.ball_distance_squared
                   <= jnp.float32(config.offball_urgent_ball_distance_m) ** 2),
                jnp.float32(config.stamina_pace_chaser_floor),
                jnp.float32(config.stamina_pace_offball_floor),
            ),
        )
        pace_cap = pace_floor + (jnp.float32(1.0) - pace_floor) * reserve
        if config.stamina_budget_pace and config.stamina_budget_end_long > 0.0:
            # Pace every live movement also by the long-stamina match schedule: down to
            # stamina_budget_pace_floor (carrier, chaser and everyone else) one band behind it.
            budget = _stamina_budget_reserve(scene.stamina_long, scene.control_tick, config)
            budget = budget * budget * (jnp.float32(3.0) - jnp.float32(2.0) * budget)
            budget_floor = jnp.float32(config.stamina_budget_pace_floor)
            budget_cap = budget_floor + (jnp.float32(config.stamina_budget_pace_max) - budget_floor) * budget
            if config.stamina_budget_duel_m > 0.0:
                # A defender closing on the ball (duel distance) is not budgeted.
                duel = (~own_possession) & (
                    features.ball_distance_squared <= jnp.float32(config.stamina_budget_duel_m) ** 2
                )
                budget_cap = jnp.where(duel, jnp.float32(1.0), budget_cap)
            if config.stamina_budget_exempt_chaser:
                # The chaser and the pressing retry keep their pace (challenges come from them).
                budget_cap = jnp.where(chase_due | retry_press, jnp.float32(1.0), budget_cap)
            if config.stamina_budget_exempt_catchup:
                # The attack-support catch-up run spends what the budget saved elsewhere.
                budget_cap = jnp.where(support_catchup, jnp.float32(1.0), budget_cap)
            pace_cap = jnp.minimum(pace_cap, budget_cap)
        paced = (~is_goalkeeper) & (
            (scene.ball_live & (restart_kind == 0)) | jnp.bool_(config.stamina_pace_dead_ball)
        )
        requested = jnp.sqrt(jnp.sum(move * move, axis=-1) + 1.0e-12)
        move = jnp.where(
            paced[:, None], move * jnp.minimum(1.0, pace_cap / requested)[:, None], move
        )
    force = jnp.where((intent == INTENT_PASS)[:, None], pass_direction, ball_direction)
    loose_control = (intent == INTENT_CONTROL) & (~scene.possessor)
    ground_loose_control = loose_control & (
        ball_height < jnp.asarray(config.aerial_intercept_height_m, jnp.float32)
    )
    force = jnp.where(
        ground_loose_control[:, None],
        -ball_direction * jnp.asarray(config.dribble_control_power, dtype=jnp.float32),
        force,
    )
    if config.reception_first_touch_away_power is not None:
        # First touch into space: away from the nearest opponent, turned toward goal.
        touch_away = (
            ground_loose_control & pressure & scene.ball_live & (restart_kind == 0)
            & (~is_goalkeeper)
            & (features.nearest_opponent_distance_squared > jnp.float32(1.0e-6))
        )
        away_direction = _unit(
            -_unit(nearest_opponent_relative)
            + jnp.float32(config.reception_first_touch_away_goal_weight)
            * _unit(goal_centre_vector)
        )
        force = jnp.where(
            touch_away[:, None],
            away_direction * jnp.float32(config.reception_first_touch_away_power),
            force,
        )
    controlled_dribble = scene.possessor & (intent == INTENT_CONTROL)
    dribble_power = jnp.full((count,), config.dribble_control_power, dtype=jnp.float32)
    if config.dribble_pressed_control_power is not None:
        dribble_power = jnp.where(
            pressure, jnp.float32(config.dribble_pressed_control_power), dribble_power
        )
    force = jnp.where(
        controlled_dribble[:, None],
        dribble_direction * dribble_power[:, None],
        force,
    )
    if config.challenge_control_power is not None:
        # Win the ball rather than poke it away; the boundary and own-goal guards
        # below still replace this with their full-power safe directions.
        force = jnp.where(
            (intent == INTENT_CHALLENGE)[:, None],
            ball_direction * jnp.float32(config.challenge_control_power),
            force,
        )
    reception_shield = (
        (player_tactical_plan == int(RuleTacticalPlan.POSSESSION))
        & loose_control & scene.ball_live & (restart_kind == 0)
        & (~is_goalkeeper) & pressure & (~boundary_control) & (~cross_ready)
        & (ball_height >= jnp.asarray(config.aerial_intercept_height_m, jnp.float32))
        & (features.nearest_opponent_distance_squared > jnp.float32(1.e-6))
        & (features.ball_distance_squared <= jnp.float32(
            (contact_physics.carry_radius_m + config.ball_radius_m) ** 2
        ))
        & (ball_position[:, 0] > -config.field_half_length_m
           + config.boundary_control_margin_m + config.own_goal_hazard_overrun_m)
    )
    shield_direction = -_unit(nearest_opponent_relative)
    shield_force_power = jnp.sqrt(jnp.sum(force * force, axis=-1))
    shield_move_power = jnp.sqrt(jnp.sum(move * move, axis=-1))
    force = jnp.where(
        reception_shield[:, None], shield_direction * shield_force_power[:, None], force,
    )
    move = jnp.where(
        reception_shield[:, None], shield_direction * shield_move_power[:, None], move,
    )
    force = jnp.where(
        ((intent == INTENT_CONTROL) & boundary_control)[:, None],
        boundary_control_direction
        * jnp.asarray(config.boundary_control_power, dtype=jnp.float32),
        force,
    )
    # A successful CONTROL request for relative velocity can turn the ball onto an own-goal ray even when the
    # incoming ball is not yet heading for goal. Especially on a high loose ball with the default force along
    # player->ball, one touch near the goal line becomes an own goal. The real release direction is checked in
    # advance with the planar projection of the same bounded-impulse computation as the contact response.
    requested_control_velocity = scene.velocity_team + force * jnp.asarray(
        contact_physics.control_request_speed_max_mps, jnp.float32
    )
    cushion_transfer, _, foot_speed_max = segment_coefficients(
        contact_physics.impact,
        SEGMENT_FOOT,
        BallPhysics().mass_kg,
        foot_speed_max_mps=contact_physics.kick_speed_max_mps,
        cushion=True,
    )
    expected_control_velocity, _ = cushion(
        ball_velocity,
        scene.velocity_team,
        requested_control_velocity,
        transfer=cushion_transfer,
        segment_speed_max=foot_speed_max,
    )
    expected_control_speed = jnp.sqrt(
        jnp.sum(expected_control_velocity * expected_control_velocity, axis=-1)
        + jnp.float32(1.0e-6)
    )
    expected_control_direction = (
        expected_control_velocity / expected_control_speed[:, None]
    )
    control_toward_own_goal = expected_control_direction[:, 0] < -1.0e-3
    control_goal_line_distance = (
        -jnp.asarray(config.field_half_length_m, jnp.float32) - ball_position[:, 0]
    ) / jnp.where(control_toward_own_goal, expected_control_direction[:, 0], -1.0)
    control_goal_line_y = (
        ball_position[:, 1]
        + control_goal_line_distance * expected_control_direction[:, 1]
    )
    control_request_into_own_mouth = (
        control_toward_own_goal
        & (control_goal_line_distance >= 0.0)
        & (
            control_goal_line_distance
            <= jnp.asarray(config.own_goal_hazard_overrun_m, jnp.float32)
        )
        & (
            jnp.abs(control_goal_line_y)
            <= jnp.asarray(
                0.5 * config.goal_width_m + config.own_goal_hazard_margin_m,
                jnp.float32,
            )
        )
    )
    # Even 2 m or more from the goal line, if the current ball ray points into the own goal mouth, an ordinary
    # settling touch (-ball_direction) can push the ball on toward goal. The touch is then aimed team-frame
    # forward (+x) and toward the outside of the nearest touchline, with boundary control power. The policy
    # request itself must always be safe, regardless of the header response's ability to redirect.
    # This exception uses full request power. With boundary_control_power=0.45, a defender moving toward the goal
    # line at 7 m/s gets player velocity + 4.05 m/s, still toward the own goal, so the CONTROL response could
    # score an own goal even with an outward request.
    own_goal_control_vector = jnp.stack(
        (
            jnp.ones(count, dtype=jnp.float32),
            jnp.float32(0.75) * jnp.sign(ball_position[:, 1]),
        ),
        axis=-1,
    )
    # A header aimed outside the goal still produces repeated corners right in front of the own goal line.
    # Both the header's requested direction and the player momentum of the ground response are checked.
    own_goal_line_touch = (
        ball_position[:, 0] <= -config.field_half_length_m + config.boundary_control_margin_m
    ) & ((force[:, 0] < 0.0) | (expected_control_velocity[:, 0] < 0.0))
    own_goal_threat_touch = (loose_control | (intent == INTENT_CHALLENGE)) & (
        ball_into_own_mouth | control_request_into_own_mouth | own_goal_line_touch
    )
    force = jnp.where(
        own_goal_threat_touch[:, None],
        _unit(own_goal_control_vector),
        force,
    )
    # A first touch can send an incoming throw-in back out while the ball moves
    # inward. Check whether the requested response reaches the line within 1 s.
    sideline_distance = (
        jnp.asarray(config.field_half_width_m, jnp.float32)
        - jnp.abs(scene.ball_position_team[:, 1])
    )
    sideline_outward = jnp.sign(scene.ball_position_team[:, 1])
    requested_power = jnp.sqrt(jnp.sum(force * force, axis=-1) + jnp.float32(1.0e-6))
    incoming_speed = jnp.sqrt(
        jnp.sum(ball_velocity * ball_velocity, axis=-1)
        + ball_vertical_velocity * ball_vertical_velocity
    )
    header_speed = _predicted_header_speed(
        ball_velocity, ball_vertical_velocity, scene.velocity_team, force, contact_physics
    )
    projected_header_outward = (
        sideline_outward * force[:, 1] * header_speed / requested_power
    )
    projected_ground_outward = sideline_outward * expected_control_velocity[:, 1]
    boundary_response_risk = (
        scene.ball_live
        & ((intent == INTENT_CONTROL) | (intent == INTENT_CHALLENGE))
        & (sideline_distance >= 0.0)
        & (sideline_distance <= jnp.float32(4.0) * config.boundary_control_margin_m)
        & (jnp.maximum(projected_header_outward, projected_ground_outward)
           >= sideline_distance)
    )
    infield_response_vector = jnp.stack(
        (
            jnp.full((count,), jnp.float32(0.75)),
            -sideline_outward,
        ),
        axis=-1,
    )
    force = jnp.where(
        boundary_response_risk[:, None], _unit(infield_response_vector), force
    )
    # A defender's first header after a corner can occur after an attacker has
    # touched the ball, when restart provenance is no longer active. Clear any
    # loose aerial ball in our penalty area away from our own goal line.
    own_box_aerial_clearance = (
        scene.ball_live
        & (ball_height >= jnp.float32(config.aerial_intercept_height_m))
        & (ball_position[:, 0]
           <= -jnp.float32(config.field_half_length_m - config.penalty_area_length_m))
        & (jnp.abs(ball_position[:, 1])
           <= jnp.float32(config.penalty_area_half_width_m))
    )
    corner_clearance = (
        (incoming_opponent_corner | own_box_aerial_clearance)
        & scene.ball_live
        & (loose_control | (intent == INTENT_CHALLENGE))
        & (~goalkeeper_claim)
        & (~goalkeeper_holding)
    )
    corner_clearance_vector = jnp.stack(
        (
            jnp.ones(count, dtype=jnp.float32),
            -jnp.float32(0.35) * jnp.sign(scene.ball_position_team[:, 1]),
        ),
        axis=-1,
    )
    force = jnp.where(
        corner_clearance[:, None], _unit(corner_clearance_vector), force
    )
    # The force of a keeper hand claim becomes the parry direction if the catch fails. Using the loose-ball
    # settling touch (toward self, low power) would let a fast shot pass the keeper and roll into the own goal, so
    # full power is requested forward and toward the nearest touchline, away from the own goal. Team-frame +x
    # always points away from the own goal.
    parry_vector = jnp.stack(
        (
            jnp.ones(count, dtype=jnp.float32),
            jnp.float32(0.75) * jnp.where(ball_position[:, 1] >= 0.0, 1.0, -1.0),
        ),
        axis=-1,
    )
    force = jnp.where(goalkeeper_claim[:, None], _unit(parry_vector), force)
    clearance_vector = jnp.stack(
        (
            jnp.ones(count, dtype=jnp.float32),
            jnp.where(scene.position_team[:, 1] >= 0.0, -0.35, 0.35),
        ),
        axis=-1,
    )
    if config.clearance_avoid_opponent_m > 0.0:
        # A presser in front blocks the fixed diagonal: clear to the far side of it.
        presser_in_front = (
            (nearest_opponent_relative[:, 0] > 0.0)
            & (jnp.sum(nearest_opponent_relative**2, axis=-1)
               <= jnp.float32(config.clearance_avoid_opponent_m) ** 2)
        )
        away_side = jnp.where(
            jnp.abs(nearest_opponent_relative[:, 1]) > jnp.float32(0.15),
            -jnp.sign(nearest_opponent_relative[:, 1]),
            jnp.where(scene.position_team[:, 1] >= 0.0, -1.0, 1.0),
        )
        clearance_vector = jnp.where(
            presser_in_front[:, None],
            jnp.stack((jnp.ones(count, dtype=jnp.float32), jnp.float32(0.75) * away_side), axis=-1),
            clearance_vector,
        )
    # The keeper's long fallback also avoids a fixed diagonal clearance toward an opponent right in front. If the
    # opponent's lateral side is clear, the opposite side is chosen; if head-on, the touchline fallback is used.
    # The outfield clearance direction is unchanged.
    nearest_opponent_lateral = nearest_opponent_relative[:, 1]
    goalkeeper_clearance_side = jnp.where(
        jnp.abs(nearest_opponent_lateral) > jnp.float32(0.15),
        -jnp.sign(nearest_opponent_lateral),
        jnp.where(scene.position_team[:, 1] >= 0.0, -1.0, 1.0),
    )
    goalkeeper_clearance_vector = jnp.stack(
        (
            jnp.ones(count, dtype=jnp.float32),
            jnp.float32(0.75) * goalkeeper_clearance_side,
        ),
        axis=-1,
    )
    shoot_direction = jnp.where(
        (clearance_ready | goalkeeper_long_distribution)[:, None],
        _unit(clearance_vector),
        _shot_request_direction(goal_vector, scene.ball_velocity_team, goal_distance, config, contact_physics,
                                compensation_eligible=shot_compensation_eligible),
    )
    force = jnp.where((intent == INTENT_SHOOT)[:, None], shoot_direction, force)
    ordinary_close_shot = (
        (intent == INTENT_SHOOT)
        & (goal_distance <= jnp.float32(config.close_shot_distance_m))
        & (~clearance_ready)
        & (~goalkeeper_long_distribution)
    )
    force = jnp.where(
        ordinary_close_shot[:, None],
        force * jnp.float32(config.close_shot_power),
        force,
    )
    held_direction = jnp.where(
        goalkeeper_safe_distribution[:, None],
        pass_direction,
        _unit(goalkeeper_clearance_vector),
    )
    force = jnp.where(goalkeeper_holding[:, None], held_direction, force)
    clearance_power = _lofted_release_power(
        config.clearance_carry_m, config.clearance_launch, config, contact_physics
    )
    distribution_power = _lofted_release_power(
        config.goalkeeper_distribution_carry_m,
        config.goalkeeper_distribution_launch,
        config,
        contact_physics,
    )
    force = jnp.where(clearance_ready[:, None], force * clearance_power, force)
    force = jnp.where(
        goalkeeper_long_distribution[:, None], force * distribution_power, force
    )
    cross_power = jnp.maximum(
        _lofted_release_power(
            pass_distance[target_scalar], effective_cross_launch, config, contact_physics
        ),
        jnp.asarray(config.cross_min_power, jnp.float32),
    )
    release_power = jnp.where(cross_ready, cross_power, pass_power)
    if config.long_aerial_launch is not None:
        long_aerial_ready = (
            (intent == INTENT_PASS) & scene.possessor & (~cross_ready)
            & has_target_scalar & use_aerial_route[target_scalar]
            & long_aerial_candidate[target_scalar]
        )
        release_power = jnp.where(
            long_aerial_ready,
            _lofted_release_power(
                pass_distance[target_scalar], jnp.float32(config.long_aerial_launch),
                config, contact_physics,
            ),
            release_power,
        )
    else:
        long_aerial_ready = jnp.zeros((count,), dtype=bool)
    force = jnp.where(
        (intent == INTENT_PASS)[:, None], force * release_power[:, None], force
    )
    restart_without_receiver = restart_contact & (intent == INTENT_PASS) & (~has_target)
    fallback_x = jnp.where(restart_kind == RK_CORNER, -1.0, 1.0)
    fallback_y = -jnp.sign(scene.position_team[:, 1]) * jnp.float32(0.5)
    fallback_vector = jnp.stack((fallback_x, fallback_y), axis=-1)
    fallback_direction = fallback_vector * jax.lax.rsqrt(
        jnp.sum(fallback_vector * fallback_vector, axis=-1, keepdims=True)
    )
    force = jnp.where(
        restart_without_receiver[:, None],
        fallback_direction
        * jnp.asarray(config.restart_fallback_power, dtype=jnp.float32),
        force,
    )
    launch = jnp.where(
        intent == INTENT_SHOOT,
        jnp.asarray(config.shot_launch, jnp.float32),
        jnp.float32(-0.65),
    )
    launch = jnp.where(
        clearance_ready, jnp.asarray(config.clearance_launch, jnp.float32), launch
    )
    launch = jnp.where(
        goalkeeper_long_distribution,
        jnp.asarray(config.goalkeeper_distribution_launch, jnp.float32),
        launch,
    )
    launch = jnp.where(
        cross_ready, jnp.asarray(effective_cross_launch, dtype=jnp.float32), launch
    )
    if config.long_aerial_launch is not None:
        launch = jnp.where(long_aerial_ready, jnp.float32(config.long_aerial_launch), launch)
    launch = _height_compensated_launch(launch, ball_height, contact_physics)
    # Possession build-up links to a nearby teammate rather than forcing a re-contact chase of a high ball.
    # Uses the nominal prediction of the environment's collision law (head segment).
    relay_actor = jnp.argmin(jnp.where(reception_shield, features.ball_distance_squared, jnp.inf))
    relay_relative = scene.relative_position[relay_actor]
    relay_distance = jnp.sqrt(scene.distance_squared[relay_actor] + jnp.float32(1.e-6))
    relay_power = jnp.sqrt(jnp.sum(force[relay_actor] ** 2))
    # Evaluate on a length-1 batch: the scalar-shaped strike trips an XLA CPU
    # fusion bug ("Failed to translate module to LLVM IR") in the full policy.
    relay_speed = _predicted_header_speed(
        ball_velocity[relay_actor][None],
        jnp.reshape(jnp.asarray(ball_vertical_velocity, jnp.float32), (-1,))[:1],
        scene.velocity_team[relay_actor][None],
        force[relay_actor][None],
        contact_physics,
    )[0]
    relay_time = relay_distance / jnp.maximum(relay_speed, jnp.float32(1.e-3))
    relay_angle = jnp.clip(jnp.arctan2(
        height * contact_physics.pelvis_height_factor - ball_height
        + jnp.float32(0.5 * config.gravity_mps2) * relay_time ** 2,
        relay_distance,
    ), -contact_physics.launch_max_radians, contact_physics.launch_max_radians)
    relay_time = relay_distance / jnp.maximum(relay_speed * jnp.cos(relay_angle), jnp.float32(1.e-3))
    relay_contact_height = ball_height + relay_speed * jnp.sin(relay_angle) * relay_time - jnp.float32(0.5 * config.gravity_mps2) * relay_time ** 2
    relay_opponent_eta = features.receiver_space / jnp.maximum(max_speed[nearest_opponent], jnp.float32(1.e-3))
    relay_height_clear = (relay_opponent_eta > relay_time) | (reach_height >= reach_height[nearest_opponent] + jnp.float32(0.15))
    relay_legal = (
        scene.teammate[relay_actor] & scene.valid & (~is_goalkeeper) & (~prospective_offside)
        & (relay_distance <= jnp.float32(8.0))
        & (features.receiver_space >= config.pressure_distance_m)
        & (relay_contact_height >= config.ball_radius_m)
        & (relay_contact_height <= reach_height + config.ball_radius_m)
        & relay_height_clear
    )
    relay_target = jnp.argmin(jnp.where(relay_legal, relay_distance, jnp.inf))
    relay_contender_eta = jnp.sqrt(scene.distance_squared[relay_target] + jnp.float32(1.e-6)) / jnp.maximum(max_speed, jnp.float32(1.e-3))
    relay_contenders = scene.opponent[relay_target] & (relay_contender_eta <= relay_time[relay_target])
    relay_strongest_reach = jnp.max(jnp.where(relay_contenders, reach_height, jnp.float32(-100.0)))
    relay_all_opponents_clear = (~jnp.any(relay_contenders)) | (reach_height[relay_target] >= relay_strongest_reach + jnp.float32(0.15))
    relay_active = (
        jnp.any(reception_shield) & jnp.any(relay_legal)
        & relay_all_opponents_clear
        & (relay_power > 0.0) & jnp.isfinite(relay_speed) & (relay_speed > 0.0)
        & availability[relay_actor, INTENT_PASS]
        & (ball_height > height[relay_actor] * contact_physics.torso_top_height_factor + config.ball_radius_m)
        & (ball_height <= reach_height[relay_actor] + config.ball_radius_m)
        & (~own_goal_threat_touch[relay_actor])
        & (~((last_contact_actor == relay_actor) & (last_contact_intent == INTENT_PASS)
             & (~last_contact_kick_applied)
             & (jnp.sum(scene.ball_relative_position[relay_actor] * (ball_velocity[relay_actor] - scene.velocity_team[relay_actor])) > 0.0)))
    )
    relay_row = relay_active & (indices == relay_actor)
    relay_direction = _unit(relay_relative[relay_target])
    relay_height_fraction = jnp.clip((ball_height - config.ball_radius_m) / (contact_physics.ground_launch_down_reference_height_m - config.ball_radius_m), 0.0, 1.0)
    relay_floor = -(contact_physics.ground_launch_down_max_radians + (contact_physics.launch_max_radians - contact_physics.ground_launch_down_max_radians) * relay_height_fraction)
    relay_launch = 2.0 * (relay_angle[relay_target] - relay_floor) / (contact_physics.launch_max_radians - relay_floor) - 1.0
    intent = jnp.where(relay_row, INTENT_PASS, intent)
    force = jnp.where(relay_row[:, None], relay_direction * relay_power, force)
    launch = jnp.where(relay_row, relay_launch, launch)
    target = jnp.where(relay_row, relay_target, target)
    has_target = has_target | relay_row
    # Do not re-contact with CONTROL while an intentional high self-header release is moving away. The real body
    # mechanism is not observed, so this is a limited estimate using the height envelope.
    relay_self_departing = (
        (player_tactical_plan == int(RuleTacticalPlan.POSSESSION))
        & (intent == INTENT_CONTROL) & (~scene.possessor)
        & (last_contact_actor == indices) & (last_contact_intent == INTENT_PASS)
        & (~last_contact_kick_applied) & scene.ball_live & (restart_kind == 0)
        & (~is_goalkeeper) & (~boundary_control) & (~own_goal_threat_touch)
        & (ball_height > height * contact_physics.torso_top_height_factor + config.ball_radius_m)
        & (ball_height <= reach_height + config.ball_radius_m)
        & (jnp.sum(scene.ball_relative_position * (ball_velocity - scene.velocity_team), axis=-1) > 0.0)
    )
    intent = jnp.where(relay_self_departing, INTENT_MOVE, intent)
    if config.goalkeeper_hold_pressure_distance_m > 0.0:
        # While holding under pressure, step away from the nearest opponent but stay
        # inside the own penalty area, where hand control remains legal.
        away = _unit(-nearest_opponent_relative)
        margin = jnp.float32(1.5)
        box_front = jnp.float32(
            -config.field_half_length_m + config.penalty_area_length_m
        ) - margin
        box_side = jnp.float32(config.penalty_area_half_width_m) - margin
        goal_line = jnp.float32(-config.field_half_length_m) + margin
        x = scene.position_team[:, 0]
        y = scene.position_team[:, 1]
        away_x = jnp.where(
            ((x >= box_front) & (away[:, 0] > 0.0))
            | ((x <= goal_line) & (away[:, 0] < 0.0)),
            0.0,
            away[:, 0],
        )
        away_y = jnp.where(
            (jnp.abs(y) >= box_side) & (y * away[:, 1] > 0.0), 0.0, away[:, 1]
        )
        # Pinned against the line or the box edge: side-step instead, away from the
        # opponent's side, or toward the goal centre when it stands straight ahead.
        rel_y = nearest_opponent_relative[:, 1]
        side = jnp.where(
            jnp.abs(rel_y) > 0.1, -jnp.sign(rel_y), jnp.where(y > 0.0, -1.0, 1.0)
        )
        blocked = (away_x * away_x + away_y * away_y) < 0.09
        away_x = jnp.where(blocked, 0.0, away_x)
        away_y = jnp.where(blocked, side, away_y)
        hold_move = jnp.stack((away_x, away_y), axis=-1) * jnp.float32(0.8)
        move = jnp.where(goalkeeper_hold_under_pressure[:, None], hold_move, move)
    move_power = jnp.sqrt(jnp.sum(move * move, axis=-1))
    force_power = jnp.sqrt(jnp.sum(force * force, axis=-1))
    action = IntentAction(
        intent=intent,
        move=linf_radial_encode(move, move_power),
        force_to_ball=linf_radial_encode(force, force_power),
        launch=launch,
        spin=jnp.zeros((count, 2), dtype=jnp.float32),
    )
    if not include_diagnostics:
        return action
    diagnostic_actor = jnp.where(relay_active, relay_actor, pass_actor)
    diagnostic_target = jnp.where(relay_active, relay_target, target_scalar)
    diagnostic_relative = jnp.where(relay_active, relay_relative[relay_target], target_relative)
    diagnostic_has_target = has_target_scalar | relay_active
    diagnostic_near = scene.distance_squared[diagnostic_actor] <= jnp.float32(8.0**2)
    diagnostic_teammates = jnp.float32(1.0) + jnp.sum(
        scene.teammate[diagnostic_actor] & diagnostic_near, dtype=jnp.float32
    )
    diagnostic_opponents = jnp.sum(
        scene.opponent[diagnostic_actor] & diagnostic_near, dtype=jnp.float32
    )
    target_cosine = diagnostic_relative[0] / jnp.maximum(
        jnp.sqrt(jnp.sum(diagnostic_relative * diagnostic_relative)), jnp.float32(1.0e-6)
    )
    target_direction_family = jnp.where(
        target_cosine <= -0.34,
        jnp.int32(-1),
        jnp.where(target_cosine < 0.34, jnp.int32(0), jnp.int32(1)),
    )
    second_pass_score = jnp.max(
        jnp.where(
            jnp.arange(count, dtype=jnp.int32) != target_scalar,
            pass_score,
            -jnp.inf,
        )
    )
    target_score_gap = jnp.where(
        has_target_scalar & jnp.isfinite(second_pass_score),
        pass_score[target_scalar] - second_pass_score,
        0.0,
    )
    next_outlet_relative = scene.relative_position[diagnostic_target]
    next_outlet_legal = scene.teammate[diagnostic_target] & (~prospective_offside)
    next_outlet_progress = jnp.clip(
        next_outlet_relative[:, 0]
        / jnp.maximum(jnp.asarray(config.field_half_length_m, jnp.float32), 1.0),
        0.0,
        1.0,
    )
    next_outlet_space = jnp.clip(
        features.receiver_space
        / jnp.maximum(jnp.asarray(2.0 * config.pressure_distance_m, jnp.float32), 1.0),
        0.0,
        1.0,
    )
    target_next_outlet_quality = jnp.max(
        jnp.where(
            next_outlet_legal,
            jnp.float32(0.7) * next_outlet_progress
            + jnp.float32(0.3) * next_outlet_space,
            0.0,
        )
    )
    diagnostics = RulePolicyDiagnostics(
        intent=intent,
        target_player=jnp.where(has_target, target, -1),
        pressure=pressure,
        ball_distance=jnp.sqrt(features.ball_distance_squared + 1.0e-6),
        availability=availability,
        prospective_offside=prospective_offside,
        goalkeeper_claim=goalkeeper_claim,
        goalkeeper_holding=goalkeeper_holding,
        pass_completion=jnp.where(relay_row, jnp.float32(0.0), jnp.where(has_target, target_completion, 0.0)),
        cross=cross_ready,
        clearance=clearance_ready,
        counterpress=counterpress_active,
        carrier_valid=pass_actor_valid | relay_active,
        carrier=jnp.where(relay_active, relay_actor, jnp.where(pass_actor_valid, pass_actor, -1)).astype(jnp.int32),
        carrier_local_teammates=jnp.where(pass_actor_valid | relay_active, diagnostic_teammates, 0.0),
        carrier_local_opponents=jnp.where(pass_actor_valid | relay_active, diagnostic_opponents, 0.0),
        target_direction_family=jnp.where(
            diagnostic_has_target, target_direction_family, jnp.int32(2)
        ),
        target_score_gap=jnp.where(relay_active, jnp.float32(0.0), target_score_gap),
        target_next_outlet_quality=jnp.where(
            diagnostic_has_target, target_next_outlet_quality, 0.0
        ),
        move_target=live_target,
        move_role=_move_role_code(dict(locals()), count),
    )
    return action, diagnostics


def rule_policy(
    observation: PolicyObservation,
    *,
    config: RulePolicyConfig = DEFAULT_RULE_POLICY_CONFIG,
    ball_physics: BallPhysics = BallPhysics(),
    contact_physics: ContactPhysics = ContactPhysics(),
    contest_physics: ContestPhysics = ContestPhysics(),
    tactical_plan=None,
    key=None,
) -> IntentAction:
    """Observation-only action policy that reads no private environment state.

    `key` is the frame-local PRNG key needed when stochastic challenges or shot aim noise are on. The default
    config uses stochastic challenges, so a key is required. The policy does not keep the key as state.
    """
    return _policy_from_observation(
        observation,
        config,
        ball_physics=ball_physics,
        contact_physics=contact_physics,
        contest_physics=contest_physics,
        tactical_plan=tactical_plan,
        key=key,
        include_diagnostics=False,
    )


def rule_policy_with_diagnostics(
    observation: PolicyObservation,
    *,
    config: RulePolicyConfig = DEFAULT_RULE_POLICY_CONFIG,
    ball_physics: BallPhysics = BallPhysics(),
    contact_physics: ContactPhysics = ContactPhysics(),
    contest_physics: ContestPhysics = ContestPhysics(),
    tactical_plan=None,
    key=None,
) -> tuple[IntentAction, RulePolicyDiagnostics]:
    """Also return policy diagnostics for evaluation and reports from the same observation."""
    return _policy_from_observation(
        observation,
        config,
        ball_physics=ball_physics,
        contact_physics=contact_physics,
        contest_physics=contest_physics,
        tactical_plan=tactical_plan,
        key=key,
        include_diagnostics=True,
    )


def _goalkeeper_policy_masks(
    state,
    roster,
    config: RulePolicyConfig,
    timebase: Timebase,
):
    count = state.players.position.shape[0]
    indices = jnp.arange(count, dtype=jnp.int32)
    hand_allowed = goalkeeper_hand_allowed_mask(
        state,
        roster,
        jnp.asarray(
            (config.field_half_length_m, config.field_half_width_m),
            dtype=state.players.position.dtype,
        ),
        penalty_area_length_m=config.penalty_area_length_m,
        penalty_area_half_width_m=config.penalty_area_half_width_m,
        ball_radius_m=config.ball_radius_m,
        goal_width_m=config.goal_width_m,
    )
    delta = state.ball.position[:2] - state.players.position
    relative_velocity = state.ball.velocity[:2] - state.players.velocity
    relative_speed_squared = jnp.sum(relative_velocity * relative_velocity, axis=-1)
    closest_time = jnp.clip(
        -jnp.sum(delta * relative_velocity, axis=-1)
        / jnp.maximum(relative_speed_squared, jnp.float32(1.0e-6)),
        0.0,
        jnp.asarray(config.goalkeeper_claim_horizon_s, dtype=jnp.float32),
    )
    closest_delta = delta + closest_time[:, None] * relative_velocity
    distance_squared = jnp.sum(closest_delta * closest_delta, axis=-1)
    predicted_height = (
        state.ball.position[2]
        + state.ball.velocity[2] * closest_time
        - jnp.float32(0.5 * config.gravity_mps2) * closest_time * closest_time
    )
    requested_claim = (
        state.ball.live
        & state.players.active
        & roster.is_goalkeeper
        & hand_allowed
        & (
            distance_squared
            <= (config.goalkeeper_claim_radius_m + config.ball_radius_m) ** 2
        )
        & (predicted_height <= roster.reach_height + config.ball_radius_m)
        & (predicted_height >= -config.ball_radius_m)
        & (state.players.contact_lock_substeps <= timebase.decimation)
        & (state.players.aerial_recovery_substeps <= timebase.decimation)
    )
    held, holder = held_ball_mask(state, roster)
    holding = held & (indices == holder)
    return requested_claim, holding


def observe_policy(
    state,
    roster,
    *,
    config: RulePolicyConfig = DEFAULT_RULE_POLICY_CONFIG,
    offside_geometry: OffsideGeometry = DEFAULT_OFFSIDE_GEOMETRY,
    timebase: Timebase = DEFAULT_TIMEBASE,
    long_stamina: LongStamina = LongStamina(),
    short_stamina: ShortStamina = ShortStamina(),
    player_physics: PlayerPhysics = PlayerPhysics(),
) -> PolicyObservation:
    """Project the authoritative state onto the shared fully observable policy input."""

    scene = observe_all(
        state,
        roster,
        timebase=timebase,
        long_stamina=long_stamina,
        short_stamina=short_stamina,
        player_physics=player_physics,
    )
    goalkeeper_claim, goalkeeper_holding = _goalkeeper_policy_masks(
        state, roster, config, timebase
    )
    prospective_offside = prospective_offside_mask(
        state,
        roster,
        ball_radius_m=config.ball_radius_m,
        geometry=offside_geometry,
    )
    direct_offside_exempt_restart = (
        (state.restart.kind == RK_THROWIN)
        | (state.restart.kind == RK_GOALKICK)
        | (state.restart.kind == RK_CORNER)
    )
    prospective_offside = jnp.where(
        direct_offside_exempt_restart,
        jnp.zeros_like(prospective_offside),
        prospective_offside,
    )
    return PolicyObservation(
        scene=scene,
        player_id=roster.player_id,
        is_goalkeeper=roster.is_goalkeeper,
        max_speed=roster.max_speed,
        reach_height=roster.reach_height,
        height=roster.height,
        ball_control=roster.ball_control,
        endurance_factor=roster.endurance_factor,
        role=roster.role,
        formation_anchor=roster.formation_anchor,
        formation_id=roster.formation_id,
        prospective_offside=prospective_offside,
        offside_flagged=state.offside_flagged,
        offside_direct_exempt_team=state.offside_direct_exempt_team,
        gk_backpass_team=state.gk_backpass_team,
        yellow_cards=state.players.yellow_cards,
        goalkeeper_claim_available=goalkeeper_claim,
        goalkeeper_holding=goalkeeper_holding,
        restart_retouch_blocked=(
            state.restart_release.active
            & state.restart_release.untouched
            & (
                jnp.arange(state.players.position.shape[0], dtype=jnp.int32)
                == state.restart_release.taker
            )
        ),
        incoming_opponent_corner=(
            state.restart_release.active
            & state.restart_release.untouched
            & (state.restart_release.kind == RK_CORNER)
            & (state.restart_release.team != scene.team_id)
        ),
        restart_kind=jnp.broadcast_to(
            state.restart.kind, state.players.position.shape[:1]
        ),
        restart_indirect=jnp.broadcast_to(
            state.restart.indirect, state.players.position.shape[:1]
        ),
        ball_height=state.ball.position[2],
        ball_vertical_velocity=state.ball.velocity[2],
        possession_team=state.possession.team,
        possession_previous_team=state.possession.previous_team,
        possession_control_ticks=state.possession.control_ticks,
        # Frames elapsed in the possession episode: 1 on the first frame and 0 without possession, so it compares
        # in the same unit as `control_ticks`.
        possession_episode_ticks=jnp.where(
            (state.possession.team >= 0) & (state.possession.episode_start_tick >= 0),
            state.control_tick - state.possession.episode_start_tick + jnp.int32(1),
            jnp.int32(0),
        ).astype(jnp.int32),
        pressure_owner=state.possession.pressure_owner,
        pressure_actor=state.possession.pressure_actor,
        pressure_seconds=state.possession.pressure_seconds,
        last_contact_actor=state.possession.last_contact.actor,
        last_contact_intent=state.possession.last_contact.intent,
        last_contact_kick_applied=state.possession.last_contact.kick_applied,
    )


def _policy_from_observation(
    observation: PolicyObservation,
    config: RulePolicyConfig,
    *,
    ball_physics: BallPhysics,
    contact_physics: ContactPhysics,
    contest_physics: ContestPhysics,
    tactical_plan=None,
    key=None,
    include_diagnostics: bool,
):
    if not isinstance(observation, PolicyObservation):
        raise TypeError("observation must be a PolicyObservation")
    # Check static config consistency before looking at runtime arguments.
    if np.float32(config.kick_speed_max_mps) != np.float32(
        contact_physics.kick_speed_max_mps
    ):
        raise ValueError(
            "RulePolicyConfig.kick_speed_max_mps and "
            "ContactPhysics.kick_speed_max_mps must be equal in float32"
        )
    stochastic_policy = (
        config.challenge_stochastic or config.shot_aim_noise_fraction > 0.0
    )
    if stochastic_policy:
        if key is None:
            raise ValueError(
                "rule_policy with stochastic challenges or shot aim noise enabled "
                "requires a key"
            )
        validate_prng_key(key, name="key")
    tactical_plan = _normalize_rule_tactical_plan(tactical_plan)
    player_tactical_plan = tactical_plan[observation.scene.team_id]
    counterpress_tick_scale = _apply_press_intensity(
        _effective_tactical_profile(player_tactical_plan, observation.scene.stamina_long),
        player_tactical_plan, config.plan_press_intensity,
    )[:, _TACTIC_COUNTERPRESS_TICKS]
    counterpress_active = (
        observation.scene.ball_live
        & (observation.scene.team_id == observation.possession_previous_team)
        & (observation.scene.team_id != observation.possession_team)
        & (observation.possession_team >= 0)
        & (
            observation.possession_episode_ticks
            <= jnp.asarray(config.counterpress_control_ticks, jnp.float32)
            * counterpress_tick_scale
        )
    )
    aerial_time, aerial_target, aerial_contest = _observed_aerial_reception(
        observation, config, contact_physics
    )
    return _policy_from_scene(
        observation.scene,
        observation.prospective_offside,
        observation.goalkeeper_claim_available,
        observation.goalkeeper_holding,
        observation.restart_retouch_blocked,
        config,
        ball_physics=ball_physics,
        contact_physics=contact_physics,
        contest_physics=contest_physics,
        is_goalkeeper=observation.is_goalkeeper,
        max_speed=_current_speed_cap(observation),
        height=observation.height,
        reach_height=observation.reach_height,
        ball_control=observation.ball_control,
        role=observation.role,
        formation_anchor=observation.formation_anchor,
        restart_kind=observation.restart_kind,
        restart_indirect=observation.restart_indirect,
        incoming_opponent_corner=observation.incoming_opponent_corner,
        ball_chase_target_team=aerial_target,
        aerial_intercept_time=aerial_time,
        aerial_contest_target=aerial_contest,
        counterpress_active=counterpress_active,
        possession_previous_team=observation.possession_previous_team,
        last_contact_actor=observation.last_contact_actor,
        last_contact_intent=observation.last_contact_intent,
        last_contact_kick_applied=observation.last_contact_kick_applied,
        possession_control_ticks=observation.possession_control_ticks,
        possession_episode_ticks=observation.possession_episode_ticks,
        pressure_owner=observation.pressure_owner,
        pressure_actor=observation.pressure_actor,
        pressure_seconds=observation.pressure_seconds,
        tactical_plan=tactical_plan,
        policy_key=key,
        ball_height=observation.ball_height,
        ball_vertical_velocity=observation.ball_vertical_velocity,
        include_diagnostics=include_diagnostics,
        yellow_cards=observation.yellow_cards,
    )

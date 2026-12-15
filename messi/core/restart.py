"""Fixed-shape restart layout, timing and deterministic release."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from messi.core import vec
from messi.core.indexed import set_at
from messi.core.action import INTENT_PASS, INTENT_SHOOT
from messi.core.collision_config import BodyCollision
from messi.core.constants import (
    NO_PLAYER,
    NO_TEAM,
    RESTART_COUNT,
    RK_CORNER,
    RK_FREEKICK,
    RK_GK_HOLD,
    RK_GOALKICK,
    RK_KICKOFF,
    RK_NONE,
    RK_OFFSIDE,
    RK_PENALTY,
    RK_THROWIN,
    TEAM_0,
    TEAM_1,
)
from messi.core.contact import (
    INTENT_SOURCE_ENVIRONMENT_FORCED,
    INTENT_SOURCE_POLICY,
    LAW11_DELIBERATE_PLAY_RESET,
    LAW11_DIRECT_RESTART_EXEMPTION,
    MECHANISM_FOOT,
    MECHANISM_THROW,
    OUTCOME_RELEASE,
    ContactPhysics,
    ContactResult,
    PhysicsAction,
    apply_foot_actuation,
)
from messi.core.formation import (
    ROLE_CENTRE_BACK,
    ROLE_CENTRE_FORWARD,
    ROLE_FULL_BACK,
    ROLE_GOALKEEPER,
    ROLE_WIDE_FORWARD,
    formation_positions,
)
from messi.core.geometry import BallGeometry
from messi.core.numeric import require_float32_representable
from messi.core.state import PlayerState, RestartReleaseProvenance
from messi.core.timebase import DEFAULT_TIMEBASE, MAX_INT32_TICKS, Timebase

_DIV_EPS = 1.0e-9
_GEOMETRY_EPS = 1.0e-6


@dataclass(frozen=True, slots=True)
class RestartPhysics:
    """Static settings for environment-owned restart timing and legal distances."""

    forced_release_delay_s: float = 3.0
    # Minimum dead time from the stoppage (restart open) to release. The default 0 deliberately
    # keeps the dead-ball share below reality for training efficiency (only the 3 s countdown
    # above remains). Real-match averages are in REAL_DEAD_TIME_RESTART_PHYSICS (opt-in, for
    # analysis). The kickoff value applies only after a goal, not to match/half-time kickoffs.
    throwin_dead_time_s: float = 0.0
    goalkick_dead_time_s: float = 0.0
    corner_dead_time_s: float = 0.0
    freekick_dead_time_s: float = 0.0  # includes offside free kicks
    penalty_dead_time_s: float = 0.0
    goal_kickoff_dead_time_s: float = 0.0
    # Upper bound so that a restart never stalls when continuous taker locomotion cannot
    # reach the release pose because of collisions with other players. After the bound the
    # taker snaps to the release pose and the usual positioning countdown runs.
    approach_timeout_s: float = 30.0
    throwin_opponent_distance_m: float = 2.0
    set_piece_opponent_distance_m: float = 9.15
    penalty_area_length_m: float = 16.5
    penalty_area_half_width_m: float = 20.16
    goal_half_width_m: float = 3.66
    forced_release_power: float = 0.35
    approach_arrival_tolerance_m: float = 0.08
    continuous_freekick_approach: bool = True
    continuous_offside_approach: bool = True
    continuous_corner_approach: bool = True
    continuous_throwin_approach: bool = True
    # During dead ball, actions are free but long- and short-term stamina are both frozen, so
    # walking into restart positions does not drain stamina. Recovery stops too: dead ball is no rest.
    freeze_dead_ball_stamina: bool = True
    # By default a restart keeps the current team shape and applies only the minimum legally
    # required moves. Re-placing players at formation anchors is opt-in.
    role_aware_positioning: bool = False
    face_ball_after_positioning: bool = True

    def __post_init__(self) -> None:
        for name, lower, upper in (
            ("forced_release_delay_s", 0.1, 10.0),
            ("throwin_dead_time_s", 0.0, 180.0),
            ("goalkick_dead_time_s", 0.0, 180.0),
            ("corner_dead_time_s", 0.0, 180.0),
            ("freekick_dead_time_s", 0.0, 180.0),
            ("penalty_dead_time_s", 0.0, 180.0),
            ("goal_kickoff_dead_time_s", 0.0, 180.0),
            ("approach_timeout_s", 1.0, 60.0),
            ("throwin_opponent_distance_m", 1.0, 5.0),
            ("set_piece_opponent_distance_m", 5.0, 15.0),
            ("penalty_area_length_m", 10.0, 25.0),
            ("penalty_area_half_width_m", 10.0, 30.0),
            ("goal_half_width_m", 2.0, 5.0),
            ("forced_release_power", 0.05, 1.0),
            ("approach_arrival_tolerance_m", 0.01, 0.5),
        ):
            value = require_float32_representable(name, getattr(self, name))
            if not lower <= value <= upper:
                raise ValueError(f"{name} must be in [{lower}, {upper}]")
        for name in (
            "continuous_freekick_approach",
            "continuous_offside_approach",
            "continuous_corner_approach",
            "continuous_throwin_approach",
            "freeze_dead_ball_stamina",
            "role_aware_positioning",
            "face_ball_after_positioning",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool")


_DEFAULT_RESTART = RestartPhysics()
# Real-match mean dead time per restart type, from public event and tracking data.
# Opt-in for comparison with real matches, not the training default.
REAL_DEAD_TIME_RESTART_PHYSICS = RestartPhysics(
    throwin_dead_time_s=14.8,
    goalkick_dead_time_s=25.7,
    corner_dead_time_s=30.4,
    freekick_dead_time_s=30.9,
    penalty_dead_time_s=78.8,
    goal_kickoff_dead_time_s=62.6,
)
_DEFAULT_BALL = BallGeometry()
_DEFAULT_BODY = BodyCollision()
_DEFAULT_CONTACT = ContactPhysics()


class RestartPreparation(NamedTuple):
    state: object
    prepared: jax.Array


class RestartRelease(NamedTuple):
    state: object
    occurred: jax.Array
    forced: jax.Array
    actor: jax.Array


class RestartTakerRepair(NamedTuple):
    state: object
    repaired: jax.Array


def restart_active(kind: jax.Array) -> jax.Array:
    kind = jnp.asarray(kind, dtype=jnp.int32)
    return (kind > RK_NONE) & (kind < RESTART_COUNT)


def forced_release_delay_substeps(
    *,
    timebase: Timebase = DEFAULT_TIMEBASE,
    config: RestartPhysics = _DEFAULT_RESTART,
) -> int:
    """Convert the minimum pre-restart countdown into physics substeps on the host."""

    return timebase.physics_steps_for(
        config.forced_release_delay_s,
        rounding="ceil",
        minimum=1,
        maximum=MAX_INT32_TICKS,
    )


def stoppage_dead_time_ticks(
    state,
    *,
    timebase: Timebase = DEFAULT_TIMEBASE,
    config: RestartPhysics = _DEFAULT_RESTART,
) -> jax.Array:
    """Minimum number of control ticks the current restart must wait after the stoppage."""

    def ticks(seconds: float) -> jax.Array:
        return jnp.int32(
            timebase.control_steps_for(seconds, minimum=0, maximum=MAX_INT32_TICKS)
        )

    kind = state.restart.kind
    opened = state.restart.opened_control_tick
    goal_kickoff = (
        (kind == RK_KICKOFF)
        & (opened > 0)
        & (opened != state.first_half_wall_end_tick)
    )
    value = jnp.int32(0)
    for restart_kind, seconds in (
        (RK_THROWIN, config.throwin_dead_time_s),
        (RK_GOALKICK, config.goalkick_dead_time_s),
        (RK_CORNER, config.corner_dead_time_s),
        (RK_FREEKICK, config.freekick_dead_time_s),
        (RK_OFFSIDE, config.freekick_dead_time_s),
        (RK_PENALTY, config.penalty_dead_time_s),
    ):
        value = jnp.where(kind == restart_kind, ticks(seconds), value)
    value = jnp.where(goal_kickoff, ticks(config.goal_kickoff_dead_time_s), value)
    return value.astype(jnp.int32)


def stoppage_dead_time_elapsed(
    state,
    *,
    timebase: Timebase = DEFAULT_TIMEBASE,
    config: RestartPhysics = _DEFAULT_RESTART,
) -> jax.Array:
    """Whether the per-restart-type minimum dead time has elapsed since the stoppage."""

    age = state.control_tick - state.restart.opened_control_tick
    return (state.restart.opened_control_tick < 0) | (
        age >= stoppage_dead_time_ticks(state, timebase=timebase, config=config)
    )


def restart_actor_mask(state, roster) -> jax.Array:
    """Allow only a single, structurally consistent restart taker."""

    count = state.players.position.shape[0]
    taker = state.restart.taker
    valid_taker = (taker >= 0) & (taker < count)
    safe_taker = jnp.clip(taker, 0, count - 1)
    valid_team = (state.restart.team == TEAM_0) | (state.restart.team == TEAM_1)
    coherent = (
        restart_active(state.restart.kind)
        & valid_team
        & valid_taker
        & state.players.active[safe_taker]
        & (roster.team_id[safe_taker] == state.restart.team)
    )
    return coherent & (jnp.arange(count, dtype=jnp.int32) == taker)


def repair_restart_taker(state, roster) -> RestartTakerRepair:
    """Replace an invalid pending restart taker with the nearest active teammate.

    A repair invalidates the layout so the new taker cannot release in the same frame before
    the policy observes him. Without candidates the state is unchanged and ``repaired=False``.
    """

    count = state.players.position.shape[0]
    taker = state.restart.taker
    valid_slot = (taker >= 0) & (taker < count)
    safe_taker = jnp.clip(taker, 0, count - 1)
    valid_team = (state.restart.team == TEAM_0) | (state.restart.team == TEAM_1)
    usable = (
        restart_active(state.restart.kind)
        & valid_team
        & valid_slot
        & state.players.active[safe_taker]
        & (roster.team_id[safe_taker] == state.restart.team)
    )
    broken = restart_active(state.restart.kind) & (~usable)
    eligible = (
        valid_team & state.players.active & (roster.team_id == state.restart.team)
    )
    distance_squared = vec.sum_squares(state.players.position - state.ball.position[:2])
    replacement = jnp.argmin(jnp.where(eligible, distance_squared, jnp.inf)).astype(
        jnp.int32
    )
    repaired = broken & jnp.any(eligible)
    next_state = state._replace(
        restart=state.restart._replace(
            taker=jnp.where(repaired, replacement, taker).astype(jnp.int32)
        ),
        restart_layout_ready=jnp.where(
            repaired, jnp.bool_(False), state.restart_layout_ready
        ),
        restart_taker_approach=jnp.where(
            repaired, jnp.bool_(False), state.restart_taker_approach
        ),
    )
    return RestartTakerRepair(next_state, repaired)


def _unit(vector: jax.Array, fallback: jax.Array) -> jax.Array:
    norm = jnp.sqrt(vec.sum_squares(vector) + _DIV_EPS)
    return jnp.where(norm > _GEOMETRY_EPS, vector / norm, fallback)


def _project_into_box_with_clearance(
    position: jax.Array,
    centre: jax.Array,
    required_distance: jax.Array,
    lower: jax.Array,
    upper: jax.Array,
    fallback_direction: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Pick the minimal-move fixed candidate inside the box that satisfies the centre clearance.

    Candidates are the clipped pose, the radial point on the clearance circle, and the
    intersections of the circle with the segments from the clipped pose to the four corners.
    x and y components are computed separately as elementwise operations, which avoids many
    small GPU kernels from concatenating candidates and reducing over a length-2 axis.
    """

    dtype = position.dtype
    count = position.shape[0]

    def rows(value, tail):
        return jnp.broadcast_to(jnp.asarray(value, dtype=dtype), (count,) + tail)

    px, py = position[:, 0], position[:, 1]
    centre = rows(centre, (2,))
    cx, cy = centre[:, 0], centre[:, 1]
    required = rows(required_distance, ())
    projection_distance = jnp.where(
        required > 0.0,
        required + jnp.asarray(8.0 * _GEOMETRY_EPS, dtype=dtype),
        required,
    )
    lower = rows(lower, (2,))
    upper = rows(upper, (2,))
    lx, ly, ux, uy = lower[:, 0], lower[:, 1], upper[:, 0], upper[:, 1]
    clipped_x = jnp.clip(px, lx, ux)
    clipped_y = jnp.clip(py, ly, uy)

    delta_x = clipped_x - cx
    delta_y = clipped_y - cy
    distance_squared = delta_x * delta_x + delta_y * delta_y
    distance = jnp.sqrt(distance_squared)
    fallback = rows(fallback_direction, (2,))
    fx, fy = fallback[:, 0], fallback[:, 1]
    fallback_norm = jnp.maximum(jnp.sqrt(fx * fx + fy * fy), _DIV_EPS)
    fx = fx / fallback_norm
    fy = fy / fallback_norm
    far = distance > _GEOMETRY_EPS
    safe_distance = jnp.maximum(distance, _DIV_EPS)
    radial_x = cx + projection_distance * jnp.where(far, delta_x / safe_distance, fx)
    radial_y = cy + projection_distance * jnp.where(far, delta_y / safe_distance, fy)

    quadratic_c = distance_squared - projection_distance * projection_distance
    candidates = [(clipped_x, clipped_y, True), (radial_x, radial_y, True)]
    for corner_x, corner_y in ((lx, ly), (lx, uy), (ux, ly), (ux, uy)):
        segment_x = corner_x - clipped_x
        segment_y = corner_y - clipped_y
        quadratic_a = segment_x * segment_x + segment_y * segment_y
        quadratic_b = 2.0 * (delta_x * segment_x + delta_y * segment_y)
        discriminant = quadratic_b * quadratic_b - (4.0 * quadratic_a * quadratic_c)
        safe_a = jnp.maximum(quadratic_a, _DIV_EPS)
        root = (-quadratic_b + jnp.sqrt(jnp.maximum(discriminant, 0.0))) / (2.0 * safe_a)
        root_valid = (
            (quadratic_a > _DIV_EPS) & (discriminant >= 0.0) & (root >= 0.0) & (root <= 1.0)
        )
        candidates.append((clipped_x + root * segment_x, clipped_y + root * segment_y, root_valid))

    box_valid = (lx <= ux) & (ly <= uy)
    costs = []
    valids = []
    for x, y, source_valid in candidates:
        inside = (
            (x >= lx - _GEOMETRY_EPS) & (x <= ux + _GEOMETRY_EPS)
            & (y >= ly - _GEOMETRY_EPS) & (y <= uy + _GEOMETRY_EPS)
        )
        to_centre_x = x - cx
        to_centre_y = y - cy
        candidate_distance = jnp.sqrt(to_centre_x * to_centre_x + to_centre_y * to_centre_y)
        valid = (
            source_valid
            & inside
            & box_valid
            & (jnp.isfinite(x) & jnp.isfinite(y))
            & (candidate_distance >= required - _GEOMETRY_EPS)
        )
        move_x = x - px
        move_y = y - py
        costs.append(move_x * move_x + move_y * move_y)
        valids.append(valid)
    masked = [jnp.where(valid, cost, jnp.inf) for valid, cost in zip(valids, costs)]
    minimum_cost = masked[0]
    for value in masked[1:]:
        minimum_cost = jnp.minimum(minimum_cost, value)
    tie_tolerance = jnp.float32(8.0 * _GEOMETRY_EPS) * jnp.maximum(jnp.float32(1.0), minimum_cost)
    # First candidate within the tolerance of the minimum, as argmax over the candidate axis picked it.
    selected_x, selected_y = clipped_x, clipped_y
    for (x, y, _), valid, cost in reversed(list(zip(candidates, valids, costs))):
        pick = valid & (cost <= minimum_cost + tie_tolerance)
        selected_x = jnp.where(pick, x, selected_x)
        selected_y = jnp.where(pick, y, selected_y)
    available = valids[0]
    for valid in valids[1:]:
        available = available | valid
    selected = jnp.stack((selected_x, selected_y), axis=-1)
    clipped = jnp.stack((clipped_x, clipped_y), axis=-1)
    return jnp.where(available[:, None], selected, clipped), available


def _project_many_into_boxes(position, specs):
    """``_project_into_box_with_clearance`` for several boxes from the same pose.

    The calls stay separate: one vmapped call over the boxes changes how XLA fuses the products and sums and moves
    the last bit of some targets. Independent calls (no stage feeding the next) still let XLA schedule and fuse
    them side by side.
    """

    return [_project_into_box_with_clearance(position, *spec) for spec in specs]


def _select_closest_projection(
    position: jax.Array,
    candidates: jax.Array,
    available: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Pick the fixed candidate projection closest to the original position."""

    displacement_squared = vec.sum_squares(candidates - position[None, :, :])
    masked_cost = jnp.where(available, displacement_squared, jnp.inf)
    minimum_cost = jnp.min(masked_cost, axis=0)
    tie_tolerance = jnp.asarray(
        8.0 * _GEOMETRY_EPS, dtype=position.dtype
    ) * jnp.maximum(jnp.asarray(1.0, dtype=position.dtype), minimum_cost)
    minimum_candidate = available & (
        displacement_squared <= minimum_cost[None, :] + tie_tolerance[None, :]
    )
    choice = jnp.argmax(minimum_candidate.astype(jnp.int32), axis=0)
    player = jnp.arange(position.shape[0], dtype=jnp.int32)
    selected = candidates[choice, player]
    any_available = jnp.any(available, axis=0)
    return jnp.where(any_available[:, None], selected, position), any_available


def _progress_limited_box(
    inset: jax.Array,
    direction: jax.Array,
    progress_limit: jax.Array,
    y_lower: jax.Array,
    y_upper: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Box intersecting ``x * direction <= progress_limit`` with the field inset."""

    boundary = direction * progress_limit
    lower_x = jnp.where(
        direction > 0.0,
        -inset[0],
        jnp.maximum(boundary, -inset[0]),
    )
    upper_x = jnp.where(
        direction > 0.0,
        jnp.minimum(boundary, inset[0]),
        inset[0],
    )
    return jnp.stack((lower_x, y_lower)), jnp.stack((upper_x, y_upper))


def _release_forward(state, roster) -> jax.Array:
    team = jnp.clip(state.restart.team, TEAM_0, TEAM_1)
    attack = state.attack_direction[team]
    ball_xy = state.ball.position[:2]
    toward_centre = _unit(
        -ball_xy,
        jnp.asarray((attack, 0.0), dtype=ball_xy.dtype),
    )
    touch_inward = jnp.asarray(
        (0.0, -jnp.where(ball_xy[1] >= 0.0, 1.0, -1.0)),
        dtype=ball_xy.dtype,
    )
    kickoff_back = jnp.asarray((-attack, 0.0), dtype=ball_xy.dtype)
    taker = jnp.clip(state.restart.taker, 0, state.players.position.shape[0] - 1)
    taker_relative_y = state.players.position[taker, 1] - ball_xy[1]
    restart_roster = state.players.active & (roster.team_id == team)
    roster_relative_y = jnp.where(
        restart_roster,
        state.players.position[:, 1] - ball_xy[1],
        0.0,
    )
    roster_chirality = jnp.sum(roster_relative_y**3)
    lateral_signal = jnp.where(
        jnp.abs(taker_relative_y) > _GEOMETRY_EPS,
        taker_relative_y,
        roster_chirality,
    )
    lateral_valid = jnp.abs(lateral_signal) > _GEOMETRY_EPS
    lateral_kickoff = jnp.asarray(
        (0.0, -jnp.where(lateral_signal >= 0.0, 1.0, -1.0)),
        dtype=ball_xy.dtype,
    )
    kickoff_forward = jnp.where(lateral_valid, lateral_kickoff, kickoff_back)
    attack_forward = jnp.asarray((attack, 0.0), dtype=ball_xy.dtype)
    return jnp.where(
        state.restart.kind == RK_KICKOFF,
        kickoff_forward,
        jnp.where(
            state.restart.kind == RK_THROWIN,
            touch_inward,
            jnp.where(state.restart.kind == RK_CORNER, toward_centre, attack_forward),
        ),
    )


# Role propensity per restart type. Rows: throw-in, corner, own-half free kick, middle free kick,
# opponent-half free kick, penalty, goal kick, kickoff; columns follow ROLE_* order.
# Taken from real-match tracking data; the free-kick depth rows and the penalty row are
# compatibility priors rather than observations.
_TAKER_PROPENSITY = (
    (0.003, 0.041, 0.839, 0.062, 0.041, 0.003, 0.010),
    (0.018, 0.071, 0.107, 0.589, 0.161, 0.036, 0.018),
    (0.771, 0.157, 0.040, 0.025, 0.004, 0.002, 0.001),
    (0.099, 0.268, 0.200, 0.278, 0.077, 0.018, 0.060),
    (0.000, 0.014, 0.185, 0.230, 0.269, 0.128, 0.174),
    (0.000, 0.000, 0.023, 0.076, 0.229, 0.505, 0.167),
    (0.889, 0.063, 0.016, 0.008, 0.008, 0.008, 0.008),
    (0.000, 0.010, 0.040, 0.160, 0.130, 0.500, 0.160),
)
_TAKER_AFFINITY = jnp.asarray(
    [
        [12.0 * math.log(max(value, 1.0e-3)) for value in row]
        for row in _TAKER_PROPENSITY
    ],
    dtype=jnp.float32,
)
_TAKER_DISTANCE_WEIGHT = jnp.asarray(
    (1.0, 0.35, 0.25, 0.5, 0.4, 0.05, 0.3, 0.2), dtype=jnp.float32
)
_TAKER_STAMINA_WEIGHT = 10.0
_TAKER_AERIAL_PENALTY = 15.0
# Role affinity alone can pick a player tens of metres from the ball. Corner and throw-in
# takers walk to the release pose, so the forced release would fire first and spoil the
# restart. Candidates are first narrowed to this radius and then ranked by role; if nobody
# is inside the radius, all players are considered.
_TAKER_CANDIDATE_RADIUS_M = 15.0


def select_restart_taker(state, roster, kind, team, spot, *, field_half_extent):
    """Pick one taker from per-restart-type role affinity, stamina and distance.

    Distance alone yields implausible takers for penalties, corners and goal kicks. Roles come
    directly from ``RosterState.role``. Corners penalize tall centre forwards/backs to keep them
    as targets. ``argmax`` uses the lowest slot as a stable tie break.
    """

    dtype = state.players.position.dtype
    kind = jnp.asarray(kind, dtype=jnp.int32)
    spot_xy = jnp.asarray(spot, dtype=dtype)[:2]
    distance = vec.norm(state.players.position - spot_xy[None, :])
    half_length = jnp.asarray(field_half_extent, dtype=dtype)[0]
    safe_team = jnp.clip(team, 0, state.attack_direction.shape[0] - 1)
    progress = jnp.clip(
        (spot_xy[0] * state.attack_direction[safe_team] + half_length)
        / jnp.maximum(2.0 * half_length, 1.0e-6),
        0.0,
        1.0,
    )
    row = jnp.where(
        progress < (1.0 / 3.0), 2, jnp.where(progress < (2.0 / 3.0), 3, 4)
    ).astype(jnp.int32)
    row = jnp.where(kind == RK_THROWIN, 0, row)
    row = jnp.where(kind == RK_CORNER, 1, row)
    row = jnp.where(kind == RK_PENALTY, 5, row)
    row = jnp.where(kind == RK_GOALKICK, 6, row)
    row = jnp.where(kind == RK_KICKOFF, 7, row).astype(jnp.int32)

    safe_role = jnp.clip(roster.role.astype(jnp.int32), 0, 6)
    score = (
        _TAKER_AFFINITY[row][safe_role]
        + _TAKER_STAMINA_WEIGHT
        * jnp.clip(state.players.stamina_long.astype(dtype), 0.0, 1.0)
        - _TAKER_DISTANCE_WEIGHT[row] * distance
    )
    corner_target = (kind == RK_CORNER) & (
        (safe_role == ROLE_CENTRE_FORWARD) | (safe_role == ROLE_CENTRE_BACK)
    )
    score = score - jnp.where(
        corner_target,
        _TAKER_AERIAL_PENALTY
        * jnp.clip(roster.reach_height.astype(dtype) / 3.0, 0.0, 1.0),
        0.0,
    )
    eligible = state.players.active & (roster.team_id == team)
    eligible = eligible & jnp.where(
        kind == RK_GK_HOLD, roster.is_goalkeeper, jnp.bool_(True)
    )
    radius = jnp.asarray(_TAKER_CANDIDATE_RADIUS_M, dtype=dtype)
    near = eligible & (distance <= radius)
    usable = jnp.where(jnp.any(near), near, eligible)
    candidate = jnp.argmax(jnp.where(usable, score, -jnp.inf)).astype(jnp.int32)
    return jnp.where(jnp.any(eligible), candidate, jnp.int32(NO_PLAYER))


def continuous_restart_approach_enabled(
    kind: jax.Array,
    *,
    config: RestartPhysics = _DEFAULT_RESTART,
) -> jax.Array:
    """Gate for the designated taker's continuous approach in ordinary restarts."""

    return (
        ((kind == RK_FREEKICK) & jnp.bool_(config.continuous_freekick_approach))
        | ((kind == RK_OFFSIDE) & jnp.bool_(config.continuous_offside_approach))
        | ((kind == RK_CORNER) & jnp.bool_(config.continuous_corner_approach))
        | ((kind == RK_THROWIN) & jnp.bool_(config.continuous_throwin_approach))
        | (kind == RK_GOALKICK)
        | (kind == RK_PENALTY)
    )


def restart_taker_release_pose(
    state,
    roster,
    *,
    ball: BallGeometry = _DEFAULT_BALL,
    body: BodyCollision = _DEFAULT_BODY,
) -> tuple[jax.Array, jax.Array]:
    """Return a feasible taker pose using the roster's same-team layout."""

    dtype = state.players.position.dtype
    gap = jnp.asarray(
        0.5 * body.effective_diameter_m + ball.radius_m + _GEOMETRY_EPS,
        dtype=dtype,
    )
    facing = _release_forward(state, roster)
    return state.ball.position[:2] - gap * facing, facing


def _project_restart_constraints(
    state,
    roster,
    actor: jax.Array,
    taker_target: jax.Array,
    forward: jax.Array,
    field_half_extent: jax.Array,
    *,
    ball: BallGeometry,
    body: BodyCollision,
    contact: ContactPhysics,
    config: RestartPhysics,
) -> tuple[jax.Array, jax.Array]:
    position = state.players.position
    active = state.players.active
    opponent = active & (roster.team_id != state.restart.team)
    dtype = position.dtype
    radius = jnp.asarray(0.5 * body.effective_diameter_m, dtype=dtype)
    prepared = jnp.where(actor[:, None], taker_target, position)
    bound = jnp.asarray(field_half_extent, dtype=dtype)
    ordinary = active & (~actor)
    prepared = jnp.where(
        ordinary[:, None],
        jnp.clip(prepared, -bound + radius, bound - radius),
        prepared,
    )

    delta = prepared - state.ball.position[:2]
    distance_squared = vec.sum_squares(delta)
    distance = jnp.sqrt(jnp.maximum(distance_squared, _DIV_EPS))
    fallback = jnp.stack(
        (state.attack_direction[roster.team_id], jnp.zeros_like(distance)), axis=-1
    )
    clearance = jnp.where(
        state.restart.kind == RK_THROWIN,
        config.throwin_opponent_distance_m,
        config.set_piece_opponent_distance_m,
    )
    distance_illegal = opponent & (
        (
            (state.restart.kind == RK_THROWIN)
            | (state.restart.kind == RK_CORNER)
            | (state.restart.kind == RK_FREEKICK)
            | (state.restart.kind == RK_OFFSIDE)
        )
        & (distance < clearance + radius)
    )
    inset = bound - radius
    team_direction = state.attack_direction[roster.team_id]
    kickoff_subject = active & (~actor)
    own_half_lower_x = jnp.where(team_direction > 0.0, -inset[0], radius)
    own_half_upper_x = jnp.where(team_direction > 0.0, -radius, inset[0])
    own_half_lower = jnp.stack(
        (own_half_lower_x, jnp.full_like(own_half_lower_x, -inset[1])), axis=-1
    )
    own_half_upper = jnp.stack(
        (own_half_upper_x, jnp.full_like(own_half_upper_x, inset[1])), axis=-1
    )
    # Law 8 sets no centre-mark distance for the kicker's teammates, but the contact model
    # treats the next visible release as a new touch when a player centre is inside the carry
    # envelope. This keeps the kick from starting inside a teammate even when the own-half
    # projection puts a centre-forward right behind the halfway line.
    kickoff_teammate_distance = jnp.asarray(
        contact.carry_radius_m + ball.radius_m,
        dtype=dtype,
    )
    kickoff_distance = jnp.where(
        opponent,
        config.set_piece_opponent_distance_m + radius,
        kickoff_teammate_distance,
    )
    end_sign = jnp.where(state.ball.position[0] >= 0.0, 1.0, -1.0)
    penalty_x = field_half_extent[0] - config.penalty_area_length_m
    area_progress_limit = penalty_x - radius
    lateral_limit = config.penalty_area_half_width_m + radius

    goal_x_lower, goal_x_upper = _progress_limited_box(
        inset,
        end_sign,
        area_progress_limit,
        -inset[1],
        inset[1],
    )
    upper_lateral_lower = jnp.stack((-inset[0], lateral_limit))
    upper_lateral_upper = inset
    lower_lateral_lower = -inset
    lower_lateral_upper = jnp.stack((inset[0], -lateral_limit))
    zero_clearance = jnp.zeros_like(distance)
    penalty = state.restart.kind == RK_PENALTY
    defending_goalkeeper = opponent & roster.is_goalkeeper
    penalty_other = active & (~actor) & (~defending_goalkeeper)
    attack = state.attack_direction[jnp.clip(state.restart.team, TEAM_0, TEAM_1)]
    # IFAB Law 14: players other than the kicker and GK must be behind the mark, outside the
    # penalty area and at least 9.15 m from the mark. Pick the minimal move among fixed
    # candidates satisfying the three legal rectangles and the clearance circle.
    mark_progress_limit = state.ball.position[0] * attack - radius
    penalty_x_progress_limit = jnp.minimum(mark_progress_limit, area_progress_limit)
    penalty_x_lower, penalty_x_upper = _progress_limited_box(
        inset,
        attack,
        penalty_x_progress_limit,
        -inset[1],
        inset[1],
    )
    penalty_upper_lower, penalty_upper_upper = _progress_limited_box(
        inset,
        attack,
        mark_progress_limit,
        lateral_limit,
        inset[1],
    )
    penalty_lower_lower, penalty_lower_upper = _progress_limited_box(
        inset,
        attack,
        mark_progress_limit,
        -inset[1],
        -lateral_limit,
    )
    penalty_fallback = jnp.stack(
        (
            jnp.full_like(distance, -attack),
            jnp.zeros_like(distance),
        ),
        axis=-1,
    )
    penalty_clearance = config.set_piece_opponent_distance_m + radius
    # Each match has one restart kind, so only one stage below changes ``prepared`` and every projection can start
    # from the same pose: one batched projection instead of eight (fewer kernel launches per substep).
    projected = _project_many_into_boxes(
        prepared,
        (
            (state.ball.position[:2], clearance + radius, -inset, inset, fallback),
            (jnp.zeros(2, dtype=dtype), kickoff_distance, own_half_lower, own_half_upper, fallback),
            (state.ball.position[:2], zero_clearance, goal_x_lower, goal_x_upper, fallback),
            (state.ball.position[:2], zero_clearance, upper_lateral_lower, upper_lateral_upper, fallback),
            (state.ball.position[:2], zero_clearance, lower_lateral_lower, lower_lateral_upper, fallback),
            (state.ball.position[:2], penalty_clearance, penalty_x_lower, penalty_x_upper, penalty_fallback),
            (state.ball.position[:2], penalty_clearance, penalty_upper_lower, penalty_upper_upper, penalty_fallback),
            (state.ball.position[:2], penalty_clearance, penalty_lower_lower, penalty_lower_upper, penalty_fallback),
        ),
    )
    clearance_target, clearance_available = projected[0]
    kickoff_target, kickoff_available = projected[1]
    goal_x_target, goal_x_available = projected[2]
    goal_upper_target, goal_upper_available = projected[3]
    goal_lower_target, goal_lower_available = projected[4]
    penalty_x_target, penalty_x_available = projected[5]
    penalty_upper_target, penalty_upper_available = projected[6]
    penalty_lower_target, penalty_lower_available = projected[7]
    # Law 13: opponents keep 9.15 m but may stand on their own goal line between the posts.
    # For an attacking indirect free kick on the goal-area line, plain radial projection
    # would push even the goalkeeper sideways and leave the goal empty.
    restart_attack = state.attack_direction[
        jnp.clip(state.restart.team, TEAM_0, TEAM_1)
    ]
    attacking_goal_area_free_kick = (
        ((state.restart.kind == RK_FREEKICK) | (state.restart.kind == RK_OFFSIDE))
        & (
            state.ball.position[0] * restart_attack
            >= field_half_extent[0] - config.penalty_area_length_m
        )
    )
    goal_line_y_limit = jnp.maximum(
        jnp.asarray(config.goal_half_width_m, dtype=dtype) - radius,
        jnp.asarray(0.0, dtype=dtype),
    )
    goal_line_target = jnp.stack(
        (
            jnp.full_like(
                distance,
                restart_attack * (field_half_extent[0] - radius),
            ),
            jnp.clip(prepared[:, 1], -goal_line_y_limit, goal_line_y_limit),
        ),
        axis=-1,
    )
    clearance_cost = vec.sum_squares(clearance_target - prepared)
    goal_line_cost = vec.sum_squares(goal_line_target - prepared)
    use_goal_line_exception = (
        opponent
        & attacking_goal_area_free_kick
        & distance_illegal
        & (goal_line_cost < clearance_cost)
    )
    clearance_target = jnp.where(
        use_goal_line_exception[:, None], goal_line_target, clearance_target
    )
    prepared = jnp.where(
        (distance_illegal & clearance_available)[:, None],
        clearance_target,
        prepared,
    )

    prepared = jnp.where(
        ((state.restart.kind == RK_KICKOFF) & kickoff_subject & kickoff_available)[
            :, None
        ],
        kickoff_target,
        prepared,
    )

    inside_penalty = (
        opponent
        & (prepared[:, 0] * end_sign > area_progress_limit)
        & (jnp.abs(prepared[:, 1]) < lateral_limit)
    )

    goal_candidates = jnp.stack(
        (goal_x_target, goal_upper_target, goal_lower_target), axis=0
    )
    goal_available = jnp.stack(
        (goal_x_available, goal_upper_available, goal_lower_available), axis=0
    )
    closest_goal_target, any_goal_available = _select_closest_projection(
        prepared, goal_candidates, goal_available
    )
    # On a standard pitch, prefer the x-axis exit away from the goal line. Only on a narrow
    # pitch where that box does not exist is the nearest lateral exit used.
    goal_target = jnp.where(
        goal_x_available[:, None], goal_x_target, closest_goal_target
    )
    prepared = jnp.where(
        ((state.restart.kind == RK_GOALKICK) & inside_penalty & any_goal_available)[
            :, None
        ],
        goal_target,
        prepared,
    )
    penalty_target, penalty_available = _select_closest_projection(
        prepared,
        jnp.stack(
            (penalty_x_target, penalty_upper_target, penalty_lower_target), axis=0
        ),
        jnp.stack(
            (
                penalty_x_available,
                penalty_upper_available,
                penalty_lower_available,
            ),
            axis=0,
        ),
    )
    prepared = jnp.where(
        (penalty & penalty_other & penalty_available)[:, None],
        penalty_target,
        prepared,
    )
    goalkeeper_target = jnp.asarray(
        (
            attack * (field_half_extent[0] - radius),
            jnp.clip(
                prepared[:, 1][jnp.argmax(defending_goalkeeper)],
                -config.goal_half_width_m + radius,
                config.goal_half_width_m - radius,
            ),
        ),
        dtype=dtype,
    )
    prepared = jnp.where(
        (penalty & defending_goalkeeper)[:, None], goalkeeper_target, prepared
    )
    prepared = jnp.where(
        ordinary[:, None],
        jnp.clip(prepared, -bound + radius, bound - radius),
        prepared,
    )
    facing = jnp.where(actor[:, None], forward, state.players.body_forward)
    return prepared, facing


def enforce_restart_countdown_positions(
    state,
    roster,
    proposed_players: PlayerState,
    field_half_extent: jax.Array,
    *,
    positioning_dt_s: float | None = None,
    ball: BallGeometry = _DEFAULT_BALL,
    body: BodyCollision = _DEFAULT_BODY,
    contact: ContactPhysics = _DEFAULT_CONTACT,
    config: RestartPhysics = _DEFAULT_RESTART,
) -> PlayerState:
    """Keep non-takers' restart positions legal after countdown locomotion.

    Acts only in the preparation window of a coherent ordinary restart. The designated
    taker and legal non-taker moves are left alone. With ``positioning_dt_s=None`` the
    administrative projection applies; when the transition passes the physics ``dt``,
    non-takers move toward their legal target within the roster speed limit.
    """

    players, _ = _enforce_restart_countdown_positions_with_status(
        state,
        roster,
        proposed_players,
        field_half_extent,
        positioning_dt_s=positioning_dt_s,
        ball=ball,
        body=body,
        contact=contact,
        config=config,
    )
    return players


def _enforce_restart_countdown_positions_with_status(
    state,
    roster,
    proposed_players: PlayerState,
    field_half_extent: jax.Array,
    *,
    positioning_dt_s: float | None,
    ball: BallGeometry = _DEFAULT_BALL,
    body: BodyCollision = _DEFAULT_BODY,
    contact: ContactPhysics = _DEFAULT_CONTACT,
    config: RestartPhysics = _DEFAULT_RESTART,
) -> tuple[PlayerState, jax.Array]:
    """Return the position correction and the post-correction ordinary legality from one projection."""

    if positioning_dt_s is not None:
        positioning_dt_s = require_float32_representable(
            "positioning_dt_s", positioning_dt_s
        )
        if positioning_dt_s <= 0.0:
            raise ValueError("positioning_dt_s must be greater than 0")

    actor = restart_actor_mask(state, roster)
    maintain = (
        restart_active(state.restart.kind)
        & (state.restart.kind != RK_GK_HOLD)
        & state.restart_layout_ready
        & jnp.any(actor)
    )
    safe_taker = jnp.clip(
        state.restart.taker, 0, proposed_players.position.shape[0] - 1
    )

    def project(players: PlayerState) -> tuple[PlayerState, jax.Array]:
        def target_for(candidate_players: PlayerState):
            candidate = state._replace(players=candidate_players)
            if config.role_aware_positioning:
                position, _ = _project_restart_layout(
                    candidate,
                    roster,
                    actor,
                    jnp.asarray(field_half_extent, dtype=players.position.dtype),
                    ball=ball,
                    body=body,
                    contact=contact,
                    config=config,
                )
            else:
                position, _ = _project_restart_constraints(
                    candidate,
                    roster,
                    actor,
                    candidate_players.position[safe_taker],
                    candidate_players.body_forward[safe_taker],
                    jnp.asarray(field_half_extent, dtype=players.position.dtype),
                    ball=ball,
                    body=body,
                    contact=contact,
                    config=config,
                )
            return position

        subject = players.active & (~actor)
        if positioning_dt_s is None:
            proposed_target = target_for(players)
            proposed_illegal = subject & jnp.any(
                proposed_target != players.position, axis=-1
            )
            corrected = proposed_illegal
            next_position = proposed_target
            next_velocity = jnp.zeros_like(players.velocity)
            positioned = jnp.bool_(True)
        else:
            # Project the pose proposed by policy locomotion once. Legal non-taker moves
            # are kept; only violating rows are corrected, speed-bounded, toward the
            # legal target nearest to the substep's starting pose.
            target = target_for(players)
            proposed_illegal = subject & jnp.any(
                target != players.position, axis=-1
            )
            delta = target - state.players.position
            distance = jnp.sqrt(vec.sum_squares(delta) + _DIV_EPS)
            maximum_step = roster.max_speed * jnp.asarray(
                positioning_dt_s, dtype=players.position.dtype
            )
            fraction = jnp.minimum(1.0, maximum_step / distance)
            corrected_position = state.players.position + fraction[:, None] * delta
            travel_velocity = (
                corrected_position - state.players.position
            ) / jnp.asarray(positioning_dt_s, dtype=players.velocity.dtype)
            corrected_velocity = jnp.where(
                (
                    (~proposed_illegal)
                    | (distance <= maximum_step + _GEOMETRY_EPS)
                )[:, None],
                jnp.zeros_like(players.velocity),
                travel_velocity,
            )
            corrected = proposed_illegal
            next_position = corrected_position
            next_velocity = corrected_velocity
            positioned = jnp.all(
                (~subject)
                | (~proposed_illegal)
                | (distance <= maximum_step + _GEOMETRY_EPS)
            )
        corrected_players = players._replace(
            position=jnp.where(
                corrected[:, None], next_position, players.position
            ),
            velocity=jnp.where(
                corrected[:, None], next_velocity, players.velocity
            ),
        )
        ordinary = state.restart.kind != RK_KICKOFF
        return corrected_players, (~ordinary) | positioned

    return jax.lax.cond(
        maintain,
        project,
        lambda players: (players, jnp.bool_(True)),
        proposed_players,
    )


def ordinary_restart_non_takers_positioned(
    state,
    roster,
    field_half_extent: jax.Array,
    *,
    ball: BallGeometry = _DEFAULT_BALL,
    body: BodyCollision = _DEFAULT_BODY,
    contact: ContactPhysics = _DEFAULT_CONTACT,
    config: RestartPhysics = _DEFAULT_RESTART,
) -> jax.Array:
    """Whether the active non-takers of an ordinary restart are in a legal layout."""

    actor = restart_actor_mask(state, roster)
    ordinary = (
        restart_active(state.restart.kind)
        & (state.restart.kind != RK_KICKOFF)
        & (state.restart.kind != RK_GK_HOLD)
        & state.restart_layout_ready
        & jnp.any(actor)
    )

    def evaluate(_):
        safe_taker = jnp.clip(
            state.restart.taker, 0, state.players.position.shape[0] - 1
        )
        if config.role_aware_positioning:
            target, _ = _project_restart_layout(
                state,
                roster,
                actor,
                jnp.asarray(field_half_extent, dtype=state.players.position.dtype),
                ball=ball,
                body=body,
                contact=contact,
                config=config,
            )
        else:
            target, _ = _project_restart_constraints(
                state,
                roster,
                actor,
                state.players.position[safe_taker],
                state.players.body_forward[safe_taker],
                jnp.asarray(field_half_extent, dtype=state.players.position.dtype),
                ball=ball,
                body=body,
                contact=contact,
                config=config,
            )
        subject = state.players.active & (~actor)
        return jnp.all(
            (~subject)
            | jnp.all(
                jnp.abs(target - state.players.position) <= _GEOMETRY_EPS,
                axis=-1,
            )
        )

    return jax.lax.cond(ordinary, evaluate, lambda _: jnp.bool_(True), operand=None)


def _restart_layouts_valid(state, layouts, actor, target, field_half_extent, *, body):
    """Audit fixed layouts with a common mask, expanding the candidate axis at once."""
    active = state.players.active
    count = layouts.shape[1]
    diameter = jnp.asarray(body.effective_diameter_m, dtype=layouts.dtype)
    delta = layouts[:, :, None, :] - layouts[:, None, :, :]
    distance_squared = vec.sum_squares(delta)
    pair = active[:, None] & active[None, :] & (~jnp.eye(count, dtype=jnp.bool_))
    separated = jnp.all(
        (~pair[None, :, :]) | (distance_squared >= diameter * diameter),
        axis=(1, 2),
    )
    radius = 0.5 * diameter
    extent = jnp.asarray(field_half_extent, dtype=layouts.dtype)
    ordinary = active & (~actor)
    inside = jnp.all(
        (~ordinary[None, :])
        | (
            (jnp.abs(layouts[:, :, 0]) <= extent[0] - radius + _GEOMETRY_EPS)
            & (jnp.abs(layouts[:, :, 1]) <= extent[1] - radius + _GEOMETRY_EPS)
        ),
        axis=1,
    )
    actor_error = jnp.max(jnp.abs(layouts - target[None, None, :]), axis=-1)
    actor_valid = jnp.all(
        (~actor[None, :]) | (actor_error <= 8.0 * _GEOMETRY_EPS), axis=1
    )
    return separated & inside & actor_valid


def _project_restart_layout(
    state,
    roster,
    actor,
    field_half_extent,
    *,
    ball,
    body,
    contact,
    config,
):
    """Pick the layout with the smallest legal displacement among three fixed candidates."""
    formation_anchor = formation_positions(
        roster,
        state.attack_direction,
        field_half_extent=field_half_extent,
    )
    kickoff = state.restart.kind == RK_KICKOFF
    kickoff_subject = kickoff & state.players.active
    # A kickoff computes chirality and the legal release pose from the opening shape,
    # independent of the last open-play pose, so players crowded in one box after a goal
    # do not change the taker's lateral stance or the next kickoff layout.
    pose_position = jnp.where(
        kickoff_subject[:, None], formation_anchor, state.players.position
    )
    pose_state = state._replace(
        players=state.players._replace(position=pose_position)
    )
    taker_target, release_forward = restart_taker_release_pose(
        pose_state, roster, ball=ball, body=body
    )
    if config.role_aware_positioning:
        direction = state.attack_direction[roster.team_id]
        role = roster.role
        advance_weight = jnp.where(
            role == ROLE_GOALKEEPER,
            0.0,
            jnp.where(
                role == ROLE_CENTRE_BACK,
                0.20,
                jnp.where(
                    role == ROLE_FULL_BACK,
                    0.30,
                    jnp.where(
                        (role == ROLE_CENTRE_FORWARD) | (role == ROLE_WIDE_FORWARD),
                        0.55,
                        0.40,
                    ),
                ),
            ),
        ).astype(state.players.position.dtype)
        ball_progress = state.ball.position[0] * direction
        longitudinal_shift = jnp.clip(
            ball_progress * advance_weight,
            -jnp.asarray(field_half_extent[0], dtype=formation_anchor.dtype)
            * (24.0 / 52.5),
            jnp.asarray(field_half_extent[0], dtype=formation_anchor.dtype)
            * (28.0 / 52.5),
        )
        role_target = formation_anchor.at[:, 0].add(direction * longitudinal_shift)
        tactical_kind = (
            (state.restart.kind == RK_KICKOFF)
            | (state.restart.kind == RK_THROWIN)
            | (state.restart.kind == RK_GOALKICK)
            | (state.restart.kind == RK_CORNER)
            | (state.restart.kind == RK_FREEKICK)
            | (state.restart.kind == RK_OFFSIDE)
        )
        role_target = jnp.where(
            (tactical_kind & state.players.active & (~actor))[:, None],
            role_target,
            state.players.position,
        )
    else:
        role_target = jnp.where(
            (kickoff & state.players.active & (~actor))[:, None],
            formation_anchor,
            state.players.position,
        )
    role_state = state._replace(players=state.players._replace(position=role_target))
    base, facing = _project_restart_constraints(
        role_state,
        roster,
        actor,
        taker_target,
        release_forward,
        field_half_extent,
        ball=ball,
        body=body,
        contact=contact,
        config=config,
    )
    active_movable = state.players.active & (~actor)
    rank = jnp.cumsum(active_movable.astype(jnp.int32)) - jnp.int32(1)
    dtype = base.dtype
    spacing = jnp.asarray(1.25 * body.effective_diameter_m, dtype=dtype)
    relative = base - state.ball.position[:2]
    norm = jnp.sqrt(vec.sum_squares(relative) + _DIV_EPS)
    radial = relative / norm[:, None]
    tangent = jnp.stack((-radial[:, 1], radial[:, 0]), axis=-1)
    local_sign = jnp.where((rank % 2) == 0, 1.0, -1.0).astype(dtype)
    local_step = ((rank + 2) // 2).astype(dtype)
    local_raw = jnp.where(
        active_movable[:, None],
        base + (spacing * local_sign * local_step)[:, None] * tangent,
        base,
    )
    local_state = state._replace(players=state.players._replace(position=local_raw))
    local, _ = _project_restart_constraints(
        local_state,
        roster,
        actor,
        taker_target,
        release_forward,
        field_half_extent,
        ball=ball,
        body=body,
        contact=contact,
        config=config,
    )
    slot = jnp.maximum(rank, 0).astype(dtype)
    angle = 2.0 * jnp.pi * slot / jnp.maximum(jnp.sum(active_movable), 1)
    ring_radius = config.set_piece_opponent_distance_m + spacing * (
        1.0 + (jnp.maximum(rank, 0) // 12).astype(dtype)
    )
    ring_raw = state.ball.position[:2] + ring_radius[:, None] * jnp.stack(
        (jnp.cos(angle), jnp.sin(angle)), axis=-1
    )
    ring_raw = jnp.where(active_movable[:, None], ring_raw, base)
    ring_state = state._replace(players=state.players._replace(position=ring_raw))
    ring, _ = _project_restart_constraints(
        ring_state,
        roster,
        actor,
        taker_target,
        release_forward,
        field_half_extent,
        ball=ball,
        body=body,
        contact=contact,
        config=config,
    )
    layouts = jnp.stack((base, local, ring), axis=0)
    valid = _restart_layouts_valid(
        state, layouts, actor, taker_target, field_half_extent, body=body
    )
    # Kickoff candidate selection must use the same formation pose as layout
    # construction, so the previous open-play position cannot change the reset.
    cost = jnp.sum((layouts - pose_position[None, :, :]) ** 2, axis=(1, 2))
    choice = jnp.argmin(jnp.where(valid, cost, jnp.inf))
    selected = jnp.where(jnp.any(valid), layouts[choice], base)
    if config.face_ball_after_positioning:
        toward_ball = state.ball.position[:2] - selected
        distance_squared = vec.sum_squares(toward_ball)
        inverse_distance = jax.lax.rsqrt(jnp.maximum(distance_squared, _DIV_EPS))
        ball_facing = jnp.where(
            (distance_squared > _GEOMETRY_EPS * _GEOMETRY_EPS)[:, None],
            toward_ball * inverse_distance[:, None],
            release_forward,
        )
        facing = jnp.where(
            state.players.active[:, None], ball_facing, state.players.body_forward
        )
    return selected, facing


def prepare_restart(
    state,
    roster,
    field_half_extent: jax.Array,
    *,
    timebase: Timebase = DEFAULT_TIMEBASE,
    ball: BallGeometry = _DEFAULT_BALL,
    body: BodyCollision = _DEFAULT_BODY,
    contact: ContactPhysics = _DEFAULT_CONTACT,
    config: RestartPhysics = _DEFAULT_RESTART,
    defer_non_taker_positioning: bool = False,
) -> RestartPreparation:
    """Project a not-yet-prepared restart once into a fixed-shape legal layout."""

    if not isinstance(defer_non_taker_positioning, bool):
        raise TypeError("defer_non_taker_positioning must be a bool")
    actor = restart_actor_mask(state, roster)
    should_prepare = restart_active(state.restart.kind) & (~state.restart_layout_ready)
    prepared = should_prepare & jnp.any(actor)
    position, facing = jax.lax.cond(
        prepared,
        lambda _: _project_restart_layout(
            state,
            roster,
            actor,
            jnp.asarray(field_half_extent, dtype=state.players.position.dtype),
            ball=ball,
            body=body,
            contact=contact,
            config=config,
        ),
        lambda _: (state.players.position, state.players.body_forward),
        operand=None,
    )
    delay = jnp.where(
        state.restart.kind == RK_KICKOFF,
        jnp.int32(0),
        jnp.int32(forced_release_delay_substeps(timebase=timebase, config=config)),
    )
    continuous_approach = continuous_restart_approach_enabled(
        state.restart.kind, config=config
    )
    approaching_actor = actor & continuous_approach
    deferred_non_taker = (
        jnp.bool_(defer_non_taker_positioning)
        & (state.restart.kind != RK_KICKOFF)
        & (state.restart.kind != RK_GK_HOLD)
        & state.players.active
        & (~actor)
    )
    candidate = state._replace(
        players=state.players._replace(
            # The production transition only computes ordinary non-takers' legal targets
            # and starts speed-bounded positioning from their current positions. Only the
            # direct helper's default administrative mode and kickoffs place them at once.
            position=jnp.where(
                (approaching_actor | deferred_non_taker)[:, None],
                state.players.position,
                position,
            ),
            velocity=jnp.zeros_like(state.players.velocity),
            body_forward=jnp.where(
                approaching_actor[:, None], state.players.body_forward, facing
            ),
        ),
        restart=state.restart._replace(substeps_remaining=delay),
        restart_layout_ready=jnp.bool_(True),
        restart_taker_approach=continuous_approach,
    )
    next_state = jax.tree.map(
        lambda new, old: jnp.where(prepared, new, old), candidate, state
    )
    return RestartPreparation(next_state, prepared)


def advance_restart_clock(state, enabled: jax.Array) -> object:
    """Advance the release countdown of a prepared, visible ordinary restart."""

    active = restart_active(state.restart.kind) & state.restart_layout_ready
    remaining = jnp.where(
        active & enabled,
        jnp.maximum(state.restart.substeps_remaining - jnp.int32(1), 0),
        state.restart.substeps_remaining,
    ).astype(jnp.int32)
    return state._replace(restart=state.restart._replace(substeps_remaining=remaining))


def release_restart(
    state,
    roster,
    action: PhysicsAction,
    visible: jax.Array,
    *,
    deadline_due: jax.Array = False,
    ball: BallGeometry = _DEFAULT_BALL,
    contact: ContactPhysics = _DEFAULT_CONTACT,
    config: RestartPhysics = _DEFAULT_RESTART,
) -> RestartRelease:
    """At the end of the countdown, apply the policy release or the forced fallback."""

    actor_mask = restart_actor_mask(state, roster)
    actor = jnp.argmax(actor_mask).astype(jnp.int32)
    coherent = jnp.any(actor_mask)
    intent = action.requested_intent[actor]
    pass_or_shoot = (intent == INTENT_PASS) | (intent == INTENT_SHOOT)
    pass_only = (state.restart.kind == RK_THROWIN) | state.restart.indirect
    legal_intent = pass_or_shoot & ((~pass_only) | (intent == INTENT_PASS))
    requested = legal_intent & (action.force_power[actor] > _GEOMETRY_EPS)
    due = (state.restart.substeps_remaining <= 0) | jnp.asarray(
        deadline_due, dtype=jnp.bool_
    )
    occurred = visible & coherent & due
    forced = occurred & (~requested)
    forward = _release_forward(state, roster)
    projected_direction = _unit(action.force_direction[actor], forward)
    into_field = vec.dot(projected_direction, forward)
    projected_direction = jnp.where(
        (state.restart.kind == RK_THROWIN) & (into_field <= _GEOMETRY_EPS),
        forward,
        projected_direction,
    )
    effective_direction = jnp.where(forced, forward, projected_direction)
    effective_power = jnp.where(
        forced,
        jnp.maximum(action.force_power[actor], config.forced_release_power),
        action.force_power[actor],
    )
    minimum_power = contact.restart_min_ball_speed_mps / contact.kick_speed_max_mps
    effective_power = jnp.maximum(effective_power, minimum_power)
    effective_intent = jnp.where(forced, INTENT_PASS, intent).astype(jnp.int32)
    effective = action._replace(
        contact=set_at(action.contact, actor, True),
        force_direction=set_at(action.force_direction, actor, effective_direction),
        force_power=set_at(action.force_power, actor, effective_power),
        requested_intent=set_at(action.requested_intent, actor, effective_intent),
    )
    live_ball = state.ball._replace(live=jnp.bool_(True))
    actuation = apply_foot_actuation(
        live_ball,
        state.players,
        effective,
        actor,
        ball_geometry=ball,
        config=contact,
    )
    mechanism = jnp.where(
        state.restart.kind == RK_THROWIN, MECHANISM_THROW, MECHANISM_FOOT
    )
    throw_speed = jnp.maximum(
        effective_power * contact.throw_speed_max_mps,
        contact.restart_min_ball_speed_mps,
    )
    launch = effective.launch[actor]
    throw_velocity = throw_speed * jnp.asarray(
        (
            jnp.cos(launch) * effective_direction[0],
            jnp.cos(launch) * effective_direction[1],
            jnp.sin(launch),
        ),
        dtype=state.ball.velocity.dtype,
    )
    throw_position = state.ball.position.at[2].set(
        roster.height[actor] * contact.torso_top_height_factor
        + contact.throw_release_height_addition_m
    )
    released_ball = state.ball._replace(
        position=jnp.where(
            mechanism == MECHANISM_THROW, throw_position, state.ball.position
        ),
        velocity=jnp.where(
            mechanism == MECHANISM_THROW,
            throw_velocity,
            actuation.ball.velocity,
        ),
        spin=jnp.where(
            mechanism == MECHANISM_THROW,
            jnp.zeros_like(state.ball.spin),
            actuation.ball.spin,
        ),
        live=jnp.bool_(True),
    )
    direct_exempt = (
        (state.restart.kind == RK_THROWIN)
        | (state.restart.kind == RK_GOALKICK)
        | (state.restart.kind == RK_CORNER)
    )
    result = ContactResult(
        actor=actor,
        mechanism=mechanism.astype(jnp.int32),
        intent=effective_intent,
        outcome=jnp.int32(OUTCOME_RELEASE),
        restart_kind=state.restart.kind,
        law11_effect=jnp.where(
            direct_exempt,
            LAW11_DIRECT_RESTART_EXEMPTION,
            LAW11_DELIBERATE_PLAY_RESET,
        ).astype(jnp.int32),
        kick_applied=(mechanism == MECHANISM_FOOT),
        intent_source=jnp.where(
            forced, INTENT_SOURCE_ENVIRONMENT_FORCED, INTENT_SOURCE_POLICY
        ).astype(jnp.int32),
    )
    candidate = state._replace(
        ball=released_ball,
        possession=state.possession._replace(
            team=jnp.int32(NO_TEAM),
            player=jnp.int32(NO_PLAYER),
            previous_team=state.possession.team,
            control_ticks=jnp.int32(0),
            pressure_owner=jnp.int32(NO_PLAYER),
            pressure_actor=jnp.int32(NO_PLAYER),
            pressure_seconds=jnp.float32(0.0),
            last_contact=result,
            touch_age_substeps=jnp.int32(0),
        ),
        restart=state.restart._replace(
            kind=jnp.int32(RK_NONE),
            team=jnp.int32(NO_TEAM),
            substeps_remaining=jnp.int32(0),
            taker=jnp.int32(NO_PLAYER),
            indirect=jnp.bool_(False),
            opened_control_tick=jnp.int32(-1),
        ),
        restart_release=RestartReleaseProvenance(
            active=jnp.bool_(True),
            untouched=jnp.bool_(True),
            kind=state.restart.kind,
            team=state.restart.team,
            taker=actor,
            indirect=state.restart.indirect,
            law11_direct_exempt=direct_exempt,
            release_mechanism=mechanism.astype(jnp.int32),
        ),
        restart_layout_ready=jnp.bool_(False),
        restart_taker_approach=jnp.bool_(False),
        penalty_completion_active=jnp.where(
            state.restart.kind == RK_PENALTY,
            jnp.bool_(True),
            state.penalty_completion_active,
        ),
        penalty_completion_team=jnp.where(
            state.restart.kind == RK_PENALTY,
            state.restart.team,
            state.penalty_completion_team,
        ).astype(jnp.int32),
    )
    next_state = jax.tree.map(
        lambda new, old: jnp.where(occurred, new, old), candidate, state
    )
    return RestartRelease(
        state=next_state,
        occurred=occurred,
        forced=forced,
        actor=jnp.where(occurred, actor, NO_PLAYER).astype(jnp.int32),
    )


__all__ = [
    "REAL_DEAD_TIME_RESTART_PHYSICS",
    "RestartPhysics",
    "RestartPreparation",
    "RestartRelease",
    "RestartTakerRepair",
    "advance_restart_clock",
    "continuous_restart_approach_enabled",
    "enforce_restart_countdown_positions",
    "ordinary_restart_non_takers_positioned",
    "forced_release_delay_substeps",
    "stoppage_dead_time_elapsed",
    "stoppage_dead_time_ticks",
    "prepare_restart",
    "release_restart",
    "repair_restart_taker",
    "restart_active",
    "restart_actor_mask",
    "restart_taker_release_pose",
]

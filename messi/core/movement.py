"""Player locomotion kernel that broadcasts over the whole player axis."""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from messi.core import vec
from messi.core.action_mapping import linf_radial_decode
from messi.core.numeric import require_float32_representable
from messi.core.stamina import (
    LongStamina,
    ShortStamina,
    compute_kinematics,
    effective_speed_limit,
    step_stamina_from_kinematics,
)
from messi.core.state import PlayerState, RosterState

_DIV_EPS = 1.0e-9
_STATIONARY_SPEED_EPS = 1.0e-3


@dataclass(frozen=True, slots=True)
class PlayerPhysics:
    """Solver limits of locomotion.

    Forward acceleration follows the in-situ acceleration-speed profile
    (Morin et al. 2021): ``a(v) = A0 (1 - v / S0)`` with ``A0 =
    forward_acceleration_mps2`` and ``S0 = theoretical_top_speed_ratio`` times
    the player's current speed limit. A0 and S0 are fitted to real-match tracking
    data. Lateral and braking limits stay constant, as their upper quantiles in
    real-match tracking data do not fall with speed. See README "Player acceleration".

    After a goalkeeper dive the speed cap is ``clip(max_speed - getup_speed_gain_mps2 *
    r, dive_floor_speed_mps, max_speed)`` while ``r`` seconds of the ground counter
    remain: near the floor while the keeper is down, then rising at the gain until it
    meets max speed as the counter ends. Fitted to the fastest real-match keepers
    after a full dive (README "Contact recovery").
    """

    forward_acceleration_mps2: float = 7.95
    lateral_acceleration_mps2: float = 8.46
    braking_deceleration_mps2: float = 10.51
    # Peak pelvis yaw in a fast 180-degree turn with the ball
    # (Zago et al. 2015); README "Contact recovery".
    body_turn_rate_max_radps: float = 8.0
    theoretical_top_speed_ratio: float = 1.085
    dive_floor_speed_mps: float = 2.0
    getup_speed_gain_mps2: float = 3.0

    def __post_init__(self) -> None:
        limits = {
            "forward_acceleration_mps2": 12.0,
            "lateral_acceleration_mps2": 12.0,
            "braking_deceleration_mps2": 15.0,
            "body_turn_rate_max_radps": 4.0 * math.pi,
        }
        for name, upper in limits.items():
            value = require_float32_representable(name, getattr(self, name))
            if not 0.0 < value <= upper:
                raise ValueError(f"{name} must be in (0, {upper}]")
        ratio = require_float32_representable(
            "theoretical_top_speed_ratio", self.theoretical_top_speed_ratio
        )
        if not 1.0 < ratio <= 4.0:
            raise ValueError("theoretical_top_speed_ratio must be in (1, 4]")
        floor = require_float32_representable(
            "dive_floor_speed_mps", self.dive_floor_speed_mps
        )
        if not 0.0 <= floor <= 15.0:
            raise ValueError("dive_floor_speed_mps must be in [0, 15]")
        gain = require_float32_representable(
            "getup_speed_gain_mps2", self.getup_speed_gain_mps2
        )
        if not 0.0 < gain <= 100.0:
            raise ValueError("getup_speed_gain_mps2 must be in (0, 100]")


_DEFAULT_PLAYER_PHYSICS = PlayerPhysics()
_DEFAULT_LONG_STAMINA = LongStamina()
_DEFAULT_SHORT_STAMINA = ShortStamina()


def decode_desired_velocity(
    move: jax.Array,
    roster: RosterState,
    attack_direction: jax.Array,
) -> jax.Array:
    """Decode a control-frame move into a world-frame target velocity once."""

    decoded = linf_radial_decode(jnp.clip(jnp.asarray(move), -1.0, 1.0))
    planar = decoded.direction * decoded.power[..., None]
    team_direction = jnp.asarray(attack_direction, dtype=jnp.float32)[roster.team_id]
    team_to_world = jnp.stack(
        (team_direction, jnp.ones_like(team_direction)), axis=-1
    )
    return (
        planar
        * team_to_world
        * jnp.asarray(roster.max_speed, dtype=jnp.float32)[..., None]
    ).astype(jnp.float32)


def _rotate_body_forward(
    current: jax.Array,
    target: jax.Array,
    valid: jax.Array,
    *,
    maximum_turn_radians: jax.Array,
) -> jax.Array:
    current_norm = vec.norm(current)[..., None]
    target_norm = vec.norm(target)[..., None]
    current_unit = current / jnp.maximum(current_norm, _DIV_EPS)
    target_unit = target / jnp.maximum(target_norm, _DIV_EPS)
    dot = jnp.clip(vec.dot(current_unit, target_unit), -1.0, 1.0)
    cross = (
        current_unit[:, 0] * target_unit[:, 1] - current_unit[:, 1] * target_unit[:, 0]
    )
    sign = jnp.where(jnp.abs(cross) > _DIV_EPS, jnp.sign(cross), 1.0)
    turn = jnp.minimum(jnp.maximum(maximum_turn_radians, 0.0), jnp.pi)
    cosine = jnp.cos(turn)
    sine = jnp.sin(turn) * sign
    rotated = jnp.stack(
        (
            cosine * current_unit[:, 0] - sine * current_unit[:, 1],
            sine * current_unit[:, 0] + cosine * current_unit[:, 1],
        ),
        axis=-1,
    )
    updated = jnp.where((dot >= cosine)[:, None], target_unit, rotated)
    use_target = jnp.asarray(valid, dtype=jnp.bool_) & (target_norm[:, 0] > _DIV_EPS)
    return jnp.where(use_target[:, None], updated, current_unit).astype(jnp.float32)


def step_velocity(
    velocity: jax.Array,
    desired_velocity: jax.Array,
    speed_limit: jax.Array,
    movement_enabled: jax.Array,
    *,
    dt: float,
    config: PlayerPhysics = _DEFAULT_PLAYER_PHYSICS,
    force_fraction: jax.Array | None = None,
) -> jax.Array:
    """Apply the longitudinal/lateral acceleration ellipse along the target velocity.

    The forward semi-axis is the exact one-step speed gain of ``dv/dt = A0 (1 -
    v / S0)`` from the current speed, so a straight sprint from rest follows
    ``v(t) = S0 (1 - exp(-A0 t / S0))`` at any ``dt``. ``force_fraction`` scales A0
    (fatigue lowers the whole force-velocity line, not only its speed end).
    """

    desired_speed = vec.norm(desired_velocity)[..., None]
    target = desired_velocity * jnp.minimum(
        speed_limit[:, None] / jnp.maximum(desired_speed, _DIV_EPS), 1.0
    )
    speed = vec.norm(velocity)[..., None]
    target_direction = target / jnp.maximum(
        vec.norm(target)[..., None], _DIV_EPS
    )
    movement_direction = jnp.where(
        speed > _STATIONARY_SPEED_EPS,
        velocity / jnp.maximum(speed, _DIV_EPS),
        target_direction,
    )
    delta = target - velocity
    longitudinal = vec.dot(delta, movement_direction)[..., None]
    lateral = delta - longitudinal * movement_direction
    lateral_magnitude = vec.norm(lateral)[..., None]
    dt_value = jnp.asarray(dt, dtype=jnp.float32)
    theoretical_speed = jnp.maximum(
        config.theoretical_top_speed_ratio * speed_limit[:, None], _DIV_EPS
    )
    forward_acceleration = config.forward_acceleration_mps2 * (
        1.0
        if force_fraction is None
        else jnp.clip(jnp.asarray(force_fraction, jnp.float32), 0.0, 1.0)[:, None]
    )
    forward_limit = jnp.maximum(theoretical_speed - speed, 0.0) * -jnp.expm1(
        -forward_acceleration * dt_value / theoretical_speed
    )
    longitudinal_limit = jnp.where(
        longitudinal >= 0.0,
        forward_limit,
        config.braking_deceleration_mps2 * dt_value,
    )
    lateral_limit = config.lateral_acceleration_mps2 * dt_value
    ellipse_radius = jnp.sqrt(
        (longitudinal / jnp.maximum(longitudinal_limit, _DIV_EPS)) ** 2
        + (lateral_magnitude / jnp.maximum(lateral_limit, _DIV_EPS)) ** 2
    )
    scale = jnp.reciprocal(jnp.maximum(ellipse_radius, 1.0))
    feasible_delta = longitudinal * scale * movement_direction + lateral * scale
    return velocity + jnp.where(movement_enabled[:, None], feasible_delta, 0.0)


def dive_speed_cap(
    max_speed: jax.Array,
    dive_remaining_s: jax.Array,
    physics: PlayerPhysics = _DEFAULT_PLAYER_PHYSICS,
) -> jax.Array:
    """Speed cap while a keeper gets up after a dive; ``max_speed`` when not down."""

    max_speed = jnp.asarray(max_speed, jnp.float32)
    remaining = jnp.maximum(jnp.asarray(dive_remaining_s, jnp.float32), 0.0)
    rising = max_speed - jnp.float32(physics.getup_speed_gain_mps2) * remaining
    capped = jnp.clip(rising, jnp.float32(physics.dive_floor_speed_mps), max_speed)
    return jnp.where(remaining > 0.0, jnp.minimum(capped, max_speed), max_speed)


def step_locomotion(
    players: PlayerState,
    roster: RosterState,
    desired_velocity: jax.Array,
    movement_enabled: jax.Array,
    field_half_extent: jax.Array,
    *,
    dt: float,
    boundary_margin_m: float = 0.0,
    physics: PlayerPhysics = _DEFAULT_PLAYER_PHYSICS,
    long_stamina: LongStamina = _DEFAULT_LONG_STAMINA,
    short_stamina: ShortStamina = _DEFAULT_SHORT_STAMINA,
    dive_remaining_s: jax.Array | None = None,
) -> PlayerState:
    """Update body turn, movement and stamina together for one physics substep.

    ``dive_remaining_s`` is the remaining get-up time after a dive. It only lowers the
    speed cap; the acceleration force (force_fraction) is set by fatigue alone.
    """

    active = players.active
    locomotion = active & jnp.asarray(movement_enabled, dtype=jnp.bool_)
    body_forward = _rotate_body_forward(
        players.body_forward,
        desired_velocity,
        locomotion,
        maximum_turn_radians=jnp.asarray(
            physics.body_turn_rate_max_radps * dt, dtype=jnp.float32
        ),
    )
    speed_limit = effective_speed_limit(
        roster.max_speed,
        players.stamina_long,
        players.stamina_short,
        long=long_stamina,
        short=short_stamina,
    )
    # Fatigue scales the force end of the force-velocity line by the same
    # fraction as its speed end (README "Player stamina").
    fatigue_fraction = speed_limit / jnp.maximum(
        jnp.asarray(roster.max_speed, jnp.float32), _DIV_EPS
    )
    if dive_remaining_s is not None:
        speed_limit = jnp.minimum(
            speed_limit, dive_speed_cap(roster.max_speed, dive_remaining_s, physics)
        )
    velocity = step_velocity(
        players.velocity,
        desired_velocity,
        speed_limit,
        locomotion,
        dt=dt,
        config=physics,
        force_fraction=fatigue_fraction,
    )
    velocity = jnp.where(active[:, None], velocity, 0.0)
    free_position = players.position + jnp.asarray(dt, dtype=jnp.float32) * velocity
    bound = jnp.asarray(field_half_extent, dtype=jnp.float32) + jnp.asarray(
        boundary_margin_m, dtype=jnp.float32
    )
    position = jnp.clip(free_position, -bound, bound)
    velocity = jnp.where(position != free_position, 0.0, velocity)
    position = jnp.where(active[:, None], position, players.position)
    kinematics = compute_kinematics(velocity, players.velocity, dt=dt)
    stamina = step_stamina_from_kinematics(
        players.stamina_long,
        players.stamina_short,
        players.stamina_short_slow,
        kinematics,
        active,
        locomotion,
        roster.max_speed,
        roster.endurance_factor,
        dt=dt,
        long=long_stamina,
        short=short_stamina,
    )
    return players._replace(
        position=position.astype(jnp.float32),
        velocity=velocity.astype(jnp.float32),
        body_forward=body_forward,
        stamina_long=stamina.long.astype(jnp.float32),
        stamina_short=stamina.short.astype(jnp.float32),
        stamina_short_slow=stamina.short_slow.astype(jnp.float32),
    )


__all__ = [
    "PlayerPhysics",
    "decode_desired_velocity",
    "dive_speed_cap",
    "step_locomotion",
    "step_velocity",
]

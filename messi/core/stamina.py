"""Pure JAX kernel that updates two-timescale player stamina."""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from messi.core import vec
from messi.core.numeric import require_float32_representable
from messi.core.timebase import DEFAULT_MATCH_DURATION_SECONDS


@dataclass(frozen=True, slots=True)
class LongStamina:
    """Match-scale workload and sustained speed response.

    reference_workload is a typical full-match outfield workload, so a player who plays the
    whole match at a realistic work rate ends near end_frac long stamina. vmax_floor matches
    the post-match sprint speed decrement at that depletion (Silva et al. 2018). See README
    "Player stamina".
    """

    sprint_speed: float = 5.5
    sprint_mult: float = 3.0
    idle_load: float = 0.12
    speed_ref: float = 2.4
    speed_load: float = 0.90
    accel_ref: float = 4.0
    accel_load: float = 0.10
    vmax_floor: float = 0.968
    end_frac: float = 0.05
    tail_knee: float = 0.20
    reference_duration_s: float = DEFAULT_MATCH_DURATION_SECONDS
    reference_workload: float = 0.83

    def __post_init__(self) -> None:
        _canonicalize_float32_fields(
            self,
            (
                "sprint_speed",
                "sprint_mult",
                "idle_load",
                "speed_ref",
                "speed_load",
                "accel_ref",
                "accel_load",
                "vmax_floor",
                "end_frac",
                "tail_knee",
                "reference_duration_s",
                "reference_workload",
            ),
        )
        _validate_long_stamina(self)


@dataclass(frozen=True, slots=True)
class ShortStamina:
    """Sprint depletion and recovery, and instantaneous speed headroom.

    Short stamina S is the weighted sum of a fast store F and a slow store R
    (S = (1 - slow_fraction) F + slow_fraction R). Sprinting drains both stores at the same
    rate, and each store recovers with its own time constant, following the two-phase
    phosphocreatine resynthesis (Harris et al. 1976). recovery_tau_s comes from the fast
    half-life; the other values are fitted to repeated-sprint protocols (Balsom et al.
    1992). The speed cap drops only when S falls below headroom_knee. See README
    "Player stamina".
    """

    vmax_floor: float = 0.70
    headroom_knee: float = 0.55
    depletion_s: float = 18.0
    depletion_speed_frac: float = 0.78
    speed_exponent: float = 2.0
    accel_ref: float = 6.0
    accel_load: float = 0.20
    recovery_tau_s: float = 31.7
    slow_recovery_tau_s: float = 420.0
    slow_fraction: float = 0.80
    recovery_speed_frac: float = 0.70
    recovery_exponent: float = 1.0

    def __post_init__(self) -> None:
        _canonicalize_float32_fields(
            self,
            (
                "vmax_floor",
                "headroom_knee",
                "depletion_s",
                "depletion_speed_frac",
                "speed_exponent",
                "accel_ref",
                "accel_load",
                "recovery_tau_s",
                "slow_recovery_tau_s",
                "slow_fraction",
                "recovery_speed_frac",
                "recovery_exponent",
            ),
        )
        _validate_short_stamina(self)


class StaminaState(NamedTuple):
    long: jax.Array
    short: jax.Array
    short_slow: jax.Array


class Kinematics(NamedTuple):
    """Per-player kinematics shared by movement and stamina."""

    speed: jax.Array
    previous_speed: jax.Array
    acceleration: jax.Array
    positive_speed_acceleration: jax.Array


def _finite(name: str, value: float) -> float:
    return require_float32_representable(name, value)


def _canonicalize_float32_fields(config, names: tuple[str, ...]) -> None:
    for name in names:
        object.__setattr__(
            config, name, float(np.float32(_finite(name, getattr(config, name))))
        )


def _positive(name: str, value: float) -> float:
    result = _finite(name, value)
    if result <= 0.0:
        raise ValueError(f"{name} must be greater than 0")
    return result


def _unit(name: str, value: float, *, open_interval: bool = False) -> float:
    result = _finite(name, value)
    valid = 0.0 < result < 1.0 if open_interval else 0.0 <= result <= 1.0
    if not valid:
        interval = "(0, 1)" if open_interval else "[0, 1]"
        raise ValueError(f"{name} must lie in the {interval} interval")
    return result


def _long_drain_base(config: LongStamina) -> float:
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        denominator = np.float32(config.reference_duration_s) * np.float32(
            config.reference_workload
        )
        drain_base = np.float32(
            (1.0 - config.end_frac)
            / (config.reference_duration_s * config.reference_workload)
        )
    if not np.isfinite(denominator) or denominator <= 0.0:
        raise ValueError(
            "reference_duration_s * reference_workload must be finite and positive in float32"
        )
    if not np.isfinite(drain_base) or drain_base <= 0.0:
        raise ValueError("long stamina drain_base must be finite and positive in float32")
    return float(drain_base)


def _long_tail_decay(config: LongStamina) -> float:
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        tail_decay = np.float32(
            math.log(config.tail_knee / config.end_frac)
            / (config.tail_knee - config.end_frac)
        )
    if not np.isfinite(tail_decay) or tail_decay <= 0.0:
        raise ValueError("long stamina tail decay must be finite and positive in float32")
    return float(tail_decay)


def _validate_long_stamina(config: LongStamina) -> None:
    for name in (
        "sprint_speed",
        "sprint_mult",
        "speed_ref",
        "accel_ref",
        "reference_duration_s",
        "reference_workload",
    ):
        _positive(name, getattr(config, name))
    for name in ("idle_load", "speed_load", "accel_load"):
        if _finite(name, getattr(config, name)) < 0.0:
            raise ValueError(f"{name} must be at least 0")
    if config.sprint_mult < 1.0:
        raise ValueError("sprint_mult must be at least 1")
    _unit("vmax_floor", config.vmax_floor, open_interval=True)
    _unit("end_frac", config.end_frac, open_interval=True)
    _unit("tail_knee", config.tail_knee, open_interval=True)
    if config.end_frac >= config.tail_knee:
        raise ValueError("end_frac must be less than tail_knee")
    _long_drain_base(config)
    _long_tail_decay(config)


def _validate_short_stamina(config: ShortStamina) -> None:
    for name in (
        "depletion_s",
        "speed_exponent",
        "accel_ref",
        "recovery_tau_s",
        "slow_recovery_tau_s",
        "recovery_exponent",
    ):
        _positive(name, getattr(config, name))
    if _finite("accel_load", config.accel_load) < 0.0:
        raise ValueError("accel_load must be at least 0")
    for name in (
        "vmax_floor",
        "headroom_knee",
        "depletion_speed_frac",
        "recovery_speed_frac",
        "slow_fraction",
    ):
        _unit(name, getattr(config, name), open_interval=True)
    if config.slow_recovery_tau_s < config.recovery_tau_s:
        raise ValueError("slow_recovery_tau_s must be at least recovery_tau_s")


_DEFAULT_LONG_STAMINA = LongStamina()
_DEFAULT_SHORT_STAMINA = ShortStamina()


def compute_kinematics(
    velocity: jax.Array,
    previous_velocity: jax.Array,
    *,
    dt: float,
) -> Kinematics:
    """Compute norms once so movement and stamina do not recompute them."""

    velocity = jnp.asarray(velocity, dtype=jnp.float32)
    previous_velocity = jnp.asarray(previous_velocity, dtype=jnp.float32)
    dt_value = jnp.asarray(dt, dtype=jnp.float32)
    speed = vec.norm(velocity)
    previous_speed = vec.norm(previous_velocity)
    acceleration = vec.norm((velocity - previous_velocity) / dt_value)
    positive = jnp.maximum((speed - previous_speed) / dt_value, 0.0)
    return Kinematics(speed, previous_speed, acceleration, positive)


def effective_speed_limit(
    max_speed: jax.Array,
    stamina_long: jax.Array,
    stamina_short: jax.Array,
    *,
    long: LongStamina = _DEFAULT_LONG_STAMINA,
    short: ShortStamina = _DEFAULT_SHORT_STAMINA,
) -> jax.Array:
    """Return the instantaneous self-propelled speed allowed by both stamina stores."""

    sustained_fraction = long.vmax_floor + (1.0 - long.vmax_floor) * jnp.clip(
        stamina_long, 0.0, 1.0
    )
    x = jnp.clip(stamina_short / short.headroom_knee, 0.0, 1.0)
    headroom = x * x * (3.0 - 2.0 * x)
    short_fraction = short.vmax_floor + (1.0 - short.vmax_floor) * headroom
    return jnp.asarray(max_speed, dtype=jnp.float32) * sustained_fraction * short_fraction


def _long_after_drain(
    stamina: jax.Array,
    nominal_drain: jax.Array,
    config: LongStamina,
) -> jax.Array:
    linear_room = jnp.maximum(stamina - config.tail_knee, 0.0)
    tail_decay = _long_tail_decay(config)
    linear_next = stamina - nominal_drain
    tail_start = jnp.minimum(stamina, config.tail_knee)
    tail_drain = jnp.maximum(nominal_drain - linear_room, 0.0)
    tail_next = tail_start * jnp.exp(-tail_decay * tail_drain)
    return jnp.clip(
        jnp.where(nominal_drain <= linear_room, linear_next, tail_next), 0.0, 1.0
    )


def _short_stores(
    stamina_short: jax.Array,
    stamina_short_slow: jax.Array,
    short: ShortStamina,
) -> tuple[jax.Array, jax.Array]:
    """Recover (F, R) while preserving S.

    If S and R were set independently so that F = (S - w R) / (1 - w) falls outside [0, 1],
    R is projected onto the interval consistent with S, [(S - (1 - w)) / w, S / w], so S
    stays unchanged.
    """

    w = short.slow_fraction
    total = jnp.clip(jnp.asarray(stamina_short, jnp.float32), 0.0, 1.0)
    slow = jnp.clip(
        jnp.asarray(stamina_short_slow, jnp.float32),
        jnp.maximum((total - (1.0 - w)) / w, 0.0),
        jnp.minimum(total / w, 1.0),
    )
    fast = jnp.clip((total - w * slow) / (1.0 - w), 0.0, 1.0)
    return fast, slow


def short_fast_store(
    stamina_short: jax.Array,
    stamina_short_slow: jax.Array,
    *,
    short: ShortStamina = _DEFAULT_SHORT_STAMINA,
) -> jax.Array:
    """Recover the fast store F = (S - w R) / (1 - w) from S and the slow store R."""

    return _short_stores(stamina_short, stamina_short_slow, short)[0]


def _combine_short(fast: jax.Array, slow: jax.Array, short: ShortStamina) -> jax.Array:
    return jnp.clip(
        (1.0 - short.slow_fraction) * fast + short.slow_fraction * slow, 0.0, 1.0
    )


def step_stamina_from_kinematics(
    stamina_long: jax.Array,
    stamina_short: jax.Array,
    stamina_short_slow: jax.Array,
    kinematics: Kinematics,
    active: jax.Array,
    locomotion: jax.Array,
    max_speed: jax.Array,
    endurance_factor: jax.Array,
    *,
    dt: float,
    long: LongStamina = _DEFAULT_LONG_STAMINA,
    short: ShortStamina = _DEFAULT_SHORT_STAMINA,
) -> StaminaState:
    """Update both stamina stores once from precomputed kinematics."""

    speed = kinematics.speed
    self_driven = jnp.asarray(active, dtype=jnp.bool_) & jnp.asarray(
        locomotion, dtype=jnp.bool_
    )
    sprint_excess = jnp.clip((speed - long.sprint_speed) / long.sprint_speed, 0.0, 2.0)
    sprint_load = jnp.where(
        speed > long.sprint_speed,
        (long.sprint_mult - 1.0) * sprint_excess,
        0.0,
    )
    speed_load = long.speed_load * jnp.clip(speed / long.speed_ref, 0.0, 4.0)
    acceleration_load = (
        long.accel_load
        * jnp.clip(kinematics.acceleration / long.accel_ref, 0.0, 4.0) ** 2
    )
    workload = jnp.where(
        active,
        long.idle_load
        + jnp.where(self_driven, sprint_load + speed_load + acceleration_load, 0.0),
        0.0,
    )
    drain_base = _long_drain_base(long)
    endurance_reciprocal = jnp.reciprocal(endurance_factor)
    next_long = _long_after_drain(
        stamina_long,
        jnp.asarray(dt, dtype=jnp.float32)
        * drain_base
        * workload
        * endurance_reciprocal,
        long,
    )

    sustained = max_speed * (
        long.vmax_floor + (1.0 - long.vmax_floor) * jnp.clip(stamina_long, 0.0, 1.0)
    )
    speed_fraction = speed / jnp.maximum(sustained, 1.0e-6)
    speed_intensity = (
        jnp.clip(
            (speed_fraction - short.depletion_speed_frac)
            / (1.0 - short.depletion_speed_frac),
            0.0,
            1.0,
        )
        ** short.speed_exponent
    )
    acceleration_intensity = short.accel_load * jnp.clip(
        kinematics.positive_speed_acceleration / short.accel_ref, 0.0, 1.0
    )
    short_load = jnp.where(
        self_driven, jnp.clip(speed_intensity + acceleration_intensity, 0.0, 2.0), 0.0
    )
    drain_rate = short_load / short.depletion_s * endurance_reciprocal
    recovery_speed_fraction = jnp.where(self_driven, speed_fraction, 0.0)
    recovery_factor = (
        jnp.clip(1.0 - recovery_speed_fraction / short.recovery_speed_frac, 0.0, 1.0)
        ** short.recovery_exponent
    )
    dt_value = jnp.asarray(dt, dtype=jnp.float32)
    recovery = jnp.where(active, recovery_factor, 0.0) * dt_value
    drain = drain_rate * dt_value
    fast, slow = _short_stores(stamina_short, stamina_short_slow, short)
    next_fast = jnp.clip(
        fast + (1.0 - fast) * recovery / short.recovery_tau_s - drain, 0.0, 1.0
    )
    next_slow = jnp.clip(
        slow + (1.0 - slow) * recovery / short.slow_recovery_tau_s - drain, 0.0, 1.0
    )
    return StaminaState(next_long, _combine_short(next_fast, next_slow, short), next_slow)


def recover_short_stamina_at_rest(
    stamina_short: jax.Array,
    stamina_short_slow: jax.Array,
    rest_seconds: float | jax.Array,
    *,
    short: ShortStamina = _DEFAULT_SHORT_STAMINA,
) -> tuple[jax.Array, jax.Array]:
    """Apply the analytic solution of the at-rest recovery ODE to both stores and return (S, R)."""

    if isinstance(rest_seconds, numbers.Real) and (
        isinstance(rest_seconds, bool)
        or not math.isfinite(rest_seconds)
        or rest_seconds < 0.0
    ):
        raise ValueError("rest_seconds must be a finite real number of at least 0")
    seconds = jnp.maximum(jnp.asarray(rest_seconds, dtype=jnp.float32), 0.0)
    fast, slow = _short_stores(stamina_short, stamina_short_slow, short)
    fast = 1.0 - (1.0 - fast) * jnp.exp(-seconds / short.recovery_tau_s)
    slow = jnp.clip(
        1.0 - (1.0 - slow) * jnp.exp(-seconds / short.slow_recovery_tau_s), 0.0, 1.0
    )
    return _combine_short(fast, slow, short), slow


__all__ = [
    "Kinematics",
    "LongStamina",
    "ShortStamina",
    "StaminaState",
    "compute_kinematics",
    "effective_speed_limit",
    "recover_short_stamina_at_rest",
    "short_fast_store",
    "step_stamina_from_kinematics",
]

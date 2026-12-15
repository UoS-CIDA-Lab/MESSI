"""Stable address contract for reproducible environment random streams."""

from __future__ import annotations

import os
from enum import IntEnum
from types import MappingProxyType

import jax
import jax.numpy as jnp
import numpy as np

RANDOM_EVENT_SCHEMA = "messi.random-event/2"
_MAX_FOLD_IN_ADDRESS = int(np.iinfo(np.uint32).max)


class RandomEvent(IntEnum):
    """Append-only addresses of stochastic mechanisms."""

    ACTIVE_ROSTER_SAMPLING = 0x41435456
    BENCH_ROSTER_SAMPLING = 0x42454E43
    RESTART_TAKER = 0x54414B52
    CONTEST_FOUL = 0x464F554C
    CONTEST_FOUL_ACTOR = 0x46414354
    CONTEST_SUCCESS = 0x0057494E
    CONTEST_DEFLECTION = 0x4445464C
    CONTEST_CARD = 0x43415244
    CONTEST_CARD_COLOUR = 0x434F4C52
    CONTEST_WINNER = 0x57494E52
    CONTEST_OUTCOME = 0x4F555443
    BODY_FOUL = 0x424F4459
    BODY_CARD = 0x42434152
    BODY_CARD_COLOUR = 0x42434F4C
    OPENING_CANDIDATE = 0x4F50454E
    OPENING_FORMATION = 0x464F524D
    OPENING_PLAYER_LINE = 0x4C494E45
    OPENING_REGION = 0x52454749
    MANAGER_SUBSTITUTION = 0x53554253
    MANAGER_SUBSTITUTION_TIMING = 0x54494D45
    MANAGER_SUBSTITUTION_OUTGOING = 0x4F555447
    MANAGER_SUBSTITUTION_INCOMING = 0x494E434D
    POLICY_ATTACK_PATTERN = 0x4154504E
    POLICY_CARRY_COMMIT = 0x434D4954
    POLICY_CARRIER_DECISION = 0x43415252
    POLICY_ATTACK_EPISODE = 0x41544550
    POLICY_RUN_BEHIND = 0x52554E52
    POLICY_CHALLENGE = 0x5441434B
    POLICY_DEEP_CLEAR = 0x434C4541
    POLICY_OFFSIDE_TIMING = 0x4F465344
    POLICY_RESTART_DECISION = 0x52535452
    POLICY_REBOUND_SHOT = 0x52425348
    POLICY_REBOUND_CHOICE = 0x52424348
    POLICY_RECEIVER = 0x52454356
    POLICY_MACRO = 0x4D414352
    POLICY_DRIBBLE_DIRECTION = 0x44524942
    POLICY_CLEAR_DIRECTION = 0x434C5244
    POLICY_SHOT_PORTION = 0x53484F54
    POLICY_CURVE = 0x43555256
    POLICY_SHOT_DIRECTION = 0x53484452
    POLICY_SHOT_LAUNCH = 0x53484C4E
    POLICY_GOALKEEPER_DISTRIBUTION = 0x474B4449
    POLICY_GROUND_RESTART = 0x47524E44
    POLICY_AERIAL_RESTART = 0x4145524C
    POLICY_GOALKEEPER_KICK = 0x474B4943
    POLICY_GOAL_TARGET = 0x474F414C
    AERIAL_DUEL_WINNER = 0x41455257
    AERIAL_DUEL_FOUL = 0x41454655
    GROUND_DUEL_WINNER = 0x47445557
    GROUND_DUEL_FOUL = 0x47444655
    POSSESSION_LOSS_RECOVERY = 0x504C5243


RANDOM_EVENT_NAMES = tuple(event.name.lower() for event in RandomEvent)
RANDOM_EVENT_ADDRESSES = MappingProxyType(
    {name.lower(): int(event) for name, event in RandomEvent.__members__.items()}
)


_AUTOTUNE_FLAG_NAME = "--xla_gpu_autotune_level"
_AUTOTUNE_FLAG = f"{_AUTOTUNE_FLAG_NAME}=0"
_EXPERIMENTAL_AUTOTUNE_FLAG = f"{_AUTOTUNE_FLAG_NAME}=4"
_EXPERIMENTAL_AUTOTUNE_OPT_IN = "MESSI_PHASE_M_ALLOW_AUTOTUNE_4"
_autotuning_checked = False


def _autotuning_tokens(xla_flags: str) -> list[str]:
    return [
        token
        for token in xla_flags.split()
        if token == _AUTOTUNE_FLAG_NAME
        or token.startswith(f"{_AUTOTUNE_FLAG_NAME}=")
    ]


def _has_deterministic_autotuning(xla_flags: str) -> bool:
    """Check that exactly one autotune-disabling token is present."""

    return _autotuning_tokens(xla_flags) == [_AUTOTUNE_FLAG]


def _has_opted_in_autotuning(xla_flags: str) -> bool:
    """Allow level 4 only with the explicit opt-in environment variable."""

    return (os.environ.get(_EXPERIMENTAL_AUTOTUNE_OPT_IN) == "1"
            and _autotuning_tokens(xla_flags) == [_EXPERIMENTAL_AUTOTUNE_FLAG])


def require_deterministic_autotuning() -> None:
    """Require GPU autotuning to be disabled, or the explicit level-4 opt-in.

    XLA picks GEMM algorithms by measurement at compile time, and the choice can differ
    between runs. Long rollouts are chaotic, so a change in the last bit can change even
    the goal count of the same seed.

    ``--xla_gpu_autotune_level=0`` has negligible cost, unlike the much slower global
    ``--xla_gpu_deterministic_ops=true``.

    Autotune level 4 can choose different paths per compilation, so it needs a separate
    opt-in.
    """

    global _autotuning_checked
    if _autotuning_checked:
        return
    xla_flags = os.environ.get("XLA_FLAGS", "")
    if (_has_deterministic_autotuning(xla_flags)
            or _has_opted_in_autotuning(xla_flags)):
        _autotuning_checked = True
        return
    try:
        platforms = {device.platform for device in jax.devices()}
    except RuntimeError:  # No backend means nothing to check.
        _autotuning_checked = True
        return
    if not platforms & {"gpu", "cuda", "rocm"}:
        _autotuning_checked = True
        return
    raise RuntimeError(
        "On GPU, MESSI requires XLA_FLAGS to contain exactly one "
        "--xla_gpu_autotune_level=0 token, with no duplicate of another value. "
        "With autotuning on, rollouts of the same seed differ between runs and "
        "candidate comparisons become meaningless. To allow level 4, set "
        "MESSI_PHASE_M_ALLOW_AUTOTUNE_4=1 explicitly"
    )


def validate_prng_key(
    key: jax.Array,
    *,
    name: str = "key",
    batch_size: int | None = None,
) -> jax.Array:
    """Validate the Threefry key contract for a scalar key or a fixed batch."""

    if bool(jax.config.jax_threefry_partitionable):
        raise RuntimeError(
            "MESSI requires JAX_THREEFRY_PARTITIONABLE=0. Enabling it changes "
            "seeded environment trajectories"
        )
    require_deterministic_autotuning()
    if not isinstance(key, (jax.Array, jax.core.Tracer, np.ndarray)):
        raise TypeError(f"{name} must be a JAX PRNG key")
    try:
        key_dtype = key.dtype
        key_shape = key.shape
        typed_key = jax.dtypes.issubdtype(key_dtype, jax.dtypes.prng_key)
    except (AttributeError, TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a JAX PRNG key") from exc
    if typed_key:
        try:
            implementation = jax.random.key_impl(key)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{name} must be a JAX PRNG key") from exc
        expected_shape = () if batch_size is None else (batch_size,)
    else:
        if key_dtype != jnp.uint32:
            raise TypeError(f"{name} must be a JAX PRNG key")
        implementation = jax.config.jax_default_prng_impl
        expected_shape = (2,) if batch_size is None else (batch_size, 2)
    if str(implementation) != "threefry2x32":
        raise ValueError(
            f"{name} must use threefry2x32 for reproducibility: {implementation}"
        )
    if key_shape != expected_shape:
        description = (
            "a single non-batched" if batch_size is None else f"exactly {batch_size} batched"
        )
        raise TypeError(f"{name} must hold {description} threefry2x32 PRNG key(s)")
    return key


def _validate_host_random_address(value: object, *, name: str) -> object:
    if isinstance(value, (jax.Array, jax.core.Tracer)):
        return value
    try:
        host = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a non-bool integer scalar") from exc
    if host.shape != ():
        return value
    if not np.issubdtype(host.dtype, np.integer) or np.issubdtype(host.dtype, np.bool_):
        return value
    integer = int(host)
    if not 0 <= integer <= _MAX_FOLD_IN_ADDRESS:
        raise ValueError(
            f"{name} must be in [0, {_MAX_FOLD_IN_ADDRESS}]: {integer}"
        )
    return np.uint32(integer)


def frame_random_key(match_key: jax.Array, control_tick: jax.Array) -> jax.Array:
    """Build a frame key from the fixed match key and the absolute control tick."""

    validate_prng_key(match_key, name="match_key")
    control_tick = _validate_host_random_address(control_tick, name="control_tick")
    return _frame_random_key_unchecked(match_key, control_tick)


def _frame_random_key_unchecked(
    match_key: jax.Array, control_tick: jax.Array
) -> jax.Array:
    tick = jnp.asarray(control_tick)
    if tick.shape != ():
        raise ValueError("control_tick must be a scalar")
    if not jnp.issubdtype(tick.dtype, jnp.integer) or tick.dtype == jnp.bool_:
        raise TypeError("control_tick must have a non-bool integer dtype")
    if tick.dtype.itemsize > np.dtype(np.uint32).itemsize:
        raise TypeError("control_tick must have an integer dtype of at most 32 bits")
    return jax.random.fold_in(match_key, tick.astype(jnp.uint32))


def event_random_key(
    base_key: jax.Array,
    event: RandomEvent,
    *addresses: jax.Array,
) -> jax.Array:
    """Fold a named event and causal scalar addresses into the key, in order."""

    if not isinstance(event, RandomEvent):
        raise TypeError("event must be a RandomEvent")
    validate_prng_key(base_key, name="base_key")
    addresses = tuple(
        _validate_host_random_address(address, name=f"addresses[{index}]")
        for index, address in enumerate(addresses)
    )
    return _event_random_key_unchecked(base_key, event, *addresses)


def _event_random_key_unchecked(
    base_key: jax.Array,
    event: RandomEvent,
    *addresses: jax.Array,
) -> jax.Array:
    if not isinstance(event, RandomEvent):
        raise TypeError("event must be a RandomEvent")
    key = jax.random.fold_in(base_key, jnp.uint32(int(event)))
    for address in addresses:
        value = jnp.asarray(address)
        if value.shape != ():
            raise ValueError("random event addresses must be scalars")
        if not jnp.issubdtype(value.dtype, jnp.integer) or value.dtype == jnp.bool_:
            raise TypeError("random event addresses must have an integer dtype")
        if value.dtype.itemsize > np.dtype(np.uint32).itemsize:
            raise TypeError("random event addresses must have an integer dtype of at most 32 bits")
        key = jax.random.fold_in(key, value.astype(jnp.uint32))
    return key


__all__ = [
    "RANDOM_EVENT_ADDRESSES",
    "RANDOM_EVENT_NAMES",
    "RANDOM_EVENT_SCHEMA",
    "RandomEvent",
    "event_random_key",
    "frame_random_key",
    "require_deterministic_autotuning",
    "validate_prng_key",
]

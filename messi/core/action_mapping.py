"""Invertible mapping of the normalized continuous action box."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp


class RadialControl(NamedTuple):
    """Two-axis command split into a unit direction and an isotropic power."""

    direction: jax.Array
    power: jax.Array


def _nonzero_l2(vector: jax.Array) -> jax.Array:
    """Exact L2 norm that stays finite at 0."""

    squared = jnp.sum(vector * vector, axis=-1, keepdims=True)
    return jnp.sqrt(squared + (squared == 0.0).astype(vector.dtype))


def linf_radial_decode(vector: jax.Array) -> RadialControl:
    """Convert a `[-1, 1]^2` command into a unit direction and an L-infinity power."""

    vector = jnp.asarray(vector, dtype=jnp.float32)
    direction = vector / _nonzero_l2(vector)
    power = jnp.max(jnp.abs(vector), axis=-1)
    return RadialControl(direction=direction, power=power)


def linf_radial_encode(direction: jax.Array, power: jax.Array) -> jax.Array:
    """Convert direction and power into the square representation of `linf_radial_decode`."""

    direction = jnp.asarray(direction, dtype=jnp.float32)
    power = jnp.asarray(power, dtype=jnp.float32)
    unit_direction = direction / _nonzero_l2(direction)
    linf = jnp.max(jnp.abs(unit_direction), axis=-1, keepdims=True)
    safe_linf = jnp.where(linf > 0.0, linf, 1.0)
    encoded = unit_direction * (jnp.clip(power, 0.0, 1.0)[..., None] / safe_linf)
    return jnp.where(linf > 0.0, encoded, 0.0).astype(jnp.float32)


def signed_to_unit(value: jax.Array) -> jax.Array:
    """Map a normalized `[-1, 1]` scalar to `[0, 1]`."""

    value = jnp.asarray(value, dtype=jnp.float32)
    return (jnp.clip(value, -1.0, 1.0) + 1.0) * 0.5


__all__ = [
    "RadialControl",
    "linf_radial_decode",
    "linf_radial_encode",
    "signed_to_unit",
]

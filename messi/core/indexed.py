"""Single-slot updates without scatter kernels.

``array.at[i].set(v)`` / ``.add(v)`` with a traced ``i`` lowers to a scatter, a kernel of its own on the GPU (under
vmap, one per call site per physics substep). For an index already clipped into range, comparing every slot with
``i`` gives the same array with an elementwise select XLA fuses into its neighbours.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def _hit(array: jax.Array, index: jax.Array) -> jax.Array:
    hit = jnp.arange(array.shape[0], dtype=jnp.int32) == jnp.asarray(index, jnp.int32)
    return hit.reshape(hit.shape + (1,) * (array.ndim - 1))


def set_at(array: jax.Array, index: jax.Array, value) -> jax.Array:
    """``array.at[index].set(value)`` for ``0 <= index < len(array)``."""

    return jnp.where(_hit(array, index), jnp.asarray(value).astype(array.dtype), array)


def add_at(array: jax.Array, index: jax.Array, value) -> jax.Array:
    """``array.at[index].add(value)`` for ``0 <= index < len(array)``."""

    return jnp.where(_hit(array, index), (array + value).astype(array.dtype), array)

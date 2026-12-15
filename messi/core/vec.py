"""Sums over a short trailing vector axis (2 or 3 components) written out.

``jnp.sum(x * x, axis=-1)``, ``jnp.dot`` and ``jnp.linalg.norm`` over a tiny axis lower to reduce ops, each a GPU
kernel of its own under ``vmap`` (an environment substep has hundreds of them). The written-out sums are elementwise
and fuse with their neighbours. They add the components left to right like the sequential reduce does, and
:func:`dot` maps -0 to +0 because a reduce that starts from +0 never returns -0.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def _check(size: int) -> None:
    if size not in (2, 3):
        raise ValueError(f"vec helpers are for 2- or 3-vectors, got a trailing axis of {size}")


def sum_squares(vector: jax.Array) -> jax.Array:
    """``jnp.sum(vector * vector, axis=-1)``."""

    _check(vector.shape[-1])
    total = vector[..., 0] * vector[..., 0]
    for k in range(1, vector.shape[-1]):
        total = total + vector[..., k] * vector[..., k]
    return total


def dot(first: jax.Array, second: jax.Array) -> jax.Array:
    """``jnp.sum(first * second, axis=-1)`` (``jnp.dot`` for two vectors), broadcasting leading axes."""

    _check(max(first.shape[-1], second.shape[-1]))
    total = first[..., 0] * second[..., 0]
    for k in range(1, max(first.shape[-1], second.shape[-1])):
        total = total + first[..., k] * second[..., k]
    return jnp.where(total == 0.0, jnp.zeros((), total.dtype), total)


def norm(vector: jax.Array) -> jax.Array:
    """``jnp.linalg.norm(vector, axis=-1)``."""

    return jnp.sqrt(sum_squares(vector))

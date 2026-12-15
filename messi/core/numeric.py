"""Host-only numeric validation for public float32 configuration values."""

from __future__ import annotations

import math
from numbers import Integral, Real

import numpy as np

_MAX_INT32 = (1 << 31) - 1


def require_bounded_integer(
    name: str,
    value: Integral,
    *,
    minimum: int,
    maximum: int = _MAX_INT32,
) -> int:
    """Validate a non-bool integer against an inclusive host range and canonicalize it."""

    if isinstance(minimum, bool) or not isinstance(minimum, Integral):
        raise TypeError("minimum must be a non-bool integer")
    if isinstance(maximum, bool) or not isinstance(maximum, Integral):
        raise TypeError("maximum must be a non-bool integer")
    minimum = int(minimum)
    maximum = int(maximum)
    if minimum > maximum:
        raise ValueError("minimum must not exceed maximum")
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be a non-bool integer")
    result = int(value)
    if not minimum <= result <= maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}]")
    return result


def require_float32_representable(name: str, value: Real) -> float:
    """Validate a finite real that does not become infinity or zero in float32."""

    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        represented = np.float32(result)
    if not np.isfinite(represented):
        raise ValueError(f"{name} must stay finite in float32")
    if result != 0.0 and float(represented) == 0.0:
        raise ValueError(f"{name} must not underflow to 0 in float32")
    return result


def require_float32_field_half_extent(
    value: object,
    *,
    name: str = "field_half_extent",
) -> tuple[float, float]:
    """Convert a static pitch extent into float32 values safe for physics and observation."""

    try:
        extent_input = np.asarray(value, dtype=object)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be two real numbers") from error
    if extent_input.shape != (2,):
        raise ValueError(f"{name} must have shape (2,)")
    half_x = require_float32_representable(f"{name}[0]", extent_input[0])
    half_y = require_float32_representable(f"{name}[1]", extent_input[1])
    if half_x <= 0.0 or half_y <= 0.0:
        raise ValueError(f"{name} must be positive")

    extent = np.asarray((half_x, half_y), dtype=np.float32)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        standard_scale = extent / np.asarray((52.5, 34.0), dtype=np.float32)
        relative_extent = np.float32(2.0) * extent
        maximum_distance_squared = np.sum(
            relative_extent * relative_extent, dtype=np.float32
        )
    if not np.all(np.isfinite(standard_scale)) or np.any(standard_scale <= 0.0):
        raise ValueError(
            f"{name} float32 scale relative to the standard pitch must be finite and positive"
        )
    if not np.isfinite(maximum_distance_squared) or maximum_distance_squared <= 0.0:
        raise ValueError(f"{name} float32 squared distance must be finite and positive")
    return float(extent[0]), float(extent[1])


__all__ = [
    "require_bounded_integer",
    "require_float32_field_half_extent",
    "require_float32_representable",
]

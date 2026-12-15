"""Strict JSON encode/decode helpers for public artifacts."""

from __future__ import annotations

import json
import math
from typing import Any


def _reject_constant(value: str):
    raise ValueError(f"JSON non-finite constants are not allowed: {value}")


def _finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"JSON number is outside the finite float range: {value}")
    return parsed


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def strict_json_dumps(value: Any, **kwargs) -> str:
    """Reject non-finite numbers while keeping the caller's formatting."""

    return json.dumps(value, allow_nan=False, **kwargs)


def strict_json_loads(value: str | bytes | bytearray) -> Any:
    """Read JSON, rejecting non-finite numbers and duplicate object keys."""

    return json.loads(
        value,
        parse_constant=_reject_constant,
        parse_float=_finite_float,
        object_pairs_hook=_unique_object,
    )

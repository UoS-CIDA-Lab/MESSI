"""Static configuration of player-player body collision."""

from __future__ import annotations

import math
from dataclasses import dataclass

from messi.core.numeric import require_float32_representable


@dataclass(frozen=True, slots=True)
class BodyCollision:
    """Collision envelope that builds an area-equivalent circle from torso dimensions."""

    shoulder_width_m: float = 0.50
    torso_depth_m: float = 0.20
    @property
    def effective_diameter_m(self) -> float:
        """Diameter of the circle with the same area as the capsule footprint."""

        core_length = self.shoulder_width_m - self.torso_depth_m
        area = (
            core_length * self.torso_depth_m + math.pi * (0.5 * self.torso_depth_m) ** 2
        )
        return 2.0 * math.sqrt(area / math.pi)

    def __post_init__(self) -> None:
        shoulder = require_float32_representable(
            "shoulder_width_m", self.shoulder_width_m
        )
        depth = require_float32_representable("torso_depth_m", self.torso_depth_m)
        if not 0.10 <= shoulder <= 0.80:
            raise ValueError("shoulder_width_m must be in [0.10, 0.80]")
        if not 0.05 <= depth <= shoulder:
            raise ValueError("torso_depth_m must be in [0.05, shoulder_width_m]")


@dataclass(frozen=True, slots=True)
class CollisionPhysics:
    """Collision impulse and bounded separation settings."""

    normal_restitution: float = 0.05
    separation_iterations: int = 1
    attribution_speed_margin_mps: float = 0.75
    attribution_speed_share: float = 0.60

    def __post_init__(self) -> None:
        restitution = require_float32_representable(
            "normal_restitution", self.normal_restitution
        )
        if not 0.0 <= restitution <= 1.0:
            raise ValueError("normal_restitution must be in [0, 1]")
        if (
            not isinstance(self.separation_iterations, int)
            or isinstance(self.separation_iterations, bool)
            or not 1 <= self.separation_iterations <= 8
        ):
            raise ValueError("separation_iterations must be an integer in [1, 8]")
        margin = require_float32_representable(
            "attribution_speed_margin_mps", self.attribution_speed_margin_mps
        )
        share = require_float32_representable(
            "attribution_speed_share", self.attribution_speed_share
        )
        if margin < 0.0:
            raise ValueError("attribution_speed_margin_mps must be non-negative")
        if not 0.5 <= share <= 1.0:
            raise ValueError("attribution_speed_share must be in [0.5, 1]")


__all__ = ["BodyCollision", "CollisionPhysics"]

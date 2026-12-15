"""One impulse-collision law for every ball-body touch.

Every touch is a 1-D collision along a contact normal ``n`` between the ball
(mass ``m``) and a body segment with effective mass ``M``, coefficient of
restitution ``e`` and velocity ``u``. With relative velocity ``w = v - u`` and
``w_n = w . n < 0`` (approaching), the ball receives

    dv = -(1 + e) M / (M + m) * w_n * n  -  f * unit(w_t)

where ``w_t`` is the tangential part of ``w``. Friction is Coulomb, as for the
goal frame: ``f = min(mu * |dv_n|, M / (M + m) * k / (1 + k) * |w_t|)`` with the
measured ball inertia ratio ``k`` (``BallPhysics.inertia_ratio``, 0.613; the second term stops at rolling
contact). Only the coefficients change between body parts. A deliberate strike
moves the segment along ``n`` at ``power * segment_speed_max`` relative to the
player and orients ``n`` so the ball leaves along the requested direction. A
passive touch uses ``power = 0``; a passive body hit uses the geometric normal.
A cushioned touch (control) chooses the segment speed that produces the
requested exit velocity. Touches are deterministic given the action: there is
no execution error or miscontrol draw.

Coefficient provenance (values marked "derived" were computed from published
pre/post-impact speeds; "proxy" values borrow another segment or sport):

- Foot: M 1.8 kg, e 0.74 (derived from Shinkai et al., ISBS 2008, instep and
  side-foot foot/ball speeds of two professionals; reproduces the ball/foot
  speed ratio 1.40 of Shinkai et al., ISBS 2006). The swing speed is not stored:
  it is ``kick_speed_max_mps / transfer`` (34.76 / 1.41 = 24.7 m/s; Shinkai
  2008 measured 21.9-24.3 m/s).
- Foot cushion: e 0.55 (derived from Iga & Nunome, ISBS 2016: side-foot stop of
  a 9.73 m/s ball to 0.52 m/s with a retracting foot).
- Head: M 10 kg, e 0.70 (Kristensen & Terp, ISBS 2001: impact mass 9.94 kg,
  e 0.7; Kristensen, ISBS 2002: 10.4-12.3 kg), head speed 5.1 m/s = mean + 1 SD
  of Teymouri et al. 2012 (3.61 +/- 1.51 m/s).
- Torso (chest): no direct evidence. Proxy M 10 kg (head impact mass includes
  the braced torso), e 0.55 (cushion value), speed 3.6 m/s (head mean).
- Goalkeeper hand: no goalkeeper evidence. Proxy from boxing straight punches:
  M 2.9 kg (Walilko et al. 2005), hand speed 9.2 m/s (Walilko 2005, Piorkowski
  et al. 2011); e 0.70 borrowed from the head.
- Friction coefficient 0.35: unsourced for body contact; the same value the
  goal frame and turf sliding use.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from messi.core import vec
from messi.core.numeric import require_float32_representable

_DIV_EPS = 1.0e-9
_SAFE_NORM_EPS = 1.0e-18

SEGMENT_FOOT = 0
SEGMENT_TORSO = 1
SEGMENT_HEAD = 2
SEGMENT_HAND = 3
STRIKE_BISECTION_STEPS = 8
STRIKE_LEVELS_PER_CALL = 4    # bisection levels per vectorised evaluation (see strike)
# Measured ball inertia ratio I / (m r^2), equal to BallPhysics.inertia_ratio
# (README "Ball spin"). ball.py imports this module's users, so it is repeated here.
_BALL_INERTIA_RATIO = 0.613


@dataclass(frozen=True, slots=True)
class SegmentImpact:
    """Collision coefficients of one body segment against the ball."""

    effective_mass_kg: float
    restitution: float
    cushion_restitution: float
    # Maximum segment speed along the normal, relative to the player's body.
    # ``None`` means "derive from the kick envelope" (foot only).
    segment_speed_max_mps: float | None

    def __post_init__(self) -> None:
        mass = require_float32_representable("effective_mass_kg", self.effective_mass_kg)
        if not 0.1 <= mass <= 100.0:
            raise ValueError("effective_mass_kg must be in [0.1, 100]")
        for name in ("restitution", "cushion_restitution"):
            value = require_float32_representable(name, getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.segment_speed_max_mps is not None:
            speed = require_float32_representable(
                "segment_speed_max_mps", self.segment_speed_max_mps
            )
            if not 0.0 <= speed <= 40.0:
                raise ValueError("segment_speed_max_mps must be in [0, 40]")

    def mass_ratio(self, ball_mass_kg: float) -> float:
        """M / (M + m)."""

        return self.effective_mass_kg / (self.effective_mass_kg + ball_mass_kg)

    def transfer(self, ball_mass_kg: float, *, cushion: bool = False) -> float:
        """(1 + e) M / (M + m): ball speed per unit of closing speed."""

        e = self.cushion_restitution if cushion else self.restitution
        return (1.0 + e) * self.mass_ratio(ball_mass_kg)


@dataclass(frozen=True, slots=True)
class BodyImpact:
    """Per-segment coefficients of the single ball-body collision law."""

    foot: SegmentImpact = SegmentImpact(1.8, 0.74, 0.55, None)
    torso: SegmentImpact = SegmentImpact(10.0, 0.55, 0.55, 3.6)
    head: SegmentImpact = SegmentImpact(10.0, 0.70, 0.70, 5.1)
    hand: SegmentImpact = SegmentImpact(2.9, 0.70, 0.70, 9.2)
    friction_coefficient: float = 0.35

    def __post_init__(self) -> None:
        for name, lower, upper in (
            ("friction_coefficient", 0.0, 2.0),
        ):
            value = require_float32_representable(name, getattr(self, name))
            if not lower <= value <= upper:
                raise ValueError(f"{name} must be in [{lower}, {upper}]")

    def segment(self, index: int) -> SegmentImpact:
        return (self.foot, self.torso, self.head, self.hand)[index]


DEFAULT_BODY_IMPACT = BodyImpact()


def _norm(x: jax.Array) -> jax.Array:
    return jnp.sqrt(vec.sum_squares(x) + _SAFE_NORM_EPS)


def segment_coefficients(
    impact: BodyImpact,
    segment: jax.Array,
    ball_mass_kg: float,
    *,
    foot_speed_max_mps: float,
    cushion: bool = False,
):
    """Gather (transfer, mass_ratio, speed_max) for a traced segment index."""

    segments = (impact.foot, impact.torso, impact.head, impact.hand)
    transfer = jnp.asarray(
        [s.transfer(ball_mass_kg, cushion=cushion) for s in segments], jnp.float32
    )
    ratio = jnp.asarray([s.mass_ratio(ball_mass_kg) for s in segments], jnp.float32)
    foot_transfer = impact.foot.transfer(ball_mass_kg)
    speed = jnp.asarray(
        [
            foot_speed_max_mps / foot_transfer
            if s.segment_speed_max_mps is None
            else s.segment_speed_max_mps
            for s in segments
        ],
        jnp.float32,
    )
    index = jnp.clip(jnp.asarray(segment, jnp.int32), 0, 3)
    return transfer[index], ratio[index], speed[index]


def collide(
    ball_velocity: jax.Array,
    segment_velocity: jax.Array,
    normal: jax.Array,
    *,
    transfer: jax.Array,
    mass_ratio: jax.Array,
    friction_coefficient: float,
):
    """Apply the impulse law; returns (exit velocity, normal impulse speed)."""

    relative = ball_velocity - segment_velocity
    normal_speed = vec.dot(relative, normal)[..., None]
    approaching = normal_speed < 0.0
    impulse = jnp.where(approaching, -transfer * normal_speed, 0.0)
    tangent = relative - normal_speed * normal
    tangent_speed = _norm(tangent)[..., None]
    sticking = (
        mass_ratio * _BALL_INERTIA_RATIO / (1.0 + _BALL_INERTIA_RATIO) * tangent_speed
    )
    friction = jnp.minimum(sticking, friction_coefficient * impulse)
    tangent_direction = tangent / jnp.maximum(tangent_speed, 1.0e-9)
    return (
        ball_velocity + impulse * normal - friction * tangent_direction,
        impulse[..., 0],
    )


def _any_perpendicular(d: jax.Array) -> jax.Array:
    """A unit vector perpendicular to unit ``d`` (used when v is parallel to d)."""

    axis = jnp.where(
        (jnp.abs(d[..., 2]) < 0.9)[..., None],
        jnp.asarray((0.0, 0.0, 1.0), d.dtype),
        jnp.asarray((1.0, 0.0, 0.0), d.dtype),
    )
    perpendicular = axis - vec.dot(axis, d)[..., None] * d
    return perpendicular / _norm(perpendicular)[..., None]


def strike(
    ball_velocity: jax.Array,
    player_velocity: jax.Array,
    direction: jax.Array,
    power: jax.Array,
    *,
    transfer: jax.Array,
    mass_ratio: jax.Array,
    segment_speed_max: jax.Array,
    friction_coefficient: float,
    iterations: int | None = None,
    levels_per_call: int | None = None,
) -> jax.Array:
    """Strike the ball so that it leaves along ``direction``.

    The player orients the contact surface (normal ``n``) and moves the segment
    along it at ``power * segment_speed_max`` on top of the body velocity; the
    exit velocity follows from :func:`collide`. To leave along ``d`` the exit
    must lie in the plane of ``d`` and the incoming velocity ``v``, so ``n`` is
    searched in that plane: ``n(phi) = cos(phi) d - sin(phi) e2`` with ``e2`` the
    unit part of ``v`` across ``d``. The exit's ``e2`` component falls from
    ``|v_perp| >= 0`` at ``phi = 0`` as ``phi`` grows, so an unrolled bisection
    on ``[0, pi/2]`` with a final interpolation finds the orientation. If no orientation can aim the
    ball (e.g. it outruns the segment), the result is still a valid collision.
    """

    v = jnp.asarray(ball_velocity, jnp.float32)
    pv = jnp.asarray(player_velocity, jnp.float32)
    d = jnp.asarray(direction, jnp.float32)
    shape = jnp.broadcast_shapes(v.shape, pv.shape, d.shape)
    v, pv, d = (jnp.broadcast_to(x, shape) for x in (v, pv, d))
    d = d / _norm(d)[..., None]
    swing = jnp.broadcast_to(
        jnp.asarray(power, jnp.float32) * segment_speed_max, shape[:-1]
    )[..., None]
    transfer = jnp.broadcast_to(jnp.asarray(transfer, jnp.float32), shape[:-1])[..., None]
    mass_ratio = jnp.broadcast_to(jnp.asarray(mass_ratio, jnp.float32), shape[:-1])[..., None]
    across = v - vec.dot(v, d)[..., None] * d
    across_norm = _norm(across)[..., None]
    e2 = jnp.where(across_norm > 1.0e-6, across / across_norm, _any_perpendicular(d))

    def exit_at(phi):
        n = jnp.cos(phi)[..., None] * d - jnp.sin(phi)[..., None] * e2
        out, _ = collide(
            v,
            pv + swing * n,
            n,
            transfer=transfer,
            mass_ratio=mass_ratio,
            friction_coefficient=friction_coefficient,
        )
        return out

    # The exit's e2 component falls from |v_perp| >= 0 at phi = 0, so bisection
    # on [0, pi/2] brackets the aiming orientation, and a final linear
    # interpolation inside the bracket removes most of the remaining error (it
    # returns phi = 0 exactly when v is already parallel to d). The bisection is
    # evaluated STRIKE_LEVELS_PER_CALL levels at a time: every midpoint those
    # levels can visit is built with the bisection's own midpoint formula and
    # struck in one vectorised call, then the levels are walked by lookup. The
    # result is the plain bisection's; the GPU runs a few strike evaluations
    # instead of one per level (a rolled loop costs ~25% of rollout throughput).
    def gap_many(phi):                                   # phi [..., K] -> [..., K]
        n = jnp.cos(phi)[..., None] * d[..., None, :] - jnp.sin(phi)[..., None] * e2[..., None, :]
        out, _ = collide(
            v[..., None, :],
            pv[..., None, :] + swing[..., None, :] * n,
            n,
            transfer=transfer[..., None, :],
            mass_ratio=mass_ratio[..., None, :],
            friction_coefficient=friction_coefficient,
        )
        return vec.dot(out, e2[..., None, :])

    low = jnp.zeros(shape[:-1], jnp.float32)
    high = jnp.full(shape[:-1], 0.5 * jnp.pi, jnp.float32)
    steps = STRIKE_BISECTION_STEPS if iterations is None else iterations
    levels = STRIKE_LEVELS_PER_CALL if levels_per_call is None else levels_per_call
    if steps <= 0 or levels <= 1:
        # one level per call: the plain sequential bisection
        gap = lambda phi: gap_many(phi[..., None])[..., 0]
        f_low, f_high = gap(low), gap(high)
        for _ in range(max(steps, 0)):
            middle = 0.5 * (low + high)
            f_middle = gap(middle)
            above = f_middle > 0.0
            low, f_low = jnp.where(above, middle, low), jnp.where(above, f_middle, f_low)
            high, f_high = jnp.where(above, high, middle), jnp.where(above, f_high, f_middle)
        steps = 0
    else:
        f_low = f_high = None                            # filled by the first call with both ends
    done = 0
    while done < steps:
        depth = min(levels, steps - done)
        width = 2 ** depth
        points = {0: low, width: high}                   # in-order position j -> phi
        half = width // 2
        while half:
            for j in range(half, width, 2 * half):
                points[j] = 0.5 * (points[j - half] + points[j + half])
            half //= 2
        first = f_low is None
        order = list(range(width + 1)) if first else list(range(1, width))
        table = gap_many(jnp.stack([points[j] for j in order], axis=-1))
        column = {j: table[..., k] for k, j in enumerate(order)}
        if first:
            f_low, f_high = column[0], column[width]
        inner = jnp.stack([column[j] for j in range(1, width)], axis=-1)    # [..., width - 1]
        phis = jnp.stack([points[j] for j in range(width + 1)], axis=-1)    # [..., width + 1]
        lo = jnp.zeros(shape[:-1], jnp.int32)
        hi = jnp.full(shape[:-1], width, jnp.int32)
        for _ in range(depth):
            mid = (lo + hi) // 2
            f_middle = jnp.take_along_axis(inner, (mid - 1)[..., None], axis=-1)[..., 0]
            above = f_middle > 0.0
            lo, f_low = jnp.where(above, mid, lo), jnp.where(above, f_middle, f_low)
            hi, f_high = jnp.where(above, hi, mid), jnp.where(above, f_high, f_middle)
        low = jnp.take_along_axis(phis, lo[..., None], axis=-1)[..., 0]
        high = jnp.take_along_axis(phis, hi[..., None], axis=-1)[..., 0]
        done += depth
    span = f_low - f_high
    phi = jnp.where(
        (f_low > 0.0) & (f_high <= 0.0) & (span > 1.0e-12),
        low + f_low / jnp.where(span > 1.0e-12, span, 1.0) * (high - low),
        jnp.where(f_low <= 0.0, low, high),
    )
    return exit_at(phi)


def cushion(
    ball_velocity: jax.Array,
    player_velocity: jax.Array,
    target_velocity: jax.Array,
    *,
    transfer: jax.Array,
    segment_speed_max: jax.Array,
):
    """Choose the segment speed that turns the ball into ``target_velocity``.

    The impulse acts along ``n = unit(target - v)``. Matching it needs the
    segment to move at ``u_n = v.n + |target - v| / transfer``; the touch is
    feasible when ``|u_n - player.n|`` does not exceed the segment speed limit.
    An infeasible touch applies the clipped segment speed. Friction is ignored
    because the player moves the segment with the ball while cushioning.
    """

    v = jnp.asarray(ball_velocity, jnp.float32)
    pv = jnp.asarray(player_velocity, jnp.float32)
    gap = jnp.asarray(target_velocity, jnp.float32) - v
    gap_norm = _norm(gap)
    n = jnp.where(gap_norm[..., None] > 1.0e-6, gap / gap_norm[..., None], 0.0)
    v_n = vec.dot(v, n)
    p_n = vec.dot(pv, n)
    needed = v_n + gap_norm / jnp.maximum(transfer, _DIV_EPS) - p_n
    feasible = jnp.abs(needed) <= segment_speed_max
    applied = jnp.clip(needed, -segment_speed_max, segment_speed_max)
    impulse = jnp.maximum(transfer * (p_n + applied - v_n), 0.0)
    impulse = jnp.where(gap_norm > 1.0e-6, impulse, 0.0)
    return v + impulse[..., None] * n, feasible


__all__ = [
    "BodyImpact",
    "DEFAULT_BODY_IMPACT",
    "SEGMENT_FOOT",
    "SEGMENT_HAND",
    "SEGMENT_HEAD",
    "SEGMENT_TORSO",
    "SegmentImpact",
    "collide",
    "cushion",
    "segment_coefficients",
    "strike",
]

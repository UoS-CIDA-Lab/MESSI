"""Swept capsule collision with goal posts and crossbar."""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from messi.core import vec
from messi.core.ball import BallPhysics
from messi.core.geometry import BallGeometry
from messi.core.numeric import require_float32_representable

WOODWORK_NONE = 0
WOODWORK_POST = 1
WOODWORK_CROSSBAR = 2


class GoalFrameEvent(NamedTuple):
    occurred: jax.Array
    kind: jax.Array
    time_fraction: jax.Array
    position: jax.Array
    normal: jax.Array


@dataclass(frozen=True, slots=True)
class GoalFramePhysics:
    frame_radius_m: float = 0.06
    # Normal restitution falls with the normal impact speed v_n:
    # e(v_n) = clip(restitution_at_rest - restitution_speed_slope * v_n,
    #               restitution_min, restitution_at_rest).
    # Values follow published ball-on-rigid-surface restitution measurements
    # (FIFA drop test; Wiart et al. 2011); see README "Goal frame".
    restitution_at_rest: float = 0.88
    restitution_speed_slope_per_mps: float = 0.007
    restitution_min: float = 0.62
    friction: float = 0.35

    def __post_init__(self) -> None:
        radius = require_float32_representable(
            "frame_radius_m", self.frame_radius_m
        )
        if not 0.01 <= radius <= 0.06:
            raise ValueError("frame_radius_m must be in [0.01, 0.06] m")
        for name in ("restitution_at_rest", "restitution_min", "friction"):
            value = require_float32_representable(name, getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        slope = require_float32_representable(
            "restitution_speed_slope_per_mps", self.restitution_speed_slope_per_mps
        )
        if not 0.0 <= slope <= 0.1:
            raise ValueError("restitution_speed_slope_per_mps must be in [0, 0.1]")
        if self.restitution_min > self.restitution_at_rest:
            raise ValueError("restitution_min must not exceed restitution_at_rest")

    def restitution(self, normal_speed: jax.Array) -> jax.Array:
        """Normal restitution at impact normal speed ``normal_speed`` (m/s, >= 0)."""

        value = self.restitution_at_rest - self.restitution_speed_slope_per_mps * normal_speed
        return jnp.clip(value, self.restitution_min, self.restitution_at_rest)


DEFAULT_GOAL_FRAME_PHYSICS = GoalFramePhysics()
_DEFAULT_BALL_GEOMETRY = BallGeometry()
_DEFAULT_BALL_PHYSICS = BallPhysics()


def empty_goal_frame_event(dtype=jnp.float32) -> GoalFrameEvent:
    return GoalFrameEvent(
        jnp.bool_(False),
        jnp.int32(WOODWORK_NONE),
        jnp.asarray(0.0, dtype),
        jnp.zeros(3, dtype),
        jnp.zeros(3, dtype),
    )


def _swept_entry(origin, delta, centers, radius):
    """Solve swept contact as an [entry, exit] interval.

    Taking only the smaller root and requiring ``fraction >= 0`` would never detect a ball
    that already overlaps the capsule at the start of the substep. An overlap has
    ``entry < 0 <= exit``, so the test intersects intervals; a ball that does not move is
    checked directly by centre distance. The last return value is twice the radial
    derivative and is used to filter egress right after a contact.
    """

    offset = origin[None, :] - centers
    quadratic = vec.sum_squares(delta)
    moving = quadratic > 1.0e-12
    linear = 2.0 * vec.dot(offset, delta[None, :])
    distance_squared = vec.sum_squares(offset)
    constant = distance_squared - radius * radius
    disc = linear * linear - 4.0 * quadratic * constant
    root = jnp.sqrt(jnp.maximum(disc, 0.0))
    denominator = jnp.where(moving, 2.0 * quadratic, 1.0)
    entry = jnp.where(moving, (-linear - root) / denominator, 0.0)
    exit_ = jnp.where(moving, (-linear + root) / denominator, 1.0)
    valid = jnp.where(
        moving,
        (disc > 0.0) & (exit_ >= 0.0) & (entry <= 1.0),
        distance_squared < radius * radius,
    )
    lower = jnp.maximum(entry, 0.0)
    upper = jnp.minimum(exit_, 1.0)
    hit = valid & (lower <= upper)
    fraction = jnp.clip(lower, 0.0, 1.0)
    at = offset + fraction[:, None] * delta[None, :]
    return hit, fraction, at, linear


def detect_goal_frame_contact(
    position,
    path_delta,
    ball_live,
    *,
    half_length=52.5,
    goal_half_width=3.66,
    goal_height=2.44,
    ball_radius=0.11,
    physics=DEFAULT_GOAL_FRAME_PHYSICS,
) -> GoalFrameEvent:
    radius = ball_radius + physics.frame_radius_m
    # IFAB defines goal width between the inner faces of the posts and height to the
    # underside of the crossbar, so the frame axes sit one frame radius outside the given
    # inner dimensions. Axes on the inner dimensions would shrink the opening by one frame
    # radius and disagree with the boundary goal test (0.5*width - ball_radius).
    post_axis_y = goal_half_width + physics.frame_radius_m
    bar_axis_z = goal_height + physics.frame_radius_m
    post_centers = jnp.asarray(
        (
            (-half_length, -post_axis_y),
            (-half_length, post_axis_y),
            (half_length, -post_axis_y),
            (half_length, post_axis_y),
        ),
        position.dtype,
    )
    post_hit, post_t, post_offset, post_radial = _swept_entry(
        position[:2], path_delta[:2], post_centers, radius
    )
    post_z = position[2] + post_t * path_delta[2]
    post_hit &= (post_z >= 0.0) & (post_z <= bar_axis_z)
    post_normal = jnp.concatenate(
        (post_offset, jnp.zeros((4, 1), position.dtype)), axis=-1
    )
    bar_centers = jnp.asarray(
        ((-half_length, bar_axis_z), (half_length, bar_axis_z)), position.dtype
    )
    bar_hit, bar_t, bar_offset, bar_radial = _swept_entry(
        position[jnp.asarray((0, 2))],
        path_delta[jnp.asarray((0, 2))],
        bar_centers,
        radius,
    )
    bar_y = position[1] + bar_t * path_delta[1]
    bar_hit &= jnp.abs(bar_y) <= post_axis_y
    bar_normal = jnp.stack(
        (bar_offset[:, 0], jnp.zeros(2, position.dtype), bar_offset[:, 1]), axis=-1
    )
    # The four corners where post and crossbar axes meet belong to no capsule, so the ball
    # would pass through them. Four spheres of the same radius fill the joints.
    corner_centers = jnp.asarray(
        (
            (-half_length, -post_axis_y, bar_axis_z),
            (-half_length, post_axis_y, bar_axis_z),
            (half_length, -post_axis_y, bar_axis_z),
            (half_length, post_axis_y, bar_axis_z),
        ),
        position.dtype,
    )
    corner_hit, corner_t, corner_offset, corner_radial = _swept_entry(
        position, path_delta, corner_centers, radius
    )
    hit = jnp.concatenate((post_hit, bar_hit, corner_hit)) & jnp.asarray(ball_live)
    fraction = jnp.concatenate((post_t, bar_t, corner_t))
    normals = jnp.concatenate((post_normal, bar_normal, corner_offset), axis=0)
    kinds = jnp.asarray((1, 1, 1, 1, 2, 2, 1, 1, 1, 1), jnp.int32)
    # Right after a real collision, float32 rounding can leave the centre on the surface.
    # That is egress, not a new collision, so time-zero candidates leaving their own
    # surface are dropped.
    radial = jnp.concatenate((post_radial, bar_radial, corner_radial))
    hit &= ~((fraction == 0.0) & (radial > 0.0))
    winner = jnp.argmin(jnp.where(hit, fraction, jnp.inf))
    occurred = jnp.any(hit)
    normal = normals[winner]
    # A reconstructed state starting exactly on an axis gives a zero normal; use the
    # reverse of the travel direction then.
    reverse = -path_delta
    axis_normals = jnp.concatenate(
        (
            jnp.broadcast_to(
                jnp.stack((reverse[0], reverse[1], jnp.zeros((), position.dtype))),
                (4, 3),
            ),
            jnp.broadcast_to(
                jnp.stack((reverse[0], jnp.zeros((), position.dtype), reverse[2])),
                (2, 3),
            ),
            jnp.broadcast_to(reverse, (4, 3)),
        ),
        axis=0,
    )
    degenerate = vec.norm(normal) <= 1.0e-6
    normal = jnp.where(degenerate, axis_normals[winner], normal)
    normal /= jnp.maximum(vec.norm(normal), 1.0e-6)
    contact = position + fraction[winner] * path_delta
    return GoalFrameEvent(
        occurred,
        jnp.where(occurred, kinds[winner], WOODWORK_NONE),
        jnp.where(occurred, fraction[winner], 0.0),
        jnp.where(occurred, contact, jnp.zeros_like(contact)),
        jnp.where(occurred, normal, jnp.zeros_like(normal)),
    )


def apply_goal_frame_contact(
    ball,
    event,
    *,
    physics=DEFAULT_GOAL_FRAME_PHYSICS,
    ball_geometry=_DEFAULT_BALL_GEOMETRY,
    ball_physics=_DEFAULT_BALL_PHYSICS,
):
    """Resolve the frame impulse with Coulomb friction, updating spin and velocity together.

    Uses the same sticking/sliding impulse as the ground bounce (:mod:`messi.core.ball`),
    so a spinning shot changes direction off the post.
    """

    normal = event.normal
    velocity = ball.velocity
    spin = ball.spin
    radius = jnp.asarray(ball_geometry.radius_m, dtype=velocity.dtype)
    inertia = jnp.asarray(ball_physics.inertia_ratio, dtype=velocity.dtype)
    friction = jnp.asarray(physics.friction, dtype=velocity.dtype)

    normal_speed = vec.dot(velocity, normal)
    restitution = physics.restitution(jnp.maximum(-normal_speed, 0.0)).astype(
        velocity.dtype
    )
    # No impulse when the ball is already moving away from the frame.
    approaching = event.occurred & (normal_speed < 0.0)
    tangential = velocity - normal_speed * normal
    slip = tangential - radius * jnp.cross(spin, normal)
    slip = slip - vec.dot(slip, normal) * normal
    slip_speed = vec.norm(slip)
    slip_direction = slip / jnp.maximum(slip_speed, 1.0e-9)

    normal_impulse = (1.0 + restitution) * jnp.maximum(-normal_speed, 0.0)
    sticking_impulse = (inertia / (1.0 + inertia)) * slip_speed
    tangential_impulse = jnp.minimum(sticking_impulse, friction * normal_impulse)
    tangential_delta = -tangential_impulse * slip_direction
    candidate_velocity = (
        tangential + tangential_delta - restitution * normal_speed * normal
    )
    candidate_spin = spin - jnp.cross(normal, tangential_delta) / jnp.maximum(
        inertia * radius, 1.0e-9
    )

    # Keep the impulse approximation from adding energy.
    rotational = inertia * radius * radius
    incoming = vec.sum_squares(velocity) + rotational * vec.sum_squares(spin)
    outgoing = vec.sum_squares(candidate_velocity) + (
        rotational * vec.sum_squares(candidate_spin)
    )
    scale = jnp.sqrt(jnp.minimum(1.0, incoming / (outgoing + 1.0e-9)))
    candidate_velocity = candidate_velocity * scale
    candidate_spin = candidate_spin * scale

    position = event.position + (1.0e-4 * normal)
    return ball._replace(
        position=jnp.where(event.occurred, position, ball.position),
        velocity=jnp.where(approaching, candidate_velocity, velocity),
        spin=jnp.where(approaching, candidate_spin, spin),
    )

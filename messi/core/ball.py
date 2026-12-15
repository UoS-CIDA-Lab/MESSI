"""Free-ball JAX kernel for flight, turf impact and ground motion."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise

import jax
import jax.numpy as jnp
import numpy as np

from messi.core import vec
from messi.core.geometry import BallGeometry
from messi.core.numeric import require_float32_representable
from messi.core.state import BallState

_SAFE_NORM_EPS = 1.0e-18
_SQUARED_EPS = 1.0e-12
_DIV_EPS = 1.0e-9
_GEOMETRY_EPS = 1.0e-6


def _finite(name: str, value: float) -> float:
    return require_float32_representable(name, value)


def _bounded(name: str, value: float, lower: float, upper: float) -> float:
    result = _finite(name, value)
    if not lower <= result <= upper:
        raise ValueError(f"{name} must be in [{lower}, {upper}]")
    return result


@dataclass(frozen=True, slots=True)
class BallPhysics:
    """Fixed coefficients of the free-ball integrator.

    Airborne defaults are explained in the module function comments. The turf deceleration
    ``rolling_deceleration_knots_mps2`` is fitted to free ground-ball deceleration in
    real-match tracking data (README "Ball on the turf"). A turf bounce is a Coulomb
    grip-slip impulse (Cross 2002); restitution, mu and tangential restitution are fitted to
    free-bounce trajectories in tracking data (README "Ball bouncing on the turf").
    """

    gravity_mps2: float = 9.81
    ground_settle_speed_mps: float = 0.5
    mass_kg: float = 0.424
    air_density_kgpm3: float = 1.2
    drag_coefficient_high_re: float = 0.155
    drag_crisis_drop: float = 0.346
    drag_crisis_speed_mps: float = 12.19
    drag_crisis_width_mps: float = 1.309
    spin_drag_scale: float = 0.4127
    spin_drag_exponent: float = 0.3056
    spin_drag_min_parameter: float = 0.05
    # C_L = limit * tanh(S / scale), fitted to published soccer-ball lift measurements
    # (Goff & Carré 2009, 2012; Carré et al. 2005); see README "Ball spin". Measured C_L
    # stays below 0.35 and levels off from S 0.3.
    lift_coefficient_limit: float = 0.325
    lift_spin_scale: float = 0.21
    # Aerodynamic spin-down: I dω/dt = -ρ A r C_M v², C_M = slope · S (Smits & Smith 1994,
    # Tavares et al. 1999), so ω decays at slope · ρ π r² |v| / (k m) per second, i.e. by a
    # fixed fraction per metre flown. The slope follows Goff & Carré 2009 (README
    # "Ball spin").
    air_spin_torque_slope: float = 0.026
    ground_slide_friction: float = 0.35
    ground_spin_decay_per_s: float = 0.31
    restitution: float = 0.75
    # I / (m r²), from measured FIFA balls (Barber & Carré 2010; README "Ball spin");
    # a thin shell would be 2/3.
    inertia_ratio: float = 0.613
    # Observed bounces identify only (1 + e_x) k / (1 + k); -0.326 keeps the value fitted
    # with k = 2/3 and e_x = -0.36 (README "Ball bouncing on the turf").
    bounce_tangential_restitution: float = -0.326
    rolling_speed_knots_mps: tuple[float, ...] = (
        0.0,
        2.0,
        4.0,
        6.0,
        9.0,
        12.0,
        16.0,
        20.0,
        26.0,
        40.0,
    )
    rolling_deceleration_knots_mps2: tuple[float, ...] = (
        0.70,
        0.95,
        1.09,
        1.70,
        6.04,
        7.85,
        9.72,
        13.29,
        17.39,
        26.96,
    )

    def __post_init__(self) -> None:
        _bounded("gravity_mps2", self.gravity_mps2, 1.0, 20.0)
        _bounded("ground_settle_speed_mps", self.ground_settle_speed_mps, 0.0, 5.0)
        # IFAB Law 2: 410--450 g at the start of the match.
        _bounded("mass_kg", self.mass_kg, 0.410, 0.450)
        _bounded("air_density_kgpm3", self.air_density_kgpm3, 0.5, 2.0)
        for name in (
            "drag_coefficient_high_re",
            "drag_crisis_drop",
            "spin_drag_scale",
            "spin_drag_exponent",
            "air_spin_torque_slope",
            "ground_slide_friction",
            "ground_spin_decay_per_s",
        ):
            _bounded(name, getattr(self, name), 0.0, 5.0)
        _bounded("spin_drag_min_parameter", self.spin_drag_min_parameter, 1.0e-6, 5.0)
        _bounded("lift_coefficient_limit", self.lift_coefficient_limit, 1.0e-6, 5.0)
        _bounded("lift_spin_scale", self.lift_spin_scale, 1.0e-3, 5.0)
        _bounded("drag_crisis_speed_mps", self.drag_crisis_speed_mps, 1.0, 60.0)
        _bounded("drag_crisis_width_mps", self.drag_crisis_width_mps, 0.01, 20.0)
        _bounded("restitution", self.restitution, 0.0, 1.0)
        _bounded(
            "bounce_tangential_restitution",
            self.bounce_tangential_restitution,
            -1.0,
            1.0,
        )
        _bounded("inertia_ratio", self.inertia_ratio, 0.01, 2.0)
        speeds = tuple(self.rolling_speed_knots_mps)
        decelerations = tuple(self.rolling_deceleration_knots_mps2)
        if len(speeds) < 2 or len(speeds) != len(decelerations):
            raise ValueError(
                "rolling knots must be two or more speed/deceleration pairs of equal length"
            )
        checked_speeds = tuple(
            float(
                np.float32(_bounded("rolling_speed_knots_mps", x, 0.0, 60.0))
            )
            for x in speeds
        )
        checked_decelerations = tuple(
            float(
                np.float32(
                    _bounded(
                        "rolling_deceleration_knots_mps2", x, 1.0e-6, 50.0
                    )
                )
            )
            for x in decelerations
        )
        if checked_speeds[0] != 0.0 or any(
            right <= left for left, right in pairwise(checked_speeds)
        ):
            raise ValueError(
                "rolling speed knots must start at 0 and increase strictly in float32"
            )
        object.__setattr__(self, "rolling_speed_knots_mps", checked_speeds)
        object.__setattr__(
            self,
            "rolling_deceleration_knots_mps2",
            checked_decelerations,
        )


_DEFAULT_GEOMETRY = BallGeometry()
_DEFAULT_PHYSICS = BallPhysics()


_sum_squares = vec.sum_squares
_dot = vec.dot


def _norm(vector: jax.Array) -> jax.Array:
    return jnp.sqrt(_sum_squares(vector) + _SAFE_NORM_EPS)


def _rotate(vector: jax.Array, axis: jax.Array, angle: jax.Array) -> jax.Array:
    cosine = jnp.cos(angle)
    sine = jnp.sin(angle)
    return (
        vector * cosine
        + jnp.cross(axis, vector) * sine
        + axis * _dot(axis, vector) * (1.0 - cosine)
    )


def _smoothstep01(value: jax.Array) -> jax.Array:
    value = jnp.clip(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


def _drag_coefficient(
    speed: jax.Array,
    spin_parameter: jax.Array,
    physics: BallPhysics,
) -> jax.Array:
    # Non-spinning fit (Eq. 3) and post-critical spin fit (Eq. 4) of Goff & Carre 2010
    # (doi:10.1088/0143-0807/31/4/007). The smooth blend between the two measured ranges
    # is an implementation choice to avoid a discontinuity, not an equation of the paper.
    crisis_fraction = jax.nn.sigmoid(
        (physics.drag_crisis_speed_mps - speed) / physics.drag_crisis_width_mps
    )
    base = physics.drag_coefficient_high_re + physics.drag_crisis_drop * crisis_fraction
    spinning = physics.spin_drag_scale * jnp.power(
        jnp.maximum(spin_parameter, _DIV_EPS), physics.spin_drag_exponent
    )
    interval = jnp.maximum(physics.spin_drag_min_parameter, _DIV_EPS)
    spin_fraction = _smoothstep01(
        (spin_parameter - physics.spin_drag_min_parameter) / interval
    )
    blend = (1.0 - crisis_fraction) * spin_fraction
    return base + blend * (spinning - base)


def _force_scale(geometry: BallGeometry, physics: BallPhysics) -> float:
    area = math.pi * geometry.radius_m * geometry.radius_m
    return 0.5 * physics.air_density_kgpm3 * area / physics.mass_kg


def _lift_coefficient(spin_parameter: jax.Array, physics: BallPhysics) -> jax.Array:
    # Saturating fit of measured soccer-ball lift (Goff & Carre 2009, 2012;
    # Carre et al. 2005).
    return physics.lift_coefficient_limit * jnp.tanh(
        spin_parameter / physics.lift_spin_scale
    )


def _advance_air_velocity(
    velocity: jax.Array,
    spin: jax.Array,
    dt: jax.Array,
    geometry: BallGeometry,
    physics: BallPhysics,
) -> jax.Array:
    speed_squared = _sum_squares(velocity)
    speed = jnp.sqrt(speed_squared + _SAFE_NORM_EPS)
    moving = speed_squared > _SQUARED_EPS
    direction = velocity / speed
    perpendicular_spin = spin - _dot(spin, direction) * direction
    perpendicular_spin_squared = _sum_squares(perpendicular_spin)
    perpendicular_spin_speed = jnp.sqrt(perpendicular_spin_squared + _SAFE_NORM_EPS)
    spin_parameter = jnp.where(
        moving, geometry.radius_m * perpendicular_spin_speed / speed, 0.0
    )
    drag_coefficient = _drag_coefficient(speed, spin_parameter, physics)
    force_scale = _force_scale(geometry, physics)
    drag_rate = force_scale * drag_coefficient * speed
    damped = velocity / (1.0 + drag_rate * dt)

    lift_coefficient = _lift_coefficient(spin_parameter, physics)
    turn_rate = force_scale * lift_coefficient * speed
    axis = perpendicular_spin / perpendicular_spin_speed
    rotated = _rotate(damped, axis, turn_rate * dt)
    lift_active = moving & (perpendicular_spin_squared > _SQUARED_EPS)
    return jnp.where(lift_active, rotated, damped)


def _interp_knots(x: jax.Array, xp, fp) -> jax.Array:
    """``jnp.interp(x, xp, fp)`` for a short static knot table (host tuples), same arithmetic.

    jnp.interp finds the segment with ``searchsorted(method="scan")``, a while loop that launches kernels on every
    iteration of every physics substep on the GPU. The segment index is the number of knots ``<= x``
    as ``searchsorted(side="right")`` counts it, and the knot values are picked by a select chain over the static
    table instead of gathers, so the whole lookup fuses into its neighbours.
    """

    xp = np.asarray(xp, dtype=x.dtype)
    fp = np.asarray(fp, dtype=x.dtype)
    count = xp.shape[0]
    index = (x >= xp[0]).astype(jnp.int32)
    for k in range(1, count):
        index = index + (x >= xp[k]).astype(jnp.int32)
    i = jnp.clip(index, 1, count - 1)

    def pick(table, offset):
        value = jnp.asarray(table[count - 1 + offset], dtype=x.dtype)
        for k in range(count - 2, 0, -1):
            value = jnp.where(i == k, jnp.asarray(table[k + offset], dtype=x.dtype), value)
        return value

    fp_i, fp_before, xp_i, xp_before = pick(fp, 0), pick(fp, -1), pick(xp, 0), pick(xp, -1)
    df = fp_i - fp_before
    dx = xp_i - xp_before
    delta = x - xp_before
    epsilon = np.spacing(np.finfo(xp.dtype).eps)
    dx0 = jax.lax.abs(dx) <= epsilon
    f = jnp.where(dx0, fp_before, fp_before + (delta / jnp.where(dx0, 1, dx)) * df)
    f = jnp.where(x < xp[0], fp[0], f)
    return jnp.where(x > xp[-1], fp[-1], f)


def _advance_ground_velocity(
    velocity: jax.Array,
    spin: jax.Array,
    dt: jax.Array,
    geometry: BallGeometry,
    physics: BallPhysics,
) -> tuple[jax.Array, jax.Array]:
    # Sidespin curls a ball on the turf only through air (Magnus): with pure
    # rolling, spin about the vertical axis does not move the contact point, so
    # turf friction gives no sideways force. The lift law is the airborne one,
    # evaluated with the whole spin perpendicular to the path, rolling topspin
    # included, so a rolling ball's lift is already near saturation. Only the
    # horizontal share omega_z / |omega_perp| of the lift turns the path; turf
    # takes the vertical share. The friction step below then spins the ball up
    # about its new path, which leaves 1 / (1 + I/(m r^2)) of the turn in the
    # velocity of a rolling ball.
    ground_axis = jnp.asarray((0.0, 0.0, 1.0), dtype=velocity.dtype)
    horizontal = velocity.at[2].set(0.0)
    horizontal_speed_squared = _sum_squares(horizontal)
    horizontal_speed = jnp.sqrt(horizontal_speed_squared + _SAFE_NORM_EPS)
    path = horizontal / horizontal_speed
    perpendicular_spin = spin - _dot(spin, path) * path
    perpendicular_spin_speed = _norm(perpendicular_spin)
    spin_parameter = jnp.where(
        horizontal_speed_squared > _SQUARED_EPS,
        geometry.radius_m * perpendicular_spin_speed / horizontal_speed,
        0.0,
    )
    lift_turn_rate = (
        _force_scale(geometry, physics)
        * _lift_coefficient(spin_parameter, physics)
        * horizontal_speed
        * spin[2]
        / perpendicular_spin_speed
    )
    velocity = _rotate(horizontal, ground_axis, lift_turn_rate * dt)
    surface_velocity = geometry.radius_m * jnp.asarray(
        (-spin[1], spin[0]), dtype=velocity.dtype
    )
    # Turf resistance D(v) is the measured along-track deceleration of a ball on
    # the grass at speed v. It bounds a skidding ball as well as a rolling one:
    # a skidding ball loses at least D(v), and more only when Coulomb friction
    # alone exceeds it. The extra part acts at the centre of mass and leaves the
    # spin to the friction impulse.
    speed_before = _norm(velocity[:2])
    turf_deceleration = _interp_knots(
        speed_before,
        physics.rolling_speed_knots_mps,
        physics.rolling_deceleration_knots_mps2,
    )
    speed_cap = jnp.maximum(0.0, speed_before - turf_deceleration * dt)
    slip = velocity[:2] + surface_velocity
    sticking_delta = -(physics.inertia_ratio / (1.0 + physics.inertia_ratio)) * slip
    sticking_speed = _norm(sticking_delta)
    maximum_delta = physics.ground_slide_friction * physics.gravity_mps2 * dt
    fraction = jnp.minimum(1.0, maximum_delta / sticking_speed)
    velocity_delta = fraction * sticking_delta
    velocity = velocity.at[:2].add(velocity_delta)
    spin_delta = jnp.asarray(
        (velocity_delta[1], -velocity_delta[0]), dtype=spin.dtype
    ) / (physics.inertia_ratio * geometry.radius_m)
    spin = spin.at[:2].add(spin_delta)
    rolling = sticking_speed <= maximum_delta + _DIV_EPS

    horizontal_speed = _norm(velocity[:2]) + _DIV_EPS
    velocity = velocity.at[:2].multiply(
        jnp.minimum(1.0, speed_cap / horizontal_speed)
    )
    spin = spin.at[2].multiply(jnp.exp(-physics.ground_spin_decay_per_s * dt))
    rolling_spin = jnp.asarray(
        (-velocity[1] / geometry.radius_m, velocity[0] / geometry.radius_m),
        dtype=spin.dtype,
    )
    spin = spin.at[:2].set(jnp.where(rolling, rolling_spin, spin[:2]))
    return velocity, spin


def advance_supported_ground_motion(
    velocity: jax.Array,
    spin: jax.Array,
    *,
    dt: float | jax.Array,
    geometry: BallGeometry = _DEFAULT_GEOMETRY,
    physics: BallPhysics = _DEFAULT_PHYSICS,
) -> tuple[jax.Array, jax.Array]:
    """Advance turf curl, slip-to-roll and rolling resistance for a turf-supported ball."""

    return _advance_ground_velocity(
        jnp.asarray(velocity),
        jnp.asarray(spin),
        jnp.asarray(dt, dtype=jnp.asarray(velocity).dtype),
        geometry,
        physics,
    )


def advance_ball_smooth(
    state: BallState,
    *,
    dt: float | jax.Array,
    geometry: BallGeometry = _DEFAULT_GEOMETRY,
    physics: BallPhysics = _DEFAULT_PHYSICS,
) -> BallState:
    """Apply the smooth forces of one interval without resolving a new surface impact.

    The airborne and ground candidates are both computed and selected by a scalar
    predicate; inside a long GPU ``lax.scan`` this fuses better and runs faster than a
    dynamic ``lax.cond``.
    """

    dt_value = jnp.asarray(dt, dtype=state.position.dtype)
    ground_height = jnp.asarray(geometry.radius_m, dtype=state.position.dtype)
    supported = (
        (state.position[2] <= ground_height + _GEOMETRY_EPS)
        & (state.velocity[2] <= 0.0)
        & (state.velocity[2] >= -physics.ground_settle_speed_mps)
    )

    velocity_with_gravity = state.velocity + dt_value * jnp.asarray(
        (0.0, 0.0, jnp.where(supported, 0.0, -physics.gravity_mps2)),
        dtype=state.velocity.dtype,
    )
    air_velocity = _advance_air_velocity(
        velocity_with_gravity, state.spin, dt_value, geometry, physics
    )
    ground_velocity, ground_spin = _advance_ground_velocity(
        velocity_with_gravity, state.spin, dt_value, geometry, physics
    )
    velocity = jnp.where(supported, ground_velocity, air_velocity)
    position = state.position + dt_value * velocity
    position = position.at[2].set(jnp.where(supported, ground_height, position[2]))
    air_spin = state.spin * jnp.exp(
        -air_spin_decay_rate(state.velocity, geometry, physics) * dt_value
    )
    spin = jnp.where(supported, ground_spin, air_spin)
    stepped = BallState(position, velocity, spin, state.live)
    return jax.tree.map(
        lambda new, old: jnp.where(state.live, new, old), stepped, state
    )


def _advance_ball_air(
    state: BallState,
    dt_value: jax.Array,
    geometry: BallGeometry,
    physics: BallPhysics,
) -> BallState:
    """:func:`advance_ball_smooth` for a ball that is not supported by the turf (air branch only).

    Used for the segment before a turf impact in :func:`step_free_ball`: that segment starts airborne, or
    at the turf moving up or falling faster than the settle speed, so the support predicate is false and
    the full function would select exactly this branch.
    """

    velocity = state.velocity + dt_value * jnp.asarray(
        (0.0, 0.0, -physics.gravity_mps2), dtype=state.velocity.dtype
    )
    velocity = _advance_air_velocity(velocity, state.spin, dt_value, geometry, physics)
    position = state.position + dt_value * velocity
    spin = state.spin * jnp.exp(
        -air_spin_decay_rate(state.velocity, geometry, physics) * dt_value
    )
    stepped = BallState(position, velocity, spin, state.live)
    return jax.tree.map(
        lambda new, old: jnp.where(state.live, new, old), stepped, state
    )


def advance_ball_airborne(
    state: BallState,
    *,
    dt: float | jax.Array,
    geometry: BallGeometry = _DEFAULT_GEOMETRY,
    physics: BallPhysics = _DEFAULT_PHYSICS,
) -> BallState:
    """:func:`advance_ball_smooth` without the turf-supported branch, for a ball known to be in flight.

    Equal to :func:`advance_ball_smooth` whenever the ball is not resting on the turf (above it, or at it
    moving up or falling faster than ``ground_settle_speed_mps``); cheaper because only the air law is built.
    """

    return _advance_ball_air(
        state, jnp.asarray(dt, dtype=state.position.dtype), geometry, physics
    )


def air_spin_decay_rate(
    velocity: jax.Array,
    geometry: BallGeometry = _DEFAULT_GEOMETRY,
    physics: BallPhysics = _DEFAULT_PHYSICS,
) -> jax.Array:
    """Spin decay rate (1/s) in still air: slope · ρ π r² |v| / (k m)."""

    speed = jnp.sqrt(_sum_squares(velocity))
    scale = (
        physics.air_spin_torque_slope
        * physics.air_density_kgpm3
        * math.pi
        * geometry.radius_m**2
        / (physics.inertia_ratio * physics.mass_kg)
    )
    return jnp.asarray(scale, speed.dtype) * speed


def ground_impact_velocity_delta(
    horizontal_velocity: jax.Array,
    spin: jax.Array,
    normal_impulse: jax.Array,
    *,
    geometry: BallGeometry = _DEFAULT_GEOMETRY,
    physics: BallPhysics = _DEFAULT_PHYSICS,
) -> tuple[jax.Array, jax.Array]:
    """Coulomb grip-slip tangential impulse of a turf impact (Cross 2002).

    ``normal_impulse`` is the vertical velocity change per unit mass, ``(1 + e)|v_z|``.
    Stopping the contact-point slip ``s = v_h + ω × r_c`` needs a change of
    ``k/(1 + k)|s|``; a real ball grips only ``1 + e_x`` times that. Friction cannot exceed
    ``μ·normal_impulse``. The same impulse acts at the contact point and changes the spin.
    Returns (Δv_h, Δω_h).
    """

    dtype = horizontal_velocity.dtype
    inertia = physics.inertia_ratio
    surface_velocity = geometry.radius_m * jnp.stack((-spin[1], spin[0])).astype(dtype)
    slip = horizontal_velocity + surface_velocity
    slip_speed = _norm(slip)
    grip = (
        (1.0 + physics.bounce_tangential_restitution)
        * (inertia / (1.0 + inertia))
        * slip_speed
    )
    friction = physics.ground_slide_friction * jnp.maximum(normal_impulse, 0.0)
    magnitude = jnp.minimum(grip, friction)
    velocity_delta = -magnitude * slip / jnp.maximum(slip_speed, _DIV_EPS)
    spin_delta = jnp.stack((velocity_delta[1], -velocity_delta[0])) / (
        inertia * geometry.radius_m
    )
    return velocity_delta, spin_delta.astype(spin.dtype)


def apply_ground_impact(
    state: BallState,
    *,
    geometry: BallGeometry = _DEFAULT_GEOMETRY,
    physics: BallPhysics = _DEFAULT_PHYSICS,
) -> BallState:
    """Apply one instantaneous turf impact at the current position.

    A ball falling faster than ``ground_settle_speed_mps`` bounces with ``-e·v_z``; a slower
    one settles on the turf. Either way, Coulomb friction proportional to the vertical
    impulse changes horizontal velocity and spin together
    (:func:`ground_impact_velocity_delta`).
    """

    ground_height = jnp.asarray(geometry.radius_m, dtype=state.position.dtype)
    falling = (
        state.live
        & (state.position[2] <= ground_height + _GEOMETRY_EPS)
        & (state.velocity[2] < 0.0)
    )
    bounce = falling & (state.velocity[2] < -physics.ground_settle_speed_mps)
    restitution = jnp.where(bounce, physics.restitution, 0.0)
    normal_impulse = jnp.where(
        falling, -(1.0 + restitution) * state.velocity[2], 0.0
    )
    velocity_delta, spin_delta = ground_impact_velocity_delta(
        state.velocity[:2],
        state.spin,
        normal_impulse,
        geometry=geometry,
        physics=physics,
    )
    velocity = state.velocity.at[:2].add(velocity_delta)
    spin = state.spin.at[:2].add(spin_delta)
    velocity = velocity.at[2].set(
        jnp.where(falling, -restitution * state.velocity[2], velocity[2])
    )
    impacted = BallState(
        state.position.at[2].set(jnp.where(falling, ground_height, state.position[2])),
        velocity,
        spin,
        state.live,
    )
    return jax.tree.map(lambda new, old: jnp.where(falling, new, old), impacted, state)


def step_free_ball(
    state: BallState,
    *,
    dt: float | jax.Array,
    geometry: BallGeometry = _DEFAULT_GEOMETRY,
    physics: BallPhysics = _DEFAULT_PHYSICS,
) -> BallState:
    """Advance one substep without player contact, including the first turf impact."""

    dt_value = jnp.asarray(dt, dtype=state.position.dtype)
    predicted = advance_ball_smooth(
        state, dt=dt_value, geometry=geometry, physics=physics
    )
    ground_height = jnp.asarray(geometry.radius_m, dtype=state.position.dtype)
    immediate = (state.position[2] <= ground_height + _GEOMETRY_EPS) & (
        state.velocity[2] < -physics.ground_settle_speed_mps
    )
    crossed = (
        (state.position[2] > ground_height + _GEOMETRY_EPS)
        & (predicted.position[2] <= ground_height)
        & (predicted.velocity[2] < 0.0)
    )
    # Semi-implicit endpoint seam: do not miss the impact when a ball leaving the ground
    # band upwards is pulled back by gravity within the same step and ends below the turf.
    depart_reimpact = (
        (state.position[2] <= ground_height + _GEOMETRY_EPS)
        & (state.velocity[2] > 0.0)
        & (predicted.position[2] <= ground_height)
        & (predicted.velocity[2] < 0.0)
    )
    crossing = state.live & (immediate | crossed | depart_reimpact)
    vertical_delta = predicted.position[2] - state.position[2]
    fraction = (ground_height - state.position[2]) / jnp.where(
        jnp.abs(vertical_delta) > _DIV_EPS, vertical_delta, -1.0
    )
    fraction = jnp.where(
        immediate,
        0.0,
        jnp.where(depart_reimpact, 1.0, jnp.clip(fraction, 0.0, 1.0)),
    )

    def impact_branch(_: None) -> BallState:
        # the segment before the impact is never turf-supported (see _advance_ball_air)
        before = _advance_ball_air(state, dt_value * fraction, geometry, physics)
        before = before._replace(position=before.position.at[2].set(ground_height))
        impacted = apply_ground_impact(before, geometry=geometry, physics=physics)
        return advance_ball_smooth(
            impacted,
            dt=dt_value * (1.0 - fraction),
            geometry=geometry,
            physics=physics,
        )

    return jax.lax.cond(crossing, impact_branch, lambda _: predicted, operand=None)


__all__ = [
    "BallGeometry",
    "BallPhysics",
    "advance_ball_airborne",
    "advance_ball_smooth",
    "advance_supported_ground_motion",
    "air_spin_decay_rate",
    "apply_ground_impact",
    "ground_impact_velocity_delta",
    "step_free_ball",
]

"""Slip-to-roll arrival-time approximation for the policy's straight low passes.

It does not replace the environment solver. The caller must restrict its use to cases
without lateral slip, curl or airborne bounces. Only a per-receiver [N,K] deceleration
profile and [N,Q] queries are kept.
"""

import math
import numbers

import jax
import jax.numpy as jnp

from messi.core.ball import BallPhysics


def _integrals(top, bottom, slope, intercept):
    delta = top-bottom
    lower_a = jnp.maximum(slope*bottom+intercept, 1.e-6)
    z = jnp.maximum(slope*delta/lower_a, -.9999999)
    small = jnp.abs(z) < .01
    safe_z = jnp.where(small, 1., z)
    log_term = jnp.where(small, 1-z/2+z**2/3-z**3/4+z**4/5,
                         jnp.log1p(z)/safe_z)
    area_term = jnp.where(small, .5-z/3+z**2/4-z**3/5+z**4/6,
                          (z-jnp.log1p(z))/safe_z**2)
    duration = delta/lower_a*log_term
    distance = bottom*duration+delta**2/lower_a*area_term
    return duration, jnp.maximum(distance, 0.)


def _interp_knots(x, xp, fp):
    """Monotonic knot interpolation without ``jnp.interp``'s search scan."""
    index = jnp.sum(x[..., None] >= xp, axis=-1, dtype=jnp.int32) - 1
    index = jnp.clip(index, 0, xp.shape[0] - 2)
    x0, x1 = xp[index], xp[index + 1]
    y0, y1 = fp[index], fp[index + 1]
    fraction = (x - x0) / (x1 - x0)
    value = y0 + fraction * (y1 - y0)
    return jnp.where(x <= xp[0], fp[0], jnp.where(x >= xp[-1], fp[-1], value))


def _rolling_profile(speed, physics):
    knots = jnp.asarray(physics.rolling_speed_knots_mps, jnp.float32)
    deceleration = jnp.asarray(physics.rolling_deceleration_knots_mps2, jnp.float32)
    low = jnp.minimum(speed[:, None], knots[::-1])
    high = jnp.concatenate((speed[:, None], low[:, :-1]), axis=-1)
    upper_a = _interp_knots(high, knots, deceleration)
    lower_a = _interp_knots(low, knots, deceleration)
    slope = (upper_a-lower_a) / jnp.maximum(high-low, 1.e-6)
    intercept = upper_a-slope*high
    duration, distance = _integrals(high, low, slope, intercept)
    end_distance = jnp.cumsum(distance, axis=-1)
    start_time = jnp.cumsum(duration, axis=-1)-duration
    return high, low, slope, intercept, end_distance, end_distance-distance, start_time


def _rolling_query(distance, speed, physics, integration_dt_s):
    high, low, slope, intercept, ends, starts, start_times = _rolling_profile(speed, physics)
    original_distance = distance
    maximum_a = max(physics.rolling_deceleration_knots_mps2)
    margin = 2*speed*integration_dt_s + .5*maximum_a*integration_dt_s**2
    # Apply the same distance margin to the ETA too, so that not only the stopping
    # gate is conservative but the arrival time is not left at the optimistic continuous value.
    distance = distance + margin[:, None]
    # One comparison counted over the knot axis instead of a per-knot loop with an
    # index carry: XLA fuses this bounded [N,Q,K] comparison into a single reduce
    # without extra temporary memory.
    index = jnp.sum(
        distance[:, :, None] > ends[:, None, :], axis=-1, dtype=jnp.int32
    )
    index = jnp.minimum(index, ends.shape[1]-1)
    def gather(value):
        return jnp.take_along_axis(value, index, axis=1)
    top, bottom, m, b, start, elapsed = map(gather, (high, low, slope, intercept, starts, start_times))
    remaining = jnp.maximum(distance-start, 0.)
    # d(distance)/d(speed) = -speed / deceleration. Newton steps clipped to the bracket
    # find the root with fewer integral evaluations than a fixed 16-step bisection.
    current = .5*(bottom+top)
    def refine(_, bounds):
        lower, upper, current = bounds
        _, travel = _integrals(top, current, m, b)
        residual = travel-remaining
        too_far = residual > 0.
        lower = jnp.where(too_far, current, lower)
        upper = jnp.where(too_far, upper, current)
        acceleration = jnp.maximum(m*current+b, 1.e-6)
        newton = current + residual*acceleration/jnp.maximum(current, 1.e-6)
        midpoint = .5*(lower+upper)
        newton = jnp.where(jnp.isfinite(newton), newton, midpoint)
        current = jnp.clip(newton, lower, upper)
        return lower, upper, current
    _, _, speed_at_distance = jax.lax.fori_loop(
        0, 8, refine, (bottom, top, current)
    )
    duration, _ = _integrals(top, speed_at_distance, m, b)
    # The distance margin bounds the stopping-point gap between continuous deceleration
    # and the semi-implicit physics; it holds only for the caller's dt and physics settings.
    reachable = distance <= ends[:, -1, None]
    return jnp.where(original_distance == 0., 0., jnp.where(reachable, elapsed+duration, jnp.inf))


def ground_arrival_times(
    distance, release_speed, surface_velocity, *,
    physics: BallPhysics = BallPhysics(), integration_dt_s: float = .0125,
):
    """Distance [N,Q] m, speed/surface speed [N] m/s -> arrival time [N,Q] s.

    Only the initial speed along the ray is used. The surface speed is the ray component of
    the contact-point velocity caused by spin. Only arrivals inside the stopping-distance
    margin are returned; unreachable, non-finite or backward initial speeds give +inf.
    Distance 0 gives 0 for valid input. Custom physics knots are integrated as given; this is
    a continuous no-player-contact ground approximation, not an exact solver for any timebase.
    """
    if not isinstance(integration_dt_s, numbers.Real) or isinstance(integration_dt_s, bool):
        raise TypeError('integration_dt_s must be a static real number')
    if not math.isfinite(integration_dt_s) or integration_dt_s <= 0.:
        raise ValueError('integration_dt_s must be a finite positive number')
    distance, release_speed, surface_velocity = (
        jnp.asarray(value, jnp.float32) for value in (distance, release_speed, surface_velocity)
    )
    valid = (jnp.isfinite(distance) & (distance >= 0.)
             & jnp.isfinite(release_speed[:, None]) & (release_speed[:, None] >= 0.)
             & jnp.isfinite(surface_velocity[:, None]))
    distance, speed, surface = (
        jnp.nan_to_num(value, nan=0., posinf=0., neginf=0.)
        for value in (distance, release_speed, surface_velocity)
    )
    speed = jnp.maximum(speed, 0.)
    delta = -physics.inertia_ratio/(1+physics.inertia_ratio)*(speed+surface)
    slide_a = physics.ground_slide_friction*physics.gravity_mps2
    if slide_a == 0.:
        rolling = jnp.abs(delta) <= 1.e-9
        rolling_time = _rolling_query(distance, speed, physics, integration_dt_s)
        constant_time = jnp.where(speed[:, None] > 0., distance/jnp.maximum(speed[:, None], 1.e-6), jnp.inf)
        result = jnp.where(rolling[:, None], rolling_time, constant_time)
        return jnp.where(valid, jnp.where(distance == 0., 0., result), jnp.inf)
    slip_time = jnp.abs(delta)/slide_a
    rolling_speed = jnp.maximum(speed+delta, 0.)
    slip_distance = .5*(speed+rolling_speed)*slip_time
    deceleration = -jnp.sign(delta)*slide_a
    energy = speed[:, None]**2-2*deceleration[:, None]*distance
    at_distance_speed = jnp.sqrt(jnp.maximum(energy, 0.))
    early_time = 2*distance/jnp.maximum(speed[:, None]+at_distance_speed, 1.e-6)
    early_time = jnp.where(energy >= 0., early_time, jnp.inf)
    # The integrator slows a skidding ball by at least the turf deceleration
    # D(v). When D at release already exceeds Coulomb friction, the ball
    # follows D from release; otherwise it skids at μg and then rolls on D.
    turf_bound = _interp_knots(
        speed,
        jnp.asarray(physics.rolling_speed_knots_mps, jnp.float32),
        jnp.asarray(physics.rolling_deceleration_knots_mps2, jnp.float32),
    ) >= slide_a
    skid_distance = jnp.where(turf_bound, 0., slip_distance)
    rolling_time = _rolling_query(
        jnp.maximum(distance-skid_distance[:, None], 0.),
        jnp.where(turf_bound, speed, rolling_speed), physics, integration_dt_s)
    result = jnp.where(
        turf_bound[:, None], rolling_time,
        jnp.where(distance <= slip_distance[:, None], early_time, slip_time[:, None]+rolling_time))
    return jnp.where(valid, jnp.where(distance == 0., 0., result), jnp.inf)

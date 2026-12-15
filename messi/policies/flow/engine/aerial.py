"""Fixed-shape aerial PASS route approximation, independent of policy preferences.

Uses the same MESSI aerial forces with a 17-step trapezoidal position approximation. It is not the real environment
transition or an exact interception solver, and is not to be read as a success probability.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from messi.core.ball import BallPhysics, advance_ball_airborne
from messi.core.contact import ContactPhysics
from messi.core.geometry import BallGeometry
from messi.core.passive_contact import PassiveContactPhysics
from messi.core.state import BallState

_STEPS = 17


class AerialRoute(NamedTuple):
    """Bounded score, feasibility and expected contact time (s) on the player candidate axis [N].

The time is +inf when no contact is found on the observed route. A failed aerial route has score=0; read it with
the other fields to tell whether eligibility, body contact or the arrival lead caused it.
delivery_feasible checks inputs, body contact, boundaries and receiver reach but not the requirement to arrive
before the opponents. viable is a safe route that also meets that requirement.
"""

    score: jax.Array
    viable: jax.Array
    delivery_feasible: jax.Array
    receiver_time_s: jax.Array
    opponent_time_s: jax.Array
    body_blocked: jax.Array
    teammate_body_blocked: jax.Array
    boundary_before_receiver: jax.Array


def aerial_route(
    *, origin, incoming_velocity, incoming_spin, position, height, reach_height,
    max_speed, opponent, eligible, power, launch_angle, intended_direction, field_half_extent,
    ball_physics: BallPhysics = BallPhysics(),
    contact_physics: ContactPhysics = ContactPhysics(),
    ball_geometry: BallGeometry = BallGeometry(), opponent_contact_radius=None,
    goalkeeper=None, opponent_penalty_x_min=None, penalty_half_width=None,
    nonreceiver_teammate=None, passive_physics: PassiveContactPhysics = PassiveContactPhysics(),
    receiver_index=None, interceptor_index=None,
) -> AerialRoute:
    """Conservatively compare [N] candidate routes for one passer in the SI team frame.

origin/velocity/spin are [3], position/direction [N, 2], other per-player values [N]. The caller computes power
and launch angle (rad) exactly as the actuator does. The PASS has zero spin action, so the current spin is kept.
Legality (active opponents, onside teammates) comes from the caller's opponent/eligible masks; this function never
relaxes it. An opponent contact radius [N], or a per-candidate [N, N], may be passed that already includes the
    keeper's legal hand area. If goalkeeper [N] is given, the opponent penalty-area x minimum and half width are
    required too, and the hand radius applies only at route points inside that area.
    nonreceiver_teammate [N] masks active teammates other than the carrier; the target itself is excluded
    internally. Teammates are not assumed to move at max_speed; only their static body envelope is checked.
    Routes on which the whole ball first leaves the real field (field_half_extent [2]) are also excluded.

The 17-step count is static. The receiver reach is reduced by 0.10 m, opponents' reach is increased by 0.15 m,
    and the receiver must arrive first by 0.05 s; these are margins for approximation error. The score is a bounded
    ranking heuristic, not a measured success probability. Future intent/recovery without possession and
acceleration are not predicted; the opponents' instant max_speed disk is a conservative envelope.
Non-finite shared observations fail all candidates closed; invalid per-candidate power/angle/direction exclude only
that candidate. Flights longer than 3 s are excluded because they lie outside the validated error range.

On the GPU backend, passing both receiver_index [R] and interceptor_index [M] (integer indices of static length)
restricts routes to the receiver_index candidates, interception and body contact to the interceptor_index players,
and teammate body envelopes to the receiver_index players (shrinking the pairwise [N, N, S] tensors). The caller
must ensure every opponent is in interceptor_index and every eligible candidate and nonreceiver_teammate is in
receiver_index; the result then equals the full computation. Other candidates get score 0, viable,
delivery_feasible and blocked False, and time +inf. With None or on CPU the full [N] axis is used.
"""
    origin, incoming_velocity, incoming_spin, position, height, reach_height, max_speed = (
        jnp.asarray(x, jnp.float32)
        for x in (origin, incoming_velocity, incoming_spin, position, height, reach_height, max_speed)
    )
    power, launch_angle, intended_direction = (
        jnp.asarray(x, jnp.float32) for x in (power, launch_angle, intended_direction)
    )
    opponent, eligible = jnp.asarray(opponent, bool), jnp.asarray(eligible, bool)
    field_half_extent = jnp.asarray(field_half_extent, jnp.float32)
    n = position.shape[0]
    finite = (jnp.all(jnp.isfinite(origin)) & jnp.all(jnp.isfinite(incoming_velocity))
              & jnp.all(jnp.isfinite(incoming_spin)) & jnp.all(jnp.isfinite(position))
              & jnp.all(jnp.isfinite(height)) & jnp.all(jnp.isfinite(reach_height))
              & jnp.all(jnp.isfinite(max_speed)) & jnp.all(height >= 0.)
              & jnp.all(reach_height >= height) & jnp.all(max_speed >= 0.)
              & jnp.all(jnp.isfinite(field_half_extent)) & jnp.all(field_half_extent > 0.))
    candidate_valid = (jnp.isfinite(power) & (power >= 0.) & (power <= 1.)
                       & jnp.isfinite(launch_angle) & (launch_angle > 0.)
                       & (launch_angle <= contact_physics.launch_max_radians)
                       & jnp.all(jnp.isfinite(intended_direction), axis=-1))
    origin, incoming_velocity, incoming_spin, position, height, reach_height, max_speed = (
        jnp.nan_to_num(x, nan=0., posinf=0., neginf=0.)
        for x in (origin, incoming_velocity, incoming_spin, position, height, reach_height, max_speed)
    )
    power, launch_angle, intended_direction = (
        jnp.nan_to_num(x, nan=0., posinf=0., neginf=0.) for x in (power, launch_angle, intended_direction)
    )
    direction_norm = jnp.linalg.norm(intended_direction, axis=-1)
    candidate_valid &= direction_norm > 1.e-6
    direction = intended_direction / jnp.maximum(direction_norm[:, None], 1.e-6)
    full_n = n
    # The split axes are used on the GPU only: with them inside the rule policy, XLA CPU (jax 0.11.2) fails
    # to compile ("Failed to translate module to LLVM IR"), whether the subsets are gathered or one-hot
    # selected; the full axes give the same result there.
    split = (receiver_index is not None and interceptor_index is not None
             and jax.default_backend() == "gpu")
    if split:
        ri = jnp.asarray(receiver_index, jnp.int32)
        oi = jnp.asarray(interceptor_index, jnp.int32)
        # Interceptor axis (j): opponents' positions, speeds, heights, reach and keeper flags.
        position_o, max_speed_o, height_o = position[oi], max_speed[oi], height[oi]
        opponent_reach = reach_height[oi] + .15
        opponent_o = opponent[oi]
        # Receiver axis (r): the candidate routes; the teammate-envelope axis uses the same players.
        position, height, reach_height, max_speed = position[ri], height[ri], reach_height[ri], max_speed[ri]
        power, launch_angle, direction = power[ri], launch_angle[ri], direction[ri]
        eligible, candidate_valid = eligible[ri], candidate_valid[ri]
        n = ri.shape[0]
    else:
        position_o, max_speed_o, height_o = position, max_speed, height
        opponent_reach = reach_height + .15
        opponent_o = opponent
    impulse = power * contact_physics.kick_speed_max_mps
    release = incoming_velocity + jnp.concatenate(
        (impulse[:, None] * jnp.cos(launch_angle)[:, None] * direction,
         (impulse * jnp.sin(launch_angle))[:, None]), axis=-1)
    limit = jnp.maximum(jnp.linalg.norm(incoming_velocity), contact_physics.kick_speed_max_mps)
    release *= jnp.minimum(1., limit / jnp.maximum(jnp.linalg.norm(release, axis=-1), 1.e-6))[:, None]
    radius = jnp.float32(ball_geometry.radius_m)
    gravity = jnp.float32(ball_physics.gravity_mps2)
    bottom = jnp.maximum(origin[2] - radius, 0.)
    vacuum_time = (release[:, 2] + jnp.sqrt(release[:, 2]**2 + 2 * gravity * bottom)) / gravity
    candidate_valid &= (vacuum_time > .05) & (vacuum_time <= 3.) & (release[:, 2] > 0.)
    dt = jnp.clip(vacuum_time, .05, 3.) / _STEPS
    initial = BallState(jnp.broadcast_to(origin, (n, 3)), release,
                        jnp.broadcast_to(incoming_spin, (n, 3)), jnp.ones(n, bool))

    def step(ball, _):
        # a valid route leaves upward and stops at its first turf contact, so it is never turf-supported
        smooth = jax.vmap(lambda b, delta: advance_ball_airborne(
            b, dt=delta, geometry=ball_geometry, physics=ball_physics))(ball, dt)
        proposed = ball.position + .5 * dt[:, None] * (ball.velocity + smooth.velocity)
        hit = (proposed[:, 2] <= radius) & (smooth.velocity[:, 2] < 0.) & ball.live
        fraction = jnp.clip((ball.position[:, 2] - radius) / jnp.maximum(ball.position[:, 2] - proposed[:, 2], 1.e-6), 0., 1.)
        hit_position = ball.position + fraction[:, None] * (proposed - ball.position)
        new = BallState(jnp.where(hit[:, None], hit_position, proposed),
                        jnp.where(hit[:, None], 0., smooth.velocity), smooth.spin, ball.live & ~hit)
        new = jax.tree.map(lambda x, old: jnp.where(ball.live.reshape((-1,) + (1,) * (x.ndim - 1)), x, old), new, ball)
        return new, (new, fraction)

    # unroll=4 helps warm throughput on a single GPU but is slower on CPU and gives no gain under multi-GPU pmap.
    scan_unroll = (
        4
        if jax.default_backend() == "gpu" and jax.local_device_count() == 1
        else 1
    )
    _, (path, fractions) = jax.lax.scan(
        step, initial, None, length=_STEPS, unroll=scan_unroll
    )
    xyz = jnp.concatenate((initial.position[:, None], jnp.swapaxes(path.position, 0, 1)), axis=1)
    live_path = jnp.swapaxes(path.live, 0, 1)
    landed = jnp.any(~live_path, axis=-1)
    impact = jnp.where(landed, jnp.argmax(~live_path, axis=-1) + 1, _STEPS)
    impact_fraction = fractions.T[jnp.arange(n), impact - 1]
    duration = dt * (impact - 1 + jnp.where(landed, impact_fraction, 1.))
    z_path = xyz[..., 2] - radius

    def crossings(levels):
        """First downward crossing time of each route [n] through each level: [L] shared or [n, L] per route."""
        a, b = z_path[:, None, :-1], z_path[:, None, 1:]
        level = levels[None, :, None] if levels.ndim == 1 else levels[:, :, None]
        indices = jnp.arange(_STEPS)[None, None, :]
        crossed = (a >= level) & (b <= level) & (a > b) & (indices < impact[:, None, None])
        fraction = jnp.clip((a - level) / jnp.maximum(a - b, 1.e-6), 0., 1.)
        segment_duration = jnp.where(indices == impact[:, None, None] - 1,
                                     dt[:, None, None] * jnp.where(landed, impact_fraction, 1.)[:, None, None], dt[:, None, None])
        times = indices * dt[:, None, None] + fraction * segment_duration
        first = jnp.min(jnp.where(crossed, times, jnp.inf), axis=-1)
        return jnp.where(jnp.isfinite(first), first, (jnp.argmax(z_path, axis=-1) * dt)[:, None])

    own_reach = jnp.maximum(reach_height - .10, 0.)
    # Each route's own receiver levels only (the diagonal of the [n, n] crossing grid).
    own_cross = crossings(own_reach[:, None])[:, 0]
    opponent_cross = crossings(opponent_reach)
    samples = jnp.concatenate((duration[:, None] * jnp.linspace(0., 1., 13)[None],
                               own_cross[:, None], crossings(height[:, None])), axis=-1)

    def points(t):
        shape = (n, *((1,) * (t.ndim - 1)))
        step_index = t / dt.reshape(shape)
        before = jnp.clip(jnp.floor(step_index).astype(jnp.int32), 0, _STEPS - 1)
        fraction = jnp.clip(step_index - before, 0., 1.)
        final = before >= (impact - 1).reshape(shape)
        final_fraction = (t - (impact - 1).reshape(shape) * dt.reshape(shape)) / jnp.maximum(
            (duration - (impact - 1) * dt).reshape(shape), 1.e-6)
        fraction = jnp.where(final, jnp.clip(final_fraction, 0., 1.), fraction)
        row = jnp.arange(n).reshape(shape)
        point = xyz[row, before] * (1 - fraction[..., None]) + xyz[row, before + 1] * fraction[..., None]
        return point[..., :2], point[..., 2] - radius

    xy, z = points(samples)
    own_radius = jnp.float32(contact_physics.carry_radius_m) + radius
    contact = jnp.asarray(contact_physics.carry_radius_m if opponent_contact_radius is None else opponent_contact_radius, jnp.float32)
    finite &= jnp.all(jnp.isfinite(contact)) & jnp.all(contact >= 0.)
    contact = jnp.broadcast_to(jnp.nan_to_num(contact, nan=0., posinf=0., neginf=0.), (full_n, full_n)) + radius
    if split:
        contact = contact[ri][:, oi]
    if goalkeeper is not None:
        if opponent_penalty_x_min is None or penalty_half_width is None:
            raise ValueError("a keeper route needs the opponent penalty-area x bound and half width")
        keeper = jnp.asarray(goalkeeper, bool)
        if split:
            keeper = keeper[oi]
        penalty_x = jnp.asarray(opponent_penalty_x_min, jnp.float32)
        penalty_width = jnp.asarray(penalty_half_width, jnp.float32)
        finite &= jnp.isfinite(penalty_x) & jnp.isfinite(penalty_width) & (penalty_width > 0.)

    def contact_at(point):
        if goalkeeper is None:
            return contact[..., None]
        legal_hand = (point[..., 0] >= penalty_x) & (jnp.abs(point[..., 1]) <= penalty_width)
        keeper_radius = jnp.where(legal_hand, contact_physics.goalkeeper_radius_m,
                                  contact_physics.carry_radius_m) + radius
        return jnp.where(keeper[None, :, None], keeper_radius, contact[..., None])
    own_ok = ((jnp.linalg.norm(xy - position[:, None, :], axis=-1) <= max_speed[:, None] * samples + own_radius)
              & (z <= own_reach[:, None] + 1.e-5) & (z >= -.01))
    own_time = jnp.min(jnp.where(own_ok, samples, jnp.inf), axis=-1)
    own_index = jnp.argmin(jnp.where(own_ok, samples, jnp.inf), axis=-1)
    offered_height = jnp.take_along_axis(z, own_index[:, None], axis=-1)[:, 0]
    gap = jnp.linalg.norm(xy[:, None] - position_o[None, :, None], axis=-1)
    intercept = (opponent_o[None, :, None] & (gap <= max_speed_o[None, :, None] * samples[:, None] + contact_at(xy[:, None]))
                 & (z[:, None] <= opponent_reach[None, :, None]) & (z[:, None] >= -.01))
    opponent_time = jnp.min(jnp.where(intercept, samples[:, None], jnp.inf), axis=(1, 2))

    # Per-segment projections of each defender catch direct body contacts between samples.
    segment = xyz[:, 1:, :2] - xyz[:, :-1, :2]
    indices = jnp.arange(_STEPS)[None, None]
    segment_duration = jnp.where(indices == impact[:, None, None] - 1,
                                 (duration - (impact - 1) * dt)[:, None, None], dt[:, None, None])

    def projection_times(players):
        """Time on each route [n] of each player's [M, 2] closest approach to each path segment: [n, M, S]."""
        relative = players[None, :, None] - xyz[:, None, :-1, :2]
        u = jnp.clip(jnp.sum(relative * segment[:, None], axis=-1)
                     / jnp.maximum(jnp.sum(segment**2, axis=-1)[:, None], 1.e-6), 0., 1.)
        return jnp.minimum(indices * dt[:, None, None] + u * segment_duration, duration[:, None, None])

    special = jnp.concatenate((projection_times(position_o), opponent_cross[..., None]), axis=-1)
    special_xy, special_z = points(special)
    special_gap = jnp.linalg.norm(special_xy - position_o[None, :, None], axis=-1)
    valid = (opponent_o[None, :, None] & (special_gap <= max_speed_o[None, :, None] * special + contact_at(special_xy))
             & (special_z <= opponent_reach[None, :, None] + 1.e-5) & (special_z >= -.01))
    opponent_time = jnp.minimum(opponent_time, jnp.min(jnp.where(valid, special, jnp.inf), axis=(1, 2)))
    body_radius = passive_physics.body_radius_m + radius
    body = jnp.any(opponent_o[None, :, None] & (special <= .20) & (special_gap <= body_radius)
                   & (special_z <= height_o[None, :, None] + .10), axis=(1, 2))
    own_safe = jnp.where(jnp.isfinite(own_time), own_time, 100.)
    other_safe = jnp.where(jnp.isfinite(opponent_time), opponent_time, own_safe + 2.)
    lead = other_safe - own_safe
    effort = jnp.clip((offered_height - height) / jnp.maximum(reach_height - height, 1.e-3), 0., 1.)
    teammate_block = jnp.zeros(n, bool)
    if nonreceiver_teammate is not None:
        if split:
            # Teammate envelopes on the receiver axis with the teammates' own projections and level crossings
            # (on the full axes they are the interceptor-axis samples of the same players).
            teammate = jnp.asarray(nonreceiver_teammate, bool)[ri][None, :] & (ri[:, None] != ri[None, :])
            mate_special = jnp.concatenate(
                (projection_times(position), crossings(reach_height + .15)[..., None]), axis=-1)
            mate_xy, mate_z = points(mate_special)
            mate_gap = jnp.linalg.norm(mate_xy - position[None, :, None], axis=-1)
        else:
            teammate = jnp.asarray(nonreceiver_teammate, bool)[None, :] & ~jnp.eye(n, dtype=bool)
            mate_special, mate_gap, mate_z = special, special_gap, special_z
        teammate_block = jnp.any(teammate[..., None] & (mate_special < own_safe[:, None, None])
                                 & (mate_gap <= body_radius)
                                 & (mate_z <= height[None, :, None]) & (mate_z >= 0.), axis=(1, 2))
    boundary_limit = jnp.nan_to_num(field_half_extent, nan=0., posinf=0., neginf=0.) + radius
    start, end = xyz[:, :-1, :2], xyz[:, 1:, :2]
    motion = end - start
    crossing_fraction = (jnp.sign(end) * boundary_limit - start) / jnp.where(jnp.abs(motion) > 1.e-6, motion, 1.)
    crossed = (jnp.abs(end) > boundary_limit) & (jnp.abs(motion) > 1.e-6)
    segment_indices = jnp.arange(_STEPS)[None, :, None]
    segment_lengths = jnp.where(segment_indices == impact[:, None, None] - 1,
                                (duration - (impact - 1) * dt)[:, None, None], dt[:, None, None])
    crossing_time = segment_indices * dt[:, None, None] + jnp.clip(crossing_fraction, 0., 1.) * segment_lengths
    boundary_time = jnp.min(jnp.where(crossed, crossing_time, jnp.inf), axis=(1, 2))
    boundary_time = jnp.where(jnp.any(jnp.abs(origin[:2]) > boundary_limit), 0., boundary_time)
    boundary_first = jnp.isfinite(boundary_time) & (boundary_time <= own_time)
    delivery_feasible = (eligible & finite & candidate_valid & ~body & ~teammate_block
                         & ~boundary_first & jnp.isfinite(own_time))
    viable = delivery_feasible & (lead >= .05)
    score = jnp.where(viable, jnp.clip(jax.nn.sigmoid(lead / .10) - .03 * effort, 0., 1.), 0.)
    if not split:
        return AerialRoute(score, viable, delivery_feasible, own_time, opponent_time,
                           body, teammate_block, boundary_first)

    def scatter(value, fill):
        return jnp.full((full_n,), fill, value.dtype).at[ri].set(value)
    return AerialRoute(scatter(score, 0.), scatter(viable, False), scatter(delivery_feasible, False),
                       scatter(own_time, jnp.inf), scatter(opponent_time, jnp.inf), scatter(body, False),
                       scatter(teammate_block, False), scatter(boundary_first, False))

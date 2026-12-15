"""Shot decision and release prediction for the rule policy, plus shared math helpers (leaf module)."""

import jax
import jax.numpy as jnp
import numpy as np

from messi.core.contact import ContactPhysics
from messi.core.impact import SEGMENT_FOOT, segment_coefficients, strike
from messi.core.passive_contact import DEFAULT_PASSIVE_CONTACT_PHYSICS
from messi.environment.observation import SharedScene
from messi.policies.flow.engine.rule_config import RulePolicyConfig
from messi.policies.flow.engine.rule_features import _inside_attacking_penalty_area

# impact.strike bisection levels per vectorised call in the policy's strike predictions. The policy already
# strikes many candidates (and many powers in _strike_inverse_power) at once, so wider calls only add arithmetic.
POLICY_STRIKE_LEVELS = 1

def _shot_compensation_eligible(position, ball_height, height, config, contact_physics):
    """[N] Compensation candidates apply only at real foot-contact height, regardless of distance."""
    return ball_height <= height*jnp.float32(contact_physics.pelvis_height_factor)+jnp.float32(config.ball_radius_m)

def _shot_request_direction(direction, incoming_xy, goal_distance, config, contact_physics, *, compensation_eligible=True):
    """Shot request direction: the unit vector of the target ray.

    The environment's foot strike (``impact.strike``) orients the foot surface so the ball leaves along the
    requested direction, so the request need not be skewed to cancel residual velocity. The compensation flag
    and arguments are kept for call compatibility.
    """
    del incoming_xy, goal_distance, config, contact_physics, compensation_eligible
    return _unit(direction)

def _shot_release_velocity(
    direction: jax.Array,
    incoming_xy: jax.Array,
    incoming_z: jax.Array,
    goal_distance: jax.Array,
    config: "RulePolicyConfig",
    contact_physics: ContactPhysics,
    *,
    compensation_eligible=True,
    player_velocity: jax.Array | None = None,
    body_forward: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Predict the nominal foot release velocity (xy, z) from broadcastable SI inputs.

    Uses the environment's collision law (``impact.strike``, foot segment) and generated-speed cap. It does not
    guarantee that the contact succeeds or predict the later flight. A zero direction gives, as in the
    environment, a passive foot block with power 0 along ``body_forward``.
    """
    del compensation_eligible
    power = jnp.where(
        goal_distance <= jnp.float32(config.close_shot_distance_m),
        jnp.float32(config.close_shot_power), jnp.float32(1.0),
    )
    launch = _ground_launch_angle(jnp.float32(config.shot_launch), contact_physics)
    direction = jnp.asarray(direction, jnp.float32)
    # Like the encoded action: |request| <= 1 scales power, its direction aims.
    request = _unit(direction)
    request_norm = jnp.sqrt(jnp.sum(request**2, axis=-1))
    has_direction = request_norm > 1.0e-3
    forward = jnp.asarray((1.0, 0.0) if body_forward is None else body_forward, jnp.float32)
    planar = jnp.where(
        has_direction[..., None],
        request / jnp.maximum(request_norm, 1.0e-6)[..., None],
        jnp.broadcast_to(forward, request.shape),
    )
    power = jnp.where(has_direction, power * jnp.minimum(request_norm, 1.0), 0.0)
    incoming_xy = jnp.asarray(incoming_xy, jnp.float32)
    shape = jnp.broadcast_shapes(planar.shape, incoming_xy.shape)
    planar = jnp.broadcast_to(planar, shape)
    incoming_xy = jnp.broadcast_to(incoming_xy, shape)
    incoming_z = jnp.broadcast_to(jnp.asarray(incoming_z, jnp.float32), shape[:-1])
    power = jnp.broadcast_to(power, shape[:-1])
    launch = jnp.broadcast_to(launch, shape[:-1])
    direction3 = jnp.concatenate(
        (jnp.cos(launch)[..., None] * planar, jnp.sin(launch)[..., None]), axis=-1
    )
    incoming3 = jnp.concatenate((incoming_xy, incoming_z[..., None]), axis=-1)
    player_xy = jnp.zeros(shape, jnp.float32) if player_velocity is None else jnp.broadcast_to(
        jnp.asarray(player_velocity, jnp.float32), shape)
    player3 = jnp.concatenate((player_xy, jnp.zeros(shape[:-1] + (1,), jnp.float32)), axis=-1)
    transfer, mass_ratio, swing_max = segment_coefficients(
        contact_physics.impact, SEGMENT_FOOT, 0.424,
        foot_speed_max_mps=contact_physics.kick_speed_max_mps,
    )
    candidate = strike(
        incoming3, player3, direction3, power,
        transfer=transfer, mass_ratio=mass_ratio, segment_speed_max=swing_max,
        friction_coefficient=contact_physics.impact.friction_coefficient, levels_per_call=POLICY_STRIKE_LEVELS,
    )
    incoming_speed = jnp.sqrt(jnp.sum(incoming3**2, axis=-1))
    candidate_speed = jnp.sqrt(jnp.sum(candidate**2, axis=-1))
    scale = jnp.minimum(
        1.0,
        jnp.maximum(incoming_speed, jnp.float32(contact_physics.kick_speed_max_mps))
        / jnp.maximum(candidate_speed, 1.0e-6),
    )
    return candidate[..., :2] * scale[..., None], candidate[..., 2] * scale

def _nominal_shot_target_y(
    shooter_position: jax.Array,
    goalkeeper_position: jax.Array,
    goalkeeper_velocity: jax.Array,
    has_goalkeeper: jax.Array,
    config: "RulePolicyConfig",
    contact_physics: ContactPhysics,
    *,
    ball_position: jax.Array | None = None,
    incoming_velocity: jax.Array | None = None,
    incoming_vertical_velocity: jax.Array | None = None,
    compensation_eligible: jax.Array | None = None,
) -> jax.Array:
    """Choose the [N] nominal goal-line y (m) from [N, 2] SI observations attacking +x.

    Among left/centre/right candidates that account for residual velocity and head on goal, pick the one that
    maximises the minimum distance to a constant-velocity keeper. A target-point approximation that ignores drag,
    height and keeper acceleration. Without a keeper, or on ties, the far-side target is preferred.
    """

    half_width = jnp.float32(
        0.5 * config.goal_width_m * config.shot_target_half_width_fraction
    )
    reference_y = jnp.where(
        has_goalkeeper, goalkeeper_position[:, 1], shooter_position[:, 1]
    )
    fallback = jnp.where(reference_y >= 0.0, -half_width, half_width)
    target_y = jnp.stack((fallback, jnp.zeros_like(fallback), -fallback), axis=-1)
    dx = jnp.float32(config.field_half_length_m) - shooter_position[:, 0]
    ray = jnp.stack(
        (jnp.broadcast_to(dx[:, None], target_y.shape),
         target_y - shooter_position[:, 1, None]),
        axis=-1,
    )
    goal_distance = jnp.sqrt(dx * dx + shooter_position[:, 1] ** 2)
    origin = shooter_position if ball_position is None else ball_position
    eligible = jnp.ones_like(dx, jnp.bool_) if compensation_eligible is None else compensation_eligible
    if config.shot_residual_velocity_compensation:
        request_origin = jnp.where(eligible[:, None], origin, shooter_position)
        ray = jnp.stack(
            (jnp.broadcast_to((jnp.float32(config.field_half_length_m)-request_origin[:, 0])[:, None], target_y.shape),
             target_y-request_origin[:, 1, None]), axis=-1,
        )
    incoming = jnp.zeros_like(shooter_position) if incoming_velocity is None else incoming_velocity
    incoming_z = jnp.zeros_like(dx) if incoming_vertical_velocity is None else jnp.broadcast_to(incoming_vertical_velocity, dx.shape)
    ball_velocity, _ = _shot_release_velocity(
        ray, incoming[:, None, :], incoming_z[:, None], goal_distance[:, None],
        config, contact_physics,
        compensation_eligible=eligible[:, None],
    )
    flight_time = jnp.maximum(
        (jnp.float32(config.field_half_length_m) - origin[:, 0, None])
        / jnp.maximum(ball_velocity[..., 0], 1.0e-6), 0.0,
    )
    crossing_y = origin[:, 1, None] + flight_time * ball_velocity[..., 1]
    on_goal_path = (
        (ball_velocity[..., 0] > 1.0e-6)
        & (flight_time > 0.0)
        & (jnp.abs(crossing_y) <= jnp.float32(0.5 * config.goal_width_m - config.ball_radius_m))
    )
    relative_position = goalkeeper_position[:, None, :] - origin[:, None, :]
    relative_velocity = goalkeeper_velocity[:, None, :] - ball_velocity
    closest_time = jnp.clip(
        -jnp.sum(relative_position * relative_velocity, axis=-1)
        / jnp.maximum(jnp.sum(relative_velocity * relative_velocity, axis=-1), 1.0e-6),
        0.0,
        flight_time,
    )
    separation = relative_position + closest_time[..., None] * relative_velocity
    clearance_squared = jnp.sum(separation * separation, axis=-1)
    candidate_value = jnp.where(on_goal_path, clearance_squared, -jnp.inf)
    selected = jnp.take_along_axis(
        target_y, jnp.argmax(candidate_value, axis=-1)[:, None], axis=-1
    )[:, 0]
    return jnp.where(has_goalkeeper, selected, fallback)

def _shot_lane_open(
    scene: SharedScene,
    goal_vector: jax.Array,
    is_goalkeeper: jax.Array,
    height: jax.Array,
    reach_height: jax.Array,
    ball_height: jax.Array,
    ball_vertical_velocity: jax.Array,
    config: "RulePolicyConfig",
    contact_physics: ContactPhysics,
) -> jax.Array:
    """[N] Shot lane feasibility: constant-velocity opponent motion and reach per contact type.

    Includes the foot-impulse speed cap but not drag, bounce, opponent acceleration or future intent. The passive
    body is a conservative horizontal envelope of the default geometry, not an exact match for the detailed
    capsules or custom passive physics.
    """

    goal_distance = jnp.sqrt(
        (jnp.float32(config.field_half_length_m) - scene.position_team[:, 0]) ** 2
        + scene.position_team[:, 1] ** 2
    )
    velocity, vertical_velocity = _shot_release_velocity(
        goal_vector, scene.ball_velocity_team, ball_vertical_velocity, goal_distance,
        config, contact_physics,
        player_velocity=scene.velocity_team,
    )
    horizontal_speed = jnp.sqrt(jnp.sum(velocity**2, axis=-1))
    goal_time = jnp.maximum(
        (jnp.float32(config.field_half_length_m) - scene.ball_position_team[:, 0])
        / jnp.maximum(velocity[:, 0], 1.0e-6),
        0.0,
    )
    relative_position = (
        scene.relative_position
        + (scene.position_team - scene.ball_position_team)[:, None, :]
    )
    relative_velocity = (
        scene.relative_velocity + (scene.velocity_team - velocity)[:, None, :]
    )
    closest_time = jnp.clip(
        -jnp.sum(relative_position * relative_velocity, axis=-1)
        / jnp.maximum(jnp.sum(relative_velocity**2, axis=-1), 1.0e-6),
        0.0,
        goal_time[:, None],
    )
    closest_delta = relative_position + closest_time[..., None] * relative_velocity
    distance_squared = jnp.sum(closest_delta**2, axis=-1)
    predicted_height = jnp.maximum(
        jnp.float32(config.ball_radius_m),
        ball_height + vertical_velocity[:, None] * closest_time
        - jnp.float32(0.5 * config.gravity_mps2) * closest_time**2,
    )
    ball_radius = jnp.float32(config.ball_radius_m)
    foot_height = predicted_height <= (
        height[None, :] * jnp.float32(contact_physics.pelvis_height_factor) + ball_radius
    )
    foot_speed_allowed = (
        horizontal_speed[:, None]
        + jnp.float32(contact_physics.height_speed_penalty_mps_per_m) * predicted_height
        <= jnp.float32(contact_physics.block_speed_limit_mps)
    )
    # After the first turf contact this approximation does not model the real deceleration, so the fast-ball
    # foot exemption is not extended; foot blocks after a bounce stay conservatively possible.
    gravity = jnp.float32(config.gravity_mps2)
    first_turf_time = (
        vertical_velocity
        + jnp.sqrt(vertical_velocity**2 + 2.0 * gravity * jnp.maximum(ball_height - ball_radius, 0.0))
    ) / gravity
    foot_speed_allowed |= closest_time >= first_turf_time[:, None]
    active_radius = jnp.minimum(
        jnp.float32(config.shot_block_radius_m),
        jnp.float32(contact_physics.carry_radius_m) + ball_radius,
    )
    active_contact = (
        (distance_squared <= active_radius**2)
        & (predicted_height <= reach_height[None, :] + ball_radius)
        & ((~foot_height) | foot_speed_allowed)
    )
    passive = DEFAULT_PASSIVE_CONTACT_PHYSICS
    body_radius = jnp.float32(passive.body_radius_m) + ball_radius
    body_contact = (
        (distance_squared <= body_radius**2)
        & (predicted_height <= height[None, :] + ball_radius)
    )
    # Keeper hands use the real 2 m envelope for both standing and diving. The standing radius sets the
    # recovery effort after contact, not a hard gate on hand contact.
    hand_radius = jnp.float32(contact_physics.goalkeeper_radius_m) + ball_radius
    a = jnp.sum(relative_velocity**2, axis=-1)
    b = jnp.sum(relative_position * relative_velocity, axis=-1)
    c = jnp.sum(relative_position**2, axis=-1) - hand_radius**2
    discriminant = b**2 - a * c
    root = jnp.sqrt(jnp.maximum(discriminant, 0.0))
    moving = a > 1.0e-6
    hand_start = jnp.where(moving, (-b - root) / jnp.maximum(a, 1.0e-6), 0.0)
    hand_end = jnp.where(moving, (-b + root) / jnp.maximum(a, 1.0e-6), goal_time[:, None])
    intersects = jnp.where(moving, discriminant >= 0.0, c <= 0.0)
    start = jnp.maximum(hand_start, 0.0)
    end = jnp.minimum(hand_end, goal_time[:, None])
    goalkeeper_position = scene.ball_position_team[:, None, :] + relative_position
    goalkeeper_velocity = velocity[:, None, :] + relative_velocity

    def inside_axis_interval(position, speed, lower, upper):
        parallel = jnp.abs(speed) <= 1.0e-6
        safe_speed = jnp.where(parallel, 1.0, speed)
        first, second = (lower - position) / safe_speed, (upper - position) / safe_speed
        inside = (position >= lower) & (position <= upper)
        entry = jnp.where(parallel, jnp.where(inside, -jnp.inf, jnp.inf), jnp.minimum(first, second))
        exit_time = jnp.where(parallel, jnp.where(inside, jnp.inf, -jnp.inf), jnp.maximum(first, second))
        return entry, exit_time

    # Hands are legal only while both the future keeper centre and the ball centre are inside the opponent
    # penalty area. Lifting the back-pass restriction after an opponent shot is left to the real transition;
    # future intent/recovery and catch probability are not resolved here.
    for point, motion in ((scene.ball_position_team[:, None, :], velocity[:, None, :]),
                          (goalkeeper_position, goalkeeper_velocity)):
        for axis, lower, upper in (
            (0, config.field_half_length_m - config.penalty_area_length_m, config.field_half_length_m),
            (1, -config.penalty_area_half_width_m, config.penalty_area_half_width_m),
        ):
            entry, exit_time = inside_axis_interval(point[..., axis], motion[..., axis], lower, upper)
            start, end = jnp.maximum(start, entry), jnp.minimum(end, exit_time)
    # The vertical parabola is concave, so a contact is possible inside the interval if the lower of its two end
    # heights is within hand reach. Checking only the closest point would miss entry and exit.
    start_safe = jnp.clip(start, 0.0, goal_time[:, None])
    end_safe = jnp.clip(end, 0.0, goal_time[:, None])
    start_height = ball_height + vertical_velocity[:, None] * start_safe - .5 * gravity * start_safe**2
    end_height = ball_height + vertical_velocity[:, None] * end_safe - .5 * gravity * end_safe**2
    hand_height = jnp.maximum(ball_radius, jnp.minimum(start_height, end_height))
    goalkeeper_hand = intersects & (start <= end) & (hand_height <= reach_height[None, :] + ball_radius)
    goalkeeper_block = goalkeeper_hand | body_contact | active_contact
    blocked = jnp.any(
        scene.opponent
        & jnp.where(is_goalkeeper[None, :], goalkeeper_block, body_contact | active_contact),
        axis=-1,
    )
    # The environment lets a foot touch the ball only below the block speed
    # envelope (ContactPhysics.block_speed_limit_mps); faster balls cannot be shot.
    incoming_horizontal = jnp.sqrt(jnp.sum(scene.ball_velocity_team**2, axis=-1))
    foot_reachable = (
        incoming_horizontal
        + jnp.float32(contact_physics.height_speed_penalty_mps_per_m) * ball_height
        <= jnp.float32(contact_physics.block_speed_limit_mps)
    )
    return (~blocked) & foot_reachable & (velocity[:, 0] > 1.0e-6) & (goal_time > 0.0)

def _shot_aim_noise_scale(
    goal_centre_vector: jax.Array,
    body_forward_team: jax.Array,
    nearest_opponent_distance_squared: jax.Array,
    stamina_short: jax.Array,
    config: "RulePolicyConfig",
) -> jax.Array:
    """Aim error, in goal half-widths, from distance, pressure, body orientation and fatigue."""

    goal_distance = jnp.sqrt(
        jnp.sum(goal_centre_vector * goal_centre_vector, axis=-1) + jnp.float32(1.0e-6)
    )
    distance = jnp.clip(
        goal_distance / jnp.float32(config.long_shot_distance_m), 0.0, 1.0
    )
    pressure = jnp.float32(1.0) - jnp.clip(
        jnp.sqrt(nearest_opponent_distance_squared + jnp.float32(1.0e-6))
        / jnp.float32(config.pressure_distance_m),
        0.0,
        1.0,
    )
    alignment = jnp.clip(
        jnp.sum(_unit(goal_centre_vector) * body_forward_team, axis=-1), -1.0, 1.0
    )
    misalignment = jnp.float32(0.5) * (jnp.float32(1.0) - alignment)
    fatigue = jnp.float32(1.0) - jnp.clip(stamina_short, 0.0, 1.0)
    clean_opportunity = (
        (jnp.float32(1.0) - distance)
        * (jnp.float32(1.0) - pressure)
        * (jnp.float32(1.0) - misalignment)
        * (jnp.float32(1.0) - fatigue)
    )
    base_noise = jnp.float32(config.shot_aim_noise_fraction) * (
        jnp.float32(1.0)
        - clean_opportunity
        * (jnp.float32(1.0) - jnp.float32(config.shot_aim_clean_base_scale))
    )
    scale = (
        base_noise
        + jnp.float32(config.shot_aim_distance_gain) * distance
        + jnp.float32(config.shot_aim_pressure_gain) * pressure
        + jnp.float32(config.shot_aim_alignment_gain) * misalignment
        + jnp.float32(config.shot_aim_fatigue_gain) * fatigue
    )
    return jnp.minimum(scale, jnp.float32(config.shot_aim_noise_max_fraction))

def _smooth_release_space(
    distance: jax.Array, close_distance: jax.Array, useful_distance: jax.Array
) -> jax.Array:
    """Rise smoothly from 0 just before contact to 1 at a useful release separation."""

    value = jnp.clip(
        (jnp.asarray(distance, jnp.float32) - jnp.asarray(close_distance, jnp.float32))
        / jnp.maximum(
            jnp.asarray(useful_distance, jnp.float32)
            - jnp.asarray(close_distance, jnp.float32),
            jnp.float32(1.0e-3),
        ),
        0.0,
        1.0,
    )
    return value * value * (jnp.float32(3.0) - jnp.float32(2.0) * value)

def _shot_opportunity_quality(
    goal_distance: jax.Array,
    goal_angle: jax.Array,
    centrality: jax.Array,
    nearest_outfield_distance: jax.Array,
    goalkeeper_distance: jax.Array,
    config: "RulePolicyConfig",
    contact_physics: ContactPhysics,
) -> jax.Array:
    """Bounded shot ordering from distance, goal angle and release separation.

    Unlike a score that only improves with shorter distance, quality opens gradually before the box and drops
    again once a defender's or keeper's contact envelope starts to overlap. This is a design prior for choosing
    the SHOOT/PASS/CONTROL macro, not xG.
    """

    distance = jnp.asarray(goal_distance, jnp.float32)
    softness = jnp.maximum(
        jnp.float32(0.20) * jnp.asarray(config.shoot_distance_m, jnp.float32),
        jnp.float32(1.0),
    )
    range_quality = jax.nn.sigmoid(
        (jnp.asarray(config.shoot_distance_m, jnp.float32) - distance) / softness
    )
    reference_angle = jnp.float32(2.0) * jnp.arctan2(
        jnp.float32(0.5) * jnp.asarray(config.goal_width_m, jnp.float32),
        jnp.maximum(jnp.asarray(config.close_shot_distance_m, jnp.float32), 1.0),
    )
    angle_quality = jnp.clip(
        jnp.asarray(goal_angle, jnp.float32)
        / jnp.maximum(reference_angle, jnp.float32(1.0e-3)),
        0.0,
        1.0,
    )
    base_quality = jnp.clip(
        jnp.asarray(config.shot_range_weight, jnp.float32) * range_quality
        + jnp.asarray(config.shot_opening_weight, jnp.float32) * angle_quality
        + jnp.asarray(config.shot_centrality_weight, jnp.float32)
        * jnp.asarray(centrality, jnp.float32),
        0.0,
        1.0,
    )

    outfield_space = _smooth_release_space(
        nearest_outfield_distance,
        jnp.asarray(
            contact_physics.challenge_radius_m + config.ball_radius_m, jnp.float32
        ),
        jnp.asarray(config.pressure_distance_m, jnp.float32),
    )
    goalkeeper_space = _smooth_release_space(
        goalkeeper_distance,
        jnp.asarray(
            contact_physics.goalkeeper_radius_m + config.ball_radius_m, jnp.float32
        ),
        jnp.maximum(
            jnp.asarray(config.pressure_distance_m, jnp.float32),
            jnp.asarray(
                contact_physics.goalkeeper_radius_m
                + config.ball_radius_m
                + config.receive_distance_m,
                jnp.float32,
            ),
        ),
    )
    usable_separation = jnp.minimum(outfield_space, goalkeeper_space)
    pressure_floor = jnp.float32(config.shot_pressure_quality_floor)
    separation_factor = pressure_floor + (jnp.float32(1.0) - pressure_floor) * usable_separation
    return jnp.clip(base_quality * separation_factor, 0.0, 1.0)

def _shot_quality_context(
    scene: SharedScene,
    is_goalkeeper: jax.Array,
    config: "RulePolicyConfig",
    contact_physics: ContactPhysics,
    *,
    carrier_release_clear=False,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Build per-player shot quality and follow-up decision context from one shared geometry pass."""

    count = scene.valid.shape[0]
    observer_index = jnp.arange(count, dtype=jnp.int32)
    opponent_goalkeeper = scene.opponent & is_goalkeeper[None, :]
    goal_centre_vector = jnp.stack(
        (
            config.field_half_length_m - scene.position_team[:, 0],
            -scene.position_team[:, 1],
        ),
        axis=-1,
    )
    goal_distance_squared = jnp.sum(goal_centre_vector * goal_centre_vector, axis=-1)
    goal_distance = jnp.sqrt(goal_distance_squared + jnp.float32(1.0e-6))
    centrality = 1.0 - jnp.clip(
        jnp.abs(scene.position_team[:, 1])
        / jnp.maximum(jnp.asarray(config.penalty_area_half_width_m, jnp.float32), 1.0),
        0.0,
        1.0,
    )
    goal_dx = (
        jnp.asarray(config.field_half_length_m, jnp.float32) - scene.position_team[:, 0]
    )
    upper_post_vector = jnp.stack(
        (
            goal_dx,
            jnp.float32(0.5) * jnp.asarray(config.goal_width_m, jnp.float32)
            - scene.position_team[:, 1],
        ),
        axis=-1,
    )
    lower_post_vector = jnp.stack(
        (
            goal_dx,
            -jnp.float32(0.5) * jnp.asarray(config.goal_width_m, jnp.float32)
            - scene.position_team[:, 1],
        ),
        axis=-1,
    )
    goal_post_cross = (
        upper_post_vector[:, 0] * lower_post_vector[:, 1]
        - upper_post_vector[:, 1] * lower_post_vector[:, 0]
    )
    goal_post_dot = jnp.sum(upper_post_vector * lower_post_vector, axis=-1)
    goal_angle = jnp.abs(jnp.arctan2(goal_post_cross, goal_post_dot))
    opponent_outfield = scene.opponent & (~is_goalkeeper[None, :])
    nearest_outfield_distance = jnp.sqrt(
        jnp.min(jnp.where(opponent_outfield, scene.distance_squared, jnp.inf), axis=-1)
    )
    if config.shot_release_contest_relief_enabled:
        # The release risk of the current ball applies only to the actual carrier. Other players' values are
        # hypothetical receiver quality, so they are not raised for being far from the current ball.
        nearest_outfield_distance = jnp.where(
            scene.possessor & carrier_release_clear,
            jnp.maximum(nearest_outfield_distance, config.pressure_distance_m),
            nearest_outfield_distance,
        )
    nearest_goalkeeper_distance = jnp.sqrt(
        jnp.min(
            jnp.where(opponent_goalkeeper, scene.distance_squared, jnp.inf), axis=-1
        )
    )
    shot_quality = _shot_opportunity_quality(
        goal_distance,
        goal_angle,
        centrality,
        nearest_outfield_distance,
        nearest_goalkeeper_distance,
        config,
        contact_physics,
    )
    inside_attacking_box = _inside_attacking_penalty_area(scene.position_team, config)
    goalkeeper_index = jnp.argmax(opponent_goalkeeper, axis=-1)
    goalkeeper_y = (
        scene.position_team[:, 1]
        + scene.relative_position[observer_index, goalkeeper_index, 1]
    )
    return (
        goal_centre_vector,
        goal_distance_squared,
        goal_distance,
        centrality,
        opponent_goalkeeper,
        goalkeeper_y,
        shot_quality,
        inside_attacking_box,
    )

def _regular_shot_quality_threshold(
    inside_attacking_box: jax.Array,
    config: "RulePolicyConfig",
) -> jax.Array:
    """Apply the extra quality margin only to regular shots outside the attacking penalty area.

    The pressure and centrality gates of the dedicated long-shot branch remain a separate contract.
    """

    base = jnp.asarray(config.shot_quality_threshold, jnp.float32)
    if config.outside_box_shot_quality_margin == 0.0:
        return base
    outside = base + jnp.asarray(config.outside_box_shot_quality_margin, jnp.float32)
    return jnp.where(inside_attacking_box, base, outside)

def _shot_macro_ranking_value(
    shot_quality: jax.Array,
    inside_attacking_box: jax.Array,
    fresh_unlinked_possession: jax.Array,
    transition_shot_scale: jax.Array,
    config: "RulePolicyConfig",
    *,
    goal_distance: jax.Array | None = None,
) -> jax.Array:
    """Compute only the SHOT macro value in possession.

    The outside-box scale does not change eligibility, loose-ball first-time release or execution control.
    The neutral value 1.0 leaves the arithmetic and the traced graph unchanged.
    """

    if config.outside_box_shot_macro_scale == 1.0:
        scaled_quality = shot_quality
    else:
        scaled_quality = shot_quality * jnp.where(
            inside_attacking_box,
            jnp.float32(1.0),
            jnp.asarray(config.outside_box_shot_macro_scale, jnp.float32),
        )
    transition_scale = jnp.where(
        inside_attacking_box,
        jnp.maximum(
            transition_shot_scale,
            jnp.asarray(config.inside_box_transition_shot_floor, jnp.float32),
        ),
        transition_shot_scale,
    )
    value = jnp.clip(
        scaled_quality * jnp.asarray(config.shot_value_gain, jnp.float32),
        0.0,
        1.0,
    ) * jnp.where(fresh_unlinked_possession, transition_scale, 1.0)
    if config.shot_distance_macro_floor == 1.0:
        return value
    if goal_distance is None:
        raise ValueError("goal_distance is required when distance attenuation is used")
    distance = jnp.asarray(goal_distance, jnp.float32)
    fraction = jnp.clip(
        (distance - config.shot_distance_macro_near_m)
        / (config.shot_distance_macro_far_m - config.shot_distance_macro_near_m),
        0.0,
        1.0,
    )
    smooth = fraction * fraction * (3.0 - 2.0 * fraction)
    scale = 1.0 - (1.0 - config.shot_distance_macro_floor) * smooth
    # An invalid observed distance never raises the shot preference.
    scale = jnp.where(jnp.isfinite(distance) & (distance >= 0.0), scale, 0.0)
    return value * scale

def _interior_limit_m(half_extent_m: float, margin_m: float) -> float:
    """Interior limit that keeps a static pitch margin from inverting the clip interval."""

    return float(
        np.maximum(
            np.float32(half_extent_m) - np.float32(margin_m),
            np.float32(0.0),
        )
    )

def _unit(vector: jax.Array) -> jax.Array:
    norm = jnp.sqrt(jnp.sum(vector * vector, axis=-1, keepdims=True) + 1.0e-6)
    return vector / jnp.maximum(norm, 1.0)

def _ground_launch_angle(signed_launch, contact_physics: ContactPhysics):
    """Actuator angle (rad) realised by the signed launch control on ground contact."""

    floor = -jnp.float32(contact_physics.ground_launch_down_max_radians)
    unit = 0.5 * (jnp.asarray(signed_launch, jnp.float32) + 1.0)
    return floor + unit * (jnp.float32(contact_physics.launch_max_radians) - floor)

"""Full-information observation that shares per-player computations."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from messi.core.action import ACTION_INTENT_COUNT
from messi.core.ball import BallGeometry
from messi.core.constants import RK_NONE
from messi.core.contact import ContactPhysics, verified_controlled_carrier
from messi.core.goalkeeper import held_ball_mask
from messi.core.movement import PlayerPhysics, dive_speed_cap
from messi.core.stamina import (
    LongStamina,
    ShortStamina,
    effective_speed_limit,
    short_fast_store,
)
from messi.core.timebase import DEFAULT_TIMEBASE, Timebase


class SharedScene(NamedTuple):
    valid: jax.Array
    team_id: jax.Array
    attack_direction: jax.Array
    position_team: jax.Array
    velocity_team: jax.Array
    body_forward_team: jax.Array
    relative_position: jax.Array
    relative_velocity: jax.Array
    distance_squared: jax.Array
    teammate: jax.Array
    opponent: jax.Array
    ball_relative_position: jax.Array
    ball_relative_velocity: jax.Array
    ball_position_team: jax.Array
    ball_velocity_team: jax.Array
    ball_spin_team: jax.Array
    ball_live: jax.Array
    stamina_long: jax.Array
    stamina_short: jax.Array
    # The two short-term stamina stores (fast F, slow R; stamina_short = (1 - w) F + w R)
    # and the speed limit each stamina currently allows / max_speed. Models use what they need.
    stamina_short_fast: jax.Array
    stamina_short_slow: jax.Array
    speed_limit_fraction: jax.Array
    possessor: jax.Array
    # The player who controls the ball now: the recorded possessor with the ball
    # still within carry reach (the contact rules' carrier). A dribbler who has
    # knocked the ball ahead is the possessor but not controlling it.
    controlling: jax.Array
    restart_taker: jax.Array
    score_for: jax.Array
    score_against: jax.Array
    control_tick: jax.Array
    # Contact recovery lock. Instead of remaining substeps, exposes only whether physics can
    # attempt contact within the next control frame, in the form availability uses.
    contact_ready: jax.Array
    challenge_ready: jax.Array


class PolicyObservation(NamedTuple):
    """Fully observable input shared by the rule policy and neural policies."""

    scene: SharedScene
    player_id: jax.Array
    is_goalkeeper: jax.Array
    max_speed: jax.Array
    reach_height: jax.Array
    height: jax.Array
    ball_control: jax.Array
    endurance_factor: jax.Array
    role: jax.Array
    formation_anchor: jax.Array
    formation_id: jax.Array
    prospective_offside: jax.Array
    offside_flagged: jax.Array
    offside_direct_exempt_team: jax.Array
    gk_backpass_team: jax.Array
    yellow_cards: jax.Array
    goalkeeper_claim_available: jax.Array
    goalkeeper_holding: jax.Array
    restart_retouch_blocked: jax.Array
    incoming_opponent_corner: jax.Array
    restart_kind: jax.Array
    restart_indirect: jax.Array
    ball_height: jax.Array
    ball_vertical_velocity: jax.Array
    possession_team: jax.Array
    possession_previous_team: jax.Array
    possession_control_ticks: jax.Array
    possession_episode_ticks: jax.Array
    pressure_owner: jax.Array
    pressure_actor: jax.Array
    pressure_seconds: jax.Array
    last_contact_actor: jax.Array
    last_contact_intent: jax.Array
    last_contact_kick_applied: jax.Array


def _team_frame_2(vector: jax.Array, direction: jax.Array) -> jax.Array:
    return vector * jnp.stack((direction, jnp.ones_like(direction)), axis=-1)


def observe_all(
    state,
    roster,
    *,
    timebase: Timebase = DEFAULT_TIMEBASE,
    long_stamina: LongStamina = LongStamina(),
    short_stamina: ShortStamina = ShortStamina(),
    player_physics: PlayerPhysics = PlayerPhysics(),
    contact: ContactPhysics = ContactPhysics(),
    ball: BallGeometry = BallGeometry(),
) -> SharedScene:
    """Build the shared geometry of every observer in one broadcast.

    Recovery readiness refers to the whole next control frame. The action is held for the
    frame and the transition decrements the counter before each substep's contact check, so
    contact can be attempted within the frame if the remaining counter is <= ``timebase.decimation``.
    """

    if not isinstance(timebase, Timebase):
        raise TypeError("timebase must be a Timebase")
    players = state.players
    count = players.position.shape[0]
    indices = jnp.arange(count, dtype=jnp.int32)
    valid = players.active
    direction = state.attack_direction[roster.team_id]
    position_team = _team_frame_2(players.position, direction)
    velocity_team = _team_frame_2(players.velocity, direction)
    body_team = _team_frame_2(players.body_forward, direction)
    relative_position = _team_frame_2(
        players.position[None, :, :] - players.position[:, None, :],
        direction[:, None],
    )
    relative_velocity = _team_frame_2(
        players.velocity[None, :, :] - players.velocity[:, None, :],
        direction[:, None],
    )
    distance_squared = jnp.sum(relative_position * relative_position, axis=-1)
    same_team = roster.team_id[:, None] == roster.team_id[None, :]
    pair_valid = valid[:, None] & valid[None, :]
    ball_relative_position = _team_frame_2(
        state.ball.position[None, :2] - players.position, direction
    )
    ball_relative_velocity = _team_frame_2(
        state.ball.velocity[None, :2] - players.velocity, direction
    )
    ball_position_team = _team_frame_2(
        jnp.broadcast_to(state.ball.position[:2], (count, 2)), direction
    )
    ball_velocity_team = _team_frame_2(
        jnp.broadcast_to(state.ball.velocity[:2], (count, 2)), direction
    )
    ball_spin_team = (
        jnp.broadcast_to(state.ball.spin, (count, 3)).at[:, 0].multiply(direction)
    )
    safe_team = jnp.clip(roster.team_id, 0, state.score.shape[0] - 1)
    max_speed = jnp.asarray(roster.max_speed, jnp.float32)
    # Fatigue and, for a keeper getting up after a dive, the ground speed cap.
    speed_limit_fraction = jnp.minimum(
        effective_speed_limit(
            max_speed,
            players.stamina_long,
            players.stamina_short,
            long=long_stamina,
            short=short_stamina,
        ),
        dive_speed_cap(
            max_speed,
            players.dive_recovery_substeps.astype(jnp.float32) * jnp.float32(timebase.dt_phys),
            player_physics,
        ),
    ) / jnp.maximum(max_speed, 1.0e-6)
    return SharedScene(
        valid=valid,
        team_id=roster.team_id,
        attack_direction=direction,
        position_team=position_team,
        velocity_team=velocity_team,
        body_forward_team=body_team,
        relative_position=relative_position,
        relative_velocity=relative_velocity,
        distance_squared=distance_squared,
        teammate=pair_valid & same_team & (indices[:, None] != indices[None, :]),
        opponent=pair_valid & (~same_team),
        ball_relative_position=ball_relative_position,
        ball_relative_velocity=ball_relative_velocity,
        ball_position_team=ball_position_team,
        ball_velocity_team=ball_velocity_team,
        ball_spin_team=ball_spin_team,
        ball_live=jnp.broadcast_to(state.ball.live, (count,)),
        stamina_long=players.stamina_long,
        stamina_short=players.stamina_short,
        stamina_short_fast=short_fast_store(
            players.stamina_short, players.stamina_short_slow, short=short_stamina
        ),
        stamina_short_slow=jnp.clip(players.stamina_short_slow, 0.0, 1.0),
        speed_limit_fraction=speed_limit_fraction,
        possessor=indices == state.possession.player,
        controlling=indices
        == verified_controlled_carrier(state, roster, contact, float(ball.radius_m)),
        restart_taker=(state.restart.kind != RK_NONE)
        & (indices == state.restart.taker),
        score_for=state.score[safe_team],
        score_against=state.score[1 - safe_team],
        control_tick=jnp.broadcast_to(state.control_tick, (count,)),
        contact_ready=(players.contact_lock_substeps <= timebase.decimation)
        & (players.aerial_recovery_substeps <= timebase.decimation)
        # Loss/challenge recovery allows only MOVE/contain pursuit. Submitting contact early
        # because the remaining lock expires within the control frame would re-CONTROL
        # immediately late in the frame and cause possession ping-pong.
        & (players.possession_loss_lock_substeps <= 0)
        & (players.challenge_recovery_substeps <= 0),
        challenge_ready=(
            players.challenge_recovery_substeps <= 0
        ),
    )


# Upper bound on how much the ball's horizontal relative position can change in one control frame
# beyond the straight-line relative motion: the player's largest acceleration limit
# (PlayerPhysics braking 10.51 m/s^2) plus the fastest turf deceleration of the ball (13.3 m/s^2 at
# 20 m/s; core README "Ball on the turf"), rounded up.
_FRAME_RELATIVE_ACCELERATION_MPS2 = 25.0
# Deflections within the frame: an obstacle within this distance of the ball's straight path (body cylinder
# 0.26 m + ball 0.11 m + margin; the goal frame's posts and bar, horizontally) may turn the ball. The ball's
# speed after a body deflection is bounded by its speed plus twice the fastest player's (10.5 m/s).
_DEFLECTOR_REACH_M = 0.6
_DEFLECTOR_SPEED_MPS = 10.5
_FRAME_SAMPLES = 9
_FIELD_HALF_LENGTH_M = 52.5
_GOAL_FRAME_HALF_SPAN_M = 3.66 + 0.12


def intent_availability(
    scene: SharedScene,
    *,
    goalkeeper_holding: jax.Array | None = None,
    restart_retouch_blocked: jax.Array | None = None,
    contact: ContactPhysics = ContactPhysics(),
    ball: BallGeometry = BallGeometry(),
    is_goalkeeper: jax.Array | None = None,
    envelope: str = "frame",
    timebase: Timebase = DEFAULT_TIMEBASE,
    frame_contact_ready: jax.Array | None = None,
) -> jax.Array:
    """5-intent mask: an upper envelope of the contacts the physics can accept in the next control frame.

    ``envelope="frame"`` (default): a player may request a contact intent when the ball can come within
    his largest contact radius at some point of the frame: the closest horizontal approach of the ball's
    straight-line motion relative to him within the frame <= radius + ball radius + 0.5 x 25 m/s^2 x
    frame^2 (the bound on the deviation from straight-line relative motion). When that straight path passes
    within reach of another player (his own contact reach, at least 0.6 m for a body hit) or within 0.6 m of
    the goal frame, the ball may be deflected or played, and the bound is its travel in any direction (ball
    speed + 2 x 10.5 m/s + the player's speed) x frame. The restart taker's retouch (an offence the physics
    applies, not refuses) stays open. Possession at the frame
    start gates nothing (the ball can be knocked loose, change hands, or be released within the frame); the
    restart taker keeps the restart rule. Readiness: ``frame_contact_ready`` (every
    recovery lock ends within the frame; ``intent_availability_from_state`` passes it), else
    ``scene.contact_ready``. Outfield radius:
    max(carry, challenge); goalkeeper radius: max of those, the keeper challenge radius and the largest
    hand reach (``goalkeeper_dive_reach_max_m``). ``is_goalkeeper`` None treats every player as a
    possible keeper. Height is not checked (an over-approximation is allowed; a contact the physics
    would accept must never be masked out). ``envelope="legacy"``: a static envelope, one
    radius (the largest of carry, challenge and keeper challenge radius) for everybody at the frame
    start; kept for the rule policy, whose decisions were tuned on it. It masks out keeper hand
    contacts beyond 2.1 m and balls arriving within the frame from further out.

    ``goalkeeper_holding`` is a per-player bool built from the authoritative state's
    ``held_ball_mask``. CATCH provenance is not inferred from the scene alone.
    """

    if envelope == "legacy":
        maximum_contact_distance = max(
            contact.carry_radius_m,
            contact.challenge_radius_m,
            contact.goalkeeper_radius_m,
        ) + float(ball.radius_m)
        near_ball = (
            jnp.sum(scene.ball_relative_position**2, axis=-1)
            <= maximum_contact_distance**2
        )
    elif envelope == "frame":
        outfield_radius = max(contact.carry_radius_m, contact.challenge_radius_m)
        keeper_radius = max(outfield_radius, contact.goalkeeper_radius_m, contact.goalkeeper_dive_reach_max_m)
        if is_goalkeeper is None:
            radius = jnp.full(scene.valid.shape, keeper_radius, jnp.float32)
        else:
            radius = jnp.where(
                jnp.broadcast_to(jnp.asarray(is_goalkeeper, jnp.bool_), scene.valid.shape),
                jnp.float32(keeper_radius), jnp.float32(outfield_radius),
            )
        frame = jnp.float32(timebase.control_dt)
        slack = jnp.float32(0.5 * _FRAME_RELATIVE_ACCELERATION_MPS2) * frame * frame
        reach = radius + jnp.float32(ball.radius_m) + slack
        # closest approach of the straight-line relative motion within the frame; the deviation from it
        # is at most 0.5 x relative acceleration x frame^2
        offset = scene.ball_relative_position
        velocity = scene.ball_relative_velocity
        speed_squared = jnp.sum(velocity * velocity, axis=-1)
        closest_time = jnp.clip(
            -jnp.sum(offset * velocity, axis=-1) / jnp.maximum(speed_squared, 1.0e-9), 0.0, frame
        )
        closest = offset + velocity * closest_time[:, None]
        straight_near = jnp.sum(closest * closest, axis=-1) <= reach * reach
        # A deflection (another player's body, the goal frame) can turn the ball within the frame. When the
        # ball's straight path passes such an obstacle, bound the ball's travel in any direction instead.
        times = jnp.linspace(0.0, 1.0, _FRAME_SAMPLES, dtype=jnp.float32) * frame
        ball_path = offset[:, None, :] + velocity[:, None, :] * times[None, :, None]  # [i, t, 2], i's frame
        others = (
            scene.relative_position[:, :, None, :]
            + scene.relative_velocity[:, :, None, :] * times[None, None, :, None]
        )  # [i, j, t, 2]
        gap = ball_path[:, None, :, :] - others
        # another player can redirect the ball with his body (0.6 m) or by playing it (his own contact reach)
        deflector_reach = jnp.maximum(jnp.float32(_DEFLECTOR_REACH_M), reach)
        body_hit = jnp.min(jnp.sum(gap * gap, axis=-1), axis=-1) <= (deflector_reach[None, :] ** 2)
        other = scene.valid[None, :] & (~jnp.eye(scene.valid.shape[0], dtype=jnp.bool_))
        player_deflection = jnp.any(body_hit & other, axis=-1)
        ball_team_path = (
            scene.ball_position_team[:, None, :] + scene.ball_velocity_team[:, None, :] * times[None, :, None]
        )
        mouth_y = jnp.clip(ball_team_path[..., 1], -_GOAL_FRAME_HALF_SPAN_M, _GOAL_FRAME_HALF_SPAN_M)
        mouth_gap = jnp.minimum(
            jnp.abs(ball_team_path[..., 0] - _FIELD_HALF_LENGTH_M), jnp.abs(ball_team_path[..., 0] + _FIELD_HALF_LENGTH_M)
        ) ** 2 + (ball_team_path[..., 1] - mouth_y) ** 2
        frame_deflection = jnp.any(mouth_gap <= _DEFLECTOR_REACH_M**2, axis=-1)
        ball_speed = jnp.sqrt(jnp.sum(scene.ball_velocity_team * scene.ball_velocity_team, axis=-1))
        own_speed = jnp.sqrt(jnp.sum(scene.velocity_team * scene.velocity_team, axis=-1))
        any_direction = reach + (ball_speed + jnp.float32(2.0 * _DEFLECTOR_SPEED_MPS) + own_speed) * frame
        deflected_near = (player_deflection | frame_deflection) & (
            jnp.sum(offset * offset, axis=-1) <= any_direction * any_direction
        )
        near_ball = straight_near | deflected_near
    else:
        raise ValueError(f"envelope must be 'frame' or 'legacy': {envelope!r}")
    # Same rule as the contact geometry: a ball is someone's only while that
    # player controls it (``controlling``). A dribbler's knocked-ahead ball can be
    # played (CONTROL/PASS/SHOOT) by anyone near it, and cannot be challenged.
    ownerless_or_self = ~jnp.any(scene.controlling) | scene.controlling
    # Possession has at most one player; the full opponent matrix is unnecessary here.
    owner_slot = jnp.argmax(scene.controlling)
    owner_valid = scene.controlling[owner_slot] & scene.valid[owner_slot]
    opposing_owner = (
        scene.valid & owner_valid & (scene.team_id != scene.team_id[owner_slot])
    )
    restart_open = jnp.any(scene.restart_taker)
    can_contact = scene.valid & scene.ball_live & near_ball & scene.contact_ready
    if goalkeeper_holding is None:
        goalkeeper_holding = jnp.zeros_like(scene.valid)
    else:
        goalkeeper_holding = jnp.broadcast_to(
            jnp.asarray(goalkeeper_holding, dtype=jnp.bool_), scene.valid.shape
        )
    if restart_retouch_blocked is None:
        restart_retouch_blocked = jnp.zeros_like(scene.valid)
    else:
        restart_retouch_blocked = jnp.broadcast_to(
            jnp.asarray(restart_retouch_blocked, dtype=jnp.bool_), scene.valid.shape
        )
    held_ball = (
        scene.valid & (~scene.ball_live) & scene.possessor & (~restart_open)
        & near_ball
        & goalkeeper_holding
    )
    normal = jnp.stack(
        (
            scene.valid,
            can_contact & ownerless_or_self,
            (can_contact & ownerless_or_self) | held_ball,
            (can_contact & ownerless_or_self) | held_ball,
            can_contact & opposing_owner & scene.challenge_ready,
        ),
        axis=-1,
    )
    restart = jnp.zeros((scene.valid.shape[0], ACTION_INTENT_COUNT), dtype=jnp.bool_)
    restart = restart.at[:, 0].set(scene.valid)
    # Held-ball and restart release are handled before open-play contact geometry and are
    # not gated by the recovery counter. Availability keeps the same exception.
    restart_contact = scene.restart_taker & near_ball
    restart = restart.at[:, 2].set(restart_contact)
    restart = restart.at[:, 3].set(restart_contact)
    if envelope == "frame":
        # Within the frame the ball can change hands, be knocked out of a carrier's reach, or be released from
        # a restart or a keeper's hands, so possession at the frame start gates nothing: every player whose
        # recovery can end within the frame and who the ball can reach may request any contact intent. Only
        # the restart taker of a pending restart keeps the restart rule.
        ready = scene.contact_ready if frame_contact_ready is None else jnp.broadcast_to(
            jnp.asarray(frame_contact_ready, jnp.bool_), scene.valid.shape)
        reachable = scene.valid & near_ball & ready
        normal = jnp.stack(
            (scene.valid, reachable, reachable | held_ball, reachable | held_ball, reachable), axis=-1
        )
        restart = jnp.where(scene.restart_taker[:, None], restart, normal)
    available = jnp.where(restart_open, restart, normal)
    if envelope == "frame":
        # A restart taker's second touch before anyone else is an offence (indirect free kick), not a contact the
        # physics refuses, so the frame envelope leaves it open.
        return available
    move_only = jnp.zeros_like(available).at[:, 0].set(scene.valid)
    return jnp.where(restart_retouch_blocked[:, None], move_only, available)


def intent_availability_from_state(
    state,
    roster,
    *,
    contact: ContactPhysics = ContactPhysics(),
    ball: BallGeometry = BallGeometry(),
    timebase: Timebase = DEFAULT_TIMEBASE,
    envelope: str = "frame",
) -> jax.Array:
    """Intent mask from the authoritative State, including held-ball legality (envelope: see intent_availability)."""

    held, holder = held_ball_mask(state, roster)
    indices = jnp.arange(state.players.position.shape[0], dtype=jnp.int32)
    goalkeeper_holding = held & (indices == holder)
    release = state.restart_release
    restart_retouch_blocked = (
        release.active & release.untouched & (indices == release.taker)
    )
    players = state.players
    frame_contact_ready = (
        (players.contact_lock_substeps <= timebase.decimation)
        & (players.aerial_recovery_substeps <= timebase.decimation)
        & (players.possession_loss_lock_substeps <= timebase.decimation)
        & (players.challenge_recovery_substeps <= timebase.decimation)
    )
    return intent_availability(
        observe_all(state, roster, timebase=timebase),
        goalkeeper_holding=goalkeeper_holding,
        restart_retouch_blocked=restart_retouch_blocked,
        contact=contact,
        ball=ball,
        is_goalkeeper=roster.is_goalkeeper,
        envelope=envelope,
        timebase=timebase,
        frame_contact_ready=frame_contact_ready,
    )

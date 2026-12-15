"""Circular player body collision computed over upper-triangle pairs."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from messi.core import vec
from messi.core.action import INTENT_CHALLENGE
from messi.core.collision_config import BodyCollision, CollisionPhysics
from messi.core.constants import NO_PLAYER
from messi.core.state import PlayerState

_DIV_EPS = 1.0e-9
_GEOMETRY_EPS = 1.0e-6
_SQUARED_EPS = 1.0e-12
_COINCIDENT_EPS = 1.0e-4
_GOLDEN_ANGLE = 2.399963229728653


class PlayerImpactFacts(NamedTuple):
    """The foul-eligible impact, or the strongest impact if none qualifies."""

    occurred: jax.Array
    actor: jax.Array
    victim: jax.Array
    contact_normal: jax.Array
    contact_position: jax.Array
    actor_attribution_decisive: jax.Array
    impact_score: jax.Array
    velocity_alignment: jax.Array
    time_fraction: jax.Array
    # Cosine between the actor's pre-impact velocity and the actor->victim normal
    # (1 = running straight into the victim), and the victim's own pre-impact speed
    # toward the actor. Used to recognise a carrier charging into a set opponent.
    actor_heading_alignment: jax.Array = 0.0
    victim_toward_speed: jax.Array = 0.0


class SeparationStep(NamedTuple):
    """Separated player state and fixed-shape transient impact."""

    players: PlayerState
    impact: PlayerImpactFacts


def _empty_impact(dtype) -> PlayerImpactFacts:
    return PlayerImpactFacts(
        occurred=jnp.bool_(False),
        actor=jnp.int32(NO_PLAYER),
        victim=jnp.int32(NO_PLAYER),
        contact_normal=jnp.zeros(2, dtype=dtype),
        contact_position=jnp.zeros(2, dtype=dtype),
        actor_attribution_decisive=jnp.bool_(False),
        impact_score=jnp.asarray(0.0, dtype=dtype),
        velocity_alignment=jnp.asarray(0.0, dtype=dtype),
        time_fraction=jnp.asarray(0.0, dtype=dtype),
        actor_heading_alignment=jnp.asarray(0.0, dtype=dtype),
        victim_toward_speed=jnp.asarray(0.0, dtype=dtype),
    )


class CarrierCharge(NamedTuple):
    """Static thresholds for a ball carrier charging into a set opponent."""

    min_closing_speed_mps: float = 1.0
    min_heading_alignment: float = 0.8
    victim_max_toward_speed_mps: float = 1.0


def carrier_charge(
    actor: jax.Array,
    victim: jax.Array,
    decisive: jax.Array,
    closing_speed: jax.Array,
    heading_alignment: jax.Array,
    victim_toward_speed: jax.Array,
    requested_intent: jax.Array,
    ball_live: jax.Array,
    carrier: jax.Array,
    charge: CarrierCharge,
    actor_intent: jax.Array | None = None,
    victim_intent: jax.Array | None = None,
) -> jax.Array:
    """The ball carrier ran head-on into an opponent who was not stepping in.

    A glancing contact while going round the opponent (low heading alignment) or a
    defender stepping into the carrier (victim approach speed, or a CHALLENGE) does
    not qualify.
    """

    return (
        ball_live
        & (carrier >= 0)
        & (actor == carrier)
        & decisive
        & (closing_speed > charge.min_closing_speed_mps)
        & (heading_alignment >= charge.min_heading_alignment)
        & (victim_toward_speed <= charge.victim_max_toward_speed_mps)
        & ((requested_intent[actor] if actor_intent is None else actor_intent) != INTENT_CHALLENGE)
        & ((requested_intent[victim] if victim_intent is None else victim_intent) != INTENT_CHALLENGE)
    )


def _foul_candidate(
    actor: jax.Array,
    victim: jax.Array,
    decisive: jax.Array,
    closing_speed: jax.Array,
    requested_intent: jax.Array,
    ball_live: jax.Array,
    protected_keeper: jax.Array,
    minimum_closing_speed_mps: float,
    heading_alignment: jax.Array = 0.0,
    victim_toward_speed: jax.Array = 0.0,
    carrier: jax.Array = NO_PLAYER,
    charge: CarrierCharge = CarrierCharge(),
    actor_intent: jax.Array | None = None,
    victim_intent: jax.Array | None = None,
) -> jax.Array:
    """Identify impacts eligible for adjudication without drawing a foul.

    ``actor_intent`` / ``victim_intent``: ``requested_intent[actor]`` / ``[victim]`` when the caller already has them
    (the pairwise caller selects them from static gathers instead of a traced gather per pair).
    """

    if actor_intent is None:
        actor_intent = requested_intent[actor]
    if victim_intent is None:
        victim_intent = requested_intent[victim]
    actor_challenge = actor_intent == INTENT_CHALLENGE
    victim_challenge = victim_intent == INTENT_CHALLENGE
    live_candidate = (
        ball_live
        & (closing_speed > 0.0)
        & (
            (actor_challenge != victim_challenge)
            | (decisive & (closing_speed > minimum_closing_speed_mps))
        )
    )
    held_pair = (protected_keeper >= 0) & (
        (actor == protected_keeper) | (victim == protected_keeper)
    )
    held_candidate = held_pair & (
        (decisive & (actor != protected_keeper))
        | ((~decisive) & (jnp.where(actor == protected_keeper, victim_intent, actor_intent) == INTENT_CHALLENGE))
    )
    charge_candidate = carrier_charge(
        actor, victim, decisive, closing_speed, heading_alignment, victim_toward_speed,
        requested_intent, ball_live, carrier, charge, actor_intent=actor_intent, victim_intent=victim_intent,
    )
    return live_candidate | held_candidate | charge_candidate


def _tie_directions(team_id: jax.Array, attack_direction: jax.Array) -> jax.Array:
    indices = jnp.arange(team_id.shape[0])
    same_team = team_id[:, None] == team_id[None, :]
    rank = jnp.sum(same_team & (indices[None, :] <= indices[:, None]), axis=1) - 1
    angle = rank.astype(jnp.float32) * _GOLDEN_ANGLE
    direction = jnp.stack((jnp.cos(angle), jnp.sin(angle)), axis=-1)
    return direction * attack_direction[team_id, None]


def separate_players(
    players: PlayerState,
    team_id: jax.Array,
    attack_direction: jax.Array,
    field_half_extent: jax.Array,
    *,
    boundary_margin_m: float,
    pinned: jax.Array | None = None,
    requested_intent: jax.Array | None = None,
    ball_live: jax.Array = False,
    protected_keeper: jax.Array = NO_PLAYER,
    minimum_closing_speed_mps: float = 5.5,
    carrier: jax.Array = NO_PLAYER,
    charge: CarrierCharge = CarrierCharge(),
    body: BodyCollision = BodyCollision(),
    physics: CollisionPhysics = CollisionPhysics(),
) -> SeparationStep:
    """Compute overlap, impulse and bounded separation of area-equivalent circular bodies."""

    position = players.position
    velocity_before = players.velocity
    active = players.active
    count = position.shape[0]
    if count < 2:
        return SeparationStep(
            players=players._replace(
                velocity=jnp.where(active[:, None], velocity_before, 0.0)
            ),
            impact=_empty_impact(position.dtype),
        )

    pinned = (
        jnp.zeros(count, dtype=jnp.bool_)
        if pinned is None
        else jnp.asarray(pinned, dtype=jnp.bool_)
    )
    movable = active & (~pinned)
    # Pairs are the upper triangle (row ``i`` < column ``j``) of dense [N, N] arrays: player rows broadcast against
    # player columns instead of gathering ``x[first]`` / ``x[second]`` along ``triu_indices``. The per-pair arithmetic
    # is unchanged; the gathers would make XLA lay pair arrays out pair-major and reduce them in slow column
    # kernels. Row-major order over the upper triangle is ``triu_indices`` order, so argmax ties resolve alike.
    upper = jnp.asarray(np.triu(np.ones((count, count), dtype=bool), k=1))
    rows_of = lambda value: value[:, None]
    cols_of = lambda value: value[None, :]
    index = jnp.arange(count, dtype=jnp.int32)
    pair_enabled = (
        upper & rows_of(active) & cols_of(active) & (~(rows_of(pinned) & cols_of(pinned)))
    )
    tie = _tie_directions(team_id, attack_direction)
    bound = jnp.asarray(field_half_extent, dtype=position.dtype) + jnp.asarray(
        boundary_margin_m, dtype=position.dtype
    )
    diameter = jnp.asarray(body.effective_diameter_m, dtype=position.dtype)

    def pair_sum(value_first, value_second):
        """Deterministically sum pair contributions over the player axis (same values and reduce as the dense buffer of ``_pair_sum``)."""

        mask = upper.reshape(upper.shape + (1,) * (value_first.ndim - 2))
        zero = jnp.zeros((), dtype=value_first.dtype)
        return jnp.sum(jnp.where(mask, value_first, zero), axis=1) + jnp.sum(
            jnp.where(mask, value_second, zero), axis=0
        )

    def pair_geometry(current_position):
        difference = current_position[:, None, :] - current_position[None, :, :]
        distance = jnp.sqrt(vec.sum_squares(difference) + _SQUARED_EPS)
        tie_difference = tie[:, None, :] - tie[None, :, :]
        tie_norm = jnp.sqrt(
            vec.sum_squares(tie_difference)[..., None]
            + _SQUARED_EPS
        )
        fallback = tie_difference / (tie_norm + _DIV_EPS)
        direction = jnp.where(
            (distance < _COINCIDENT_EPS)[..., None],
            fallback,
            difference / (distance[..., None] + _DIV_EPS),
        )
        return direction, distance

    def apply_separation(current_position, direction, distance):
        overlap = jnp.where(
            pair_enabled, jnp.clip(diameter - distance, 0.0, diameter), 0.0
        )
        direction_first = direction
        direction_second = -direction
        position_first = current_position[:, None, :]
        position_second = current_position[None, :, :]
        blocked_first = (
            (position_first <= -bound + _GEOMETRY_EPS)
            & (direction_first < 0.0)
        ) | (
            (position_first >= bound - _GEOMETRY_EPS) & (direction_first > 0.0)
        )
        blocked_second = (
            (position_second <= -bound + _GEOMETRY_EPS)
            & (direction_second < 0.0)
        ) | (
            (position_second >= bound - _GEOMETRY_EPS)
            & (direction_second > 0.0)
        )
        feasible_first = jnp.where(blocked_first, 0.0, direction_first)
        feasible_second = jnp.where(blocked_second, 0.0, direction_second)
        effectiveness_first = jnp.maximum(
            vec.dot(feasible_first, direction_first), 0.0
        )
        effectiveness_second = jnp.maximum(
            vec.dot(feasible_second, direction_second), 0.0
        )
        capacity_first = effectiveness_first * rows_of(movable)
        capacity_second = effectiveness_second * cols_of(movable)
        capacity = capacity_first + capacity_second
        distance_first = jnp.where(
            effectiveness_first > _DIV_EPS,
            overlap
            * capacity_first
            / (capacity + _DIV_EPS)
            / (effectiveness_first + _DIV_EPS),
            0.0,
        )
        distance_second = jnp.where(
            effectiveness_second > _DIV_EPS,
            overlap
            * capacity_second
            / (capacity + _DIV_EPS)
            / (effectiveness_second + _DIV_EPS),
            0.0,
        )
        correction = pair_sum(
            distance_first[..., None] * feasible_first,
            distance_second[..., None] * feasible_second,
        )
        return jnp.clip(current_position + correction, -bound, bound)

    velocity_first = velocity_before[:, None, :]
    velocity_second = velocity_before[None, :, :]
    direction, distance = pair_geometry(position)
    overlap = jnp.where(pair_enabled, jnp.clip(diameter - distance, 0.0, diameter), 0.0)
    relative_velocity = velocity_first - velocity_second
    closing_speed = jnp.maximum(-vec.dot(relative_velocity, direction), 0.0)
    responding = (
        pair_enabled & (overlap > _GEOMETRY_EPS) & (closing_speed > _GEOMETRY_EPS)
    )
    responding_count = responding.astype(jnp.int32)
    incident = pair_sum(responding_count, responding_count)
    divisor = jnp.maximum(jnp.maximum(rows_of(incident), cols_of(incident)), 1).astype(
        position.dtype
    )
    response = (1.0 + physics.normal_restitution) * closing_speed / divisor
    first_magnitude = jnp.where(
        responding,
        response * rows_of(movable) * jnp.where(cols_of(pinned), 1.0, 0.5),
        0.0,
    )
    second_magnitude = jnp.where(
        responding,
        response * cols_of(movable) * jnp.where(rows_of(pinned), 1.0, 0.5),
        0.0,
    )
    velocity_correction = pair_sum(
        first_magnitude[..., None] * direction,
        -second_magnitude[..., None] * direction,
    )
    budget = pair_sum(first_magnitude, second_magnitude)
    correction_norm = jnp.sqrt(
        vec.sum_squares(velocity_correction) + _SQUARED_EPS
    )
    velocity = (
        velocity_before
        + velocity_correction
        * jnp.minimum(budget / (correction_norm + _DIV_EPS), 1.0)[:, None]
    )

    def pair_argmax(score):
        """argmax over pairs in ``triu_indices`` order, as a flat ``i * N + j`` index."""

        return jnp.argmax(jnp.where(upper, score, -jnp.inf).reshape(-1)).astype(jnp.int32)

    impact_candidate = responding & (rows_of(team_id) != cols_of(team_id))
    score = jnp.where(impact_candidate, closing_speed, -1.0)
    strongest_pair = pair_argmax(score)
    intent = (
        jnp.zeros(count, dtype=jnp.int32)
        if requested_intent is None
        else jnp.asarray(requested_intent, dtype=jnp.int32)
    )

    def select_foul_candidate(_):
        first_toward_all = jnp.maximum(
            -vec.dot(velocity_first, direction), 0.0
        )
        second_toward_all = jnp.maximum(
            vec.dot(velocity_second, direction), 0.0
        )
        total_toward_all = first_toward_all + second_toward_all
        decisive_all = (
            (jnp.abs(first_toward_all - second_toward_all)
             >= physics.attribution_speed_margin_mps)
            & (jnp.maximum(first_toward_all, second_toward_all)
               >= physics.attribution_speed_share * total_toward_all)
            & (total_toward_all > _GEOMETRY_EPS)
        )
        actor_first_all = first_toward_all >= second_toward_all
        actor_all = jnp.where(actor_first_all, rows_of(index), cols_of(index))
        victim_all = jnp.where(actor_first_all, cols_of(index), rows_of(index))
        actor_velocity_all = jnp.where(
            actor_first_all[..., None], velocity_first, velocity_second
        )
        actor_normal_all = jnp.where(actor_first_all[..., None], -direction, direction)
        heading_all = vec.dot(actor_velocity_all, actor_normal_all) / jnp.maximum(
            vec.norm(actor_velocity_all),
            jnp.asarray(1.0e-9, dtype=position.dtype),
        )
        victim_toward_all = jnp.where(actor_first_all, second_toward_all, first_toward_all)
        priority = impact_candidate & _foul_candidate(
            actor_all,
            victim_all,
            decisive_all,
            closing_speed,
            intent,
            ball_live,
            protected_keeper,
            minimum_closing_speed_mps,
            heading_all,
            victim_toward_all,
            carrier,
            charge,
            actor_intent=jnp.where(actor_first_all, rows_of(intent), cols_of(intent)),
            victim_intent=jnp.where(actor_first_all, cols_of(intent), rows_of(intent)),
        )
        priority_score = jnp.where(priority, closing_speed, -1.0)
        return jnp.where(jnp.any(priority), pair_argmax(priority_score), strongest_pair)

    # One impact needs no ranking; skip pairwise attribution in that case.
    strongest_pair = jax.lax.cond(
        jnp.sum(impact_candidate.astype(jnp.int32)) > 1,
        select_foul_candidate,
        lambda _: strongest_pair,
        operand=None,
    )
    occurred = jnp.any(impact_candidate)
    safe_pair = jnp.where(occurred, strongest_pair, jnp.int32(1))   # pair 0 is (0, 1)
    first_player = safe_pair // count
    second_player = safe_pair % count
    normal = direction[first_player, second_player]
    first_velocity = velocity_before[first_player]
    second_velocity = velocity_before[second_player]
    first_toward = jnp.maximum(-vec.dot(first_velocity, normal), 0.0)
    second_toward = jnp.maximum(vec.dot(second_velocity, normal), 0.0)
    actor_is_first = first_toward >= second_toward
    total_toward = first_toward + second_toward
    decisive = (
        (jnp.abs(first_toward - second_toward) >= physics.attribution_speed_margin_mps)
        & (jnp.maximum(first_toward, second_toward)
           >= physics.attribution_speed_share * total_toward)
        & (total_toward > _GEOMETRY_EPS)
    )
    actor = jnp.where(actor_is_first, first_player, second_player).astype(jnp.int32)
    victim = jnp.where(actor_is_first, second_player, first_player).astype(jnp.int32)
    actor_normal = jnp.where(actor_is_first, -normal, normal)
    actor_velocity = jnp.where(actor_is_first, first_velocity, second_velocity)
    actor_heading = vec.dot(actor_velocity, actor_normal) / jnp.maximum(
        vec.norm(actor_velocity), jnp.asarray(1.0e-9, dtype=position.dtype)
    )
    victim_toward = jnp.where(actor_is_first, second_toward, first_toward)
    alignment = jnp.clip(
        vec.dot(first_velocity, second_velocity)
        / jnp.maximum(
            vec.norm(first_velocity) * vec.norm(second_velocity),
            jnp.asarray(1.0e-9, dtype=position.dtype),
        ),
        0.0,
        1.0,
    )
    impact = PlayerImpactFacts(
        occurred=occurred,
        actor=jnp.where(occurred, actor, NO_PLAYER).astype(jnp.int32),
        victim=jnp.where(occurred, victim, NO_PLAYER).astype(jnp.int32),
        contact_normal=jnp.where(
            occurred, actor_normal, jnp.zeros(2, dtype=position.dtype)
        ).astype(jnp.float32),
        contact_position=jnp.where(
            occurred,
            0.5 * (position[first_player] + position[second_player]),
            jnp.zeros(2, dtype=position.dtype),
        ).astype(jnp.float32),
        actor_attribution_decisive=occurred & decisive,
        impact_score=jnp.where(occurred, closing_speed[first_player, second_player], 0.0).astype(
            jnp.float32
        ),
        velocity_alignment=jnp.where(occurred, alignment, 0.0).astype(jnp.float32),
        time_fraction=jnp.where(occurred, 1.0, 0.0).astype(jnp.float32),
        actor_heading_alignment=jnp.where(occurred, actor_heading, 0.0).astype(jnp.float32),
        victim_toward_speed=jnp.where(occurred, victim_toward, 0.0).astype(jnp.float32),
    )

    position = apply_separation(position, direction, distance)

    def separate_once(_, current_position):
        current_direction, current_distance = pair_geometry(current_position)
        return apply_separation(current_position, current_direction, current_distance)

    position = jax.lax.fori_loop(
        1, physics.separation_iterations, separate_once, position
    )
    at_lower = position <= -bound + _GEOMETRY_EPS
    at_upper = position >= bound - _GEOMETRY_EPS
    outward = (at_lower & (velocity < 0.0)) | (at_upper & (velocity > 0.0))
    velocity = jnp.where(outward, 0.0, velocity)
    velocity = jnp.where(active[:, None], velocity, 0.0)
    position = jnp.where(active[:, None], position, players.position)
    return SeparationStep(
        players=players._replace(
            position=position.astype(jnp.float32),
            velocity=velocity.astype(jnp.float32),
        ),
        impact=impact,
    )


__all__ = [
    "CarrierCharge",
    "PlayerImpactFacts",
    "SeparationStep",
    "carrier_charge",
    "separate_players",
]

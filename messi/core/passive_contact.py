"""Bounded passive contact between a free-ball segment and a player body (one vertical cylinder)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from messi.core import vec
from messi.core.indexed import set_at
from messi.core.action import INTENT_MOVE
from messi.core.constants import NO_PLAYER, NO_TEAM, RK_NONE, RK_THROWIN
from messi.core.contact import (
    INTENT_SOURCE_NONE,
    LAW11_DEFLECTION_NO_RESET,
    MECHANISM_HEAD,
    MECHANISM_NONE,
    MECHANISM_PASSIVE_BODY,
    OUTCOME_DEFLECTION,
)
from messi.core.impact import (
    DEFAULT_BODY_IMPACT,
    SEGMENT_FOOT,
    SEGMENT_HEAD,
    SEGMENT_TORSO,
    BodyImpact,
    collide,
    segment_coefficients,
)
from messi.core.numeric import require_float32_representable


@dataclass(frozen=True, slots=True)
class PassiveContactPhysics:
    # The whole body is one vertical cylinder of radius body_radius_m from the
    # ground to the top of the head (height + ball radius): a single circle test
    # from above. 0.26 m is chosen from authored shot-block scenes to match the
    # real-match shot-block rate by the nearest lane defender's distance.
    body_radius_m: float = 0.26
    # Hits above height - 2 x head_radius_m are head contacts (MECHANISM_HEAD).
    head_radius_m: float = 0.10
    # Passive hits below leg_apex_height_factor x height use the foot
    # coefficients, hits above it the torso coefficients.
    leg_apex_height_factor: float = 0.50
    # Passive hits use the same collision law as deliberate touches with the
    # struck segment's coefficients (torso, head, leg = foot coefficients).
    impact: BodyImpact = DEFAULT_BODY_IMPACT

    def __post_init__(self) -> None:
        for name, lower, upper in (
            ("body_radius_m", 0.10, 0.45),
            ("head_radius_m", 0.05, 0.20),
            ("leg_apex_height_factor", 0.35, 0.65),
        ):
            value = require_float32_representable(name, getattr(self, name))
            if not lower <= value <= upper:
                raise ValueError(f"{name} must be in [{lower}, {upper}]")


DEFAULT_PASSIVE_CONTACT_PHYSICS = PassiveContactPhysics()


class PassiveContactEvent(NamedTuple):
    occurred: jax.Array
    actor: jax.Array
    mechanism: jax.Array
    time_fraction: jax.Array
    position: jax.Array
    normal: jax.Array


class NutmegEvent(NamedTuple):
    """Ball through an opponent's legs. Kept in the receipt schema, but it never
    occurs: the body is one closed cylinder, so there is no leg gap."""

    occurred: jax.Array
    attacker: jax.Array
    defender: jax.Array
    time_fraction: jax.Array
    position: jax.Array


def empty_passive_contact_event(dtype=jnp.float32) -> PassiveContactEvent:
    return PassiveContactEvent(
        occurred=jnp.bool_(False),
        actor=jnp.int32(NO_PLAYER),
        mechanism=jnp.int32(MECHANISM_NONE),
        time_fraction=jnp.asarray(0.0, dtype=dtype),
        position=jnp.zeros(3, dtype=dtype),
        normal=jnp.zeros(3, dtype=dtype),
    )


def empty_nutmeg_event(dtype=jnp.float32) -> NutmegEvent:
    return NutmegEvent(
        occurred=jnp.bool_(False),
        attacker=jnp.int32(NO_PLAYER),
        defender=jnp.int32(NO_PLAYER),
        time_fraction=jnp.asarray(0.0, dtype=dtype),
        position=jnp.zeros(3, dtype=dtype),
    )


def _relative_segment_circle_entry(relative_origin, relative_delta, radius):
    """Compute the swept circle entry in each player's relative coordinates.

    Only entries from outside count: a ball that starts the segment already
    inside a body is not hit again. Otherwise a ball caught between two
    overlapping bodies bounces back and forth and nobody can touch it.
    """

    a = vec.sum_squares(relative_delta)
    b = 2.0 * vec.dot(relative_origin, relative_delta)
    c = vec.sum_squares(relative_origin) - radius * radius
    discriminant = b * b - 4.0 * a * c
    root = jnp.sqrt(jnp.maximum(discriminant, 0.0))
    fraction = (-b - root) / jnp.maximum(2.0 * a, 1.0e-12)
    hit = (
        (a > 1.0e-12)
        & (c > 0.0)
        & (discriminant >= 0.0)
        & (fraction >= 0.0)
        & (fraction <= 1.0)
    )
    offset_at = relative_origin + fraction[:, None] * relative_delta
    return hit, jnp.clip(fraction, 0.0, 1.0), offset_at


def detect_passive_contact(
    position,
    path_delta,
    ball_live,
    players,
    roster,
    *,
    excluded_actor: jax.Array = NO_PLAYER,
    excluded_actor_mask: jax.Array | None = None,
    player_start_position: jax.Array | None = None,
    player_path_delta: jax.Array | None = None,
    ball_radius_m: float = 0.11,
    physics: PassiveContactPhysics = DEFAULT_PASSIVE_CONTACT_PHYSICS,
) -> PassiveContactEvent:
    """Detect the earliest body/head contact on one free-ball segment."""

    count = players.position.shape[0]
    indices = jnp.arange(count, dtype=jnp.int32)
    eligible = players.active & (indices != excluded_actor) & jnp.asarray(ball_live)
    if excluded_actor_mask is not None:
        eligible &= ~jnp.asarray(excluded_actor_mask, dtype=jnp.bool_)
    player_start_position = (
        players.position
        if player_start_position is None
        else jnp.asarray(player_start_position, dtype=position.dtype)
    )
    player_path_delta = (
        jnp.zeros_like(players.position)
        if player_path_delta is None
        else jnp.asarray(player_path_delta, dtype=position.dtype)
    )
    if player_start_position.shape != players.position.shape:
        raise ValueError("player_start_position shape must match players.position")
    if player_path_delta.shape != players.position.shape:
        raise ValueError("player_path_delta shape must match players.position")
    relative_xy = position[:2] - player_start_position
    relative_path_xy = path_delta[:2] - player_path_delta
    hit, fraction, offset = _relative_segment_circle_entry(
        relative_xy, relative_path_xy, ball_radius_m + physics.body_radius_m
    )
    contact_z = position[2] + fraction * path_delta[2]
    hit &= eligible & (contact_z <= roster.height + ball_radius_m)
    head = contact_z >= roster.height - 2.0 * physics.head_radius_m
    winner = jnp.argmin(jnp.where(hit, fraction, jnp.inf))
    occurred = jnp.any(hit)
    normal = jnp.concatenate((offset[winner], jnp.zeros(1, dtype=position.dtype)))
    normal = normal / jnp.maximum(vec.norm(normal), 1.0e-6)
    contact_position = position + fraction[winner] * path_delta
    return PassiveContactEvent(
        occurred=occurred,
        actor=jnp.where(occurred, indices[winner], NO_PLAYER).astype(jnp.int32),
        mechanism=jnp.where(
            occurred,
            jnp.where(head[winner], MECHANISM_HEAD, MECHANISM_PASSIVE_BODY),
            MECHANISM_NONE,
        ).astype(jnp.int32),
        time_fraction=jnp.where(occurred, fraction[winner], 0.0),
        position=jnp.where(occurred, contact_position, jnp.zeros_like(contact_position)),
        normal=jnp.where(occurred, normal, jnp.zeros_like(normal)),
    )


def passive_contact_segment(
    event: PassiveContactEvent,
    player_height: jax.Array,
    *,
    ball_radius_m: float = 0.11,
    physics: PassiveContactPhysics = DEFAULT_PASSIVE_CONTACT_PHYSICS,
) -> jax.Array:
    """Struck body segment (``impact.SEGMENT_*``) of a passive hit.

    Head hits carry MECHANISM_HEAD. Other body hits carry
    MECHANISM_PASSIVE_BODY and are split at the leg apex into torso and leg.
    """

    torso = event.position[2] >= (
        player_height * physics.leg_apex_height_factor - ball_radius_m
    )
    return jnp.where(
        event.mechanism == MECHANISM_HEAD,
        SEGMENT_HEAD,
        jnp.where(torso, SEGMENT_TORSO, SEGMENT_FOOT),
    ).astype(jnp.int32)


def apply_passive_contact(
    ball,
    event: PassiveContactEvent,
    *,
    dt: float,
    advance_remaining: bool = True,
    surface_velocity: jax.Array | None = None,
    physics: PassiveContactPhysics = DEFAULT_PASSIVE_CONTACT_PHYSICS,
    ball_mass_kg: float = 0.424,
    segment: jax.Array = SEGMENT_TORSO,
):
    """Reflect at the earliest contact with ``impact.collide`` and advance the remaining time."""

    surface_velocity = (
        jnp.zeros_like(ball.velocity)
        if surface_velocity is None
        else jnp.asarray(surface_velocity, dtype=ball.velocity.dtype)
    )
    transfer, mass_ratio, _ = segment_coefficients(
        physics.impact,
        segment,
        ball_mass_kg,
        foot_speed_max_mps=1.0,  # unused: a passive hit has no swing
    )
    reflected, _ = collide(
        ball.velocity,
        surface_velocity,
        event.normal,
        transfer=transfer,
        mass_ratio=mass_ratio,
        friction_coefficient=physics.impact.friction_coefficient,
    )
    remaining = jnp.maximum(1.0 - event.time_fraction, 0.0)
    if advance_remaining:
        position = event.position + 1.0e-4 * event.normal + reflected * dt * remaining
    else:
        position = event.position + 1.0e-4 * event.normal
    return ball._replace(
        position=jnp.where(event.occurred, position, ball.position),
        velocity=jnp.where(event.occurred, reflected, ball.velocity),
        # impact.collide does not model spin transfer; spin is left unchanged.
        spin=ball.spin,
    )


def apply_passive_contact_provenance(
    state,
    roster,
    actor,
    occurred,
    *,
    possession_loss_lock_substeps=0,
    possession_loss_recovery_substeps=0,
):
    """Apply the last applied passive contact to possession provenance."""

    count = state.players.position.shape[0]
    actor = jnp.asarray(actor, dtype=jnp.int32)
    applied = jnp.asarray(occurred) & (actor >= 0) & (actor < count)
    safe_actor = jnp.clip(actor, 0, count - 1)
    old_player = state.possession.player
    old_player_valid = (old_player >= 0) & (old_player < count)
    safe_old_player = jnp.clip(old_player, 0, count - 1)
    opponent_loss = (
        applied
        & old_player_valid
        & (roster.team_id[safe_actor] != roster.team_id[safe_old_player])
    )
    loss_lock = set_at(state.players.possession_loss_lock_substeps, safe_old_player, 
        jnp.where(
            opponent_loss,
            jnp.maximum(
                state.players.possession_loss_lock_substeps[safe_old_player],
                jnp.asarray(possession_loss_lock_substeps, dtype=jnp.int32),
            ),
            state.players.possession_loss_lock_substeps[safe_old_player],
        )
    )
    window = jnp.asarray(possession_loss_lock_substeps, jnp.int32) + jnp.asarray(
        possession_loss_recovery_substeps, jnp.int32)
    loss_recovery = set_at(state.players.possession_loss_recovery_substeps, safe_old_player, 
        jnp.where(
            opponent_loss & (jnp.asarray(possession_loss_recovery_substeps) > 0),
            jnp.maximum(state.players.possession_loss_recovery_substeps[safe_old_player], window),
            state.players.possession_loss_recovery_substeps[safe_old_player],
        )
    )
    contact = state.possession.last_contact._replace(
        actor=jnp.where(applied, actor, state.possession.last_contact.actor).astype(
            jnp.int32
        ),
        mechanism=jnp.where(
            applied,
            MECHANISM_PASSIVE_BODY,
            state.possession.last_contact.mechanism,
        ).astype(jnp.int32),
        intent=jnp.where(
            applied, INTENT_MOVE, state.possession.last_contact.intent
        ).astype(jnp.int32),
        outcome=jnp.where(
            applied, OUTCOME_DEFLECTION, state.possession.last_contact.outcome
        ).astype(jnp.int32),
        restart_kind=jnp.where(
            applied, RK_NONE, state.possession.last_contact.restart_kind
        ).astype(jnp.int32),
        law11_effect=jnp.where(
            applied,
            LAW11_DEFLECTION_NO_RESET,
            state.possession.last_contact.law11_effect,
        ).astype(jnp.int32),
        kick_applied=jnp.where(
            applied, jnp.bool_(False), state.possession.last_contact.kick_applied
        ),
        intent_source=jnp.where(
            applied, INTENT_SOURCE_NONE, state.possession.last_contact.intent_source
        ).astype(jnp.int32),
    )
    possession = state.possession._replace(
        team=jnp.where(applied, NO_TEAM, state.possession.team).astype(jnp.int32),
        player=jnp.where(applied, NO_PLAYER, state.possession.player).astype(jnp.int32),
        previous_team=jnp.where(
            applied & (state.possession.team != NO_TEAM),
            state.possession.team,
            state.possession.previous_team,
        ).astype(jnp.int32),
        control_ticks=jnp.where(applied, 0, state.possession.control_ticks).astype(
            jnp.int32
        ),
        pressure_owner=jnp.where(
            applied, NO_PLAYER, state.possession.pressure_owner
        ).astype(jnp.int32),
        pressure_actor=jnp.where(
            applied, NO_PLAYER, state.possession.pressure_actor
        ).astype(jnp.int32),
        pressure_seconds=jnp.where(
            applied, 0.0, state.possession.pressure_seconds
        ).astype(jnp.float32),
        last_contact=contact,
        touch_age_substeps=jnp.where(
            applied, 0, state.possession.touch_age_substeps
        ).astype(jnp.int32),
    )
    release = state.restart_release
    restricted_throw_goalkeeper = (
        applied
        & release.active
        & (release.kind == RK_THROWIN)
        & roster.is_goalkeeper[safe_actor]
        & (roster.team_id[safe_actor] == release.team)
    )
    other_player_contact = (
        applied
        & release.active
        & (actor != release.taker)
        & (~restricted_throw_goalkeeper)
    )
    restart_release = release._replace(
        active=jnp.where(other_player_contact, jnp.bool_(False), release.active),
        untouched=jnp.where(applied, jnp.bool_(False), release.untouched),
    )
    return state._replace(
        players=state.players._replace(
            possession_loss_lock_substeps=loss_lock,
            possession_loss_recovery_substeps=loss_recovery,
        ),
        possession=possession,
        restart_release=restart_release,
    )


__all__ = [
    "DEFAULT_PASSIVE_CONTACT_PHYSICS",
    "NutmegEvent",
    "PassiveContactEvent",
    "PassiveContactPhysics",
    "apply_passive_contact",
    "passive_contact_segment",
    "apply_passive_contact_provenance",
    "detect_passive_contact",
    "empty_nutmeg_event",
    "empty_passive_contact_event",
]

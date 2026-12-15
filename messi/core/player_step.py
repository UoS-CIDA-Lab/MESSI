"""Physics substep that combines locomotion and circular body collision."""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from messi.core.collision import (
    CarrierCharge,
    PlayerImpactFacts,
    _foul_candidate,
    separate_players,
)
from messi.core.collision_config import BodyCollision, CollisionPhysics
from messi.core.constants import MAX_SUPPORTED_PLAYER_SPEED_MPS, NO_PLAYER
from messi.core.movement import PlayerPhysics, step_locomotion
from messi.core.stamina import LongStamina, ShortStamina
from messi.core.state import PlayerState, RosterState


class PlayerStep(NamedTuple):
    """Updated player state and the impact selected for adjudication."""

    players: PlayerState
    impact: PlayerImpactFacts


def _stronger_impact(
    previous: PlayerImpactFacts,
    current: PlayerImpactFacts,
    requested_intent: jax.Array,
    ball_live: jax.Array,
    protected_keeper: jax.Array,
    minimum_closing_speed_mps: float,
    carrier: jax.Array = NO_PLAYER,
    charge: CarrierCharge = CarrierCharge(),
) -> PlayerImpactFacts:
    """Keep an eligible impact; break ties by strength and then occurrence time."""

    def priority(impact):
        return impact.occurred & _foul_candidate(
            jnp.maximum(impact.actor, 0),
            jnp.maximum(impact.victim, 0),
            impact.actor_attribution_decisive,
            impact.impact_score,
            requested_intent,
            ball_live,
            protected_keeper,
            minimum_closing_speed_mps,
            impact.actor_heading_alignment,
            impact.victim_toward_speed,
            carrier,
            charge,
        )

    previous_priority = priority(previous)
    current_priority = priority(current)
    select = current.occurred & (
        (~previous.occurred)
        | (current_priority & ~previous_priority)
        | ((current_priority == previous_priority)
           & (current.impact_score > previous.impact_score))
    )
    return jax.tree.map(lambda new, old: jnp.where(select, new, old), current, previous)


def step_players(
    players: PlayerState,
    roster: RosterState,
    desired_velocity: jax.Array,
    movement_enabled: jax.Array,
    attack_direction: jax.Array,
    field_half_extent: jax.Array,
    *,
    dt: float,
    boundary_margin_m: float = 0.0,
    pinned: jax.Array | None = None,
    requested_intent: jax.Array | None = None,
    ball_live: jax.Array = False,
    protected_keeper: jax.Array = NO_PLAYER,
    minimum_closing_speed_mps: float = 5.5,
    carrier: jax.Array = NO_PLAYER,
    charge: CarrierCharge = CarrierCharge(),
    player_physics: PlayerPhysics = PlayerPhysics(),
    body: BodyCollision = BodyCollision(),
    collision_physics: CollisionPhysics = CollisionPhysics(),
    long_stamina: LongStamina = LongStamina(),
    short_stamina: ShortStamina = ShortStamina(),
) -> PlayerStep:
    """Apply body impulse and separation once after one locomotion step.

    With the public roster speed limit and the default 80 Hz timebase, the largest relative travel is
    smaller than the body diameter, so tunnelling is prevented in the supported range without collision microsteps.
    """

    # Keep two players approaching head-on at the supported speed limit from skipping a whole collision
    # envelope in one step. It is 1 at the default 80 Hz; only allowed coarse Timebases get a static
    # microstep variant.
    relative_travel_m = 2.0 * MAX_SUPPORTED_PLAYER_SPEED_MPS * float(dt)
    microsteps = max(1, math.ceil(relative_travel_m / body.effective_diameter_m))
    micro_dt = float(dt) / microsteps
    intent = (
        jnp.zeros(players.position.shape[0], dtype=jnp.int32)
        if requested_intent is None
        else jnp.asarray(requested_intent, dtype=jnp.int32)
    )

    dive_remaining_s = players.dive_recovery_substeps.astype(jnp.float32) * jnp.float32(dt)

    def step_once(current_players: PlayerState):
        moved = step_locomotion(
            current_players,
            roster,
            desired_velocity,
            movement_enabled,
            field_half_extent,
            dt=micro_dt,
            boundary_margin_m=boundary_margin_m,
            physics=player_physics,
            long_stamina=long_stamina,
            short_stamina=short_stamina,
            dive_remaining_s=dive_remaining_s,
        )
        return separate_players(
            moved,
            roster.team_id,
            attack_direction,
            field_half_extent,
            boundary_margin_m=boundary_margin_m,
            pinned=pinned,
            requested_intent=intent,
            ball_live=ball_live,
            protected_keeper=protected_keeper,
            minimum_closing_speed_mps=minimum_closing_speed_mps,
            carrier=carrier,
            charge=charge,
            body=body,
            physics=collision_physics,
        )

    first = step_once(players)
    if microsteps == 1:
        return PlayerStep(players=first.players, impact=first.impact)

    first_impact = first.impact._replace(
        time_fraction=jnp.where(
            first.impact.occurred,
            jnp.asarray(1.0 / microsteps, dtype=players.position.dtype),
            first.impact.time_fraction,
        )
    )

    def advance(carry, microstep_index):
        current_players, selected_impact = carry
        separated = step_once(current_players)
        impact = separated.impact._replace(
            time_fraction=jnp.where(
                separated.impact.occurred,
                (microstep_index + 1).astype(players.position.dtype) / microsteps,
                separated.impact.time_fraction,
            )
        )
        return (
            separated.players,
            _stronger_impact(
                selected_impact,
                impact,
                intent,
                ball_live,
                protected_keeper,
                minimum_closing_speed_mps,
                carrier,
                charge,
            ),
        ), None

    (final_players, selected_impact), _ = jax.lax.scan(
        advance,
        (first.players, first_impact),
        jnp.arange(1, microsteps, dtype=jnp.int32),
    )
    return PlayerStep(players=final_players, impact=selected_impact)


__all__ = ["PlayerStep", "step_players"]

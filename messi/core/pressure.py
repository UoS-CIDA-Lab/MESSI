"""Track sustained, ball-reachable pressure without forcing a turnover."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from messi.core import vec
from messi.core.constants import NO_PLAYER


def update_sustained_pressure(
    state,
    roster,
    possession,
    verified_carrier: jax.Array,
    previous_owner: jax.Array,
    *,
    control_dt: float,
    challenge_radius_m: float,
    ball_radius_m: float,
    maximum_seconds: float,
):
    """Keep one defender's uninterrupted front-or-side pressure on the carrier."""

    players = state.players
    count = players.position.shape[0]
    owner = possession.player
    safe_owner = jnp.clip(owner, 0, count - 1)
    to_owner = players.position[safe_owner] - players.position
    owner_distance_squared = vec.sum_squares(to_owner)
    ball_distance_squared = vec.sum_squares(state.ball.position[:2] - players.position)
    # Only the sign is needed; avoid a per-player square root and division.
    front_or_side = vec.dot(to_owner, players.body_forward[safe_owner]) <= 0.0
    reach_squared = jnp.float32(challenge_radius_m + ball_radius_m) ** 2
    candidates = (
        players.active
        & (roster.team_id != roster.team_id[safe_owner])
        & (owner_distance_squared <= reach_squared)
        & (ball_distance_squared <= reach_squared)
        & front_or_side
    )
    has_candidate = jnp.any(candidates)
    old_actor = possession.pressure_actor
    safe_old_actor = jnp.clip(old_actor, 0, count - 1)
    keep_old_actor = (
        (possession.pressure_owner == owner)
        & (old_actor >= 0)
        & (old_actor < count)
        & candidates[safe_old_actor]
        & (previous_owner == owner)
    )
    nearest = jnp.argmin(jnp.where(candidates, owner_distance_squared, jnp.inf))
    actor = jnp.where(keep_old_actor, old_actor, nearest).astype(jnp.int32)
    active_pressure = (
        (owner >= 0)
        & (owner < count)
        & (verified_carrier == owner)
        & state.ball.live
        & has_candidate
    )
    continuing = active_pressure & keep_old_actor
    seconds = jnp.where(
        continuing,
        possession.pressure_seconds + jnp.float32(control_dt),
        jnp.float32(control_dt),
    )
    return possession._replace(
        pressure_owner=jnp.where(active_pressure, owner, NO_PLAYER).astype(jnp.int32),
        pressure_actor=jnp.where(active_pressure, actor, NO_PLAYER).astype(jnp.int32),
        pressure_seconds=jnp.where(
            active_pressure,
            jnp.minimum(seconds, jnp.float32(maximum_seconds)),
            jnp.float32(0.0),
        ).astype(jnp.float32),
    )


def sustained_pressure_logit_bonus(
    possession,
    challenger: jax.Array,
    carrier: jax.Array,
    *,
    maximum_seconds: float,
    maximum_bonus: float,
) -> jax.Array:
    valid = (
        (possession.pressure_owner == carrier)
        & (possession.pressure_actor == challenger)
        & (carrier >= 0)
    )
    fraction = jnp.clip(
        possession.pressure_seconds / jnp.float32(maximum_seconds), 0.0, 1.0
    )
    return jnp.where(valid, fraction * jnp.float32(maximum_bonus), 0.0)

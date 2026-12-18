"""Actor inputs built from the official public SI observation contract."""

from dataclasses import asdict
from typing import NamedTuple

import jax
import jax.numpy as jnp

from footballworld.core.constants import RESTART_COUNT
from footballworld.environment.api import FootballWorld
from footballworld.environment.normalization import (
    normalize_observation,
    normalize_player_tactics,
    normalize_roster_metadata,
)
from footballworld.environment.observation import PLAYER_OBSERVATION_SCHEMA_VERSION
from footballworld.environment.tactics import ROLE_COUNT


TEAM_SIZE = 11
FEATURE_VERSION = 1
NORMALIZATION = FootballWorld().normalization_context()


class Features(NamedTuple):
    player: jax.Array
    ball: jax.Array
    context: jax.Array
    allies: jax.Array
    opponents: jax.Array
    ally_mask: jax.Array
    opponent_mask: jax.Array
    active: jax.Array


class Identity(NamedTuple):
    player_id: jax.Array
    generation: jax.Array
    active: jax.Array


def _column(values):
    return jnp.asarray(values, jnp.float32)[..., None]


def _own_slots(observation):
    return jnp.clip(observation.self_state.player_index, 0, 2 * TEAM_SIZE - 1)


def _active(observation, slots):
    row = jnp.arange(TEAM_SIZE)
    return (
        observation.valid
        & observation.players.on_pitch[row, slots]
        & ~observation.players.sent_off[row, slots]
    )


def identity(observation, roster):
    """Memory keys use the public player ID and managed slot generation."""
    slots = _own_slots(observation)
    return Identity(roster.player_id[slots], roster.slot_generation[slots],
                    _active(observation, slots))


def continuity(before: Identity, after: Identity):
    """Return the rows on which recurrent state belongs to the same player."""
    return (
        before.active & after.active
        & (before.player_id == after.player_id)
        & (before.generation == after.generation)
    )


def encode(observation, roster, tactics) -> Features:
    """Use fixed official scales shared by the Windows, Linux and host paths."""
    slots = _own_slots(observation)
    teams = roster.team_id[slots]
    row = jnp.arange(TEAM_SIZE)
    index = row[None, :]
    teammates = teams[:, None] * TEAM_SIZE + index
    opponents = (1 - teams[:, None]) * TEAM_SIZE + index
    active = _active(observation, slots)

    obs = normalize_observation(observation, NORMALIZATION)
    ros = normalize_roster_metadata(roster, NORMALIZATION)
    tac = normalize_player_tactics(tactics, NORMALIZATION)
    players = obs.players
    roster_features = jnp.stack(
        (ros.max_speed, ros.reach_height, ros.height, ros.ball_control,
         ros.endurance_factor, ros.is_goalkeeper),
        axis=-1,
    ).astype(jnp.float32)
    location = obs.self_state.position
    relative = observation.players.relative_position
    distance = jnp.linalg.norm(relative, axis=-1) / NORMALIZATION.relative_position_scale_x_m
    availability = players.on_pitch & ~players.sent_off
    ally_mask = availability[row[:, None], teammates] & (teammates != slots[:, None])
    opponent_mask = availability[row[:, None], opponents]
    ally_distance = jnp.min(jnp.where(ally_mask, distance[row[:, None], teammates], 1), axis=1)
    pressure_distance = jnp.min(jnp.where(opponent_mask, distance[row[:, None], opponents], 1), axis=1)
    pitch_aspect = NORMALIZATION.position_scale_y_m / NORMALIZATION.position_scale_x_m
    attacking = jnp.stack((1.0 - location[:, 0], -location[:, 1] * pitch_aspect), axis=-1)
    defending = attacking - jnp.array((2.0, 0.0), dtype=jnp.float32)
    attacking_distance = jnp.linalg.norm(attacking, axis=1)
    attacking_angle = attacking / jnp.maximum(attacking_distance[:, None], 1e-6)
    player = jnp.concatenate(
        (
            jax.nn.one_hot(slots % TEAM_SIZE, TEAM_SIZE),
            jax.nn.one_hot(tac.formation_role[slots], ROLE_COUNT),
            tac.formation_anchor[slots],
            location,
            obs.self_state.velocity,
            roster_features[slots],
            attacking_angle,
            jnp.stack((players.stamina_long[row, slots], players.stamina_short[row, slots],
                       players.yellow_cards[row, slots], attacking_distance,
                       jnp.linalg.norm(defending, axis=1), ally_distance, pressure_distance), axis=-1),
        ),
        axis=-1,
    )
    entity = jnp.concatenate(
        (
            players.relative_position,
            players.relative_velocity,
            jnp.stack((distance, players.facing_sin, players.facing_cos,
                       players.stamina_long, players.stamina_short, players.offside,
                       players.possessor, players.restart_taker, players.release_taker,
                       players.contact_may_occur_this_frame), axis=-1),
            jnp.broadcast_to(roster_features, (TEAM_SIZE, *roster_features.shape)),
        ),
        axis=-1,
    )
    own_possession = jnp.any(players.possessor[row[:, None], teammates], axis=1)
    other_possession = jnp.any(players.possessor[row[:, None], opponents], axis=1)
    ball = jnp.concatenate(
        (
            obs.ball.relative_state, _column(obs.ball.live),
            _column(own_possession), _column(other_possession),
            _column(players.possessor[row, slots]),
        ),
        axis=-1,
    )
    clock = obs.match.clock
    context = jnp.concatenate(
        (
            obs.match.score[row[:, None], jnp.stack((teams, 1 - teams), axis=-1)] / 5.0,
            jax.nn.one_hot(obs.restart.kind, RESTART_COUNT),
            jax.nn.one_hot(obs.restart_release.kind, RESTART_COUNT),
            jnp.stack(
                (clock.period, clock.period_regulation_progress,
                 clock.match_regulation_progress, clock.added_time_active,
                 obs.restart.team == teams, obs.restart.team == 1 - teams,
                 obs.restart.indirect, obs.restart.substeps_remaining,
                 obs.restart_release.active, obs.restart_release.untouched,
                 players.restart_taker[row, slots], players.release_taker[row, slots],
                 obs.possession.previous_team == teams),
                axis=-1,
            ),
        ),
        axis=-1,
    )
    ally_mask &= active[:, None]
    opponent_mask &= active[:, None]
    return Features(
        jnp.where(active[:, None], player, 0),
        jnp.where(active[:, None], ball, 0),
        jnp.where(active[:, None], context, 0),
        jnp.where(ally_mask[..., None], entity[row[:, None], teammates], 0),
        jnp.where(opponent_mask[..., None], entity[row[:, None], opponents], 0),
        ally_mask, opponent_mask, active,
    )


def feature_metadata():
    """Record the exact official scales needed to load an exported actor."""
    return {
        "version": FEATURE_VERSION,
        "observation_version": PLAYER_OBSERVATION_SCHEMA_VERSION,
        "normalization": asdict(NORMALIZATION),
    }

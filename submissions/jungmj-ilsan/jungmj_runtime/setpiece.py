"""Causal attacking-set-piece phases built from the public player view."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from footballworld.core.constants import RK_CORNER, RK_FREEKICK, RK_NONE, RK_OFFSIDE, RK_PENALTY
from footballworld.core.contact import INTENT_MOVE, INTENT_PASS, INTENT_SHOT
from footballworld.environment.action_availability import intent_availability_hint

from .features import NORMALIZATION, TEAM_SIZE, identity
from .macro import INTENT_COUNT


IDLE, PENDING, FOLLOW = range(3)


class SetPieceState(NamedTuple):
    phase: jax.Array
    kind: jax.Array
    taker: jax.Array
    participants: jax.Array
    deadline_tick: jax.Array
    score: jax.Array
    period: jax.Array


class SetPieceGate(NamedTuple):
    state: SetPieceState
    kicker: jax.Array
    movers: jax.Array
    legal: jax.Array


def initial_set_piece(observation):
    row = jnp.argmax(observation.valid)
    return SetPieceState(
        jnp.int32(IDLE), jnp.int32(RK_NONE), jnp.int32(-1),
        jnp.zeros(TEAM_SIZE, dtype=bool), jnp.int32(-1),
        observation.match.score[row], observation.match.clock.period[row],
    )


def set_piece_gate(
    observation, roster, tactics, previous, *, attackers=2,
    free_kick_radius_m=32.0, follow_ticks=192, opponent_control_ticks=8,
) -> SetPieceGate:
    """Keep placement with the rule policy and activate runners after release."""
    rows = jnp.arange(TEAM_SIZE)
    slot = observation.self_state.player_index
    row = jnp.argmax(observation.valid)
    team = roster.team_id[slot[row]]
    active = identity(observation, roster).active
    active_outfield = active & ~roster.is_goalkeeper[slot]
    kind = observation.restart.kind[row]
    match = observation.match
    tick, score, period = match.control_tick[row], match.score[row], match.clock.period[row]
    unchanged_period = period == previous.period
    no_goal = jnp.all(score == previous.score)
    ball_xy = observation.self_state.position[row] + observation.ball.relative_state[row, :2]
    distance = jnp.linalg.norm(ball_xy - jnp.array([NORMALIZATION.position_scale_x_m, 0]))
    close_free_kick = ((kind == RK_FREEKICK) | (kind == RK_OFFSIDE)) & (distance <= free_kick_radius_m)
    pending = (
        jnp.any(observation.valid) & no_goal
        & (observation.restart.team[row] == team)
        & ((kind == RK_CORNER) | (kind == RK_PENALTY) | close_free_kick)
    )
    takers = active_outfield & observation.players.restart_taker[rows, slot]
    taker = jnp.where(jnp.count_nonzero(takers) == 1, jnp.argmax(takers), -1)
    
    
    player_x = observation.self_state.position[:, 0]
    cover_candidates = active_outfield & ~takers
    order = jnp.argsort(jnp.where(cover_candidates, player_x, jnp.inf), stable=True)
    rank = jnp.zeros(TEAM_SIZE, dtype=jnp.int32).at[order].set(rows)
    rest_defenders = cover_candidates & (rank < 2)
    advanced = player_x >= NORMALIZATION.position_scale_x_m - free_kick_radius_m
    selected = active_outfield & (advanced | takers) & ~rest_defenders & (taker >= 0)

    release = observation.restart_release
    safe_old_taker = jnp.maximum(previous.taker, 0)
    released = (
        (previous.phase == PENDING) & (previous.taker >= 0)
        & release.active[row] & (release.kind[row] == previous.kind)
        & observation.players.release_taker[row, slot[safe_old_taker]]
    )
    opponent = observation.players.possessor[row] & (roster.team_id != team)
    opponents_control = jnp.any(opponent) & (
        (observation.possession.control_ticks[row] >= opponent_control_ticks)
        | jnp.any(opponent & roster.is_goalkeeper)
    )
    deadline = jnp.where(released, tick + follow_ticks, previous.deadline_tick)
    follow = (
        ((previous.phase == FOLLOW) | released)
        & (kind == RK_NONE) & observation.ball.live[row]
        & unchanged_period & no_goal & ~opponents_control & (tick < deadline)
    )
    phase = jnp.where(pending, PENDING, jnp.where(follow, FOLLOW, IDLE)).astype(jnp.int32)
    state = SetPieceState(
        phase,
        jnp.where(pending, kind, jnp.where(follow, previous.kind, RK_NONE)),
        jnp.where(pending, taker, jnp.where(follow, previous.taker, -1)),
        jnp.where(pending, selected, follow & previous.participants),
        jnp.where(follow, deadline, -1),
        score, period,
    )
    permitted = intent_availability_hint(observation, roster)
    kicker = pending & takers & (taker >= 0) & (
        (permitted[:, INTENT_PASS] & (kind != RK_PENALTY))
        | (permitted[:, INTENT_SHOT] & (kind != RK_CORNER) & ~observation.restart.indirect)
    )
    possessor = observation.players.possessor[rows, slot]
    movers = follow & state.participants & active_outfield & ~possessor
    legal = jnp.zeros((TEAM_SIZE, INTENT_COUNT), dtype=bool)
    legal = legal.at[:, INTENT_MOVE].set(movers)
    legal = legal.at[:, INTENT_PASS].set(kicker & permitted[:, INTENT_PASS] & (kind != RK_PENALTY))
    legal = legal.at[:, INTENT_SHOT].set(
        kicker & permitted[:, INTENT_SHOT] & (kind != RK_CORNER) & ~observation.restart.indirect
    )
    return SetPieceGate(state, kicker, movers, legal)

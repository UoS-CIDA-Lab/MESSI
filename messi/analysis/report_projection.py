"""Compact post-step state projection for the structured match report."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp


class ReportPlayers(NamedTuple):
    position: jax.Array
    active: jax.Array


class ReportBall(NamedTuple):
    position: jax.Array
    velocity: jax.Array
    live: jax.Array


class ReportPossession(NamedTuple):
    player: jax.Array
    team: jax.Array
    control_ticks: jax.Array
    last_contact: object


class ReportRestart(NamedTuple):
    kind: jax.Array


class ReportState(NamedTuple):
    control_tick: jax.Array
    ball: ReportBall
    players: ReportPlayers
    possession: ReportPossession
    restart: ReportRestart
    dead_ball_control_ticks: jax.Array
    first_half_wall_end_tick: jax.Array
    first_half_live_extension_ticks: jax.Array
    restart_layout_ready: jax.Array
    nonfinite_frames: jax.Array


def project_report_state(state) -> ReportState:
    """Keep one post-step report state and audit all original float fields."""
    nonfinite = jnp.bool_(False)
    for leaf in jax.tree.leaves(state):
        if jnp.issubdtype(leaf.dtype, jnp.inexact):
            nonfinite = nonfinite | ~jnp.all(jnp.isfinite(leaf))
    return ReportState(
        control_tick=state.control_tick,
        ball=ReportBall(
            position=state.ball.position,
            velocity=state.ball.velocity,
            live=state.ball.live,
        ),
        players=ReportPlayers(
            position=state.players.position,
            active=state.players.active,
        ),
        possession=ReportPossession(
            player=state.possession.player,
            team=state.possession.team,
            control_ticks=state.possession.control_ticks,
            last_contact=state.possession.last_contact,
        ),
        restart=ReportRestart(kind=state.restart.kind),
        dead_ball_control_ticks=state.dead_ball_control_ticks,
        first_half_wall_end_tick=state.first_half_wall_end_tick,
        first_half_live_extension_ticks=state.first_half_live_extension_ticks,
        restart_layout_ready=state.restart_layout_ready,
        nonfinite_frames=nonfinite,
    )

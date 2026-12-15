"""Immutable JAX state that separates the physics carry from the rollout-invariant roster."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from messi.core.contact import ContactResult


class BallState(NamedTuple):
    """Ball state that may change every physics substep."""

    position: jax.Array
    velocity: jax.Array
    spin: jax.Array
    live: jax.Array


class RosterState(NamedTuple):
    """Player identity and ability, constant within one uninterrupted rollout chunk."""

    team_id: jax.Array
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


class PlayerState(NamedTuple):
    """Per-player dynamic carry updated by physics and rules."""

    position: jax.Array
    velocity: jax.Array
    body_forward: jax.Array
    on_pitch: jax.Array
    sent_off: jax.Array
    stamina_long: jax.Array
    stamina_short: jax.Array
    # Slow store of short-term stamina. stamina_short is the weighted sum of both stores.
    stamina_short_slow: jax.Array
    challenge_recovery_substeps: jax.Array
    contact_lock_substeps: jax.Array
    aerial_recovery_substeps: jax.Array
    # Time left for a goalkeeper to get up after a dive. Only lowers the speed cap.
    dive_recovery_substeps: jax.Array
    possession_loss_lock_substeps: jax.Array
    # Substeps left in the whole dispossession window (lock + recovery,
    # ContactResponsePhysics.possession_loss_recovery_s). After the lock the player's
    # contact attempts succeed only with a probability that rises to 1 over the recovery.
    possession_loss_recovery_substeps: jax.Array
    yellow_cards: jax.Array

    @property
    def active(self) -> jax.Array:
        """Mask of players currently taking part in physics and rules."""

        return self.on_pitch & (~self.sent_off)


TOUCH_AGE_CAP = 1 << 20


class PossessionState(NamedTuple):
    """Current control and the last contact that caused it.

    ``control_ticks`` counts ticks since the last control touch, so it restarts at 1 when
    the same player completes a new ``CONTROL/TRAP`` while dribbling. ``episode_start_tick``
    is instead the ``control_tick`` at which the possession episode began; it stays fixed
    while the same team and player keep the ball, and is ``-1`` without possession. The two
    answer different questions, so both are kept.
    """

    team: jax.Array
    player: jax.Array
    previous_team: jax.Array
    control_ticks: jax.Array
    episode_start_tick: jax.Array
    last_contact: ContactResult
    pressure_owner: jax.Array
    pressure_actor: jax.Array
    pressure_seconds: jax.Array
    # Physics substeps since any player last touched the ball (applied contact,
    # passive body hit, restart release, goalkeeper release). Saturates at
    # TOUCH_AGE_CAP. A goalkeeper's catch chance depends on this reaction time.
    touch_age_substeps: jax.Array


class RestartState(NamedTuple):
    """Causal state of a pending or active restart."""

    kind: jax.Array
    team: jax.Array
    substeps_remaining: jax.Array
    taker: jax.Array
    indirect: jax.Array
    opened_control_tick: jax.Array


class RestartReleaseProvenance(NamedTuple):
    """Restart release facts needed by the retouch and direct-goal rules."""

    active: jax.Array
    untouched: jax.Array
    kind: jax.Array
    team: jax.Array
    taker: jax.Array
    indirect: jax.Array
    law11_direct_exempt: jax.Array
    release_mechanism: jax.Array


POLICY_MEMORY_SLOTS = 8


class PolicyMemory(NamedTuple):
    """Scratch memory of a stateful controller, carried by the environment unread.

    The physics never reads or writes it. A kernel running a policy that updates memory writes the policy's
    returned memory into the state before the transition; reset and halftime zero it. Per player and per
    team, POLICY_MEMORY_SLOTS int32 and float32 slots whose meaning belongs to the policy.
    """

    player_int: jax.Array
    player_float: jax.Array
    team_int: jax.Array
    team_float: jax.Array


def empty_policy_memory(player_count: int) -> PolicyMemory:
    return PolicyMemory(
        player_int=jnp.zeros((player_count, POLICY_MEMORY_SLOTS), jnp.int32),
        player_float=jnp.zeros((player_count, POLICY_MEMORY_SLOTS), jnp.float32),
        team_int=jnp.zeros((2, POLICY_MEMORY_SLOTS), jnp.int32),
        team_float=jnp.zeros((2, POLICY_MEMORY_SLOTS), jnp.float32),
    )


class State(NamedTuple):
    """Authoritative dynamic rollout carry, excluding observation, events and roster."""

    control_tick: jax.Array
    ball: BallState
    players: PlayerState
    attack_direction: jax.Array
    kickoff_team: jax.Array
    possession: PossessionState
    restart: RestartState
    score: jax.Array
    restart_release: RestartReleaseProvenance
    offside_flagged: jax.Array
    offside_direct_exempt_team: jax.Array
    gk_backpass_team: jax.Array
    dead_ball_control_ticks: jax.Array
    first_half_wall_end_tick: jax.Array
    first_half_live_extension_ticks: jax.Array
    penalty_completion_active: jax.Array
    penalty_completion_team: jax.Array
    restart_layout_ready: jax.Array
    restart_taker_approach: jax.Array
    # Controller scratch memory (PolicyMemory); None in hand-built test states.
    policy_memory: PolicyMemory | None = None


def initial_player_body_forward(
    team_id: jax.Array,
    attack_direction: jax.Array,
) -> jax.Array:
    """Build a seamless initial body direction from the team attack direction."""

    team_direction = attack_direction[team_id]
    return jnp.stack((team_direction, jnp.zeros_like(team_direction)), axis=-1).astype(
        jnp.float32
    )


def body_forward_from_angle(angle: jax.Array) -> jax.Array:
    """Convert a scalar angle into a unit body-forward vector."""

    angle = jnp.asarray(angle, dtype=jnp.float32)
    return jnp.stack((jnp.cos(angle), jnp.sin(angle)), axis=-1).astype(jnp.float32)


def body_angle_from_forward(body_forward: jax.Array) -> jax.Array:
    """Return the geometric angle of a body-forward vector."""

    body_forward = jnp.asarray(body_forward, dtype=jnp.float32)
    return jnp.arctan2(body_forward[..., 1], body_forward[..., 0]).astype(jnp.float32)


__all__ = [
    "BallState",
    "PlayerState",
    "POLICY_MEMORY_SLOTS",
    "PolicyMemory",
    "empty_policy_memory",
    "PossessionState",
    "RestartReleaseProvenance",
    "RestartState",
    "RosterState",
    "State",
    "body_angle_from_forward",
    "body_forward_from_angle",
    "initial_player_body_forward",
]

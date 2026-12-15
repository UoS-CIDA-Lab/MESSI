"""Bounded-memory match summaries for large independent evaluations."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from messi.analysis.recording import _validate_recording_batch_inputs
from messi.control_rollout import (
    _bounded_step_budget,
    _map_independent_matches,
    _require_max_steps,
)
from messi.core.collision_config import BodyCollision
from messi.core.contact import (
    INTENT_SOURCE_NONE,
    OUTCOME_CATCH,
    OUTCOME_INTERCEPTION,
    OUTCOME_RELEASE,
    OUTCOME_TACKLE_WON,
    OUTCOME_TRAP,
)
from messi.core.foul import DEFAULT_FOUL_LAW
from messi.core.numeric import require_float32_field_half_extent
from messi.core.randomness import frame_random_key, validate_prng_key
from messi.core.restart import RestartPhysics
from messi.core.timebase import DEFAULT_TIMEBASE, Timebase
from messi.core.transition import _validate_static_restart_pitch_compatibility
from messi.environment.episode import (
    DEFAULT_MATCH_CONFIG,
    MatchConfig,
    MatchSetup,
    match_status,
    transition_match_with_events,
)


class MatchSummaryChunk(NamedTuple):
    final_state: object
    steps_executed: jax.Array
    possession_frames: jax.Array
    live_chain_possession_frames: jax.Array
    chain_team: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    termination_reason: jax.Array


@dataclass(frozen=True, slots=True)
class MatchSummaryBatch:
    """Host-side arrays in the original match order; no frame trajectory is kept."""

    scores: np.ndarray
    frames: np.ndarray
    possession_frames: np.ndarray
    live_chain_possession_frames: np.ndarray
    termination_reasons: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    chunks: int


def make_match_summary_chunk(
    max_steps: int,
    policy: Callable,
    *,
    match_config: MatchConfig = DEFAULT_MATCH_CONFIG,
    timebase: Timebase = DEFAULT_TIMEBASE,
    policy_returns_telemetry: bool = False,
    policy_takes_key: bool = False,
    policy_takes_context: bool = False,
    policy_context=None,
    policy_updates_memory: bool = False,
    **transition_kwargs,
):
    """Advance physics and return only score-related carry and possession counts.

    Possession is sampled after each active transition, exactly as in MatchReport.
    The previous live-chain team is carried across chunk boundaries.
    """
    max_steps = _require_max_steps(max_steps)
    if not callable(policy):
        raise TypeError("policy must be callable")
    for name, value in (
        ("policy_returns_telemetry", policy_returns_telemetry),
        ("policy_takes_key", policy_takes_key),
        ("policy_takes_context", policy_takes_context),
        ("policy_updates_memory", policy_updates_memory),
    ):
        if type(value) is not bool:
            raise TypeError(f"{name} must be bool")
    if policy_takes_context and policy_context is None:
        raise ValueError("policy_context is required when policy_takes_context=True")
    transition_kwargs = dict(transition_kwargs)
    field_half_extent = require_float32_field_half_extent(
        transition_kwargs.get("field_half_extent", (52.5, 34.0))
    )
    transition_kwargs["field_half_extent"] = field_half_extent
    _validate_static_restart_pitch_compatibility(
        field_half_extent,
        transition_kwargs.get("restart_physics", RestartPhysics()),
        transition_kwargs.get("body_collision", BodyCollision()),
        transition_kwargs.get("foul_law", DEFAULT_FOUL_LAW),
    )

    def summarize_chunk(
        initial_state,
        roster,
        match_key,
        setup: MatchSetup,
        step_budget,
        previous_chain_team,
        runtime_policy_context=None,
    ) -> MatchSummaryChunk:
        validate_prng_key(match_key, name="match_key")
        if not isinstance(setup, MatchSetup):
            raise TypeError("setup must be MatchSetup")
        safe_budget = _bounded_step_budget(step_budget, max_steps=max_steps)
        initial_status = match_status(
            initial_state, roster, config=match_config, timebase=timebase
        )
        initial_done = initial_status.terminated | initial_status.truncated
        active_context = (
            policy_context if runtime_policy_context is None else runtime_policy_context
        )
        team_ids = jnp.arange(2, dtype=jnp.int32)
        last_player = roster.team_id.shape[0] - 1

        def step(_, carry):
            state, done, count, controlled, chained, chain_team = carry
            active = (count < safe_budget) & ~done
            if policy_takes_context:
                output = (
                    policy(state, roster, active_context,
                           frame_random_key(match_key, state.control_tick))
                    if policy_takes_key else policy(state, roster, active_context)
                )
            else:
                output = (
                    policy(state, roster,
                           frame_random_key(match_key, state.control_tick))
                    if policy_takes_key else policy(state, roster)
                )
            if policy_updates_memory:
                output, memory = output
                state = state._replace(policy_memory=memory)
            action = output[0] if policy_returns_telemetry else output
            transition, _ = transition_match_with_events(
                state, roster, action, match_key, setup,
                already_done=~active, config=match_config, timebase=timebase,
                **transition_kwargs,
            )
            next_state = transition.state
            owner = next_state.possession.player
            owner_team = jnp.where(
                (owner >= 0) & (owner <= last_player),
                roster.team_id[jnp.clip(owner, 0, last_player)], -1,
            )
            controlled = controlled + (
                (team_ids == owner_team) & active
            ).astype(jnp.int32)
            contact = next_state.possession.last_contact
            actor = contact.actor
            reliable = (
                (contact.outcome == OUTCOME_CATCH)
                | (contact.outcome == OUTCOME_INTERCEPTION)
                | (contact.outcome == OUTCOME_RELEASE)
                | (contact.outcome == OUTCOME_TACKLE_WON)
                | (contact.outcome == OUTCOME_TRAP)
            )
            contact_team = roster.team_id[jnp.clip(actor, 0, last_player)]
            direct_team = next_state.possession.team
            observed_chain_team = jnp.where(
                ~next_state.ball.live,
                -1,
                jnp.where(
                    (direct_team == 0) | (direct_team == 1),
                    direct_team,
                    jnp.where(
                        (actor >= 0) & (actor <= last_player)
                        & (contact.intent_source != INTENT_SOURCE_NONE) & reliable,
                        contact_team, chain_team,
                    ),
                ),
            ).astype(jnp.int32)
            chained = chained + (
                (team_ids == observed_chain_team) & active
            ).astype(jnp.int32)
            chain_team = jnp.where(active, observed_chain_team, chain_team)
            return (
                next_state,
                done | (active & transition.done),
                count + active.astype(jnp.int32),
                controlled,
                chained,
                chain_team,
            )

        final_state, _, steps, controlled, chained, chain_team = lax.fori_loop(
            0, max_steps, step,
            (initial_state, initial_done, jnp.int32(0),
             jnp.zeros(2, dtype=jnp.int32), jnp.zeros(2, dtype=jnp.int32),
             jnp.asarray(previous_chain_team, dtype=jnp.int32)),
        )
        status = match_status(
            final_state, roster, config=match_config, timebase=timebase
        )
        return MatchSummaryChunk(
            final_state, steps, controlled, chained, chain_team,
            status.terminated, status.truncated, status.reason,
        )

    summarize_chunk.max_steps = max_steps
    summarize_chunk.policy_takes_context = policy_takes_context
    summarize_chunk.output_profile = "score-and-possession-summary"
    return summarize_chunk


def _make_batch_summary_kernel(chunk_kernel):
    if jax.local_device_count() <= 1:
        return jax.jit(jax.vmap(chunk_kernel))
    mapper = jax.pmap(
        lambda *local_trees: jax.vmap(chunk_kernel)(*local_trees)
    )
    return lambda *trees: _map_independent_matches(
        chunk_kernel, *trees, device_mapper=mapper
    )


@lru_cache(maxsize=16)
def _cached_batch_summary_kernel(chunk_kernel):
    return _make_batch_summary_kernel(chunk_kernel)


def summarize_match_batch(
    chunk_kernel: Callable,
    initial_states,
    rosters,
    match_keys,
    setups,
    maximum_steps: int,
    *,
    policy_contexts=None,
    initial_chain_teams=None,
    local_batch_size: int | None = None,
) -> MatchSummaryBatch:
    """Run independent matches with O(batch) host output and bounded device carry.

    `maximum_steps` is a cap, so callers must inspect termination reasons.
    A fixed local batch preserves each device's compiled match dimension
    for seeded comparisons across device counts on the same hardware.
    """
    maximum_steps = _require_max_steps(maximum_steps)
    chunk_size = getattr(chunk_kernel, "max_steps", None)
    if not isinstance(chunk_size, int) or chunk_size <= 0:
        raise TypeError("chunk_kernel must come from make_match_summary_chunk")
    if policy_contexts is not None and not chunk_kernel.policy_takes_context:
        raise TypeError("this chunk kernel does not accept policy_contexts")
    trees = {"rosters": rosters, "setups": setups}
    if policy_contexts is not None:
        trees["policy_contexts"] = policy_contexts
    if initial_chain_teams is not None:
        trees["initial_chain_teams"] = initial_chain_teams
    batch_size = _validate_recording_batch_inputs(
        initial_states, match_keys, **trees
    )
    if local_batch_size is not None:
        if isinstance(local_batch_size, bool) or not isinstance(local_batch_size, int):
            raise TypeError("local_batch_size must be a positive integer")
        if local_batch_size <= 0:
            raise ValueError("local_batch_size must be a positive integer")
        wave_size = local_batch_size * jax.local_device_count()
        waves = []

        def slice_and_pad(tree, start, stop):
            padding = wave_size - (stop - start)

            def pad_leaf(leaf):
                segment = leaf[start:stop]
                if padding:
                    segment = jnp.concatenate(
                        (segment, jnp.broadcast_to(
                            segment[-1:], (padding, *segment.shape[1:])
                        )), axis=0,
                    )
                return segment

            return jax.tree.map(pad_leaf, tree)

        for start in range(0, batch_size, wave_size):
            stop = min(start + wave_size, batch_size)
            wave = summarize_match_batch(
                chunk_kernel,
                slice_and_pad(initial_states, start, stop),
                slice_and_pad(rosters, start, stop),
                slice_and_pad(match_keys, start, stop),
                slice_and_pad(setups, start, stop),
                maximum_steps,
                policy_contexts=(
                    None if policy_contexts is None
                    else slice_and_pad(policy_contexts, start, stop)
                ),
                initial_chain_teams=(
                    None if initial_chain_teams is None
                    else slice_and_pad(initial_chain_teams, start, stop)
                ),
            )
            waves.append((wave, stop - start))
        return MatchSummaryBatch(
            scores=np.concatenate([wave.scores[:count] for wave, count in waves]),
            frames=np.concatenate([wave.frames[:count] for wave, count in waves]),
            possession_frames=np.concatenate([
                wave.possession_frames[:count] for wave, count in waves
            ]),
            live_chain_possession_frames=np.concatenate([
                wave.live_chain_possession_frames[:count] for wave, count in waves
            ]),
            termination_reasons=np.concatenate([
                wave.termination_reasons[:count] for wave, count in waves
            ]),
            terminated=np.concatenate([
                wave.terminated[:count] for wave, count in waves
            ]),
            truncated=np.concatenate([
                wave.truncated[:count] for wave, count in waves
            ]),
            chunks=sum(wave.chunks for wave, _ in waves),
        )
    if initial_chain_teams is None:
        chain_teams = jnp.full((batch_size,), -1, dtype=jnp.int32)
    else:
        chain_teams = jnp.asarray(initial_chain_teams, dtype=jnp.int32)
        if chain_teams.ndim != 1:
            raise ValueError("initial_chain_teams must be one-dimensional")
    try:
        hash(chunk_kernel)
    except TypeError:
        compiled_chunk = _make_batch_summary_kernel(chunk_kernel)
    else:
        compiled_chunk = _cached_batch_summary_kernel(chunk_kernel)
    states = initial_states
    frames = jnp.zeros((batch_size,), dtype=jnp.int32)
    controlled = jnp.zeros((batch_size, 2), dtype=jnp.int32)
    chained = jnp.zeros((batch_size, 2), dtype=jnp.int32)
    elapsed = 0
    chunks = 0
    done = np.zeros(batch_size, dtype=bool)
    while elapsed < maximum_steps and not bool(np.all(done)):
        budget = min(chunk_size, maximum_steps - elapsed)
        budgets = jnp.full((batch_size,), budget, dtype=jnp.int32)
        arguments = (states, rosters, match_keys, setups, budgets, chain_teams)
        result = (
            compiled_chunk(*arguments) if policy_contexts is None
            else compiled_chunk(*arguments, policy_contexts)
        )
        states = result.final_state
        frames = frames + result.steps_executed
        controlled = controlled + result.possession_frames
        chained = chained + result.live_chain_possession_frames
        chain_teams = result.chain_team
        done = np.asarray(jax.device_get(result.terminated | result.truncated))
        elapsed += budget
        chunks += 1
    scores, frame_counts, possession_counts, chain_counts, reasons, terminated, truncated = (
        jax.device_get((states.score, frames, controlled, chained,
                        result.termination_reason, result.terminated, result.truncated))
    )
    return MatchSummaryBatch(
        scores=np.asarray(scores), frames=np.asarray(frame_counts),
        possession_frames=np.asarray(possession_counts),
        live_chain_possession_frames=np.asarray(chain_counts),
        termination_reasons=np.asarray(reasons),
        terminated=np.asarray(terminated), truncated=np.asarray(truncated),
        chunks=chunks,
    )

"""Flat actor/critic features for each learned player.

Inputs are *only* that player's own observation (never ``global_state_view``).
Kinematic features come from the **normalized** model view produced by
``normalize_observation`` (fixed config-derived scales, no running
statistics).  Two scalar facts are taken from the SI view of the same
observation because their normalized encodings are not convenient:

* ``match.control_tick`` (raw ticks) -> wall-clock episode progress in [0, 1].
  The episode ends on the wall clock (no added time), so this keeps the
  observation Markov with respect to the time limit.
* ``match.score`` (integer goals) -> own/opponent score, divided by 5.

Every position/velocity is already in the observer's team-attacking frame
(+x attacks the opponent goal) for both home and away learners.

With several learners sharing one network (``learners: outfield``) a one-hot
of the learner's index within the team is appended so the shared policy can
specialise by role.  With one learner it is omitted, so the 3v3 single-learner
layout (62 features) is unchanged.

``central=True`` (MAPPO) appends a team-level state for the centralised
critic: the same kinematic/context block encoded from the own goalkeeper's
observation (all 22 players and the ball, team-attacking frame), without the
intent mask and role one-hot.  The actor never reads it (``ActorCritic``
splits the row at ``local_dim``).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from footballworld.core.constants import RESTART_COUNT
from footballworld.environment.normalization import normalize_observation

from .match import MatchSpec, learner_index_tables, team_slot_range, team_slots


def _base_layout(spec: MatchSpec) -> list[tuple[str, int]]:
    n_own, n_opp = spec.team_size - 1, spec.team_size
    return [
        ("self_position", 2),
        ("self_velocity", 2),
        ("ball_relative_state", 9),
        ("ball_live", 1),
        ("teammate_relative_position", 2 * n_own),
        ("teammate_relative_velocity", 2 * n_own),
        ("opponent_relative_position", 2 * n_opp),
        ("opponent_relative_velocity", 2 * n_opp),
        ("possessor_self_team_opp", 1 + n_own + n_opp),
        ("self_contact_may_occur", 1),
        ("restart_kind_onehot", RESTART_COUNT),
        ("restart_team_own_opp", 2),
        ("self_is_restart_taker", 1),
        ("score_own_opp", 2),
        ("episode_progress", 1),
    ]


def _layout(spec: MatchSpec, central: bool = False) -> list[tuple[str, int]]:
    layout = _base_layout(spec) + [("intent_mask", 6)]
    if spec.num_learners > 1:
        layout.append(("learner_role_onehot", spec.num_learners))
    if central:
        layout += [(f"global_{name}", n) for name, n in _base_layout(spec)]
    return layout


def feature_dim(spec: MatchSpec, central: bool = False) -> int:
    return sum(n for _, n in _layout(spec, central))


def feature_layout(spec: MatchSpec, central: bool = False) -> list[tuple[str, int]]:
    return _layout(spec, central)


def make_encoder(env, spec: MatchSpec, central: bool = False):
    """Return ``encode(obs_si_rows, masks, obs_all=None) -> float32[L, feature_dim]``.

    ``obs_si_rows`` is the SI observation tree restricted to the learner
    slots (leading axis L, in ``spec.learner_slots`` order).  ``obs_all``
    (every slot) is required when ``central`` to read the goalkeeper's view.
    """

    slots, own_tab, opp = learner_index_tables(spec)
    slots, own_tab, opp = jnp.asarray(slots), jnp.asarray(own_tab), jnp.asarray(opp)
    team = spec.learner_team
    gk = int(team_slot_range(spec, team)[0])
    gk_own = jnp.asarray(team_slots(spec, gk)[0])
    num_learners = spec.num_learners
    context = env.normalization_context()
    episode_ticks = float(getattr(spec, "progress_steps", 0) or spec.episode_steps)

    def base_parts(obs_si, slot, own):
        norm = normalize_observation(obs_si, context)
        players = norm.players
        restart_team = obs_si.restart.team
        score = obs_si.match.score.astype(jnp.float32)
        parts = [
            norm.self_state.position,
            norm.self_state.velocity,
            norm.ball.relative_state,
            norm.ball.live.astype(jnp.float32)[None],
            players.relative_position[own].reshape(-1),
            players.relative_velocity[own].reshape(-1),
            players.relative_position[opp].reshape(-1),
            players.relative_velocity[opp].reshape(-1),
            jnp.concatenate(
                (players.possessor[slot][None], players.possessor[own], players.possessor[opp])
            ).astype(jnp.float32),
            players.contact_may_occur_this_frame[slot].astype(jnp.float32)[None],
            jax.nn.one_hot(obs_si.restart.kind, RESTART_COUNT, dtype=jnp.float32),
            jnp.stack((restart_team == team, restart_team == 1 - team)).astype(jnp.float32),
            players.restart_taker[slot].astype(jnp.float32)[None],
            jnp.stack((score[team], score[1 - team])) / 5.0,
            jnp.clip(obs_si.match.control_tick.astype(jnp.float32) / episode_ticks, 0.0, 1.0)[None],
        ]
        return parts

    def flat(parts):
        features = jnp.concatenate([jnp.asarray(p, dtype=jnp.float32).reshape(-1) for p in parts])
        return jnp.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    def encode_one(obs_si, mask, slot, own, k):
        parts = base_parts(obs_si, slot, own) + [mask.astype(jnp.float32)]
        if num_learners > 1:
            parts.append(jax.nn.one_hot(k, num_learners, dtype=jnp.float32))
        return flat(parts)

    def encode(obs_rows, masks, obs_all=None):
        local = jax.vmap(encode_one)(obs_rows, masks, slots, own_tab, jnp.arange(num_learners))
        if not central:
            return local
        gk_view = flat(base_parts(jax.tree.map(lambda x: x[gk], obs_all), gk, gk_own))
        return jnp.concatenate([local, jnp.broadcast_to(gk_view, (num_learners,) + gk_view.shape)], -1)

    return encode


def describe(spec: MatchSpec, central: bool = False) -> dict:
    offsets, start = {}, 0
    for name, n in _layout(spec, central):
        offsets[name] = [start, start + n]
        start += n
    return {"dim": start, "offsets": offsets, "source": "normalized player observation "
            "(SI only for control_tick and integer score)", "frame": "observer team-attacking",
            "learner_slots": list(spec.learner_slots)}


__all__ = ["describe", "feature_dim", "feature_layout", "make_encoder"]

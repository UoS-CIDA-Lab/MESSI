"""The learned team as a pure-JAX league TeamPolicy.

Every player first gets the built-in rule policy's action (the goalkeeper and
all off-ball movement stay rule-based, exactly as in training).  For the ten
outfield players a shared MLP actor (trained with MAPPO/PPO) then picks one of
the six intents greedily among the available ones, and the contact controls
of that intent are filled in by the training-time action adapter.

Inputs are only the team's own eleven observer rows; the opponent rows that
the rule policy and the action-availability hint read are rebuilt with
:func:`footballworld.contest.expand_team_observation`, as the league's own
``RuleTeamPolicy`` does.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from footballworld.contest import TEAM_SIZE, RuleTeamPolicy, expand_team_observation, _team_of
from footballworld.core.action import IntentAction
from footballworld.policies import RulePolicyConfig, make_rule_based_policy
from footballworld.policies.player import PlayerPolicyStep

from .action_adapter import make_action_adapter, make_mask_fn
from .match import MatchSpec
from .observation_adapter import make_encoder

NEG_INF = -1e9


class Actor(NamedTuple):
    layers: tuple[tuple[jax.Array, jax.Array], ...]  # (kernel, bias) per Dense layer


def load_actor(path) -> tuple[Actor, int]:
    """``weights.npz``: w0,b0,w1,b1,w2,b2 (tanh MLP) and ``episode_steps``."""

    data = np.load(path)
    n = sum(1 for k in data.files if k.startswith("w"))
    layers = tuple((jnp.asarray(data[f"w{i}"]), jnp.asarray(data[f"b{i}"])) for i in range(n))
    return Actor(layers), int(data["episode_steps"])


def actor_logits(actor: Actor, x: jax.Array) -> jax.Array:
    *hidden, (w_out, b_out) = actor.layers
    for w, b in hidden:
        x = jnp.tanh(x @ w + b)
    return x @ w_out + b_out


class LearnedTeamPolicy:
    """One team: rule policy everywhere, learned intents on the outfield slots."""

    def __init__(self, env, actor: Actor, episode_steps: int, rule_config: Any = None) -> None:
        self.actor = actor
        self.rule = RuleTeamPolicy(make_rule_based_policy(env, rule_config or RulePolicyConfig()))
        self._per_team = []
        for team in (0, 1):
            spec = MatchSpec(learner_team=team, episode_steps=episode_steps)
            self._per_team.append(
                (
                    jnp.asarray(spec.learner_slots),
                    make_encoder(env, spec, central=False),
                    make_mask_fn(env, spec),
                    make_action_adapter(env, spec),
                )
            )

    # -- TeamPolicy contract ------------------------------------------------
    def initialize(self, observations, roster):
        return self.rule.initialize(observations, roster)

    def refresh_roster(self, observations, previous_roster, roster, state):
        return self.rule.refresh_roster(observations, previous_roster, roster, state)

    def apply_tactics(self, tactics, roster, state):
        return self.rule.apply_tactics(tactics, roster, state)

    def step(self, observations, roster, state, match_key):
        rule = self.rule.step(observations, roster, state, match_key)
        team = _team_of(observations)
        full = expand_team_observation(observations)  # 22 observer rows
        actions = [self._override(t, full, roster, rule.action) for t in (0, 1)]
        action = jax.tree.map(lambda a, b: jnp.where(team == 0, a, b), *actions)
        return PlayerPolicyStep(action=action, state=rule.state)

    def _override(self, team: int, full, roster, own_rule: IntentAction) -> IntentAction:
        slots, encode, mask_fn, adapt = self._per_team[team]
        start = team * TEAM_SIZE
        # Place the team's eleven rule rows into a 22-slot action (other rows unused).
        rule22 = jax.tree.map(
            lambda leaf: jnp.zeros((2 * TEAM_SIZE,) + leaf.shape[1:], leaf.dtype).at[start : start + TEAM_SIZE].set(leaf),
            own_rule,
        )
        mask = mask_fn(full, roster)  # [10, 6]
        rows = jax.tree.map(lambda x: x[slots], full)
        logits = actor_logits(self.actor, encode(rows, mask))
        intent = jnp.argmax(jnp.where(mask, logits, NEG_INF), axis=-1).astype(jnp.int32)
        action22 = adapt(intent, rule22, rows)
        return jax.tree.map(lambda leaf: leaf[start : start + TEAM_SIZE], action22)

"""CF2 rule actions, a frozen MAPPO-GNN, pressure-pass steering, then V4b."""
from pathlib import Path

import jax
import jax.numpy as jnp
from footballworld.contest import RuleTeamPolicy
from footballworld.environment.api import FootballWorld
from footballworld.submission import RulePolicy, contract_sample, to_numpy

import build_support
import gk_safety
import hybrid_repair_model
import receiver_rotation
import relational_residual
import wide_build
from messi_rule.submission import load_config, load_values, make_tactic_policy

GK_PARAMS = (1., 1., 1., 0., .5, 6., 1., 0., 0., 0., 80., -.2, 3., 8., 1., 3., 3., 1.)


def integrate(actor, obs, roster, rule):
    # The pressure, eligibility and lane masks are computed from this frame alone.
    _, context = build_support.situation(obs, roster, tuple(map(jnp.int32, wide_build.INITIAL)))
    learned = relational_residual.deterministic(actor, obs, roster, rule, scale=1.)
    aimed, _, _ = receiver_rotation.pressure_pass(learned, context, obs, True)
    return gk_safety.apply(obs, roster, aimed, GK_PARAMS)


class Policy(RulePolicy):
    def __init__(self, directory: str):
        path = Path(directory)
        config = path / "cfg.json"
        rule = make_tactic_policy(FootballWorld(), load_values(config),
                                  config_overrides=load_config(config))
        self._policy = RuleTeamPolicy(rule)
        sample = contract_sample()
        self._observation = sample.observations[0]
        self._roster = sample.roster
        self._tactics = sample.tactics[0]
        self._initialize = jax.jit(self._policy.initialize)
        self._step = jax.jit(self._policy.step)
        self._refresh = jax.jit(self._policy.refresh_roster)
        self._apply = jax.jit(self._policy.apply_tactics)
        self._params, self.metadata = hybrid_repair_model.load(path / "actor.npz")
        self._correct = jax.jit(integrate)
        self._key = jax.random.key(0)
        self._state = None

    def act(self, observation, roster):
        obs, ros = self._jax(observation, roster)
        step = self._step(obs, ros, self._state, self._key)
        action = self._correct(self._params, obs, ros, step.action)
        self._state = step.state
        return to_numpy(action)

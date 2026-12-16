"""Official format-2 CF2 + trained residual actor; copied into its own bundle."""
from pathlib import Path

import jax
from footballworld.contest import RuleTeamPolicy
from footballworld.environment.api import FootballWorld
from footballworld.submission import RulePolicy, contract_sample, to_numpy

from hybrid_repair_rule.submission import load_config, load_values, make_tactic_policy
import hybrid_repair_model as residual
import relational_residual


class Policy(RulePolicy):
    def __init__(self, directory: str):
        directory = Path(directory)
        rule = make_tactic_policy(FootballWorld(), load_values(directory / "cfg.json"),
                                 config_overrides=load_config(directory / "cfg.json"))
        self._policy = RuleTeamPolicy(rule)
        sample = contract_sample()
        self._observation, self._roster, self._tactics = sample.observations[0], sample.roster, sample.tactics[0]
        self._initialize = jax.jit(self._policy.initialize)
        self._step = jax.jit(self._policy.step)
        self._refresh = jax.jit(self._policy.refresh_roster)
        self._apply = jax.jit(self._policy.apply_tactics)
        self._params, self.metadata = residual.load(directory / "actor.npz")
        self._correct = jax.jit(lambda a, obs, ros, act: relational_residual.deterministic(a, obs, ros, act, scale=1.0))
        self._key, self._state = jax.random.key(0), None

    def act(self, observation, roster):
        obs, ros = self._jax(observation, roster)
        proposed = self._step(obs, ros, self._state, self._key)
        action = self._correct(self._params, obs, ros, proposed.action)
        self._state = proposed.state
        return to_numpy(action)

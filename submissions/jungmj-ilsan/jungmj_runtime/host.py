"""FootballWorld's NumPy submission hooks for an exported JAX actor."""

import jax

from footballworld.contest import contract_sample
from footballworld.environment.api import FootballWorld
from footballworld.submission import check_action, from_numpy, to_numpy

from .hybrid import HybridTeam
from .weights import load_actor


class HostHybrid:
    def __init__(self, directory, attackers, *, general=True, setpieces=True):
        params, config = load_actor(directory / "actor.npz")
        team = HybridTeam(FootballWorld(), params, config, deterministic=True, attackers=attackers,
                          general=general, setpieces=setpieces)
        self.sample = contract_sample()
        self.initialize = jax.jit(team.initialize)
        self.step = jax.jit(team.step)
        self.roster_change = jax.jit(team.refresh_roster)
        self.tactics_change = jax.jit(team.apply_tactics)
        self.state = None

    def reset(self, team, observation, roster):
        self.observation_template = self.sample.observations[int(team)]
        self.tactics_template = self.sample.tactics[int(team)]
        self.state = self.initialize(
            from_numpy(self.observation_template, observation), from_numpy(self.sample.roster, roster)
        )

    def act(self, observation, roster):
        result = self.step(
            from_numpy(self.observation_template, observation), from_numpy(self.sample.roster, roster),
            self.state, jax.random.key(0),
        )
        self.state = result.state
        return check_action(to_numpy(result.action))

    def on_roster_change(self, observation, previous_roster, roster):
        self.state = self.roster_change(
            from_numpy(self.observation_template, observation),
            from_numpy(self.sample.roster, previous_roster),
            from_numpy(self.sample.roster, roster), self.state,
        )

    def on_tactics(self, tactics, roster):
        self.state = self.tactics_change(
            from_numpy(self.tactics_template, tactics), from_numpy(self.sample.roster, roster), self.state,
        )

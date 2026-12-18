"""jw0112 league entry: MAPPO-trained outfield intents on top of the rule policy.

The ten outfield players share one actor network (tanh MLP 152-128-128-6,
weights in ``weights.npz``).  It chooses each player's intent (MOVE, CONTROL,
PASS, SHOT, CLEAR, CHALLENGE) among the available ones; movement, the
goalkeeper and the contact parameters come from the built-in rule policy and
fixed intent templates, as during training.  The whole decision is one jitted
JAX function (see ``jw0112_agent/team_policy.py``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import jax

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from footballworld.contest import contract_sample  # noqa: E402
from footballworld.environment.api import FootballWorld  # noqa: E402
from footballworld.submission import from_numpy, to_numpy  # noqa: E402

from jw0112_agent.team_policy import LearnedTeamPolicy, load_actor  # noqa: E402


class Policy:
    def __init__(self, directory: str) -> None:
        actor, episode_steps = load_actor(Path(directory) / "weights.npz")
        self._policy = LearnedTeamPolicy(FootballWorld(), actor, episode_steps)
        sample = contract_sample()
        self._observation = sample.observations[0]
        self._roster = sample.roster
        self._tactics = sample.tactics[0]
        self._initialize = jax.jit(self._policy.initialize)
        self._step = jax.jit(self._policy.step)
        self._refresh = jax.jit(self._policy.refresh_roster)
        self._apply = jax.jit(self._policy.apply_tactics)
        self._key = jax.random.key(0)
        self._state = None

    def _obs(self, observation):
        return from_numpy(self._observation, observation)

    def _ros(self, roster):
        return from_numpy(self._roster, roster)

    def reset(self, team: int, observation: dict, roster: dict) -> None:
        self._state = self._initialize(self._obs(observation), self._ros(roster))

    def act(self, observation: dict, roster: dict) -> dict:
        step = self._step(self._obs(observation), self._ros(roster), self._state, self._key)
        self._state = step.state
        return to_numpy(step.action)

    def on_roster_change(self, observation, previous_roster, roster) -> None:
        self._state = self._refresh(
            self._obs(observation), self._ros(previous_roster), self._ros(roster), self._state
        )

    def on_tactics(self, tactics: dict, roster: dict) -> None:
        self._state = self._apply(
            from_numpy(self._tactics, tactics), self._ros(roster), self._state
        )

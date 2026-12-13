"""Doha's frozen positional player policy for the 11-a-side league.

The four JAX models were built from the same learned player checkpoint.
They take the league's named observation, roster and tactics dictionaries.
Only the local player memory carries over between calls. The league manager
owns the roster, formation and set-piece selections.
"""

from pathlib import Path

import jax
import numpy as np
from jax import export


class Policy:
    def __init__(self, directory: str) -> None:
        def load(name):
            model = export.deserialize((Path(directory) / f"{name}.jax").read_bytes())
            return jax.jit(model.call)

        self._cpu = jax.devices("cpu")[0]
        self._initial = load("initial")
        self._decide = load("decide")
        self._substitute = load("substitute")
        self._adapt = load("adapt")

    def reset(self, team: int, observation: dict, roster: dict) -> None:
        # The player uses the supplied slot IDs to determine its side.
        # The league does not supply a random key. Use the fixed key from
        # the original reference run for the player's rule-based decisions.
        self._key = np.array([0, 1], dtype=np.uint32)
        with jax.default_device(self._cpu):
            self._memory = self._initial(observation, roster)

    def act(self, observation: dict, roster: dict) -> dict:
        with jax.default_device(self._cpu):
            action, self._memory = self._decide(
                observation, roster, self._memory, self._key
            )
        return {name: np.asarray(value) for name, value in action.items()}

    def on_roster_change(
        self, observation: dict, previous_roster: dict, roster: dict
    ) -> None:
        with jax.default_device(self._cpu):
            self._memory = self._substitute(
                observation, previous_roster, roster, self._memory
            )

    def on_tactics(self, tactics: dict, roster: dict) -> None:
        with jax.default_device(self._cpu):
            self._memory = self._adapt(tactics, roster, self._memory)

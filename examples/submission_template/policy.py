"""League entry template: copy this folder to submissions/<github-handle>/.

The evaluator imports this file, builds ``Policy(directory)`` once per match,
then calls ``reset`` at kickoff and ``act`` ten times per simulated second.
Everything is NumPy, so any framework (PyTorch, JAX, ...) can sit inside.
This example is a small per-player network with a recurrent hidden vector;
replace it with your own model.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

TEAM_SIZE = 11
HIDDEN = 128


def player_features(observation: dict) -> np.ndarray:
    """Flatten each of the team's eleven observer rows into one vector."""

    leaves = []

    def collect(node):
        if isinstance(node, dict):
            for value in node.values():
                collect(value)
        else:
            leaves.append(np.asarray(node, np.float32).reshape(TEAM_SIZE, -1))

    collect(observation)
    return np.concatenate(leaves, axis=1)


class Policy:
    def __init__(self, directory: str) -> None:
        # Load your trained weights from this folder.  Small files can be
        # committed; files over 16 MB go in [[weights]] in submission.toml.
        path = Path(directory) / "weights.npz"
        self.params = dict(np.load(path)) if path.exists() else None
        self.hidden = np.zeros((TEAM_SIZE, HIDDEN), np.float32)

    def reset(self, team: int, observation: dict, roster: dict) -> None:
        """Kickoff.  ``team`` is 0 or 1; you control slots team*11 .. team*11+10."""

        if self.params is None:  # untrained example: random weights
            self.params = random_params(player_features(observation).shape[1])
        self.hidden[:] = 0.0

    def act(self, observation: dict, roster: dict) -> dict:
        p = self.params
        x = np.concatenate((player_features(observation) / 50.0, self.hidden), 1)
        self.hidden = np.tanh(np.tanh(x @ p["w1"]) @ p["w2"])
        continuous = np.tanh(self.hidden @ p["w_continuous"])
        return {
            "intent": np.argmax(self.hidden @ p["w_intent"], axis=1),
            "move": continuous[:, 0:2],
            "force_to_ball": continuous[:, 2:4],
            "launch": continuous[:, 4],
            "spin": continuous[:, 5:7],
        }

    # Optional hooks (delete them if you do not need them):
    def on_roster_change(self, observation, previous_roster, roster) -> None:
        """A substitution changed who stands in some of your slots."""

    def on_tactics(self, tactics: dict, roster: dict) -> None:
        """Your (rule-based) manager changed the formation."""


def random_params(feature_dim: int, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)

    def layer(rows, cols):
        return (rng.standard_normal((rows, cols)) / np.sqrt(rows)).astype(np.float32)

    return {
        "w1": layer(feature_dim + HIDDEN, HIDDEN),
        "w2": layer(HIDDEN, HIDDEN),
        "w_intent": layer(HIDDEN, 6),
        "w_continuous": layer(HIDDEN, 7),
    }

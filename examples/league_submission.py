#!/usr/bin/env python3
"""Save a course-league entry for one team.

A minimal template: replace ``MyTeamPolicy`` with your trained policy, then

    JAX_THREEFRY_PARTITIONABLE=0 python examples/league_submission.py <github-handle>

which writes ``submissions/<github-handle>/entry.bin`` and ``entry.toml``.
``--rule`` saves the built-in rule policy instead (useful to try the workflow).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_THREEFRY_PARTITIONABLE", "0")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import jax
import jax.numpy as jnp
import numpy as np

import footballworld as fw
from footballworld.core.action import IntentAction
from footballworld.policies import make_rule_based_policy
from footballworld.policies.player import PlayerPolicyStep

TEAM_SIZE = 11


def player_features(observations) -> jax.Array:
    """Flatten each of the team's eleven observer rows into one vector."""

    return jnp.concatenate(
        [
            jnp.asarray(leaf, jnp.float32).reshape(TEAM_SIZE, -1)
            for leaf in jax.tree.leaves(observations)
        ],
        axis=1,
    )


class MyTeamPolicy:
    """Per-player two-layer network with a recurrent hidden vector.

    The weights here are random; load your trained parameters instead
    (for example from an ``.npz`` file).  Weights become graph constants
    when the entry is saved.
    """

    def __init__(self, params: dict[str, np.ndarray]):
        self.params = {name: jnp.asarray(value) for name, value in params.items()}
        self.hidden = self.params["w2"].shape[1]

    def initialize(self, observations, roster):
        return {"hidden": jnp.zeros((TEAM_SIZE, self.hidden), jnp.float32)}

    def step(self, observations, roster, state, match_key):
        p = self.params
        x = jnp.concatenate((player_features(observations) / 50.0, state["hidden"]), 1)
        hidden = jnp.tanh(jnp.tanh(x @ p["w1"]) @ p["w2"])
        continuous = jnp.tanh(hidden @ p["w_continuous"])
        action = IntentAction(
            intent=jnp.argmax(hidden @ p["w_intent"], axis=1).astype(jnp.int32),
            move=continuous[:, 0:2],
            force_to_ball=continuous[:, 2:4],
            launch=continuous[:, 4],
            spin=continuous[:, 5:7],
        )
        return PlayerPolicyStep(action=action, state={"hidden": hidden})


def random_params(feature_dim: int, hidden: int = 128, seed: int = 0):
    rng = np.random.default_rng(seed)

    def layer(rows, cols):
        return (rng.standard_normal((rows, cols)) / np.sqrt(rows)).astype(np.float32)

    return {
        "w1": layer(feature_dim + hidden, hidden),
        "w2": layer(hidden, hidden),
        "w_intent": layer(hidden, 6),
        "w_continuous": layer(hidden, 7),
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("handle", help="your GitHub handle (lowercase)")
    parser.add_argument("--name", default=None, help="team name shown in results")
    parser.add_argument("--description", default="MESSI league entry")
    parser.add_argument("--rule", action="store_true", help="save the rule policy")
    args = parser.parse_args(argv)

    if args.rule:
        policy = make_rule_based_policy(fw.FootballWorld())
    else:
        from footballworld.contest import contract_sample

        feature_dim = player_features(contract_sample().observations[0]).shape[1]
        policy = MyTeamPolicy(random_params(feature_dim))

    directory = ROOT / "submissions" / args.handle
    submission = fw.save_submission(
        policy,
        directory,
        name=args.name or args.handle,
        description=args.description,
    )
    print(f"saved {directory}")
    print(
        f"  {submission.size_bytes:,} bytes, "
        f"{submission.flops_per_decision:,.0f} flops and "
        f"{submission.decision_memory_bytes:,} bytes of working memory per "
        f"decision, {submission.state_bytes:,} bytes of state"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

"""League contract: one-team policies split out of the 22-player runner."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from footballworld import FootballWorld, initialize_policy_state, make_managed_runner
from footballworld.contest import (
    TeamSplitPolicy,
    contract_sample,
    expand_team_observation,
    team_rows,
)
from footballworld.policies import make_rule_based_policy
from footballworld.rollout import apply_management_tactics, refresh_policy_state

REPOSITORY = Path(__file__).resolve().parents[1]


def _leaves_equal(left, right) -> bool:
    return all(
        np.array_equal(np.asarray(a), np.asarray(b))
        for a, b in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True)
    )


@pytest.fixture(scope="module")
def rule():
    return make_rule_based_policy(FootballWorld())


def test_team_rows_follow_fixed_slot_ownership():
    sample = contract_sample()
    assert np.asarray(sample.roster.team_id).tolist() == [0] * 11 + [1] * 11
    for team in (0, 1):
        index = np.asarray(sample.observations[team].self_state.player_index)
        assert index.tolist() == list(range(team * 11, team * 11 + 11))


def test_expanded_observation_matches_the_environment_view():
    env = FootballWorld()
    sample = contract_sample()
    full = jax.tree.map(lambda a, b: jnp.concatenate((a, b)), *sample.observations)
    for team in (0, 1):
        rebuilt = expand_team_observation(sample.observations[team])
        for real, approx in zip(
            jax.tree.leaves(full), jax.tree.leaves(rebuilt), strict=True
        ):
            real, approx = np.asarray(real), np.asarray(approx)
            assert real.shape == approx.shape and real.dtype == approx.dtype
            np.testing.assert_allclose(real, approx, atol=1e-4)
        # The team's own rows are passed through unchanged.
        own = team_rows(rebuilt, team)
        assert _leaves_equal(own, sample.observations[team])
    del env


def test_split_rule_teams_reproduce_the_full_rule_policy(rule):
    sample = contract_sample()
    observations = jax.tree.map(
        lambda a, b: jnp.concatenate((a, b)), *sample.observations
    )
    roster = sample.roster
    full_state = rule.initialize(observations, roster)
    split = TeamSplitPolicy(rule, rule)
    split_state = split.initialize(observations, roster)
    full = rule.step(observations, roster, full_state, sample.key)
    parts = split.step(observations, roster, split_state, sample.key)
    assert _leaves_equal(full.action, parts.action)


def test_split_hooks_match_rule_hooks_on_own_rows(rule):
    env = FootballWorld()
    from footballworld.config import Player, PlayerProfile
    from footballworld.contest import _KICKOFF_SHAPE

    def team(base):
        return tuple(
            Player(PlayerProfile(player_id=base + i, is_goalkeeper=i == 0), xy)
            for i, xy in enumerate(_KICKOFF_SHAPE)
        )

    reset = env.reset(team(1_000), team(2_000), key=jax.random.key(5))
    management = env.initialize_management(reset.rollout, (), ())
    rollout = reset.rollout
    roster = env.roster_metadata_si(rollout, management.state)
    observations = env.observe_all_si(rollout)
    full_state = rule.initialize(observations, roster)
    split = TeamSplitPolicy(rule, rule)
    split_state = split.initialize(observations, roster)
    changed = jnp.asarray([3, 15])
    previous = roster._replace(
        slot_generation=roster.slot_generation.at[changed].add(1),
        player_id=roster.player_id.at[changed].add(500),
    )
    checks = (
        (
            refresh_policy_state(env, rule, rollout, previous, roster, full_state),
            split.refresh_roster_state(env, rollout, previous, roster, split_state),
        ),
        (
            apply_management_tactics(
                env, rule, rollout, management.state, roster, full_state
            ),
            split.apply_management_tactics(
                env, rollout, management.state, roster, split_state
            ),
        ),
    )
    for full, parts in checks:
        for field in full._fields:
            value = np.asarray(getattr(full, field))
            if value.shape[:1] != (22,):
                continue
            for team in (0, 1):
                rows = slice(team * 11, team * 11 + 11)
                assert np.array_equal(
                    value[rows], np.asarray(getattr(parts[team], field))[rows]
                ), field


def test_managed_runner_accepts_split_policy(rule):
    sample_env = FootballWorld()
    del sample_env
    env = FootballWorld()
    from footballworld.config import Player, PlayerProfile
    from footballworld.contest import _KICKOFF_SHAPE

    def team(base):
        return tuple(
            Player(PlayerProfile(player_id=base + i, is_goalkeeper=i == 0), xy)
            for i, xy in enumerate(_KICKOFF_SHAPE)
        )

    key = jax.random.key(9)
    reset = env.reset(team(1_000), team(2_000), key=key)
    management = env.initialize_management(reset.rollout, (), ())
    roster = env.roster_metadata_si(reset.rollout, management.state)
    results = []
    for policy in (rule, TeamSplitPolicy(rule, rule)):
        runner = make_managed_runner(env, player_policy=policy, chunk_steps=32)
        state = runner.initialize(
            reset.rollout,
            reset.setup,
            management.squad,
            management.state,
            roster,
            initialize_policy_state(env, policy, reset.rollout, roster),
        )
        results.append(runner.run(state, management.squad, key, 64).state.rollout)
    assert _leaves_equal(*results)

"""League submission contract: one-team policies, export, budgets, validator."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from footballworld import FootballWorld, initialize_policy_state, make_managed_runner
from footballworld.contest import (
    MAGIC,
    RuleTeamPolicy,
    SubmissionError,
    TeamSplitPolicy,
    contract_sample,
    expand_team_observation,
    export_team_policy,
    load_submission,
    pack_graphs,
    save_submission,
    team_rows,
    unpack_graphs,
)
from footballworld.core.action import IntentAction
from footballworld.policies import make_rule_based_policy
from footballworld.policies.player import PlayerPolicyStep
from footballworld.rollout import apply_management_tactics, refresh_policy_state

REPOSITORY = Path(__file__).resolve().parents[1]


def _leaves_close(left, right) -> None:
    for a, b in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-6, atol=1e-6)


def _leaves_equal(left, right) -> bool:
    return all(
        np.array_equal(np.asarray(a), np.asarray(b))
        for a, b in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True)
    )


class _Linear:
    """A small learned-style team policy with dict state and both hooks."""

    def __init__(self, rows: int = 11, poison: bool = False, grow: bool = False):
        self.rows = rows
        self.poison = poison
        self.grow = grow

    def initialize(self, observations, roster):
        return {"h": jnp.zeros((11, 4), jnp.float32), "t": jnp.int32(0)}

    def step(self, observations, roster, state, match_key):
        x = observations.self_state.position[: self.rows]
        noise = jax.random.normal(match_key, (self.rows, 2)) * 0.0
        move = jnp.tanh(x / 50.0) + noise
        if self.poison:
            move = move * jnp.nan
        action = IntentAction(
            intent=jnp.zeros((self.rows,), jnp.int32),
            move=move,
            force_to_ball=jnp.zeros((self.rows, 2), jnp.float32),
            launch=jnp.zeros((self.rows,), jnp.float32),
            spin=jnp.zeros((self.rows, 2), jnp.float32),
        )
        h = (
            jnp.concatenate((state["h"], state["h"][:, :1]), 1)
            if self.grow
            else state["h"]
        )
        return PlayerPolicyStep(
            action=action, state={"h": h + 1.0, "t": state["t"] + 1}
        )

    def refresh_roster(self, observations, previous_roster, roster, state):
        return {"h": state["h"] * 0.0, "t": state["t"]}

    def apply_tactics(self, tactics, roster, state):
        return {"h": state["h"], "t": state["t"] + 100}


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


def test_save_and_load_round_trip(tmp_path):
    policy = _Linear()
    submission = save_submission(
        policy, tmp_path / "some-handle", name="Linear", description="test entry"
    )
    blob = (tmp_path / "some-handle" / "entry.bin").read_bytes()
    assert blob.startswith(MAGIC)
    toml = (tmp_path / "some-handle" / "entry.toml").read_text(encoding="utf-8")
    assert 'name = "Linear"' in toml and "format = 1" in toml
    assert submission.state_bytes == 11 * 4 * 4 + 4
    sample = contract_sample()
    loaded = load_submission(blob, "x").policy
    for team in (0, 1):
        observations = sample.observations[team]
        live_state = policy.initialize(observations, sample.roster)
        live = policy.step(observations, sample.roster, live_state, sample.key)
        state = loaded.initialize(observations, sample.roster)
        result = loaded.step(observations, sample.roster, state, sample.key)
        # Eager execution versus one compiled graph: equal up to float rounding.
        _leaves_close(live.action, result.action)
        _leaves_close(jax.tree.leaves(live.state), result.state)
        tactical = loaded.apply_tactics(
            sample.tactics[team], sample.roster, result.state
        )
        assert int(tactical[1]) == 101
        refreshed = loaded.refresh_roster(
            observations, sample.roster, sample.roster, result.state
        )
        assert float(np.max(np.asarray(refreshed[0]))) == 0.0


def test_rule_policy_exports_exactly(rule):
    blob = export_team_policy(rule)
    submission = load_submission(blob, "rule")
    sample = contract_sample()
    live = RuleTeamPolicy(rule)
    for team in (0, 1):
        observations = sample.observations[team]
        state = jax.jit(live.initialize)(observations, sample.roster)
        # Compare one compiled graph with another (eager op-by-op execution
        # may round differently and flip a near-tie decision).
        expected = jax.jit(live.step)(observations, sample.roster, state, sample.key)
        exported = submission.policy
        got = exported.step(
            observations,
            sample.roster,
            exported.initialize(observations, sample.roster),
            sample.key,
        )
        assert _leaves_equal(expected.action, got.action)
    assert submission.flops_per_decision < 20_000_000


@pytest.mark.parametrize(
    ("policy", "message"),
    [
        (_Linear(poison=True), "non-finite"),
        (_Linear(rows=10), "step outputs"),
    ],
)
def test_bad_policies_are_refused(policy, message):
    with pytest.raises(SubmissionError, match=message):
        load_submission(export_team_policy(policy), "bad")


def test_state_shape_must_not_change():
    with pytest.raises((SubmissionError, ValueError, TypeError)):
        load_submission(export_team_policy(_Linear(grow=True)), "bad")


def test_budgets_are_enforced():
    blob = export_team_policy(_Linear())
    with pytest.raises(SubmissionError, match="bytes, over"):
        load_submission(blob, "big", max_bytes=len(blob) - 1)
    with pytest.raises(SubmissionError, match="flops per decision"):
        load_submission(blob, "slow", max_flops=1)
    with pytest.raises(SubmissionError, match="state is"):
        load_submission(blob, "fat", max_state_bytes=8)


def test_container_is_strict():
    blob = export_team_policy(_Linear())
    with pytest.raises(SubmissionError, match="bad header"):
        load_submission(b"NOTMESSI" + blob[8:], "x")
    with pytest.raises(SubmissionError, match="trailing"):
        load_submission(blob + b"\0", "x")
    graphs = unpack_graphs(blob)
    graphs["step"] = graphs["initialize"]
    with pytest.raises(SubmissionError):
        load_submission(pack_graphs(graphs), "x")


def test_host_callbacks_cannot_be_submitted():
    class Callback(_Linear):
        def step(self, observations, roster, state, match_key):
            result = super().step(observations, roster, state, match_key)
            move = jax.pure_callback(
                lambda x: np.asarray(x),
                jax.ShapeDtypeStruct((11, 2), jnp.float32),
                result.action.move,
            )
            return result._replace(action=result.action._replace(move=move))

    with pytest.raises(SubmissionError, match="pure XLA"):
        export_team_policy(Callback())


def _validator():
    spec = importlib.util.spec_from_file_location(
        "league_validate", REPOSITORY / "submissions" / "validate.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_validator_checks_folder_and_metadata(tmp_path):
    validate = _validator()
    good = tmp_path / "good-handle"
    save_submission(_Linear(), good, name="ok", description="fine")
    problems, entry = validate.check(good)
    assert problems == [] and entry is not None

    bad_name = tmp_path / "Bad_Name"
    bad_name.mkdir()
    for file in ("entry.bin", "entry.toml"):
        (bad_name / file).write_bytes((good / file).read_bytes())
    problems, _ = validate.check(bad_name)
    assert any("GitHub" in problem for problem in problems)

    missing = tmp_path / "missing-meta"
    missing.mkdir()
    (missing / "entry.bin").write_bytes((good / "entry.bin").read_bytes())
    problems, _ = validate.check(missing)
    assert problems == ["missing-meta: no entry.toml"]

    (good / "entry.toml").write_text('name = "x"\n', encoding="utf-8")
    problems, _ = validate.check(good)
    assert any("description" in problem for problem in problems)

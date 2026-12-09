"""League code submissions: format, process host, and the JAX adapter."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import jax
import numpy as np
import pytest

from footballworld import FootballWorld, initialize_policy_state, make_managed_runner
from footballworld.config import Player, PlayerProfile
from footballworld.contest import _KICKOFF_SHAPE, TeamSplitPolicy, contract_sample
from footballworld.core.action import IntentAction
from footballworld.policies import RulePolicyConfig, make_rule_based_policy
from footballworld.submission import (
    ACTION_SPEC,
    HostTeamPolicy,
    LocalPolicy,
    ProcessPolicy,
    SubmissionError,
    Weight,
    check_action,
    ensure_weights,
    file_sha256,
    from_numpy,
    read_spec,
    to_numpy,
)

REPOSITORY = Path(__file__).resolve().parents[1]
RULE_ENTRY = REPOSITORY / "examples" / "submission_rule"
TEMPLATE_ENTRY = REPOSITORY / "examples" / "submission_template"


def _good_action() -> dict:
    return {
        name: np.zeros(shape, dtype) for name, (shape, dtype) in ACTION_SPEC.items()
    }


def _entry(tmp_path: Path, source: str, toml: str | None = None) -> Path:
    directory = tmp_path / "some-team"
    directory.mkdir()
    (directory / "policy.py").write_text(source)
    (directory / "submission.toml").write_text(
        toml or 'name = "t"\ndescription = "d"\nformat = 2\n'
    )
    return directory


def test_numpy_views_round_trip():
    sample = contract_sample()
    for tree in (sample.observations[0], sample.roster, sample.tactics[1]):
        data = to_numpy(tree)
        assert isinstance(data, dict)
        back = from_numpy(tree, data)
        for a, b in zip(jax.tree.leaves(tree), jax.tree.leaves(back), strict=True):
            assert np.asarray(a).dtype == np.asarray(b).dtype
            assert np.array_equal(np.asarray(a), np.asarray(b))
    observation = to_numpy(sample.observations[0])
    assert observation["players"]["relative_position"].shape == (11, 22, 2)


def test_actions_are_checked():
    good = check_action(_good_action())
    assert good["intent"].dtype == np.int32
    assert check_action(IntentAction(**_good_action()))["move"].shape == (11, 2)
    for change, message in (
        (lambda a: a.pop("spin"), "keys"),
        (lambda a: a.update(move=np.zeros((10, 2))), "shape"),
        (lambda a: a.update(launch=np.full(11, np.nan)), "NaN"),
        (lambda a: a.update(intent=np.full(11, 6)), "0..5"),
        (lambda a: a.update(intent=np.zeros(11, np.float32)), "integers"),
    ):
        action = _good_action()
        change(action)
        with pytest.raises(SubmissionError, match=message):
            check_action(action)
    with pytest.raises(SubmissionError, match="dict"):
        check_action([1, 2])


def test_submission_toml_is_strict(tmp_path):
    directory = _entry(
        tmp_path,
        "",
        'name = "n"\ndescription = "d"\nformat = 2\n'
        '[[weights]]\npath = "w/model.pt"\nurl = "https://example.com/m.pt"\n'
        f'sha256 = "{"a" * 64}"\n',
    )
    spec = read_spec(directory)
    assert spec.weights == (Weight("w/model.pt", "https://example.com/m.pt", "a" * 64),)
    for text, message in (
        ('description = "d"\nformat = 1\n', "format"),
        ("format = 2\n", "description"),
        ('description = "d"\nformat = 2\nextra = 1\n', "unknown"),
        (
            (
                'description = "d"\nformat = 2\n[[weights]]\npath = "../x"\n'
                f'url = "https://e.com/x"\nsha256 = "{"a" * 64}"\n'
            ),
            "relative",
        ),
        (
            (
                'description = "d"\nformat = 2\n[[weights]]\npath = "x"\n'
                f'url = "http://e.com/x"\nsha256 = "{"a" * 64}"\n'
            ),
            "https",
        ),
        (
            (
                'description = "d"\nformat = 2\n[[weights]]\npath = "x"\n'
                'url = "https://e.com/x"\nsha256 = "ABC"\n'
            ),
            "hex",
        ),
    ):
        (directory / "submission.toml").write_text(text)
        with pytest.raises(SubmissionError, match=message):
            read_spec(directory)


def test_weights_hashes_are_checked(tmp_path):
    directory = _entry(tmp_path, "")
    (directory / "model.bin").write_bytes(b"weights")
    spec = read_spec(directory)
    good = spec.__class__(
        directory,
        "n",
        "d",
        (Weight("model.bin", "https://e.com", file_sha256(directory / "model.bin")),),
    )
    ensure_weights(good, download=False)
    bad = good.__class__(
        directory, "n", "d", (Weight("model.bin", "https://e.com", "0" * 64),)
    )
    with pytest.raises(SubmissionError, match="sha256"):
        ensure_weights(bad, download=False)
    missing = good.__class__(
        directory, "n", "d", (Weight("none.bin", "https://e.com", "0" * 64),)
    )
    with pytest.raises(SubmissionError, match="missing"):
        ensure_weights(missing, download=False)


def test_template_entry_runs_in_a_process():
    sample = contract_sample()
    client = ProcessPolicy(TEMPLATE_ENTRY)
    try:
        client.request(
            "reset", 1, to_numpy(sample.observations[1]), to_numpy(sample.roster)
        )
        action = client.request(
            "act", to_numpy(sample.observations[1]), to_numpy(sample.roster)
        )
        assert set(action) == set(ACTION_SPEC)
        client.request("tactics", to_numpy(sample.tactics[1]), to_numpy(sample.roster))
    finally:
        client.close()
    assert client.timer.calls == 1


def test_entry_errors_carry_the_traceback(tmp_path):
    directory = _entry(
        tmp_path,
        "class Policy:\n"
        "    def __init__(self, directory):\n"
        "        pass\n"
        "    def reset(self, team, observation, roster):\n"
        "        pass\n"
        "    def act(self, observation, roster):\n"
        "        raise RuntimeError('boom in act')\n",
    )
    sample = contract_sample()
    client = ProcessPolicy(directory)
    try:
        with pytest.raises(SubmissionError, match="boom in act"):
            client.request(
                "act", to_numpy(sample.observations[0]), to_numpy(sample.roster)
            )
    finally:
        client.close()
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(SubmissionError, match="class Policy"):
        LocalPolicy(_entry(other, "Policy = 3\n"))


def test_hosted_rule_entry_matches_the_rule_policy():
    env = FootballWorld()

    def team(base):
        return tuple(
            Player(PlayerProfile(player_id=base + i, is_goalkeeper=i == 0), xy)
            for i, xy in enumerate(_KICKOFF_SHAPE)
        )

    key = jax.random.key(3)
    reset = env.reset(team(1_000), team(2_000), key=key)
    management = env.initialize_management(reset.rollout, (), ())
    roster = env.roster_metadata_si(reset.rollout, management.state)
    rule = make_rule_based_policy(env, RulePolicyConfig())
    client = LocalPolicy(RULE_ENTRY)
    results = []
    for policy in (
        TeamSplitPolicy(rule, rule),
        TeamSplitPolicy(rule, HostTeamPolicy(client, 1)),
    ):
        runner = make_managed_runner(env, player_policy=policy, chunk_steps=32)
        state = runner.initialize(
            reset.rollout,
            reset.setup,
            management.squad,
            management.state,
            roster,
            initialize_policy_state(env, policy, reset.rollout, roster),
        )
        results.append(runner.run(state, management.squad, key, 96).state.rollout)
    assert client.timer.calls == 96
    for a, b in zip(*(jax.tree.leaves(r) for r in results), strict=True):
        assert np.array_equal(np.asarray(a), np.asarray(b))


def _validator():
    spec = importlib.util.spec_from_file_location(
        "messi_validate", REPOSITORY / "submissions" / "validate.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_validator_checks_the_folder(tmp_path):
    validate = _validator()
    good = tmp_path / "good-team"
    shutil.copytree(TEMPLATE_ENTRY, good)
    assert validate.check(good)[0] == []

    named = tmp_path / "Bad_Name"
    shutil.copytree(TEMPLATE_ENTRY, named)
    assert "GitHub" in validate.check(named)[0][0]

    nopolicy = tmp_path / "no-policy"
    shutil.copytree(TEMPLATE_ENTRY, nopolicy)
    (nopolicy / "policy.py").unlink()
    assert "policy.py" in validate.check(nopolicy)[0][0]

    big = tmp_path / "big-file"
    shutil.copytree(TEMPLATE_ENTRY, big)
    with open(big / "model.pt", "wb") as stream:
        stream.truncate(17 * 2**20)
    assert "[[weights]]" in validate.check(big)[0][0]
    (big / "submission.toml").write_text(
        'name = "b"\ndescription = "d"\nformat = 2\n[[weights]]\npath = "model.pt"\n'
        f'url = "https://e.com/m"\nsha256 = "{"a" * 64}"\n'
    )
    assert validate.check(big)[0] == []

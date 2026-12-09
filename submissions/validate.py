"""Validate league entries, or the ones a pull request touched.

Check every entry:

    python submissions/validate.py

Check only the entries behind some changed paths:

    python submissions/validate.py submissions/<handle>/entry.bin

Also play each checked entry against the built-in rule policy for N full
90-minute matches (sides alternate, seeds 0..N-1):

    python submissions/validate.py submissions/<handle>/entry.bin --play 2
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

# FootballWorld pins non-partitionable Threefry; set it before JAX loads.
os.environ.setdefault("JAX_THREEFRY_PARTITIONABLE", "0")

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent
REPOSITORY = ROOT.parent
for import_root in (REPOSITORY, REPOSITORY / "src"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from footballworld.contest import (
    MAX_SUBMISSION_BYTES,
    Submission,
    SubmissionError,
    load_submission,
)

TEAM = re.compile(r"^[a-z0-9](?:[a-z0-9]|-(?=[a-z0-9])){0,38}$")
MAX_METADATA_BYTES = 16 * 1024
FULL_MATCH_STEP_LIMIT = 200_000


def _one_line(value: object, field: str, limit: int) -> str | None:
    if not isinstance(value, str):
        return f"entry.toml {field} must be a string"
    stripped = value.strip()
    if not stripped:
        return f"entry.toml has an empty {field}"
    if "\n" in value or "\r" in value:
        return f"entry.toml {field} must fit on one line"
    if len(stripped) > limit:
        return f"entry.toml {field} must be at most {limit} characters"
    return None


def check(directory: Path) -> tuple[list[str], Submission | None]:
    """Check one team's entry.  The directory is the team (a GitHub handle),
    so a second submission edits the same path and replaces the first."""

    name = directory.name
    if directory.is_symlink():
        return [f"{name}: team directory must not be a symbolic link"], None
    blob = directory / "entry.bin"
    meta = directory / "entry.toml"
    problems = [f"{name}: no {path.name}" for path in (blob, meta) if not path.exists()]
    if problems:
        return problems, None
    if blob.is_symlink() or meta.is_symlink():
        return [f"{name}: entry files must not be symbolic links"], None
    if not blob.is_file() or not meta.is_file():
        return [f"{name}: entry files must be regular files"], None
    if blob.stat().st_size > MAX_SUBMISSION_BYTES:
        problems.append(f"{name}: entry.bin is over {MAX_SUBMISSION_BYTES:,} bytes")
    if meta.stat().st_size > MAX_METADATA_BYTES:
        problems.append(f"{name}: entry.toml is over {MAX_METADATA_BYTES:,} bytes")
    if not TEAM.match(name):
        problems.append(
            f"{name}: a team directory is a 1-39 character lowercase GitHub"
            " handle with only alphanumerics and single internal hyphens"
        )
    if problems:
        return problems, None

    try:
        declared = tomllib.loads(meta.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, tomllib.TOMLDecodeError) as error:
        return [f"{name}: entry.toml is not readable: {error}"], None
    for field, limit, default in (
        ("description", 200, None),
        ("name", 64, name),
    ):
        problem = _one_line(declared.get(field, default), field, limit)
        if problem:
            problems.append(f"{name}: {problem}")
    if declared.get("format", 1) != 1:
        problems.append(f"{name}: entry.toml format must be 1")
    if problems:
        return problems, None

    try:
        entry = load_submission(blob.read_bytes(), name)
    except SubmissionError as error:
        return [f"{name}: {error}"], None
    print(
        f"  {name}: {entry.size_bytes:,} bytes, "
        f"{entry.flops_per_decision:,.0f} flops and "
        f"{entry.decision_memory_bytes:,} bytes of working memory per decision, "
        f"{entry.state_bytes:,} bytes of state"
    )
    return [], entry


def play_against_rule(entry: Submission, seed: int, entry_team: int) -> dict:
    """One full match of ``entry`` against the rule policy (rule manager)."""

    import jax
    import numpy as np

    import examples.render_full_match as demo
    from footballworld import (
        FootballWorld,
        RuleBasedOpeningManagerPolicy,
        RuleOpeningManagerConfig,
        build_opening_policy_inputs,
        create_opening_match,
        initialize_policy_state,
        make_managed_runner,
    )
    from footballworld.contest import TeamSplitPolicy
    from footballworld.policies import (
        RuleManagerConfig,
        RulePolicyConfig,
        make_rule_based_manager,
        make_rule_based_policy,
    )

    env = FootballWorld()
    key = jax.random.key(seed)
    count = demo.DEFAULT_CANDIDATE_COUNT
    inputs = build_opening_policy_inputs(
        env,
        demo._team_candidates(0, count),
        demo._team_candidates(1, count),
        demo.FORMATION_CATALOG,
        demo.FORMATION_CATALOG,
        max_registered_players=(count, count),
        formation_probabilities=demo.STARTING_FORMATION_PRIOR,
        key=key,
    )
    plans, _ = demo._resolve_team_tactical_plans(
        (demo.AUTO_TACTICAL_PLAN, demo.AUTO_TACTICAL_PLAN),
        key,
        inputs.observation.players,
    )
    opening = RuleBasedOpeningManagerPolicy(
        RuleOpeningManagerConfig(team_tactical_plans=plans)
    )
    decision = opening.step(
        inputs.observation, key, opening.initialize(inputs.observation)
    ).decision
    match = create_opening_match(env, inputs.observation, decision)
    rule = make_rule_based_policy(env, RulePolicyConfig(team_tactical_plans=plans))
    teams = [rule, rule]
    teams[entry_team] = entry.policy
    policy = TeamSplitPolicy(*teams)
    runner = make_managed_runner(
        env,
        player_policy=policy,
        manager_policy=make_rule_based_manager(
            env, RuleManagerConfig(team_tactical_plans=plans)
        ),
        chunk_steps=256,
    )
    rollout = match.reset.rollout
    roster = env.roster_metadata_si(rollout, match.management.state)
    state = runner.initialize(
        rollout,
        match.reset.setup,
        match.management.squad,
        match.management.state,
        roster,
        initialize_policy_state(env, policy, rollout, roster),
    )
    started = time.perf_counter()
    result = runner.run(state, match.management.squad, key, FULL_MATCH_STEP_LIMIT)
    score = np.asarray(jax.device_get(result.state.rollout.state.score)).tolist()
    return {
        "seed": seed,
        "entry_team": entry_team,
        "score": score,
        "entry_goals": score[entry_team],
        "rule_goals": score[1 - entry_team],
        "steps": result.steps_executed,
        "seconds": time.perf_counter() - started,
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="*", help="changed repository paths")
    parser.add_argument(
        "--play",
        type=int,
        default=0,
        metavar="N",
        help="play N full matches per entry against the rule policy",
    )
    args = parser.parse_args(argv)
    if args.play < 0:
        parser.error("--play must be non-negative")

    everything = sorted(
        path for path in ROOT.iterdir() if path.is_dir() and path.name != "__pycache__"
    )
    if args.paths:
        touched = set()
        for item in args.paths:
            path = (
                Path(item).resolve() if Path(item).is_absolute() else REPOSITORY / item
            )
            try:
                parts = path.resolve().relative_to(ROOT).parts
            except ValueError:
                continue
            if parts and (ROOT / parts[0]).is_dir():
                touched.add(ROOT / parts[0])
        directories = sorted(touched & set(everything))
    else:
        directories = everything
    if not directories:
        print("no entries to check")
        return 0

    plural = "y" if len(directories) == 1 else "ies"
    print(f"checking {len(directories)} entr{plural}")
    problems: list[str] = []
    accepted: list[Submission] = []
    for directory in directories:
        found, entry = check(directory)
        problems += found
        if entry is not None:
            accepted.append(entry)
    for problem in problems:
        print(f"  refused - {problem}", file=sys.stderr)

    for entry in accepted:
        for game in range(args.play):
            outcome = play_against_rule(entry, seed=game, entry_team=game % 2)
            print(
                f"  {entry.name} as team {outcome['entry_team']} vs rule policy, "
                f"seed {outcome['seed']}: {outcome['entry_goals']}-"
                f"{outcome['rule_goals']} ({outcome['steps']:,} steps, "
                f"{outcome['seconds']:.0f} s)"
            )
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

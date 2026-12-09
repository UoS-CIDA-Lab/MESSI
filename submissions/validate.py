"""Check league entries (code submissions), and optionally play them.

Check the format of every entry (what CI runs; no entry code is executed):

    python submissions/validate.py

Check some entries only (any path inside the entry folder works):

    python submissions/validate.py submissions/<handle>

Also run each checked entry against the built-in rule policy for N full
90-minute matches (sides alternate, seeds 0..N-1).  Missing [[weights]] are
downloaded and every hash is checked first:

    python submissions/validate.py submissions/<handle> --play 1

``--steps 600`` stops each match after 600 decisions (a one-minute smoke
test); ``--python`` runs the entry with another interpreter, such as the
entry's own virtual environment.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

# FootballWorld pins non-partitionable Threefry; set it before JAX loads.
os.environ.setdefault("JAX_THREEFRY_PARTITIONABLE", "0")

ROOT = Path(__file__).resolve().parent
REPOSITORY = ROOT.parent
for import_root in (REPOSITORY, REPOSITORY / "src"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from footballworld.submission import (
    MAX_REPOSITORY_FILE_BYTES,
    VRAM_LIMIT_BYTES,
    SubmissionError,
    SubmissionSpec,
    ensure_weights,
    read_spec,
)

TEAM = re.compile(r"^[a-z0-9](?:[a-z0-9]|-(?=[a-z0-9])){0,38}$")
FULL_MATCH_STEP_LIMIT = 200_000
MAX_REQUIREMENTS_BYTES = 16 * 1024


def _tracked_files(directory: Path) -> list[Path] | None:
    """Files git tracks in ``directory`` (None outside a git checkout)."""

    try:
        listed = subprocess.run(
            ["git", "ls-files", "-z", "--", "."],
            cwd=directory,
            capture_output=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return [directory / name for name in listed.decode().split("\0") if name]


def check(directory: Path) -> tuple[list[str], SubmissionSpec | None]:
    """Check one team's folder.  The folder is the team (a GitHub handle), so
    a later submission edits the same path and replaces the earlier one."""

    name = directory.name
    if directory.is_symlink():
        return [f"{name}: the team folder must not be a symbolic link"], None
    if not TEAM.match(name):
        return [
            (
                f"{name}: a team folder is a 1-39 character lowercase GitHub"
                " handle with only alphanumerics and single internal hyphens"
            )
        ], None
    try:
        spec = read_spec(directory)
    except SubmissionError as error:
        return [f"{name}: {error}"], None

    problems = []
    policy = directory / "policy.py"
    if not policy.is_file() or policy.is_symlink():
        problems.append(f"{name}: policy.py is missing")
    requirements = directory / "requirements.txt"
    if requirements.exists() and requirements.stat().st_size > MAX_REQUIREMENTS_BYTES:
        problems.append(f"{name}: requirements.txt is too large")

    tracked = _tracked_files(directory)
    weights = {(directory / weight.path).resolve() for weight in spec.weights}
    candidates = (
        tracked
        if tracked is not None
        else [p for p in directory.rglob("*") if p.is_file()]
    )
    for path in candidates:
        relative = path.relative_to(directory)
        if path.is_symlink():
            problems.append(f"{name}: {relative} must not be a symbolic link")
            continue
        if tracked is not None and path.resolve() in weights:
            problems.append(
                f"{name}: {relative} is listed in [[weights]]; do not commit it"
            )
            continue
        if path.is_file() and path.stat().st_size > MAX_REPOSITORY_FILE_BYTES:
            if tracked is None and path.resolve() in weights:
                continue
            problems.append(
                f"{name}: {relative} is over {MAX_REPOSITORY_FILE_BYTES // 2**20} MB;"
                " upload it elsewhere and list it in [[weights]]"
            )
    if problems:
        return problems, None
    weights_note = f", {len(spec.weights)} linked file(s)" if spec.weights else ""
    print(f"  {name}: format ok ({spec.name}{weights_note})")
    return [], spec


def play_against_rule(
    spec: SubmissionSpec,
    seed: int,
    entry_team: int,
    *,
    python: str | None,
    max_steps: int,
) -> dict:
    """One match of the entry against the rule policy (rule manager)."""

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
    from footballworld.submission import HostTeamPolicy, ProcessPolicy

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

    client = ProcessPolicy(spec.directory, python=python)
    entry = HostTeamPolicy(client, entry_team)
    try:
        rule = make_rule_based_policy(env, RulePolicyConfig(team_tactical_plans=plans))
        teams = [rule, rule]
        teams[entry_team] = entry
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
        started = time.perf_counter()
        try:
            state = runner.initialize(
                rollout,
                match.reset.setup,
                match.management.squad,
                match.management.state,
                roster,
                initialize_policy_state(env, policy, rollout, roster),
            )
            result = runner.run(state, match.management.squad, key, max_steps)
        except Exception:
            if entry.error is not None:
                raise entry.error from None
            raise
        score = np.asarray(jax.device_get(result.state.rollout.state.score)).tolist()
    finally:
        report = client.close()
    return {
        "seed": seed,
        "entry_team": entry_team,
        "entry_goals": score[entry_team],
        "rule_goals": score[1 - entry_team],
        "steps": result.steps_executed,
        "seconds": time.perf_counter() - started,
        "decision_ms": client.timer.mean_ms,
        "vram_peak_bytes": report.get("vram_peak_bytes"),
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="*", help="entry folders or changed paths")
    parser.add_argument(
        "--play",
        type=int,
        default=0,
        metavar="N",
        help="play N matches per entry against the rule policy",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=FULL_MATCH_STEP_LIMIT,
        metavar="N",
        help="stop each match after N decisions (default: the full match)",
    )
    parser.add_argument(
        "--python", default=None, help="interpreter that runs the entry's code"
    )
    args = parser.parse_args(argv)
    if args.play < 0 or args.steps < 1:
        parser.error("--play must be non-negative and --steps positive")

    everything = sorted(
        path
        for path in ROOT.iterdir()
        if path.is_dir() and not path.name.startswith((".", "_"))
    )
    if args.paths:
        touched = set()
        for item in args.paths:
            path = Path(item) if Path(item).is_absolute() else Path.cwd() / item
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
    accepted: list[SubmissionSpec] = []
    for directory in directories:
        found, spec = check(directory)
        problems += found
        if spec is not None:
            accepted.append(spec)

    for spec in accepted if args.play else ():
        name = spec.directory.name
        try:
            ensure_weights(spec)
        except (SubmissionError, OSError) as error:
            problems.append(f"{name}: {error}")
            continue
        for game in range(args.play):
            try:
                outcome = play_against_rule(
                    spec,
                    seed=game,
                    entry_team=game % 2,
                    python=args.python,
                    max_steps=args.steps,
                )
            except SubmissionError as error:
                problems.append(str(error))
                break
            vram = outcome["vram_peak_bytes"]
            vram_note = (
                "" if vram is None else f", GPU memory peak {vram / 2**30:.2f} GB"
            )
            print(
                f"  {name} as team {outcome['entry_team']} vs rule policy, seed "
                f"{outcome['seed']}: {outcome['entry_goals']}-{outcome['rule_goals']} "
                f"({outcome['steps']:,} steps, {outcome['seconds']:.0f} s, "
                f"{outcome['decision_ms']:.1f} ms per decision{vram_note})"
            )
            if vram is not None and vram > VRAM_LIMIT_BYTES:
                problems.append(
                    f"{name}: GPU memory peak {vram / 2**30:.2f} GB is over the "
                    f"{VRAM_LIMIT_BYTES / 2**30:.0f} GB limit"
                )

    for problem in problems:
        print(f"  refused - {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

"""Course-league code submissions.

Every entry is a folder ``submissions/<github-handle>/`` holding

``submission.toml``
    ``name``, ``description``, ``format = 2`` and an optional list of
    ``[[weights]]`` (``path``, ``url``, ``sha256``) for large files that are
    downloaded instead of committed.
``policy.py``
    A class ``Policy`` with this interface (all arrays are NumPy)::

        class Policy:
            def __init__(self, directory: str) -> None: ...
            def reset(self, team: int, observation: dict, roster: dict) -> None: ...
            def act(self, observation: dict, roster: dict) -> dict: ...
            # optional
            def on_roster_change(self, observation, previous_roster, roster) -> None: ...
            def on_tactics(self, tactics: dict, roster: dict) -> None: ...

``requirements.txt`` (optional)
    Extra pip packages installed on top of ``footballworld``.

``observation`` is the team's eleven observer rows of the SI observation as
nested dicts (leading axis 11, rows in slot order), ``roster`` the 22-slot SI
roster sheet, and ``tactics`` the team's SI tactical observation.  ``act``
returns the eleven players' actions as a dict with the :data:`ACTION_SPEC`
keys; continuous controls are clipped to ``[-1, 1]``.  The policy keeps
any memory it needs on ``self``.

Each entry runs in its own process (:class:`ProcessPolicy`) and the match
calls it through :class:`HostTeamPolicy`, a :class:`~footballworld.contest.
TeamPolicy` built on ordered host callbacks, so student code never runs
inside the JAX graph and may use any framework.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import pickle
import subprocess
import sys
import time
import traceback
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import io_callback

from footballworld.contest import TEAM_SIZE, RuleTeamPolicy, contract_sample
from footballworld.core.action import IntentAction
from footballworld.policies.player import PlayerPolicyStep

FORMAT_VERSION = 2
INTENT_COUNT = 6
ACTION_SPEC: dict[str, tuple[tuple[int, ...], Any]] = {
    "intent": ((TEAM_SIZE,), np.int32),
    "move": ((TEAM_SIZE, 2), np.float32),
    "force_to_ball": ((TEAM_SIZE, 2), np.float32),
    "launch": ((TEAM_SIZE,), np.float32),
    "spin": ((TEAM_SIZE, 2), np.float32),
}
# Files committed to the repository; larger files go through [[weights]].
MAX_REPOSITORY_FILE_BYTES = 16 * 1024 * 1024
# Demonstration machine budget per team (the two teams share one GPU).
VRAM_LIMIT_BYTES = 8 * 1024**3


class SubmissionError(ValueError):
    """An entry does not satisfy the league submission format."""


# --------------------------------------------------------------------------
# NumPy views of the JAX structures
# --------------------------------------------------------------------------


def to_numpy(tree: Any) -> Any:
    """NamedTuples become dicts (field order kept) and arrays NumPy arrays."""

    if hasattr(tree, "_fields"):
        return {name: to_numpy(getattr(tree, name)) for name in tree._fields}
    return np.asarray(tree)


def from_numpy(template: Any, data: Any) -> Any:
    """Inverse of :func:`to_numpy` for the NamedTuple ``template``."""

    if hasattr(template, "_fields"):
        return type(template)(
            *(
                from_numpy(getattr(template, name), data[name])
                for name in template._fields
            )
        )
    return jnp.asarray(data, dtype=jnp.asarray(template).dtype)


def check_action(action: Any) -> dict[str, np.ndarray]:
    """Return ``action`` as the exact :data:`ACTION_SPEC` arrays or raise."""

    if isinstance(action, IntentAction):
        action = action._asdict()
    if not isinstance(action, dict):
        raise SubmissionError(
            f"act() must return a dict with keys {list(ACTION_SPEC)}, "
            f"got {type(action).__name__}"
        )
    if set(action) != set(ACTION_SPEC):
        raise SubmissionError(
            f"act() keys must be exactly {sorted(ACTION_SPEC)}, got {sorted(action)}"
        )
    checked = {}
    for name, (shape, dtype) in ACTION_SPEC.items():
        value = np.asarray(action[name])
        if value.shape != shape:
            raise SubmissionError(
                f"action[{name!r}] must have shape {shape}, got {value.shape}"
            )
        if dtype is np.int32:
            if not np.issubdtype(value.dtype, np.integer):
                raise SubmissionError(
                    f"action['intent'] must be integers, got {value.dtype}"
                )
            if np.any((value < 0) | (value >= INTENT_COUNT)):
                raise SubmissionError(
                    f"action['intent'] must be in 0..{INTENT_COUNT - 1}"
                )
        else:
            if not np.all(np.isfinite(value)):
                raise SubmissionError(f"action[{name!r}] has NaN or infinite values")
            value = np.clip(value, -1.0, 1.0)  # the public normalized range
        checked[name] = value.astype(dtype)
    return checked


# --------------------------------------------------------------------------
# The built-in rule policy in the submission format
# --------------------------------------------------------------------------


class RulePolicy:
    """The built-in rule policy behind the code-submission interface.

    Use it as a baseline, or call it from your own ``Policy`` (for example
    ``self.rule.act(observation, roster)``) and change what you like.
    """

    def __init__(self, directory: str | None = None, config: Any = None) -> None:
        from footballworld.environment.api import FootballWorld
        from footballworld.policies import RulePolicyConfig, make_rule_based_policy

        env = FootballWorld()
        rule = make_rule_based_policy(env, config or RulePolicyConfig())
        self._policy = RuleTeamPolicy(rule)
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

    def _jax(self, observation=None, roster=None):
        parts = []
        if observation is not None:
            parts.append(from_numpy(self._observation, observation))
        if roster is not None:
            parts.append(from_numpy(self._roster, roster))
        return parts

    def reset(self, team: int, observation: dict, roster: dict) -> None:
        self._state = self._initialize(*self._jax(observation, roster))

    def act(self, observation: dict, roster: dict) -> dict:
        obs, ros = self._jax(observation, roster)
        step = self._step(obs, ros, self._state, self._key)
        self._state = step.state
        return to_numpy(step.action)

    def on_roster_change(self, observation, previous_roster, roster) -> None:
        obs, previous = self._jax(observation, previous_roster)
        self._state = self._refresh(
            obs, previous, from_numpy(self._roster, roster), self._state
        )

    def on_tactics(self, tactics: dict, roster: dict) -> None:
        self._state = self._apply(
            from_numpy(self._tactics, tactics),
            from_numpy(self._roster, roster),
            self._state,
        )


# --------------------------------------------------------------------------
# Running an entry
# --------------------------------------------------------------------------


def load_policy_class(directory: str | os.PathLike) -> type:
    """Import ``policy.py`` from ``directory`` and return its ``Policy``."""

    directory = Path(directory).resolve()
    source = directory / "policy.py"
    if not source.is_file():
        raise SubmissionError(f"{directory.name}: no policy.py")
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    spec = importlib.util.spec_from_file_location(
        f"messi_entry_{directory.name.replace('-', '_')}", source
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    policy = getattr(module, "Policy", None)
    if not isinstance(policy, type):
        raise SubmissionError(f"{directory.name}: policy.py must define class Policy")
    for method in ("reset", "act"):
        if not callable(getattr(policy, method, None)):
            raise SubmissionError(f"{directory.name}: Policy.{method} is missing")
    return policy


class _Dispatcher:
    """Applies protocol messages to a ``Policy`` instance."""

    def __init__(self, policy: Any) -> None:
        self.policy = policy

    def __call__(self, op: str, args: tuple) -> Any:
        if op == "reset":
            self.policy.reset(*args)
            return None
        if op == "act":
            return check_action(self.policy.act(*args))
        if op == "roster":
            hook = getattr(self.policy, "on_roster_change", None)
            if hook is not None:
                hook(*args)
            return None
        if op == "tactics":
            hook = getattr(self.policy, "on_tactics", None)
            if hook is not None:
                hook(*args)
            return None
        if op == "close":
            return _resource_report()
        raise SubmissionError(f"unknown request {op!r}")


def _resource_report() -> dict[str, Any]:
    report: dict[str, Any] = {}
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.cuda.is_available():
                report["vram_peak_bytes"] = int(torch.cuda.max_memory_allocated())
        except (AttributeError, RuntimeError):  # pragma: no cover - student torch
            report["vram_peak_bytes"] = None
    return report


@dataclass
class DecisionTimer:
    calls: int = 0
    seconds: float = 0.0

    @property
    def mean_ms(self) -> float:
        return 1e3 * self.seconds / self.calls if self.calls else 0.0


class LocalPolicy:
    """Run an entry in this process (tests and quick experiments)."""

    def __init__(self, directory: str | os.PathLike) -> None:
        directory = Path(directory).resolve()
        self.name = directory.name
        self._dispatch = _Dispatcher(load_policy_class(directory)(str(directory)))
        self.timer = DecisionTimer()
        self.report: dict[str, Any] = {}

    def request(self, op: str, *args: Any) -> Any:
        started = time.perf_counter()
        try:
            result = self._dispatch(op, args)
        except SubmissionError as error:
            raise SubmissionError(f"{self.name}: {error}") from None
        if op == "act":
            self.timer.calls += 1
            self.timer.seconds += time.perf_counter() - started
        return result

    def close(self) -> dict[str, Any]:
        self.report = self.request("close")
        return self.report


class ProcessPolicy:
    """Run an entry in its own Python process and talk to it over pipes.

    ``python`` selects the interpreter (for example the entry's own virtual
    environment with its ``requirements.txt`` installed).  Anything the entry
    prints goes to this process's stderr.
    """

    def __init__(self, directory: str | os.PathLike, python: str | None = None) -> None:
        directory = Path(directory).resolve()
        self.name = directory.name
        source = Path(__file__).resolve().parents[1]
        env = dict(os.environ)
        env.setdefault("JAX_THREEFRY_PARTITIONABLE", "0")
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, [str(source), env.get("PYTHONPATH")])
        )
        self._process = subprocess.Popen(
            [
                python or sys.executable,
                "-m",
                "footballworld.submission",
                str(directory),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            cwd=directory,
            env=env,
        )
        self.timer = DecisionTimer()
        self.report: dict[str, Any] = {}
        self._expect("ready")

    def _expect(self, op: str) -> Any:
        try:
            status, payload = pickle.load(self._process.stdout)
        except EOFError:
            code = self._process.wait()
            raise SubmissionError(
                f"{self.name}: policy process exited (code {code}) during {op}"
            ) from None
        if status == "error":
            raise SubmissionError(f"{self.name}: {op} failed\n{payload}")
        return payload

    def request(self, op: str, *args: Any) -> Any:
        started = time.perf_counter()
        pickle.dump((op, args), self._process.stdin, protocol=pickle.HIGHEST_PROTOCOL)
        self._process.stdin.flush()
        result = self._expect(op)
        if op == "act":
            self.timer.calls += 1
            self.timer.seconds += time.perf_counter() - started
        return result

    def close(self) -> dict[str, Any]:
        if self._process.poll() is None:
            try:
                self.report = self.request("close")
            finally:
                self._process.stdin.close()
                self._process.wait(timeout=60)
        return self.report

    def __del__(self) -> None:  # pragma: no cover - best effort
        process = getattr(self, "_process", None)
        if process is not None and process.poll() is None:
            process.kill()


def serve(directory: str) -> int:
    """Child side of :class:`ProcessPolicy` (``python -m footballworld.submission``)."""

    protocol_out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # the entry's own prints go to stderr
    sys.stdout = sys.stderr
    protocol_in = sys.stdin.buffer

    def reply(status: str, payload: Any) -> None:
        pickle.dump((status, payload), protocol_out, protocol=pickle.HIGHEST_PROTOCOL)
        protocol_out.flush()

    try:
        dispatch = _Dispatcher(load_policy_class(directory)(directory))
    except BaseException:  # noqa: BLE001 - every entry failure goes back to the host
        reply("error", traceback.format_exc())
        return 1
    reply("ok", None)
    while True:
        try:
            op, args = pickle.load(protocol_in)
        except EOFError:
            return 0
        try:
            result = dispatch(op, args)
        except BaseException:  # noqa: BLE001 - every entry failure goes back to the host
            reply("error", traceback.format_exc())
            continue
        reply("ok", result)
        if op == "close":
            return 0


# --------------------------------------------------------------------------
# JAX adapter
# --------------------------------------------------------------------------


def _action_shapes() -> IntentAction:
    return IntentAction(
        **{
            name: jax.ShapeDtypeStruct(shape, dtype)
            for name, (shape, dtype) in ACTION_SPEC.items()
        }
    )


_TOKEN = jax.ShapeDtypeStruct((), np.int32)


@dataclass(eq=False)
class HostTeamPolicy:
    """A :class:`~footballworld.contest.TeamPolicy` backed by a running entry.

    ``client`` is a :class:`ProcessPolicy` or :class:`LocalPolicy`.  Calls are
    ordered host callbacks; the JAX-side state is a call counter.  The first
    exception raised by the entry is kept in :attr:`error`.
    """

    client: Any
    team: int
    error: BaseException | None = field(default=None, init=False)

    def _call(self, op: str, *args: Any) -> Any:
        if self.error is not None:
            raise self.error
        try:
            return self.client.request(op, *args)
        except BaseException as error:
            self.error = error
            raise

    def initialize(self, observations, roster):
        def reset(obs, ros):
            self._call("reset", self.team, to_numpy(obs), to_numpy(ros))
            return np.int32(0)

        return io_callback(reset, _TOKEN, observations, roster, ordered=True)

    def step(self, observations, roster, state, match_key):
        def act(obs, ros):
            action = self._call("act", to_numpy(obs), to_numpy(ros))
            return IntentAction(**action)

        action = io_callback(act, _action_shapes(), observations, roster, ordered=True)
        return PlayerPolicyStep(action=action, state=state + jnp.int32(1))

    def refresh_roster(self, observations, previous_roster, roster, state):
        def changed(obs, previous, ros):
            self._call("roster", to_numpy(obs), to_numpy(previous), to_numpy(ros))
            return np.int32(0)

        token = io_callback(
            changed, _TOKEN, observations, previous_roster, roster, ordered=True
        )
        return state + token

    def apply_tactics(self, tactics, roster, state):
        def applied(tac, ros):
            self._call("tactics", to_numpy(tac), to_numpy(ros))
            return np.int32(0)

        return state + io_callback(applied, _TOKEN, tactics, roster, ordered=True)


# --------------------------------------------------------------------------
# submission.toml and downloaded weights
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Weight:
    path: str
    url: str
    sha256: str


@dataclass(frozen=True)
class SubmissionSpec:
    directory: Path
    name: str
    description: str
    weights: tuple[Weight, ...]


def _toml():
    try:
        import tomllib
    except ModuleNotFoundError:  # pragma: no cover - Python 3.10
        import tomli as tomllib
    return tomllib


def _one_line(value: object, field_name: str, limit: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SubmissionError(
            f"submission.toml {field_name} must be a non-empty string"
        )
    if "\n" in value or "\r" in value:
        raise SubmissionError(f"submission.toml {field_name} must fit on one line")
    if len(value.strip()) > limit:
        raise SubmissionError(
            f"submission.toml {field_name} must be at most {limit} characters"
        )
    return value.strip()


def read_spec(directory: str | os.PathLike) -> SubmissionSpec:
    """Parse and check ``submission.toml`` (not the files it points to)."""

    directory = Path(directory)
    meta = directory / "submission.toml"
    if not meta.is_file():
        raise SubmissionError("no submission.toml")
    tomllib = _toml()
    try:
        declared = tomllib.loads(meta.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, tomllib.TOMLDecodeError) as error:
        raise SubmissionError(f"submission.toml is not readable: {error}") from None
    unknown = set(declared) - {"name", "description", "format", "weights"}
    if unknown:
        raise SubmissionError(f"submission.toml has unknown keys {sorted(unknown)}")
    if declared.get("format") != FORMAT_VERSION:
        raise SubmissionError(f"submission.toml format must be {FORMAT_VERSION}")
    name = _one_line(declared.get("name", directory.name), "name", 64)
    description = _one_line(declared.get("description"), "description", 200)
    weights = []
    entries = declared.get("weights", [])
    if not isinstance(entries, list):
        raise SubmissionError("submission.toml weights must be [[weights]] tables")
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"path", "url", "sha256"}:
            raise SubmissionError("each [[weights]] needs exactly path, url and sha256")
        path, url, digest = entry["path"], entry["url"], entry["sha256"]
        if not all(isinstance(value, str) for value in (path, url, digest)):
            raise SubmissionError("[[weights]] path, url and sha256 must be strings")
        relative = Path(path)
        if (
            not path
            or relative.is_absolute()
            or ".." in relative.parts
            or path.startswith("~")
        ):
            raise SubmissionError(
                f"[[weights]] path {path!r} must be relative to the folder"
            )
        if path in seen:
            raise SubmissionError(f"[[weights]] path {path!r} is listed twice")
        seen.add(path)
        if not url.startswith("https://"):
            raise SubmissionError(f"[[weights]] url for {path!r} must use https://")
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise SubmissionError(
                f"[[weights]] sha256 for {path!r} must be 64 lowercase hex digits"
            )
        weights.append(Weight(path, url, digest))
    return SubmissionSpec(directory, name, description, tuple(weights))


def file_sha256(path: str | os.PathLike) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_weights(spec: SubmissionSpec, *, download: bool = True) -> None:
    """Download missing ``[[weights]]`` files and check every hash."""

    for weight in spec.weights:
        target = spec.directory / weight.path
        if not target.exists():
            if not download:
                raise SubmissionError(f"{weight.path} is missing")
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".part")
            print(f"  downloading {weight.path} from {weight.url}", file=sys.stderr)
            request = urllib.request.Request(
                weight.url, headers={"User-Agent": "messi-league"}
            )
            with (
                urllib.request.urlopen(request) as response,
                open(partial, "wb") as out,
            ):
                while block := response.read(1 << 20):
                    out.write(block)
            partial.replace(target)
        actual = file_sha256(target)
        if actual != weight.sha256:
            raise SubmissionError(
                f"{weight.path}: sha256 is {actual}, submission.toml says "
                f"{weight.sha256} (is the link a direct download?)"
            )


if __name__ == "__main__":
    raise SystemExit(serve(sys.argv[1]))

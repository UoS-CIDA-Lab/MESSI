"""Course-league submissions: export one team's policy, load it without its code.

A submission controls exactly one team.  Its policy sees that team's eleven
observer rows of the SI player observation (each row still describes the
whole pitch from that player's attacking frame), the public SI roster sheet,
and its own recurrent state, and it returns eleven :class:`IntentAction`
rows.  The same entry plays either side: team 0 owns slots ``0..10`` and team 1
owns slots ``11..21`` for the whole match, and observations are already in
each team's attacking frame.

``save_submission`` traces the policy into four ``jax.export`` graphs and
stores them in ``entry.bin``:

``initialize(observations, roster) -> state``
    Build recurrent state at kickoff.
``step(observations, roster, state, key_data) -> (action, state)``
    One 10 Hz control decision for the team's eleven players.
``refresh(observations, previous_roster, roster, state) -> state``
    Called after the team's roster metadata changes (substitutions).
``tactics(tactics, roster, state) -> state``
    Called after the team's manager changes formation anchors.

Every graph takes and returns flat leaf tuples of fixed-shape arrays for one
match, so the evaluator never imports student code.  There is deliberately no
batch axis: the managed batch runner maps matches with ``lax.map`` (dense
vectorization expands the branch-heavy football graph), and a vmapped export
runs a single match about twice as slowly.
:func:`load_submission` checks the declared contract, the compute and memory
budgets, and a finite probe before returning an :class:`ExportedTeamPolicy`.
:class:`TeamSplitPolicy` combines two team policies into the ordinary
22-player :class:`~footballworld.policies.player.PlayerPolicy` accepted by
:func:`~footballworld.managed.make_managed_runner`.
"""

from __future__ import annotations

import functools
import json
import os
import re
import struct
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np

from footballworld.core.action import IntentAction
from footballworld.core.constants import TEAM_0, TEAM_1
from footballworld.policies.player import PlayerPolicyStep
from footballworld.policies.rule_based.policy import RuleBasedPolicy
from footballworld.rollout import refresh_rule_state_from_observations

TEAM_SIZE = 11
PLAYER_COUNT = 2 * TEAM_SIZE
GRAPH_NAMES = ("initialize", "step", "refresh", "tactics")
FORMAT_VERSION = 1
MAGIC = b"MESSIEX1"

# Budgets.  Every entry lives in the repository and the league plays many
# full matches (~54,000 decisions per team each) on CPU, so entries are
# bounded the way HEART bounds them.  Reference (built-in rule policy as an
# entry, measured 2026-12-09 on an Apple M1 CPU): 0.46 MB, ~2.18M flops and
# ~0.25 MB of working memory per decision, 1.9 KB of state.
#
# entry.bin size (GitHub itself refuses files over 100 MB).
MAX_SUBMISSION_BYTES = 16 * 1024 * 1024
# XLA cost-analysis flops of one ``step`` for eleven players.  Measured on an
# Apple M1 CPU: one environment step is ~0.85M flops but ~0.55 ms (branchy),
# and a dense per-player MLP entry at ~17M flops takes ~0.25 ms per decision.
# A 20M budget therefore keeps a dense policy near the cost of the simulation.
MAX_FLOPS_PER_DECISION = 20_000_000
# Compiled temporary (working) memory of one ``step``.
MAX_DECISION_MEMORY_BYTES = 64 * 1024 * 1024
# Recurrent state carried between decisions (multiplied by every parallel
# match in batched evaluation).
MAX_STATE_BYTES = 256 * 1024

_CUSTOM_CALL = re.compile(
    r'call_target_name\s*=\s*"([^"]+)"'
    r'|stablehlo\.custom_call\s+@(?:"([^"]+)"|([\w.$-]+))'
)
_ALLOWED_CUSTOM_CALLS = frozenset({"shape_assertion"})
_KICKOFF_SHAPE = (
    (-50.0, 0.0),
    (-35.0, -24.0),
    (-35.0, -8.0),
    (-35.0, 8.0),
    (-35.0, 24.0),
    (-20.0, -18.0),
    (-20.0, 0.0),
    (-20.0, 18.0),
    (-8.0, -24.0),
    (-8.0, 0.0),
    (-8.0, 24.0),
)


class SubmissionError(ValueError):
    """An entry does not satisfy the league contract."""


# --------------------------------------------------------------------------
# Team-policy contract
# --------------------------------------------------------------------------


@runtime_checkable
class TeamPolicy(Protocol):
    """One team's controller.

    ``observations`` are the team's eleven observer rows (leading axis 11) of
    :meth:`FootballWorld.observe_all_si`; ``roster`` is the full 22-slot SI
    roster sheet.  ``step`` returns a
    :class:`~footballworld.policies.player.PlayerPolicyStep` whose action has
    leading axis 11.  The state PyTree must keep its structure, shapes, and
    dtypes.  Two optional hooks keep state consistent with management events:

    ``refresh_roster(observations, previous_roster, roster, state) -> state``
    ``apply_tactics(tactics, roster, state) -> state``

    Without them the state is left unchanged at those boundaries.
    """

    def initialize(self, observations: Any, roster: Any) -> Any: ...

    def step(
        self, observations: Any, roster: Any, state: Any, match_key: jax.Array
    ) -> PlayerPolicyStep: ...


def team_rows(tree: Any, team: int) -> Any:
    """Slice one team's eleven rows from a leading 22-slot axis."""

    start = int(team) * TEAM_SIZE
    return jax.tree.map(lambda leaf: leaf[start : start + TEAM_SIZE], tree)


def _team_of(observations: Any) -> jax.Array:
    """Team index of an eleven-row observation (fixed slot ownership)."""

    index = jnp.max(observations.self_state.player_index)
    return (index >= TEAM_SIZE).astype(jnp.int32)


def expand_team_observation(observations: Any) -> Any:
    """Rebuild a 22-row SI observation from one team's eleven rows.

    Every observer receives the same public facts; only the frame differs.
    The two teams always attack in opposite directions, so an opponent's
    frame is this team's frame rotated by 180 degrees.  Opponent rows are
    therefore reconstructed from this team's first row (positions,
    velocities, facing, and ball state re-expressed relative to that
    opponent).  The team's own rows are returned unchanged.  Reconstructed
    coordinates can differ from the environment's own opponent view by
    float32 rounding (about 1e-6 m).
    """

    reference = jax.tree.map(lambda leaf: leaf[0], observations)
    own_position = reference.self_state.position
    own_velocity = reference.self_state.velocity
    position = own_position[None, :] + reference.players.relative_position
    velocity = own_velocity[None, :] + reference.players.relative_velocity
    ball = reference.ball.relative_state
    ball_position = own_position + ball[0:2]
    ball_velocity = own_velocity + ball[3:5]

    def opponent_row(slot):
        self_position = position[slot]
        self_velocity = velocity[slot]
        relative_ball = jnp.concatenate(
            (
                -(ball_position - self_position),
                ball[2:3],
                -(ball_velocity - self_velocity),
                ball[5:6],
                -ball[6:8],
                ball[8:9],
            )
        )
        return reference._replace(
            self_state=reference.self_state._replace(
                player_index=slot.astype(reference.self_state.player_index.dtype),
                position=-self_position,
                velocity=-self_velocity,
            ),
            players=reference.players._replace(
                relative_position=-(position - self_position[None, :]),
                relative_velocity=-(velocity - self_velocity[None, :]),
                facing_sin=-reference.players.facing_sin,
                facing_cos=-reference.players.facing_cos,
            ),
            ball=reference.ball._replace(relative_state=relative_ball),
        )

    team = _team_of(observations)
    opponent_slots = (1 - team) * TEAM_SIZE + jnp.arange(TEAM_SIZE, dtype=jnp.int32)
    opponents = jax.vmap(opponent_row)(opponent_slots)
    own_first = team == TEAM_0
    return jax.tree.map(
        lambda own, other: jnp.where(
            own_first,
            jnp.concatenate((own, other)),
            jnp.concatenate((other, own)),
        ),
        observations,
        opponents,
    )


@dataclass(frozen=True, slots=True)
class RuleTeamPolicy:
    """Run the built-in rule policy as a one-team controller.

    The rule policy also reads other observers' rows (it chooses one sparse
    planning row and compares players' ball distances across rows), so the
    opponent rows are rebuilt with :func:`expand_team_observation` rather than
    left empty.  Only the owning team's actions are returned.
    """

    policy: RuleBasedPolicy

    def __post_init__(self) -> None:
        if not isinstance(self.policy, RuleBasedPolicy):
            raise TypeError("policy must be RuleBasedPolicy")

    @staticmethod
    def _tile(observations: Any) -> Any:
        return expand_team_observation(observations)

    def initialize(self, observations, roster):
        return self.policy.initialize(self._tile(observations), roster)

    def step(self, observations, roster, state, match_key):
        result = self.policy.step(self._tile(observations), roster, state, match_key)
        own_first = _team_of(observations) == TEAM_0
        action = jax.tree.map(
            lambda leaf: jnp.where(own_first, leaf[:TEAM_SIZE], leaf[TEAM_SIZE:]),
            result.action,
        )
        return PlayerPolicyStep(action=action, state=result.state)

    def refresh_roster(self, observations, previous_roster, roster, state):
        return refresh_rule_state_from_observations(
            self.policy, self._tile(observations), previous_roster, roster, state
        )

    def apply_tactics(self, tactics, roster, state):
        return self.policy.apply_tactics(tactics, roster, state)


def as_team_policy(policy: Any) -> TeamPolicy:
    """Accept a :class:`TeamPolicy` or wrap a built-in rule policy."""

    if isinstance(policy, RuleBasedPolicy):
        return RuleTeamPolicy(policy)
    if not isinstance(policy, TeamPolicy):
        raise TypeError("policy must implement TeamPolicy.initialize and .step")
    for hook in ("refresh_roster", "apply_tactics"):
        value = getattr(policy, hook, None)
        if value is not None and not callable(value):
            raise TypeError(f"policy.{hook} must be callable")
    return policy


def _refresh_hook(policy) -> Callable:
    hook = getattr(policy, "refresh_roster", None)
    return hook if hook is not None else (lambda obs, prev, roster, state: state)


def _tactics_hook(policy) -> Callable:
    hook = getattr(policy, "apply_tactics", None)
    return hook if hook is not None else (lambda tactics, roster, state: state)


def _team_tactics(env, rollout, management, roster, team: int):
    """One team's SI tactical observation, as the managed runner builds it."""

    belongs = roster.team_id == jnp.int32(team)
    tactics = env.observe_player_tactics_si(
        rollout, management, jnp.int32(team * TEAM_SIZE)
    )
    return tactics._replace(valid=tactics.valid & jnp.any(belongs))


@dataclass(frozen=True, slots=True)
class TeamSplitPolicy:
    """Two team policies as one 22-player policy for the managed runner.

    Each team policy sees only its own observer rows and decides only its own
    players.  The managed runner's roster and tactics hooks are forwarded to
    each team with that team's own observations.
    """

    team_0: Any
    team_1: Any

    def __post_init__(self) -> None:
        object.__setattr__(self, "team_0", as_team_policy(self.team_0))
        object.__setattr__(self, "team_1", as_team_policy(self.team_1))

    @property
    def teams(self) -> tuple[Any, Any]:
        return (self.team_0, self.team_1)

    def initialize(self, observations, roster):
        return tuple(
            policy.initialize(team_rows(observations, team), roster)
            for team, policy in enumerate(self.teams)
        )

    def step(self, observations, roster, state, match_key):
        steps = [
            policy.step(team_rows(observations, team), roster, state[team], match_key)
            for team, policy in enumerate(self.teams)
        ]
        action = jax.tree.map(
            lambda first, second: jnp.concatenate((first, second)),
            steps[0].action,
            steps[1].action,
        )
        return PlayerPolicyStep(
            action=action, state=tuple(step.state for step in steps)
        )

    def refresh_roster_state(self, env, rollout, previous_roster, roster, state):
        observations = env.observe_all_si(rollout)
        return tuple(
            _refresh_hook(policy)(
                team_rows(observations, team), previous_roster, roster, state[team]
            )
            for team, policy in enumerate(self.teams)
        )

    def apply_management_tactics(self, env, rollout, management, roster, state):
        return tuple(
            _tactics_hook(policy)(
                _team_tactics(env, rollout, management, roster, team),
                roster,
                state[team],
            )
            for team, policy in enumerate(self.teams)
        )


# --------------------------------------------------------------------------
# Contract samples
# --------------------------------------------------------------------------


class ContractSample(NamedTuple):
    """Concrete inputs that fix every graph's input shapes and dtypes."""

    observations: tuple[Any, Any]
    roster: Any
    tactics: tuple[Any, Any]
    key: jax.Array


@functools.lru_cache(maxsize=1)
def contract_sample() -> ContractSample:
    """Build one league-configuration kickoff (default :class:`FootballWorld`)."""

    from footballworld.config import Player, PlayerProfile
    from footballworld.environment.api import FootballWorld

    def team(base: int):
        return tuple(
            Player(PlayerProfile(player_id=base + index, is_goalkeeper=index == 0), xy)
            for index, xy in enumerate(_KICKOFF_SHAPE)
        )

    env = FootballWorld()
    key = jax.random.key(0)
    reset = env.reset(team(1_000), team(2_000), key=key)
    management = env.initialize_management(reset.rollout, (), ())
    roster = env.roster_metadata_si(reset.rollout, management.state)
    observations = env.observe_all_si(reset.rollout)
    tactics = tuple(
        _team_tactics(env, reset.rollout, management.state, roster, team)
        for team in (TEAM_0, TEAM_1)
    )
    return ContractSample(
        observations=(team_rows(observations, 0), team_rows(observations, 1)),
        roster=roster,
        tactics=tactics,
        key=jax.random.key(1),
    )


def _avals(tree: Any) -> list[tuple[tuple[int, ...], str]]:
    return [
        (tuple(np.shape(leaf)), str(jnp.asarray(leaf).dtype))
        for leaf in jax.tree.leaves(tree)
    ]


def _action_avals() -> list[tuple[tuple[int, ...], str]]:
    sample = contract_sample()
    zero = jax.tree.map(jnp.zeros_like, sample.observations[0].self_state.position)
    action = IntentAction(
        intent=jnp.zeros((TEAM_SIZE,), jnp.int32),
        move=zero,
        force_to_ball=zero,
        launch=jnp.zeros((TEAM_SIZE,), jnp.float32),
        spin=zero,
    )
    return _avals(action)


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------


def host_platforms() -> tuple[str, ...]:
    """CPU (the league's evaluation platform) plus the local accelerator."""

    local = jax.default_backend()
    return ("cpu",) if local == "cpu" else ("cpu", local)


def _export_flat(fn: Callable, args: tuple, platforms: tuple[str, ...]) -> bytes:
    """Export ``fn(*args) -> pytree`` as a fixed-shape flat-leaf graph."""

    from jax import export

    leaves, treedef = jax.tree.flatten(args)
    specs = [
        jax.ShapeDtypeStruct(np.shape(leaf), jnp.asarray(leaf).dtype) for leaf in leaves
    ]

    def flat_fn(*flat):
        return tuple(jax.tree.leaves(fn(*jax.tree.unflatten(treedef, flat))))

    try:
        return export.export(jax.jit(flat_fn), platforms=platforms)(*specs).serialize()
    except NotImplementedError as error:
        if "host_callback" in str(error):
            raise SubmissionError(
                "the policy calls back into Python (pure_callback/io_callback/"
                "debug callbacks); an entry must be a pure XLA graph"
            ) from error
        raise


def _key_from_data(key_data: jax.Array) -> jax.Array:
    return jax.random.wrap_key_data(key_data)


def export_team_policy(policy: Any, *, platforms=None) -> bytes:
    """Trace a team policy into the four-graph ``entry.bin`` payload."""

    try:
        import flatbuffers  # noqa: F401
    except ModuleNotFoundError as error:  # pragma: no cover - environment
        raise ModuleNotFoundError(
            "saving a submission needs flatbuffers: pip install 'messi-football[contest]'"
        ) from error
    policy = as_team_policy(policy)
    platforms = tuple(platforms) if platforms else host_platforms()
    sample = contract_sample()
    observations, roster = sample.observations[0], sample.roster
    state = policy.initialize(observations, roster)
    state_leaves, state_tree = jax.tree.flatten(state)
    state_flat = tuple(jnp.asarray(leaf) for leaf in state_leaves)
    key_data = jax.random.key_data(sample.key)

    def unflat(flat_state):
        return jax.tree.unflatten(state_tree, list(flat_state))

    def initialize(obs, ros):
        return tuple(jax.tree.leaves(policy.initialize(obs, ros)))

    def step(obs, ros, flat_state, data):
        result = policy.step(obs, ros, unflat(flat_state), _key_from_data(data))
        return (result.action, tuple(jax.tree.leaves(result.state)))

    refresh_hook = _refresh_hook(policy)
    tactics_hook = _tactics_hook(policy)

    def refresh(obs, previous, ros, flat_state):
        return tuple(
            jax.tree.leaves(refresh_hook(obs, previous, ros, unflat(flat_state)))
        )

    def tactics(tac, ros, flat_state):
        return tuple(jax.tree.leaves(tactics_hook(tac, ros, unflat(flat_state))))

    graphs = {
        "initialize": _export_flat(initialize, (observations, roster), platforms),
        "step": _export_flat(
            step, (observations, roster, state_flat, key_data), platforms
        ),
        "refresh": _export_flat(
            refresh, (observations, roster, roster, state_flat), platforms
        ),
        "tactics": _export_flat(
            tactics, (sample.tactics[0], roster, state_flat), platforms
        ),
    }
    return pack_graphs(graphs)


def pack_graphs(graphs: dict[str, bytes]) -> bytes:
    """``MAGIC | u32 count | (u16 name_len, name, u64 size, blob) * count``."""

    parts = [MAGIC, struct.pack("<I", len(graphs))]
    for name in GRAPH_NAMES:
        encoded = name.encode("ascii")
        blob = graphs[name]
        parts += [
            struct.pack("<H", len(encoded)),
            encoded,
            struct.pack("<Q", len(blob)),
            blob,
        ]
    return b"".join(parts)


def unpack_graphs(blob: bytes) -> dict[str, bytes]:
    view = memoryview(blob)
    if bytes(view[: len(MAGIC)]) != MAGIC:
        raise SubmissionError("entry.bin is not a MESSI submission (bad header)")
    offset = len(MAGIC)
    try:
        (count,) = struct.unpack_from("<I", view, offset)
        offset += 4
        graphs: dict[str, bytes] = {}
        for _ in range(count):
            (name_len,) = struct.unpack_from("<H", view, offset)
            offset += 2
            name = bytes(view[offset : offset + name_len]).decode("ascii")
            offset += name_len
            (size,) = struct.unpack_from("<Q", view, offset)
            offset += 8
            if offset + size > len(view):
                raise SubmissionError("entry.bin is truncated")
            if name in graphs:
                raise SubmissionError(f"entry.bin repeats graph {name!r}")
            graphs[name] = bytes(view[offset : offset + size])
            offset += size
    except (struct.error, UnicodeDecodeError) as error:
        raise SubmissionError(f"entry.bin is malformed: {error}") from error
    if offset != len(view):
        raise SubmissionError("entry.bin has trailing bytes")
    if set(graphs) != set(GRAPH_NAMES):
        raise SubmissionError(
            f"entry.bin must hold graphs {list(GRAPH_NAMES)}, got {sorted(graphs)}"
        )
    return graphs


# --------------------------------------------------------------------------
# Load and check
# --------------------------------------------------------------------------


def _custom_call_targets(module_text: str) -> set[str]:
    return {
        next(group for group in match.groups() if group)
        for match in _CUSTOM_CALL.finditer(module_text)
    }


def _in_avals(exported) -> list[tuple[tuple[Any, ...], str]]:
    return [(tuple(aval.shape), str(aval.dtype)) for aval in exported.in_avals]


def _out_avals(exported) -> list[tuple[tuple[Any, ...], str]]:
    return [(tuple(aval.shape), str(aval.dtype)) for aval in exported.out_avals]


def _concrete(avals, graph: str, side: str) -> list[tuple[tuple[int, ...], str]]:
    """Require concrete shapes (no symbolic dimensions)."""

    concrete = []
    for shape, dtype in avals:
        if not all(isinstance(dim, (int, np.integer)) for dim in shape):
            raise SubmissionError(f"{graph} {side} must have fixed shapes")
        concrete.append((tuple(int(dim) for dim in shape), dtype))
    return concrete


def _expect(actual, expected, what: str) -> None:
    if actual != expected:
        raise SubmissionError(f"{what} do not match the league contract")


def _flat(tree: Any) -> list[jax.Array]:
    return [jnp.asarray(leaf) for leaf in jax.tree.leaves(tree)]


def _all_finite(leaves) -> bool:
    for leaf in leaves:
        array = np.asarray(leaf)
        if np.issubdtype(array.dtype, np.floating) and not np.all(np.isfinite(array)):
            return False
    return True


@dataclass(frozen=True)
class ExportedTeamPolicy:
    """A :class:`TeamPolicy` backed only by the four exported graphs."""

    graphs: dict[str, Any]
    state_avals: tuple[tuple[tuple[int, ...], str], ...]

    @staticmethod
    def _call(exported, *trees):
        return tuple(exported.call(*_flat(trees)))

    def initialize(self, observations, roster):
        return self._call(self.graphs["initialize"], observations, roster)

    def step(self, observations, roster, state, match_key):
        out = self._call(
            self.graphs["step"],
            observations,
            roster,
            tuple(state),
            jax.random.key_data(match_key),
        )
        action = IntentAction(*out[:5])
        return PlayerPolicyStep(action=action, state=tuple(out[5:]))

    def refresh_roster(self, observations, previous_roster, roster, state):
        return self._call(
            self.graphs["refresh"], observations, previous_roster, roster, tuple(state)
        )

    def apply_tactics(self, tactics, roster, state):
        return self._call(self.graphs["tactics"], tactics, roster, tuple(state))


@dataclass(frozen=True)
class Submission:
    """A checked entry and its measured budgets."""

    name: str
    policy: ExportedTeamPolicy
    size_bytes: int
    flops_per_decision: float
    decision_memory_bytes: int
    state_bytes: int


def _measure_step(exported, sample_args: list) -> tuple[float, int]:
    compiled = jax.jit(exported.call).lower(*sample_args).compile()
    cost = compiled.cost_analysis()
    if isinstance(cost, (list, tuple)):
        cost = cost[0] if cost else {}
    flops = float((cost or {}).get("flops", 0.0))
    memory = compiled.memory_analysis()
    temp = int(getattr(memory, "temp_size_in_bytes", 0) or 0) if memory else 0
    return flops, temp


def load_submission(
    blob: bytes,
    name: str,
    *,
    max_bytes: int = MAX_SUBMISSION_BYTES,
    max_flops: float = MAX_FLOPS_PER_DECISION,
    max_decision_memory: int = MAX_DECISION_MEMORY_BYTES,
    max_state_bytes: int = MAX_STATE_BYTES,
) -> Submission:
    """Check an ``entry.bin`` against the league contract and load it."""

    from jax import export

    if not isinstance(blob, (bytes, bytearray)):
        raise SubmissionError("entry must be bytes")
    if len(blob) > max_bytes:
        raise SubmissionError(f"entry.bin is {len(blob):,} bytes, over {max_bytes:,}")
    payloads = unpack_graphs(bytes(blob))
    graphs = {}
    for graph, payload in payloads.items():
        try:
            graphs[graph] = export.deserialize(bytearray(payload))
        except Exception as error:
            raise SubmissionError(
                f"{graph} graph does not deserialize: {error}"
            ) from error
        exported = graphs[graph]
        if "cpu" not in exported.platforms:
            raise SubmissionError(f"{graph} graph is not exported for cpu")
        extra = sorted(
            _custom_call_targets(exported.mlir_module()) - _ALLOWED_CUSTOM_CALLS
        )
        if extra:
            raise SubmissionError(f"{graph} graph calls out of XLA: {extra}")

    sample = contract_sample()
    obs = _avals(sample.observations[0])
    roster = _avals(sample.roster)
    tactics = _avals(sample.tactics[0])
    key = _avals(jax.random.key_data(sample.key))
    action = _action_avals()

    init_in = _concrete(_in_avals(graphs["initialize"]), "initialize", "inputs")
    _expect(init_in, obs + roster, "initialize inputs")
    state = _concrete(_out_avals(graphs["initialize"]), "initialize", "outputs")
    state_bytes = sum(
        int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
        for shape, dtype in state
    )
    if state_bytes > max_state_bytes:
        raise SubmissionError(
            f"state is {state_bytes:,} bytes, over {max_state_bytes:,}"
        )

    _expect(
        _concrete(_in_avals(graphs["step"]), "step", "inputs"),
        obs + roster + state + key,
        "step inputs",
    )
    _expect(
        _concrete(_out_avals(graphs["step"]), "step", "outputs"),
        action + state,
        "step outputs (eleven IntentAction rows, then the unchanged state)",
    )
    _expect(
        _concrete(_in_avals(graphs["refresh"]), "refresh", "inputs"),
        obs + roster + roster + state,
        "refresh inputs",
    )
    _expect(
        _concrete(_out_avals(graphs["refresh"]), "refresh", "outputs"),
        state,
        "refresh outputs",
    )
    _expect(
        _concrete(_in_avals(graphs["tactics"]), "tactics", "inputs"),
        tactics + roster + state,
        "tactics inputs",
    )
    _expect(
        _concrete(_out_avals(graphs["tactics"]), "tactics", "outputs"),
        state,
        "tactics outputs",
    )

    policy = ExportedTeamPolicy(graphs=graphs, state_avals=tuple(state))

    # Budgets per decision: one step for one team.
    probe_state = [jnp.zeros(shape, dtype) for shape, dtype in state]
    step_args = (
        _flat(sample.observations[0])
        + _flat(sample.roster)
        + probe_state
        + _flat(jax.random.key_data(sample.key))
    )
    flops, memory = _measure_step(graphs["step"], step_args)
    if flops > max_flops:
        raise SubmissionError(
            f"step costs {flops:,.0f} flops per decision, over {max_flops:,.0f}"
        )
    if memory > max_decision_memory:
        raise SubmissionError(
            f"step needs {memory:,} bytes of working memory, over {max_decision_memory:,}"
        )

    # Finite probe on both sides of the pitch.
    for team in (TEAM_0, TEAM_1):
        observations = sample.observations[team]
        state_now = policy.initialize(observations, sample.roster)
        result = policy.step(observations, sample.roster, state_now, sample.key)
        refreshed = policy.refresh_roster(
            observations, sample.roster, sample.roster, result.state
        )
        tactical = policy.apply_tactics(sample.tactics[team], sample.roster, refreshed)
        leaves = [
            *state_now,
            *jax.tree.leaves(result.action),
            *result.state,
            *refreshed,
            *tactical,
        ]
        if not _all_finite(leaves):
            raise SubmissionError(f"entry produced non-finite values as team {team}")

    return Submission(
        name=name,
        policy=policy,
        size_bytes=len(blob),
        flops_per_decision=flops,
        decision_memory_bytes=memory,
        state_bytes=state_bytes,
    )


# --------------------------------------------------------------------------
# Save
# --------------------------------------------------------------------------


def _one_line(value: str, field: str, limit: int) -> str:
    if not isinstance(value, str):
        raise SubmissionError(f"{field} must be a string")
    stripped = value.strip()
    if not stripped:
        raise SubmissionError(f"{field} must not be empty")
    if "\n" in value or "\r" in value:
        raise SubmissionError(f"{field} must fit on one line")
    if len(stripped) > limit:
        raise SubmissionError(f"{field} must be at most {limit} characters")
    return stripped


def _write_atomic(path: Path, data: bytes) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def save_submission(
    policy: Any,
    directory: str | os.PathLike,
    *,
    name: str,
    description: str,
    platforms: tuple[str, ...] | None = None,
) -> Submission:
    """Export ``policy`` and write ``entry.bin`` and ``entry.toml``.

    ``policy`` is a :class:`TeamPolicy` or a
    :class:`~footballworld.policies.rule_based.policy.RuleBasedPolicy`.
    The entry is loaded and checked before anything is written, so a refused
    entry never reaches disk.  ``directory`` should be
    ``submissions/<your GitHub handle>``.
    """

    name = _one_line(name, "name", 64)
    description = _one_line(description, "description", 200)
    blob = export_team_policy(policy, platforms=platforms)
    submission = load_submission(blob, name)
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    _write_atomic(target / "entry.bin", blob)
    toml = (
        f"name = {json.dumps(name, ensure_ascii=False)}\n"
        f"description = {json.dumps(description, ensure_ascii=False)}\n"
        f"format = {FORMAT_VERSION}\n"
    )
    _write_atomic(target / "entry.toml", toml.encode("utf-8"))
    return submission


__all__ = [
    "MAX_DECISION_MEMORY_BYTES",
    "MAX_FLOPS_PER_DECISION",
    "MAX_STATE_BYTES",
    "MAX_SUBMISSION_BYTES",
    "TEAM_SIZE",
    "ExportedTeamPolicy",
    "RuleTeamPolicy",
    "Submission",
    "SubmissionError",
    "TeamPolicy",
    "TeamSplitPolicy",
    "as_team_policy",
    "contract_sample",
    "export_team_policy",
    "load_submission",
    "save_submission",
    "team_rows",
]

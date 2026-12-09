"""One-team policies for the course league.

A league policy controls exactly one team.  It sees that team's eleven
observer rows of the SI player observation (each row still describes the
whole pitch from that player's attacking frame) and the public SI roster
sheet, and it returns eleven :class:`IntentAction` rows.  The same policy
plays either side: team 0 owns slots ``0..10`` and team 1 owns slots
``11..21`` for the whole match, and observations are already in each team's
attacking frame.

:class:`TeamSplitPolicy` combines two team policies into the ordinary
22-player :class:`~footballworld.policies.player.PlayerPolicy` accepted by
:func:`~footballworld.managed.make_managed_runner`.  Submitted code runs
outside JAX; :mod:`footballworld.submission` adapts it to this contract.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple, Protocol, runtime_checkable

import jax
import jax.numpy as jnp

from footballworld.core.constants import TEAM_0, TEAM_1
from footballworld.policies.player import PlayerPolicyStep
from footballworld.policies.rule_based.policy import RuleBasedPolicy
from footballworld.rollout import refresh_rule_state_from_observations

TEAM_SIZE = 11
PLAYER_COUNT = 2 * TEAM_SIZE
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

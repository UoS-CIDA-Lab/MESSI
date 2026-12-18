"""One team controller shared by the native training and NumPy host adapters."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from footballworld.contest import expand_team_observation
from footballworld.core.action import IntentAction
from footballworld.core.contact import INTENT_MOVE, INTENT_PASS, INTENT_SHOT
from footballworld.environment.management import PlayerTacticalObservation
from footballworld.policies import RulePolicyConfig, make_rule_based_policy as make_reference_rule
from footballworld.policies.player import PlayerPolicyStep
from footballworld.policies.rule_based.tactical_plan import TacticalPlan
from footballworld.rollout import refresh_rule_state_from_observations

from .distribution import Decision, select
from .features import Features, Identity, NORMALIZATION, TEAM_SIZE, continuity, encode, identity
from .macro import open_play_choices, resolve_open_play
from .model import Memory, NetworkConfig, actor, empty_memory, preserve_memory
from .rule_policy import make_rule_based_policy
from .setpiece import SetPieceState, initial_set_piece, set_piece_gate


class HybridState(NamedTuple):
    rule: object
    tactics: PlayerTacticalObservation
    piece: SetPieceState
    memory: Memory
    identity: Identity
    parameters: dict
    attackers: jax.Array
    general: jax.Array
    setpieces: jax.Array


class OpenPlayAudit(NamedTuple):
    opportunity: jax.Array
    legal: jax.Array
    selected_open: jax.Array
    pressure_m: jax.Array


class Trace(NamedTuple):
    features: Features
    memory: Memory
    keep: jax.Array
    decision: Decision
    open_play: OpenPlayAudit | None = None


def catenaccio():
    return RulePolicyConfig(team_tactical_plans=(TacticalPlan.CATENACCIO, TacticalPlan.CATENACCIO))


def team_index(observation):
    return (jnp.max(observation.self_state.player_index) >= TEAM_SIZE).astype(jnp.int32)


def _continuous(action):
    return jnp.concatenate((action.move, action.force_to_ball, action.launch[:, None], action.spin), axis=-1)


def _execution_controls(rule_action, set_piece):
    currently_kicking = (rule_action.intent == INTENT_PASS) | (rule_action.intent == INTENT_SHOT)
    kicker = set_piece.kicker & currently_kicking
    movers = set_piece.movers & (rule_action.intent == INTENT_MOVE)
    force = jnp.where(kicker[:, None], rule_action.force_to_ball, 0)
    
    
    force_center = 0.9 * force
    force_scale = 0.08 * jnp.abs(force)
    centers = jnp.zeros((TEAM_SIZE, 7), dtype=jnp.float32).at[:, 2:4].set(force_center)
    scales = (
        jnp.zeros_like(centers)
        .at[:, :2].set(movers[:, None])
        .at[:, 2:4].set(force_scale)
        .at[:, 4:].set(0.95 * kicker[:, None])
    )
    legal = set_piece.legal & (movers | kicker)[:, None]
    return centers, scales, legal, kicker


class HybridTeam:
    def __init__(self, env, parameters, config=NetworkConfig(), *, deterministic=False, attackers=2,
                 general=True, setpieces=True):
        self.rule = make_rule_based_policy(env, catenaccio())
        self.reference = make_reference_rule(env, self.rule.config)
        self.parameters = parameters
        self.config = config
        self.deterministic = deterministic
        self.attackers = attackers
        self.general = general
        self.setpieces = setpieces
        self.cadence = max(1, round(self.rule.config.dribble_touch_interval_s * env.timebase.control_fps))

    def initialize(self, observation, roster):
        rule = self.rule.initialize(expand_team_observation(observation), roster)
        team = team_index(observation)
        own = roster.team_id == team
        tactics = PlayerTacticalObservation(
            jnp.bool_(True), team, jnp.int32(-1), jnp.int32(-1), jnp.int32(-1),
            jnp.where(own[:, None], rule.formation_anchor, 0),
            jnp.where(own, rule.role, -1),
        )
        return HybridState(
            rule, tactics, initial_set_piece(observation), empty_memory(self.config),
            identity(observation, roster), self.parameters, jnp.int32(self.attackers),
            jnp.bool_(self.general), jnp.bool_(self.setpieces),
        )

    def step_with_trace(self, observation, roster, state, key):
        current_identity = identity(observation, roster)
        keep = continuity(state.identity, current_identity)
        memory = preserve_memory(state.memory, keep)
        features = encode(observation, roster, state.tactics)
        distribution, next_memory = actor(state.parameters, features, memory, self.config)
        set_piece = set_piece_gate(observation, roster, state.tactics, state.piece, attackers=state.attackers)
        choices = open_play_choices(self.rule, observation, roster, state.rule, key, self.cadence, state.general)
        team = team_index(observation)
        rule_action, _ = resolve_open_play(choices, jnp.zeros(TEAM_SIZE, dtype=jnp.int32), team)
        centers, scales, restart_legal, kicker = _execution_controls(rule_action, set_piece)
        scales = jnp.where(state.setpieces, scales, 0)
        restart_legal &= state.setpieces
        kicker &= state.setpieces
        sample_key = jax.random.fold_in(key, observation.match.control_tick[0])
        sample_key = jax.random.fold_in(sample_key, jnp.uint32(0x4A4D4A00) + team.astype(jnp.uint32))
        sampled = select(distribution, choices.mask | restart_legal, scales, sample_key, self.deterministic)
        action, rule_state = resolve_open_play(choices, sampled.intent, team)
        values = jnp.where(scales > 0, centers + scales * jnp.tanh(sampled.latent), _continuous(action))
        intent = jnp.where(kicker, sampled.intent, action.intent)
        action = IntentAction(intent, values[:, :2], values[:, 2:4], values[:, 4], values[:, 5:])
        record = sampled._replace(intent=action.intent)
        carrier = choices.carrier
        open_play = OpenPlayAudit(
            choices.opportunity, choices.mask[carrier],
            jnp.where(choices.mask[carrier, action.intent[carrier]], action.intent[carrier], -1),
            features.player[carrier, -1] * NORMALIZATION.relative_position_scale_x_m,
        )
        next_state = state._replace(
            rule=rule_state, piece=set_piece.state, memory=next_memory, identity=current_identity,
        )
        return PlayerPolicyStep(action, next_state), Trace(features, memory, keep, record, open_play)

    def step(self, observation, roster, state, key):
        return self.step_with_trace(observation, roster, state, key)[0]

    def refresh_roster(self, observation, previous_roster, roster, state):
        current = identity(observation, roster)
        memory = preserve_memory(state.memory, continuity(state.identity, current))
        rule = refresh_rule_state_from_observations(
            self.reference, expand_team_observation(observation), previous_roster, roster, state.rule
        )
        return state._replace(rule=rule, memory=memory, identity=current)

    def apply_tactics(self, tactics, roster, state):
        return state._replace(rule=self.rule.apply_tactics(tactics, roster, state.rule), tactics=tactics)

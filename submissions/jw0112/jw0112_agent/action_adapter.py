"""Discrete intent -> full ``IntentAction`` row for the learned player.

The learned policy outputs only one of the six MESSI intents.  The seven
continuous controls are filled in as follows (all in the learner's
team-attacking frame, computed from the learner's SI observation only):

``move`` (2)
    Always the rule policy's movement command for this slot.  Movement is
    independent of contact in MESSI, so the learner decides *what to do with
    the ball* while off-ball positioning stays rule-based.

``force_to_ball`` / ``launch`` / ``spin`` (5)
    * If the chosen intent equals the rule policy's own intent for this slot,
      the rule policy's tuned contact parameters are reused verbatim.
    * Otherwise an intent-specific template is used.  Templates are *never*
      copied across intents (e.g. a MOVE row's body-target vector is not used
      as a shot):

      ==========  ===========================================================
      MOVE        rule controls (MOVE consumes ``force_to_ball`` only as a
                  body-facing target; ``launch``/``spin`` are inert)
      CONTROL     gentle forward dribble touch, power 0.20, ground launch
      PASS        best-scored teammate (forward gain + openness + clear
                  lane), lead 0.5 s, speed from the rule policy's physics-
                  calibrated ground-pass lookup table, ground launch
      SHOT        far post (side away from opponent GK, 0.9 m inside the
                  post), power 1.0, launch -0.55 (rule ``shoot_launch``)
      CLEAR       upfield and wide (1, 0.6*sign(y)), power 0.88, launch 0.10
                  (rule ``clear_power``/``clear_launch``)
      CHALLENGE   win the ball and push it toward goal, power 0.5
      ==========  ===========================================================

The environment remains authoritative: it re-checks reach, phase, contests and
legality, and the intent is additionally masked with
``intent_availability_hint`` before sampling.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from footballworld.core.action import IntentAction
from footballworld.core.action_mapping import linf_radial_encode
from footballworld.core.contact import (
    INTENT_CHALLENGE,
    INTENT_CLEAR,
    INTENT_CONTROL,
    INTENT_MOVE,
    INTENT_PASS,
    INTENT_SHOT,
)
from footballworld.environment.action_availability import intent_availability_hint
from footballworld.policies.rule_based.pass_model import ground_pass_lookup

from .match import MatchSpec, learner_index_tables

NUM_INTENTS = 6
INTENT_NAMES = ("MOVE", "CONTROL", "PASS", "SHOT", "CLEAR", "CHALLENGE")


def _unit(v: jax.Array) -> jax.Array:
    n = jnp.linalg.norm(v)
    return jnp.where(n > 1e-6, v / jnp.maximum(n, 1e-6), jnp.array([1.0, 0.0], jnp.float32))


def make_mask_fn(env, spec: MatchSpec):
    """``mask(obs_si_all, roster) -> bool[L, 6]`` for the learner slots.

    If (e.g. for an invalid observer) nothing is available, MOVE is forced on
    so the categorical distribution is always well defined (no NaN).
    """

    slots = jnp.asarray(spec.learner_slots)

    def mask_fn(obs_si_all, roster) -> jax.Array:
        hint = intent_availability_hint(
            obs_si_all,
            roster,
            ball=env.ball,
            stadium=env.stadium,
            reach=env.reach,
            scale=env.action_scale,
            body=env.body,
        )[slots]
        none = ~jnp.any(hint, axis=-1)
        return hint.at[:, INTENT_MOVE].set(hint[:, INTENT_MOVE] | none)

    return mask_fn


def make_action_adapter(env, spec: MatchSpec):
    """Return ``apply(intents[L], rule_action, obs_si_rows[L]) -> IntentAction``."""

    slots, own_tab, opp = learner_index_tables(spec)
    slots, own_tab, opp = jnp.asarray(slots), jnp.asarray(own_tab), jnp.asarray(opp)
    half_length = float(env.stadium.half_length)
    half_goal = float(env.stadium.goal_width) / 2.0
    scale = env.action_scale
    kick_max = float(scale.kick_speed_max_mps)
    down = float(scale.ground_launch_down_max_radians)
    ground_launch = 2.0 * down / (float(scale.launch_max_radians) + down) - 1.0
    lookup = ground_pass_lookup(
        float(env.timebase.dt_phys), float(env.ball.radius), kick_max, 7.0, env.ball_physics
    )
    lookup_d = jnp.asarray(lookup.distance_m, jnp.float32)
    lookup_v = jnp.asarray(lookup.launch_speed_mps, jnp.float32)
    goal = jnp.array([half_length, 0.0], jnp.float32)
    opp_gk = opp[0]  # slot order is GK first within each team

    def templates(obs, own):
        me = obs.self_state.position
        ball = me + obs.ball.relative_state[:2]
        rel = obs.players.relative_position
        rel_vel = obs.players.relative_velocity
        my_vel = obs.self_state.velocity
        pos = me[None, :] + rel
        vel = my_vel[None, :] + rel_vel

        # --- PASS: pick a teammate (outfield preferred) -----------------------
        mates = pos[own]
        mates_lead = mates + 0.5 * vel[own]
        opps = pos[opp]
        d_open = jnp.min(jnp.linalg.norm(mates[:, None, :] - opps[None, :, :], axis=-1), axis=1)
        seg = mates_lead - ball[None, :]
        seg_len2 = jnp.maximum(jnp.sum(seg * seg, -1), 1e-6)
        t = jnp.clip(jnp.sum((opps[None, :, :] - ball[None, None, :]) * seg[:, None, :], -1)
                     / seg_len2[:, None], 0.0, 1.0)
        closest = ball[None, None, :] + t[..., None] * seg[:, None, :]
        lane = jnp.min(jnp.linalg.norm(opps[None, :, :] - closest, axis=-1), axis=1)
        is_gk = jnp.arange(own.shape[0]) == 0  # own[0] is the goalkeeper
        score = (0.05 * (mates[:, 0] - me[0]) + jnp.minimum(d_open, 8.0) / 8.0
                 + jnp.minimum(lane, 3.0) / 3.0 - 1.0 * is_gk)
        target = mates_lead[jnp.argmax(score)]
        pass_vec = target - ball
        dist = jnp.linalg.norm(pass_vec)
        speed = jnp.interp(dist, lookup_d, lookup_v)
        pass_power = jnp.clip(speed / kick_max, 0.15, 1.0)

        # --- SHOT: far post from the opponent goalkeeper ----------------------
        gk_y = pos[opp_gk, 1]
        aim_y = jnp.where(gk_y >= 0.0, -1.0, 1.0) * (half_goal - 0.9)
        shot_vec = jnp.array([half_length, 0.0]) + jnp.stack((0.0, aim_y)) - ball

        clear_vec = jnp.stack((1.0, 0.6 * jnp.where(ball[1] >= 0.0, 1.0, -1.0)))
        goal_vec = goal - ball

        z = jnp.zeros((), jnp.float32)
        rows = {
            INTENT_CONTROL: (linf_radial_encode(_unit(goal_vec), 0.20), ground_launch),
            INTENT_PASS: (linf_radial_encode(_unit(pass_vec), pass_power), ground_launch),
            INTENT_SHOT: (linf_radial_encode(_unit(shot_vec), 1.0), -0.55),
            INTENT_CLEAR: (linf_radial_encode(_unit(clear_vec), 0.88), 0.10),
            INTENT_CHALLENGE: (linf_radial_encode(_unit(goal_vec), 0.5), ground_launch),
        }
        force = jnp.zeros((NUM_INTENTS, 2), jnp.float32)
        launch = jnp.zeros((NUM_INTENTS,), jnp.float32)
        for k, (f, l) in rows.items():
            force = force.at[k].set(f)
            launch = launch.at[k].set(jnp.asarray(l, jnp.float32) + z)
        return force, launch

    def one(intent, obs, own, rule_intent, rule_force, rule_launch, rule_spin):
        force_t, launch_t = templates(obs, own)
        use_rule = (intent == rule_intent) | (intent == INTENT_MOVE)
        force = jnp.where(use_rule, rule_force, force_t[intent])
        launch = jnp.where(use_rule, rule_launch, launch_t[intent])
        spin = jnp.where(use_rule, rule_spin, jnp.zeros(2, jnp.float32))
        return force, launch, spin

    def apply(intents: jax.Array, rule_action: IntentAction, obs_rows) -> IntentAction:
        intents = jnp.asarray(intents, jnp.int32)
        force, launch, spin = jax.vmap(one)(
            intents, obs_rows, own_tab, rule_action.intent[slots], rule_action.force_to_ball[slots],
            rule_action.launch[slots], rule_action.spin[slots])
        return IntentAction(
            intent=rule_action.intent.at[slots].set(intents),
            move=rule_action.move,
            force_to_ball=rule_action.force_to_ball.at[slots].set(force),
            launch=rule_action.launch.at[slots].set(launch),
            spin=rule_action.spin.at[slots].set(spin),
        )

    return apply


__all__ = [
    "INTENT_NAMES",
    "NUM_INTENTS",
    "make_action_adapter",
    "make_mask_fn",
    "INTENT_CHALLENGE",
    "INTENT_CLEAR",
    "INTENT_CONTROL",
    "INTENT_PASS",
    "INTENT_SHOT",
]

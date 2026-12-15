"""Flow on-ball choices for the team-mate on the ball: escape pressure, avoid risky passes, find the runner.

Evaluated for the possessor's row only (one pass-candidate set of N receivers), reusing the rule policy's
ground pass controls (lead and rolling power), its strike-inverse power and its lane completion model.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from messi.core.action import INTENT_CONTROL, INTENT_PASS, INTENT_SHOOT
from messi.core.action_mapping import linf_radial_encode
from messi.core.ball import BallPhysics
from messi.core.contact import ContactPhysics
from messi.policies.flow.engine.rule_based import (
    _ground_pass_controls,
    _height_compensated_launch,
    _pass_lane_completion,
    _strike_inverse_power,
)

_BALL_PHYSICS = BallPhysics()
_CONTACT_PHYSICS = ContactPhysics()
REASON_NONE, REASON_RUNNER, REASON_ESCAPE, REASON_RISKY = 0, 1, 2, 3


class OnBallChoice(NamedTuple):
    override: jax.Array          # [] bool
    passer: jax.Array            # [] int32
    target: jax.Array            # [] int32
    force_to_ball: jax.Array     # [2] encoded
    launch: jax.Array            # []
    reason: jax.Array            # [] int32 REASON_*


def onball_choice(observation, rule_action, diagnostics, carrier_mask, value_fn, runner, config):
    """carrier_mask [N]: the flow team's possessor in open play (at most one row true).
    runner [N] bool: an active depth runner. value_fn(xy[..., 2]) -> position value (team frame)."""

    scene = observation.scene
    count = scene.valid.shape[0]
    indices = jnp.arange(count, dtype=jnp.int32)
    has = jnp.any(carrier_mask)
    p = jnp.argmax(carrier_mask).astype(jnp.int32)
    rel = scene.relative_position[p]                         # [N,2] everyone relative to the passer
    ball_rel = scene.ball_relative_position[p]               # [2]
    from_ball = rel - ball_rel[None, :]
    distance = jnp.sqrt(jnp.sum(rel * rel, -1) + 1e-6)
    teammate = scene.teammate[p] & scene.valid & (indices != p) & (~observation.is_goalkeeper)
    opponent = scene.opponent[p] & scene.valid

    completion = _pass_lane_completion(from_ball, from_ball, opponent, config.rule)
    gap = rel[:, None, :] - rel[None, :, :]
    space = jnp.sqrt(jnp.min(jnp.where(opponent[None, :], jnp.sum(gap * gap, -1), jnp.inf), axis=-1) + 1e-6)
    passer_xy = scene.position_team[p]
    receiver_xy = passer_xy[None, :] + rel
    gain = value_fn(receiver_xy) - value_fn(scene.ball_position_team[p])
    onside = ~observation.prospective_offside
    in_range = (distance >= config.pass_min_m) & (distance <= config.pass_max_m)
    safe = (teammate & onside & in_range & (completion >= config.safe_completion)
            & (space >= config.safe_receiver_space_m))
    score = (completion + config.pass_gain_weight * jnp.clip(gain, -0.3, 0.6)
             + config.pass_space_weight * jnp.clip(space / 10.0, 0.0, 1.0))
    best_safe = jnp.argmax(jnp.where(safe, score, -jnp.inf)).astype(jnp.int32)
    has_safe = jnp.any(safe)

    runner_ok = runner & teammate & onside & (completion >= config.runner_completion)
    best_runner = jnp.argmax(jnp.where(runner_ok, completion, -jnp.inf)).astype(jnp.int32)
    has_runner = jnp.any(runner_ok)

    nearest = jnp.sqrt(jnp.min(jnp.where(opponent, scene.distance_squared[p], jnp.inf)) + 1e-6)
    intent = rule_action.intent[p]
    ground = observation.ball_height <= 0.5
    pass_ok = diagnostics.availability[p, INTENT_PASS] & ground & has
    runner_pass = jnp.bool_(config.pass_to_runner) & pass_ok & has_runner & (intent != INTENT_SHOOT)
    escape = (jnp.bool_(config.escape_pass) & pass_ok & has_safe & (nearest < config.escape_pressure_m)
              & (intent == INTENT_CONTROL))
    risky = (jnp.bool_(config.replace_risky_pass) & pass_ok & has_safe & (intent == INTENT_PASS)
             & (diagnostics.pass_completion[p] < config.risky_completion)
             & (completion[best_safe] >= diagnostics.pass_completion[p] + 0.2))
    target = jnp.where(runner_pass, best_runner, best_safe)
    reason = jnp.where(runner_pass, REASON_RUNNER, jnp.where(escape, REASON_ESCAPE,
                                                             jnp.where(risky, REASON_RISKY, REASON_NONE)))
    override = reason != REASON_NONE

    # Ground pass controls toward the chosen receiver (rule law: lead, rolling power, strike inverse).
    speed_max = jnp.float32(config.rule.kick_speed_max_mps)
    direction, power = _ground_pass_controls(
        from_ball[target][None, :], (scene.velocity_team[target] - scene.velocity_team[p])[None, :],
        config.rule, ball_physics=_BALL_PHYSICS, passer_position=scene.ball_position_team[p],
        release_speed_max_mps=speed_max, boundary_safe_ground=jnp.bool_(True),
    )
    direction, power = direction[0], power[0]
    if config.rule.pass_power_strike_inverse:
        ball3 = jnp.concatenate((scene.ball_velocity_team[p], jnp.reshape(observation.ball_vertical_velocity, (1,))))
        player3 = jnp.concatenate((scene.velocity_team[p], jnp.zeros(1, jnp.float32)))
        power = jnp.clip(_strike_inverse_power(ball3, player3, direction, power * speed_max,
                                               _CONTACT_PHYSICS, _BALL_PHYSICS), 0.05, 1.0)
    launch = _height_compensated_launch(jnp.float32(-0.65), observation.ball_height, _CONTACT_PHYSICS)
    return OnBallChoice(override, p, target, linf_radial_encode(direction, power), launch, reason)


def apply_onball(action, choice):
    row = (jnp.arange(action.intent.shape[0]) == choice.passer) & choice.override
    return action._replace(
        intent=jnp.where(row, INTENT_PASS, action.intent).astype(jnp.int32),
        force_to_ball=jnp.where(row[:, None], choice.force_to_ball[None, :], action.force_to_ball),
        launch=jnp.where(row, choice.launch, action.launch),
    )


__all__ = ["OnBallChoice", "apply_onball", "onball_choice"]

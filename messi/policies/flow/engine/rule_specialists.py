"""Pure tactical-preference, activation and fatigue-interpolation leaves of the rule policy."""

import jax
import jax.numpy as jnp

from messi.policies.flow.engine.rule_config import (
    RuleTacticalPlan,
    _TACTIC_DIRECT_PASS_GAIN,
    _TACTIC_SHORT_PASS_GAIN,
    _TACTICAL_PROFILE,
    _TACTIC_FATIGUE_FLOOR,
    _TACTIC_FATIGUE_KNEE,
)


def _specialist_pass_bonus(plan, distance, progress, completion, arrival, open_play,
                           short_gain=None, direct_gain=None, own_third=None, own_third_floor=None):
    """Bounded preference score for [N] receiver candidates from metre/dimensionless inputs.

    own_third (passer in his own third) with own_third_floor (per-plan tuple) raises the
    completion a short pass needs for its bonus there; the direct-pass bonus is unchanged.
    """
    short = jnp.clip(distance / 6.0, 0.0, 1.0) * jnp.clip((28.0 - distance) / 12.0, 0.0, 1.0)
    direct = jnp.clip((distance - 18.0) / 16.0, 0.0, 1.0) * jnp.clip(progress / 20.0, 0.0, 1.0)
    safe = (completion >= 0.65) & (arrival >= 0.35)
    if own_third_floor is not None:
        short = jnp.where(
            (~jnp.asarray(own_third, bool)) | (completion >= jnp.asarray(own_third_floor, jnp.float32)[plan]),
            short, 0.0)
    value = completion * (
        (_TACTIC_SHORT_PASS_GAIN if short_gain is None else jnp.asarray(short_gain, jnp.float32))[plan]
        * short * (progress >= -4.0)
        + (_TACTIC_DIRECT_PASS_GAIN if direct_gain is None else jnp.asarray(direct_gain, jnp.float32))[plan]
        * direct
    )
    return jnp.where(open_play & safe, value, 0.0)


def _possession_pressure_escape_bonus(
    scene, passer, plan, relative, completion, arrival, receiver_space,
    legal_receiver, pressure_distance, open_play, plan_mask=0b0100,
):
    """Switch play under pressure when there is no safe forward outlet."""

    pressed = jnp.min(jnp.where(
        scene.opponent[passer], scene.distance_squared[passer], jnp.inf
    )) <= (1.25 * pressure_distance) ** 2
    forward_open = jnp.any(
        legal_receiver
        & (relative[:, 0] >= 8.0)
        & (completion >= 0.78)
        & (arrival >= 0.45)
        & (receiver_space >= pressure_distance)
    )
    opposite_side = (
        scene.position_team[passer, 1] * scene.position_team[:, 1] <= 0.0
    )
    switch = (
        opposite_side
        & (jnp.abs(relative[:, 1]) >= 10.0)
        & (relative[:, 0] >= -4.0)
        & (jnp.sum(relative * relative, axis=-1) <= 38.0**2)
        & (completion >= 0.72)
        & (arrival >= 0.35)
        & (receiver_space >= pressure_distance)
    )
    in_mask = ((jnp.int32(plan_mask) >> jnp.clip(plan, 0, 30)) & 1).astype(bool)
    eligible = in_mask & open_play & pressed & (~forward_open) & switch
    quality = (
        completion
        * jnp.clip(jnp.abs(relative[:, 1]) / 20.0, 0.0, 1.0)
        * jnp.clip(receiver_space / (2.0 * pressure_distance), 0.0, 1.0)
    )
    return jnp.where(eligible, 2.0 * quality, 0.0)


def _possession_midfield_outlet_bonus(
    scene, passer, plan, relative, completion, arrival, receiver_space,
    legal_receiver, open_play, pressure_distance,
):
    """Prefer a secure receiver just beyond halfway over another deep recycle."""

    receiver_x = scene.position_team[:, 0]
    eligible = (
        (plan == int(RuleTacticalPlan.POSSESSION)) & open_play
        & (scene.position_team[passer, 0] >= -30.0)
        & (scene.position_team[passer, 0] <= 0.0)
        & legal_receiver
        & (receiver_x >= 0.0) & (receiver_x <= 25.0)
        & (relative[:, 0] >= 8.0) & (relative[:, 0] <= 30.0)
        & (completion >= 0.82) & (arrival >= 0.45)
        & (receiver_space >= pressure_distance)
    )
    quality = completion * jnp.clip(
        receiver_space / (2.0 * pressure_distance), 0.0, 1.0
    )
    return jnp.where(eligible, 2.0 * quality, 0.0)


def _possession_halfspace_entry_bonus(
    scene, passer, plan, relative, completion, arrival, receiver_space,
    legal_receiver, open_play, pressure_distance,
):
    """Use a safe inward pass after drawing the defense toward a wide carrier."""

    passer_y = scene.position_team[passer, 1]
    receiver_y = scene.position_team[:, 1]
    receiver_x = scene.position_team[:, 0]
    inward = (
        jnp.abs(passer_y) >= 12.0
    ) & (
        jnp.abs(receiver_y) + 5.0 <= jnp.abs(passer_y)
    )
    eligible = (
        (plan == int(RuleTacticalPlan.POSSESSION)) & open_play
        & (scene.position_team[passer, 0] >= 8.0)
        & legal_receiver & inward
        & (relative[:, 0] >= 5.0)
        & (receiver_x >= 20.0) & (receiver_x <= 46.0)
        & (jnp.sum(relative * relative, axis=-1) <= 26.0**2)
        & (completion >= 0.75) & (arrival >= 0.4)
        & (receiver_space >= pressure_distance)
    )
    quality = completion * jnp.clip(relative[:, 0] / 14.0, 0.0, 1.0)
    return jnp.where(eligible, 1.5 * quality, 0.0)


def _tiki_chain_bonus(
    scene, passer, plan, relative, completion, arrival, receiver_space,
    legal_receiver, prospective_offside, open_play, pressure_distance, min_passer_x=10.0,
):
    """Favor a short forward receiver with another nearby forward outlet.

    Applies from passer x >= min_passer_x (team frame, metres; designed 10 m, the opponent half).
    """

    next_relative = scene.relative_position
    next_distance_squared = jnp.sum(next_relative * next_relative, axis=-1)
    next_outlet = (
        scene.teammate & (~prospective_offside)[None, :]
        & (next_relative[..., 0] >= 3.0)
        & (next_relative[..., 0] <= 12.0)
        & (next_distance_squared <= 16.0**2)
        & (receiver_space[None, :] >= 0.75 * pressure_distance)
    )
    has_next_outlet = jnp.any(next_outlet, axis=-1)
    distance_squared = jnp.sum(relative * relative, axis=-1)
    eligible = (
        (plan == int(RuleTacticalPlan.TIKI_TAKA)) & open_play
        & (scene.position_team[passer, 0] >= jnp.float32(min_passer_x))
        & legal_receiver & (relative[:, 0] >= 3.0)
        & (distance_squared <= 16.0**2)
        & (completion >= 0.75) & (arrival >= 0.35)
        & (receiver_space >= 0.75 * pressure_distance)
        & has_next_outlet
    )
    quality = completion * (0.8 + 0.8 * jnp.clip(relative[:, 0] / 10.0, 0.0, 1.0))
    return jnp.where(eligible, quality, 0.0)


def _tiki_press_break_bonus(
    scene, passer, plan, relative, completion, arrival, receiver_space,
    legal_receiver, open_play, pressure_distance,
):
    """Find a safe forward outlet beyond a compact press before recycling."""

    passer_x = scene.position_team[passer, 0]
    nearby_pressers = (
        scene.opponent[passer]
        & (scene.distance_squared[passer] <= 12.0**2)
    )
    # Opponent rows use the opposite attack frame. Measure their line in the
    # passer's frame before comparing it with a teammate receiver.
    presser_x_in_passer_frame = (
        scene.position_team[passer, 0] + scene.relative_position[passer, :, 0]
    )
    press_line_x = jnp.max(jnp.where(
        nearby_pressers, presser_x_in_passer_frame, -jnp.inf
    ))
    eligible = (
        (plan == int(RuleTacticalPlan.TIKI_TAKA)) & open_play
        & (passer_x >= -30.0) & (passer_x <= 25.0)
        & (jnp.sum(nearby_pressers.astype(jnp.int32)) >= 2)
        & legal_receiver
        & (relative[:, 0] >= 12.0) & (relative[:, 0] <= 30.0)
        & (scene.position_team[:, 0] >= press_line_x + 3.0)
        & (completion >= 0.75) & (arrival >= 0.4)
        & (receiver_space >= 1.25 * pressure_distance)
    )
    quality = completion * jnp.clip(relative[:, 0] / 24.0, 0.0, 1.0)
    return jnp.where(eligible, 2.0 * quality, 0.0)


def _fresh_receiver_pressure(scene, plan, restart_kind, episode_ticks, config):
    """[N] Gegenpressing/Tiki-Taka press window right after an opponent receives the ball."""
    owner_index = jnp.argmax(scene.possessor)
    opponent_owner = jnp.any(scene.possessor) & (scene.team_id != scene.team_id[owner_index])
    # Window share by design: GEGENPRESSING 1, TIKI_TAKA 0.75, others none. Press
    # intensity (config.plan_press_intensity) moves BALANCE/POSSESSION/TIKI_TAKA
    # toward GEGENPRESSING's full window.
    design = jnp.asarray((0.0, 1.0, 0.0, 0.75), jnp.float32)[plan]
    press = jnp.asarray(config.plan_press_intensity, jnp.float32)[plan]
    is_gegen = plan == int(RuleTacticalPlan.GEGENPRESSING)
    share = jnp.where(is_gegen, design, design + press * (jnp.float32(1.0) - design))
    window = jnp.asarray(config.fresh_receiver_pressure_control_ticks, jnp.float32) * share
    return (
        scene.ball_live & opponent_owner & (restart_kind == 0)
        & (share > 0.0)
        & (episode_ticks > 0)
        & (episode_ticks <= window)
    )


def _effective_tactical_profile(
    player_tactical_plan: jax.Array, stamina_long: jax.Array
) -> jax.Array:
    """Interpolate aggressive tactical deviations toward BALANCE as long-term stamina drops."""

    raw = _TACTICAL_PROFILE[player_tactical_plan]
    reserve = jnp.clip(
        jnp.asarray(stamina_long, jnp.float32) / _TACTIC_FATIGUE_KNEE,
        0.0,
        1.0,
    )
    reserve = reserve * reserve * (jnp.float32(3.0) - jnp.float32(2.0) * reserve)
    floor = _TACTIC_FATIGUE_FLOOR[player_tactical_plan]
    intensity = floor + (jnp.float32(1.0) - floor) * reserve
    neutral = _TACTICAL_PROFILE[jnp.int32(RuleTacticalPlan.BALANCE)]
    return neutral + intensity[:, None] * (raw - neutral)

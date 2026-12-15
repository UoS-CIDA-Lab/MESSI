"""Receiver bonus and possession macro-value leaves of the rule policy."""

import jax
import jax.numpy as jnp

from messi.policies.flow.engine.rule_config import RulePolicyConfig
from messi.core.action import INTENT_SHOOT, INTENT_PASS, INTENT_CONTROL


def _inside_box_receiver_score_bonus(
    carrier_shot_quality: jax.Array,
    receiver_shot_quality: jax.Array,
    receiver_completion: jax.Array,
    receiver_in_service_zone: jax.Array,
    carrier_inside_box: jax.Array,
    config: "RulePolicyConfig",
) -> jax.Array:
    """Selection bonus for safe entry/link passes that create a better shot inside the box."""

    gain = jnp.maximum(
        jnp.asarray(receiver_shot_quality, jnp.float32)
        - jnp.asarray(carrier_shot_quality, jnp.float32),
        jnp.float32(0.0),
    )
    return jnp.where(
        jnp.asarray(receiver_in_service_zone, jnp.bool_)
        & (
            jnp.asarray(carrier_inside_box, jnp.bool_)
            | (
                (receiver_completion >= config.pass_completion_threshold)
                & (receiver_shot_quality >= config.shot_quality_threshold)
            )
        ),
        jnp.asarray(config.inside_box_receiver_shot_gain, jnp.float32)
        * jnp.asarray(receiver_completion, jnp.float32)
        * gain,
        jnp.float32(0.0),
    )


def _release_urgency_control_scale(
    possession_episode_ticks: jax.Array,
    viable_release: jax.Array,
    config: "RulePolicyConfig",
) -> jax.Array:
    """Gradually lower the CONTROL value only in long possessions that have a viable release."""

    elapsed = jnp.asarray(possession_episode_ticks, jnp.float32)
    start = jnp.float32(config.release_urgency_start_ticks)
    duration = jnp.maximum(
        jnp.float32(
            config.release_urgency_full_ticks - config.release_urgency_start_ticks
        ),
        jnp.float32(1.0),
    )
    progress = jnp.clip((elapsed - start) / duration, 0.0, 1.0)
    scale = jnp.float32(1.0) - progress * (
        jnp.float32(1.0) - jnp.float32(config.release_urgency_control_floor)
    )
    return jnp.where(jnp.asarray(viable_release, jnp.bool_), scale, jnp.float32(1.0))


def _box_possession_macro_values(
    pass_value: jax.Array,
    control_value: jax.Array,
    carrier_shot_quality: jax.Array,
    receiver_shot_quality: jax.Array,
    target_completion: jax.Array,
    inside_attacking_box: jax.Array,
    target_in_service_zone: jax.Array,
    config: "RulePolicyConfig",
) -> tuple[jax.Array, jax.Array]:
    """Inside the box, discount only recycling passes and CONTROL that do not create a better shot."""

    receiver_gain = jnp.maximum(
        receiver_shot_quality - carrier_shot_quality, jnp.float32(0.0)
    )
    creates_better_shot = target_in_service_zone & (receiver_gain > 0.0)
    box_pass_value = jnp.where(
        creates_better_shot,
        jnp.clip(
            pass_value
            + jnp.asarray(config.inside_box_receiver_shot_gain, jnp.float32)
            * target_completion
            * receiver_gain,
            0.0,
            1.0,
        ),
        pass_value * jnp.asarray(config.inside_box_recycle_pass_scale, jnp.float32),
    )
    return (
        jnp.where(inside_attacking_box, box_pass_value, pass_value),
        jnp.where(
            inside_attacking_box,
            control_value
            * jnp.asarray(config.inside_box_control_macro_scale, jnp.float32),
            control_value,
        ),
    )


def _select_receiver(
    pass_score, safe_receiver, box_receiver_bonus, lane_completion,
    receiver_space_score, specialist_preference, pass_actor_valid,
    scene, restart_kind, pass_actor, config,
):
    """Return score, int32[] target and bool[] validity from the [N] scores after the safety gate.

    N>=1 and scene positions are SI/team-frame. The caller computes the safety mask.
    Ties go to the first slot; if every slot is unsafe, score=-inf, target=0, validity=false.
    No further input validation or separate physics gate is applied.
    """
    has_box_improvement = jnp.any(
        safe_receiver & (box_receiver_bonus > 0.0)
        & (lane_completion >= config.pass_completion_threshold)
    )
    box_entry_ranking = (
        has_box_improvement & scene.ball_live[pass_actor] & (restart_kind[pass_actor] == 0)
        & (scene.position_team[pass_actor, 0] >= 0.0)
    )
    pass_score = pass_score - jnp.where(
        box_entry_ranking,
        0.25 * jnp.maximum(receiver_space_score - 2.0 * config.pressure_distance_m, 0.0),
        0.0,
    )
    pass_score = pass_score + jnp.where(has_box_improvement, 0.0, specialist_preference)
    pass_score = jnp.where(safe_receiver, pass_score, -jnp.inf)
    target_scalar = jnp.argmax(pass_score).astype(jnp.int32)
    has_target_scalar = pass_actor_valid & jnp.any(safe_receiver)
    return pass_score, target_scalar, has_target_scalar


def _select_possession_macro(
    shot_ready, shot_macro_value, has_target, availability, macro_pass_viable,
    pass_dwell_met, quick_relay, carry_release, pass_macro_value,
    pressure_escape_release, control_macro_value, forced_close_shot,
):
    """Pick SHOOT/PASS/CONTROL from [N] eligibility, keeping the tie order and forced shots.

    availability is an [N,5] intent mask. Returns bool[N] availability and int32[N]
    intent. If nothing is available, availability=false and the fallback slot-0 intent
    stays SHOOT; the caller decides whether to apply it. Consumes no random key.
    """
    macro_value = jnp.stack(
        (
            jnp.where(shot_ready, shot_macro_value, -jnp.inf),
            jnp.where(
                has_target
                & availability[:, INTENT_PASS]
                & macro_pass_viable
                & (pass_dwell_met | quick_relay)
                & carry_release,
                pass_macro_value,
                -jnp.inf,
            ),
            jnp.where(
                availability[:, INTENT_CONTROL] & (~pressure_escape_release),
                control_macro_value,
                -jnp.inf,
            ),
        ),
        axis=-1,
    )
    macro_available = jnp.any(jnp.isfinite(macro_value), axis=-1)
    macro_choice = jnp.argmax(macro_value, axis=-1)
    macro_intent = jnp.take(
        jnp.asarray((INTENT_SHOOT, INTENT_PASS, INTENT_CONTROL), jnp.int32),
        macro_choice,
    )
    macro_intent = jnp.where(
        shot_ready & forced_close_shot,
        jnp.int32(INTENT_SHOOT),
        macro_intent,
    )
    return macro_available, macro_intent

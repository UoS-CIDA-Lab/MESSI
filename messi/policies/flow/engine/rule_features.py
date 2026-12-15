"""Fixed-shape feature, coordinate and area-test leaves of the rule policy."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from messi.environment.observation import SharedScene
from messi.policies.flow.engine.rule_config import RulePolicyConfig


class _RulePolicyFeatures(NamedTuple):
    """Policy-only fixed-shape features shared by several intent decisions."""

    ball_distance_squared: jax.Array
    nearest_opponent_distance_squared: jax.Array
    receiver_space: jax.Array


def _policy_features(scene: SharedScene) -> _RulePolicyFeatures:
    opponent_distance_squared = jnp.where(
        scene.opponent, scene.distance_squared, jnp.inf
    )
    nearest_opponent_distance_squared = jnp.min(opponent_distance_squared, axis=-1)
    return _RulePolicyFeatures(
        ball_distance_squared=jnp.sum(
            scene.ball_relative_position * scene.ball_relative_position, axis=-1
        ),
        nearest_opponent_distance_squared=nearest_opponent_distance_squared,
        receiver_space=jnp.sqrt(nearest_opponent_distance_squared + 1.0e-6),
    )


def _target_relative_velocity(scene: SharedScene, target: jax.Array) -> jax.Array:
    """Team-frame velocity relative to the selected teammate only."""

    return scene.velocity_team[target] - scene.velocity_team


def _receiver_arrival_eta(
    pass_distance: jax.Array,
    max_speed: jax.Array,
    config: RulePolicyConfig,
) -> jax.Array:
    """Receiver travel-time prior from a fraction of the pass distance plus a fixed forward lead.

    This is not an ETA measured from the receiver's actual position to the planned target.
    By default the distance term is unused and only the forward lead counts as travel distance.
    """

    receiver_travel = jnp.asarray(
        config.receiver_arrival_distance_fraction, dtype=jnp.float32
    ) * pass_distance + jnp.asarray(
        config.planned_receiver_forward_lead_m, dtype=jnp.float32
    )
    return receiver_travel / jnp.maximum(max_speed, jnp.float32(1.0e-3))


def _inside_attacking_penalty_area(
    position_team: jax.Array,
    config: "RulePolicyConfig",
) -> jax.Array:
    """Test for the attacking penalty area in authoritative SI coordinates attacking +x."""

    return (
        position_team[:, 0]
        >= jnp.asarray(
            config.field_half_length_m - config.penalty_area_length_m, jnp.float32
        )
    ) & (
        jnp.abs(position_team[:, 1])
        <= jnp.asarray(config.penalty_area_half_width_m, jnp.float32)
    )


def _inside_own_penalty_area(scene: SharedScene, config: RulePolicyConfig) -> jax.Array:
    return (
        scene.position_team[:, 0]
        <= -jnp.float32(config.field_half_length_m - config.penalty_area_length_m)
    ) & (
        jnp.abs(scene.position_team[:, 1])
        <= jnp.float32(config.penalty_area_half_width_m)
    )

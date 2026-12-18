"""A shared recurrent actor and separate centralized team value network."""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .features import Features, TEAM_SIZE
from .macro import INTENT_COUNT


CONTINUOUS_DIM = 7


@dataclass(frozen=True)
class NetworkConfig:
    width: int = 64
    hidden: int = 32
    heads: int = 2

    def __post_init__(self):
        if min(self.width, self.hidden, self.heads) < 1 or self.width % self.heads:
            raise ValueError("Use positive network dimensions and a width divisible by heads")


class Memory(NamedTuple):
    hidden: jax.Array
    cell: jax.Array


class DistributionInputs(NamedTuple):
    logits: jax.Array
    mean: jax.Array
    log_std: jax.Array


def empty_memory(config=NetworkConfig()):
    zeros = jnp.zeros((2, TEAM_SIZE, config.hidden), jnp.float32)
    return Memory(zeros, zeros)


def preserve_memory(memory, keep):
    return jax.tree.map(lambda value: jnp.where(keep[None, :, None], value, 0), memory)


def _linear_init(key, fan_in, fan_out):
    scale = jnp.sqrt(2.0 / (fan_in + fan_out))
    return (
        jax.random.normal(key, (fan_in, fan_out), dtype=jnp.float32) * scale,
        jnp.zeros(fan_out, dtype=jnp.float32),
    )


def _linear(layer, value):
    weight, bias = layer
    return value @ weight + bias


def _mlp_init(keys, fan_in, width, fan_out):
    return _linear_init(next(keys), fan_in, width), _linear_init(next(keys), width, fan_out)


def _mlp(layers, x):
    inner, outer = layers
    return _linear(outer, jnp.tanh(_linear(inner, x)))


def _attention(query, keys, values, mask, heads):
    depth = query.shape[-1] // heads
    query = query.reshape((*query.shape[:-1], heads, depth))
    keys = keys.reshape((*keys.shape[:-1], heads, depth))
    logits = jnp.einsum("...hd,...nhd->...hn", query, keys) / jnp.sqrt(float(depth))
    weights = jax.nn.softmax(jnp.where(mask[..., None, :], logits, -1e9), axis=-1)
    weights = jnp.where(mask[..., None, :], weights, 0)
    values = values.reshape((*values.shape[:-1], heads, depth))
    pooled = jnp.einsum("...hn,...nhd->...hd", weights, values)
    return pooled.reshape((*pooled.shape[:-2], heads * depth))


def create_actor(key, features: Features, config=NetworkConfig()):
    keys = iter(jax.random.split(key, 19))
    width, hidden = config.width, config.hidden
    return {
        "self": _mlp_init(keys, features.player.shape[-1], width, width),
        "context": _mlp_init(keys, features.ball.shape[-1] + features.context.shape[-1], width, width),
        "ally": _mlp_init(keys, features.allies.shape[-1], width, width),
        "opponent": _mlp_init(keys, features.opponents.shape[-1], width, width),
        "query": _mlp_init(keys, width * 2, width, width),
        "value": _mlp_init(keys, width, width, width),
        "lstm": (
            _linear_init(next(keys), width * 3 + hidden, 4 * hidden),
            _linear_init(next(keys), hidden * 2, 4 * hidden),
        ),
        "intent": _linear_init(next(keys), hidden, INTENT_COUNT),
        "continuous": _linear_init(next(keys), hidden, CONTINUOUS_DIM),
        "log_std": jnp.full(CONTINUOUS_DIM, -0.5, dtype=jnp.float32),
    }


def _lstm(layer, hidden, cell, x):
    retain, write, output, candidate = jnp.split(
        _linear(layer, jnp.concatenate((x, hidden), axis=-1)), 4, axis=-1
    )
    cell = jax.nn.sigmoid(retain + 1.0) * cell + jax.nn.sigmoid(write) * jnp.tanh(candidate)
    return jax.nn.sigmoid(output) * jnp.tanh(cell), cell


def actor(params, features: Features, memory: Memory, config=NetworkConfig()):
    personal = _mlp(params["self"], features.player)
    situation = _mlp(params["context"], jnp.concatenate((features.ball, features.context), axis=-1))
    local = jnp.concatenate((personal, situation), axis=-1)
    entities = jnp.concatenate((
        _mlp(params["ally"], features.allies), _mlp(params["opponent"], features.opponents)
    ), axis=-2)
    pooled = _attention(_mlp(params["query"], local), entities, _mlp(params["value"], entities),
        jnp.concatenate((features.ally_mask, features.opponent_mask), axis=-1), config.heads)
    embedded = jnp.concatenate((local, pooled), axis=-1)
    hidden0, cell0 = _lstm(params["lstm"][0], memory.hidden[0], memory.cell[0], embedded)
    hidden1, cell1 = _lstm(params["lstm"][1], memory.hidden[1], memory.cell[1], hidden0)
    next_memory = preserve_memory(Memory(jnp.stack((hidden0, hidden1)), jnp.stack((cell0, cell1))),
                                  features.active)
    output = next_memory.hidden[-1]
    return DistributionInputs(
        _linear(params["intent"], output),
        _linear(params["continuous"], output),
        jnp.broadcast_to(jnp.clip(params["log_std"], -3.0, 1.0), (TEAM_SIZE, CONTINUOUS_DIM)),
    ), next_memory


def create_critic(key, features: Features, config=NetworkConfig()):
    keys = iter(jax.random.split(key, 10))
    width = config.width
    return {
        "player": _mlp_init(keys, features.player.shape[-1], width, width),
        "context": _mlp_init(keys, features.context.shape[-1] + features.ball.shape[-1], width, width),
        "query": _mlp_init(keys, width, width, width),
        "value": _mlp_init(keys, width, width, width),
        "out": _mlp_init(keys, width * 2, width, 1),
    }


def critic(params, team_features: Features, config=NetworkConfig()):
    """A team value may combine the entire team batch during training."""
    mask = team_features.active
    observations = jnp.concatenate((team_features.ball, team_features.context), axis=-1)
    context = _mlp(params["context"], observations)
    team_context = jnp.sum(jnp.where(mask[:, None], context, 0), axis=0) / jnp.maximum(1, mask.sum())
    players = _mlp(params["player"], team_features.player)
    pooled = _attention(_mlp(params["query"], team_context), players,
                        _mlp(params["value"], players), mask, config.heads)
    return _mlp(params["out"], jnp.concatenate((team_context, pooled), axis=-1))[0]

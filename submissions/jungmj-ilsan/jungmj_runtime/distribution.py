"""Masked categorical and affine tanh-normal densities."""

from typing import NamedTuple

import jax
import jax.numpy as jnp


class Decision(NamedTuple):
    intent: jax.Array
    latent: jax.Array
    legal: jax.Array
    scale: jax.Array
    log_prob: jax.Array


def categorical(logits, legal):
    fallback = jnp.arange(logits.shape[-1]) == 0
    support = jnp.where(jnp.any(legal, axis=-1, keepdims=True), legal, fallback)
    masked = jnp.where(support, logits, -jnp.inf)
    return masked, support


def _log_jacobian(latent):
    return 2 * (jnp.log(2.0) - latent - jax.nn.softplus(-2 * latent))


def log_probability(params, intent, latent, legal, scale):
    masked, support = categorical(params.logits, legal)
    categorical_active = jnp.count_nonzero(legal, axis=-1) > 1
    safe_intent = jnp.where(categorical_active, intent, jnp.argmax(support, axis=-1))
    logs = jax.nn.log_softmax(masked)
    chosen = jnp.take_along_axis(logs, safe_intent[..., None], axis=-1)[..., 0]
    cat = jnp.where(categorical_active, chosen, 0.0)
    normal = -0.5 * jnp.square((latent - params.mean) * jnp.exp(-params.log_std))
    normal -= params.log_std + 0.5 * jnp.log(2 * jnp.pi)
    log_scale = jnp.log(jnp.where(scale > 0, scale, 1.0))
    cont = jnp.where(scale > 0, normal - _log_jacobian(latent) - log_scale, 0)
    return cat + cont.sum(axis=-1)


def entropy(params, legal, scale, key):
    """Categorical entropy plus a reparameterized transformed entropy sample."""
    masked, support = categorical(params.logits, legal)
    logs = jax.nn.log_softmax(masked)
    cat = -jnp.sum(jnp.exp(logs) * jnp.where(support, logs, 0), axis=-1)
    latent = params.mean + jnp.exp(params.log_std) * jax.random.normal(key, params.mean.shape)
    normal = params.log_std + 0.5 * (1.0 + jnp.log(2 * jnp.pi))
    log_scale = jnp.log(jnp.where(scale > 0, scale, 1.0))
    continuous = jnp.where(scale > 0, normal + _log_jacobian(latent) + log_scale, 0)
    return cat + jnp.sum(continuous, axis=-1)


def select(params, legal, scale, key, deterministic):
    masked, _ = categorical(params.logits, legal)
    if deterministic:
        intent = jnp.argmax(masked, axis=-1).astype(jnp.int32)
        latent = params.mean
    else:
        cat_key, cont_key = jax.random.split(key)
        intent = jax.random.categorical(cat_key, masked).astype(jnp.int32)
        latent = params.mean + jnp.exp(params.log_std) * jax.random.normal(cont_key, params.mean.shape)
    latent = jnp.where(scale > 0, latent, 0)
    return Decision(intent, latent, legal, scale, log_probability(params, intent, latent, legal, scale))


def active_decision(decision):
    return (jnp.count_nonzero(decision.legal, axis=-1) > 1) | jnp.any(decision.scale > 0, axis=-1)

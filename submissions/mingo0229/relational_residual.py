"""Shared inference for global, local, and graph-attention CF2 residual actors."""
import jax.numpy as jnp

if __package__:
    from . import hybrid_repair as H
else:
    import hybrid_repair_model as H


def expand_support_actor(params):
    """Retain the two movement outputs and initialize kick corrections to zero."""
    if "entity" not in params or params["w2"].shape != (32, 2):
        raise ValueError("Expected a pretrained two-output support actor")
    return {**params, "w2": jnp.pad(params["w2"], ((0, 0), (0, 2))),
            "b2": jnp.pad(params["b2"], (0, 2)),
            "log_std": jnp.concatenate([params["log_std"], jnp.full((2,), -2.)])}


def masks(obs, roster, action):
    support = H.support_rows(obs, roster, action)
    kick = H.learnable_rows(obs, roster) & ((action.intent == 2) | (action.intent == 3))
    return support | kick, jnp.stack([support, support, kick, kick], axis=-1)


def correct(action, pre, used, scale=1.):
    move = H.correct(action, pre[..., :2], used[..., 0], scale).move
    force = H.correct(action, pre, used[..., 2], scale).force_to_ball
    return action._replace(move=move, force_to_ball=force)


def deterministic(params, obs, roster, action, scale=1.):
    _, used = masks(obs, roster, action)
    features = H.relational_features(obs, roster, action)
    return correct(action, H.network(params, features), used, scale)

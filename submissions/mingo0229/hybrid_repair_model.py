"""Small shared residual actor for CF2, reused by training and code submission.

The network observes public SI observations and the rule's proposed action.
Four bounded corrections alter field-player movement and ball-force angle/power;
goalkeepers retain the exact rule action. The critic is training-only.
"""
from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

FORMAT = "rl-messi.hybrid-repair/2"
MOVE_BOUND = 0.10
FORCE_ANGLE_BOUND = 0.10
FORCE_POWER_BOUND = 0.15
LOG_STD_MIN, LOG_STD_MAX = -4.0, -0.5


def features(observations, roster, action):
    """Public one-team or all-team SI rows -> shared player features [...,41]."""
    me = observations.self_state.player_index.astype(jnp.int32)
    team = roster.team_id[me]
    own = roster.team_id[None, :] == team[:, None]
    active = observations.players.on_pitch & ~observations.players.sent_off
    own = own & active
    other = ~own & active
    relative = observations.players.relative_position / jnp.array([105.0, 68.0])
    average = lambda mask: jnp.sum(relative * mask[..., None], axis=1) / jnp.maximum(mask.sum(1, keepdims=True), 1)
    distance = jnp.linalg.norm(relative, axis=-1)
    nonself = jnp.arange(active.shape[-1])[None, :] != me[:, None]
    nearest = jnp.stack([jnp.min(jnp.where(own & nonself, distance, 2.0), axis=1),
                         jnp.min(jnp.where(other, distance, 2.0), axis=1)], axis=-1)
    row = jnp.arange(me.shape[0])
    possessor = observations.players.possessor
    control = jnp.stack([jnp.any(possessor & own, axis=1), possessor[row, me],
                         jnp.any(possessor & other, axis=1)], axis=-1)
    score = observations.match.score
    score = jnp.stack([score[row, team], score[row, 1 - team]], axis=-1) / 5.0
    rule = jnp.concatenate([jax.nn.one_hot(action.intent, 6), action.move,
                            action.force_to_ball, action.launch[:, None], action.spin], axis=-1)
    out = jnp.concatenate([
        observations.self_state.position / jnp.array([52.5, 34.0]),
        observations.self_state.velocity / 10.0,
        observations.ball.relative_state / jnp.array([105., 68., 5., 30., 30., 30., 100., 100., 100.]),
        average(own), average(other), nearest, control.astype(jnp.float32), score,
        jnp.minimum(observations.possession.control_ticks[:, None] / 100.0, 1.0),
        observations.ball.live[:, None], observations.restart.kind[:, None] / 10.0,
        observations.valid[:, None], rule], axis=-1)
    return jnp.where(observations.valid[:, None], out, 0.).astype(jnp.float32)


def relational_features(observations, roster, action):
    base = features(observations, roster, action)
    me = observations.self_state.player_index.astype(jnp.int32)
    players = observations.players
    same = roster.team_id[None, :] == roster.team_id[me, None]
    active = players.on_pitch & ~players.sent_off & observations.valid[:, None]
    neighbors = active & (jnp.arange(active.shape[1])[None, :] != me[:, None])
    roles = jnp.stack((same, players.possessor, players.offside,
                       jnp.broadcast_to(roster.is_goalkeeper, active.shape), neighbors), axis=-1)
    tokens = jnp.concatenate((players.relative_position / 30., players.relative_velocity / 10., roles), axis=-1)
    return jnp.concatenate((base, tokens.reshape(me.shape[0], -1)), axis=-1)


def init_support_actor(key, kind):
    if kind not in ("attention", "gnn", "graph_attention"):
        raise ValueError(f"Unknown relational actor: {kind}")
    head, tokens, context = jax.random.split(key, 3)
    params = init_network(head, 41 + 16, 2, actor=True)
    params["entity"] = jax.random.normal(tokens, (8, 16)) / jnp.sqrt(8.)
    name = "query" if kind == "attention" else "edge_context"
    params[name] = jax.random.normal(context, (41, 16)) / jnp.sqrt(41.)
    if kind == "graph_attention":
        # Shared edge score, conditioned on the receiver through edge_context.
        params["attention_vector"] = jax.random.normal(jax.random.fold_in(key, 7), (16,)) / 4.
    return params


def graph_weights(messages, neighbors, vector):
    """Masked attention on the proximity graph. Isolated players receive zero."""
    logits = messages @ vector
    return jax.nn.softmax(jnp.where(neighbors, logits, -1e9), axis=-1) * neighbors


def init_network(key, inputs, outputs, *, actor=False):
    keys = jax.random.split(key, 3)
    sizes = (inputs, 64, 32, outputs)
    params = {}
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        params[f"w{i}"] = (jax.random.normal(keys[i], (a, b)) * jnp.sqrt(2.0 / a)
                            if i < 2 else jnp.zeros((a, b)))
        params[f"b{i}"] = jnp.zeros((b,))
    if actor:
        params["log_std"] = jnp.full((outputs,), -1.5)
    return params


def network(params, inputs):
    if "entity" in params:
        own = inputs[..., :41]
        tokens = inputs[..., 41:].reshape((*own.shape[:-1], -1, 9))
        encoded = tokens[..., :8] @ params["entity"]
        mask = tokens[..., 8] > 0
        if "query" in params:
            # Attention over every observable player, conditioned on the observer.
            messages = jnp.tanh(encoded)
            query = jnp.tanh(own @ params["query"])
            logits = (messages * query[..., None, :]).sum(-1) / 4.
            weights = jax.nn.softmax(jnp.where(mask, logits, -1e9), axis=-1) * mask
        else:
            # One shared message-passing layer on a directed 24 m proximity graph.
            messages = jnp.tanh(encoded + (own @ params["edge_context"])[..., None, :])
            neighbors = mask & (jnp.square(tokens[..., :2]).sum(-1) <= (24. / 30.)**2)
            if "attention_vector" in params:
                weights = graph_weights(messages, neighbors, params["attention_vector"])
            else:
                weights = neighbors / jnp.maximum(neighbors.sum(-1, keepdims=True), 1)
        inputs = jnp.concatenate((own, (weights[..., None] * messages).sum(-2)), axis=-1)
    x = jnp.tanh(inputs @ params["w0"] + params["b0"])
    x = jnp.tanh(x @ params["w1"] + params["b1"])
    return x @ params["w2"] + params["b2"]


def used_dimensions(action):
    force = (action.intent >= 1) & (action.intent <= 4)
    return jnp.stack([jnp.ones_like(force), jnp.ones_like(force), force, force], axis=-1)


def learnable_rows(observations, roster):
    """The same public eligibility mask is used during learning and deployment."""
    me = observations.self_state.player_index.astype(jnp.int32)
    row = jnp.arange(me.shape[0])
    active = observations.players.on_pitch[row, me] & ~observations.players.sent_off[row, me]
    return observations.valid & active & ~roster.is_goalkeeper[me]


def support_rows(observations, roster, action):
    me = observations.self_state.player_index.astype(jnp.int32)
    own = roster.team_id[None, :] == roster.team_id[me, None]
    holder = observations.players.possessor
    return (learnable_rows(observations, roster) & observations.ball.live & (action.intent == 0)
            & (own & holder).any(axis=1) & ~holder[jnp.arange(me.shape[0]), me])


def log_probability(params, mean, pre, used):
    log_std = jnp.clip(params["log_std"], LOG_STD_MIN, LOG_STD_MAX)
    terms = -.5 * jnp.square((pre - mean) * jnp.exp(-log_std)) - log_std - .5 * jnp.log(2 * jnp.pi)
    # The deterministic transform from latent correction to engine action is
    # unchanged between old/new policies; latent density is the PPO contract.
    return jnp.sum(terms * used, axis=-1)


def correct(action, pre, eligible, scale=1.0):
    correction = jnp.tanh(pre) * jnp.asarray(scale, jnp.float32)
    if pre.shape[-1] == 2:
        move = jnp.clip(action.move + .06 * correction, -1., 1.)
        return action._replace(move=jnp.where(eligible[..., None], move, action.move))
    move = jnp.clip(action.move + MOVE_BOUND * correction[..., :2], -1., 1.)
    angle = FORCE_ANGLE_BOUND * correction[..., 2]
    x, y = action.force_to_ball[..., 0], action.force_to_ball[..., 1]
    force = jnp.stack([jnp.cos(angle) * x - jnp.sin(angle) * y,
                       jnp.sin(angle) * x + jnp.cos(angle) * y], axis=-1)
    force = jnp.clip(force * (1 + FORCE_POWER_BOUND * correction[..., 3, None]), -1., 1.)
    enabled = eligible & (action.intent >= 1) & (action.intent <= 4)
    return action._replace(move=jnp.where(eligible[..., None], move, action.move),
                           force_to_ball=jnp.where(enabled[..., None], force, action.force_to_ball))


def deterministic(params, observations, roster, action, scale=1.0):
    if "entity" in params:
        return correct(action, network(params, relational_features(observations, roster, action)),
                       support_rows(observations, roster, action), scale)
    return correct(action, network(params, features(observations, roster, action)),
                   learnable_rows(observations, roster), scale)


def save(path, params, metadata):
    path = Path(path)
    with path.open("xb") as stream:
        np.savez(stream, **{key: np.asarray(value) for key, value in params.items()},
                 __meta__=np.array(json.dumps({"format": FORMAT, **metadata}, ensure_ascii=False)))


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive["__meta__"]))
        if meta.get("format") != FORMAT:
            raise ValueError("Unsupported hybrid residual checkpoint")
        params = {key: jnp.asarray(archive[key]) for key in archive.files if key != "__meta__"}
    return params, meta

"""Actor, per-agent utility, and monotonic mixer for team FACMAC.

The actor has exactly the B50 behaviour-cloning structure
(529 -> 256 tanh -> 256 tanh -> 6 logits + 7 pre-tanh controls), so a B50
checkpoint initialises it bit-exactly. Utilities are shared across the 11
agents (slot one-hot is already in the features). The mixer is a QMIX-style
state-conditioned hypernetwork with non-negative weights, as in FACMAC's
default monotonic mixer. Twin critics (two utility+mixer sets, min target)
are our TD3-style addition, not part of the original FACMAC.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

NUM_INTENTS = 6
NUM_CONTROLS = 7
MOVE = 0


def dense_init(key, fan_in, fan_out, scale=1.0):
    bound = scale * np.sqrt(6.0 / (fan_in + fan_out))
    return {
        "w": jax.random.uniform(key, (fan_in, fan_out), minval=-bound, maxval=bound),
        "b": jnp.zeros((fan_out,), jnp.float32),
    }


def dense(p, x):
    return x @ p["w"] + p["b"]


# ---------------------------------------------------------------- actor

def load_b50_actor(path) -> dict:
    """B50 layout (parameter_0..7); an optional kick head is stored as kick_w/kick_b."""
    with np.load(path, allow_pickle=False) as artifact:
        leaves = [jnp.asarray(artifact[f"parameter_{i}"], jnp.float32) for i in range(8)]
        kick = ({"w": jnp.asarray(artifact["kick_w"], jnp.float32),
                 "b": jnp.asarray(artifact["kick_b"], jnp.float32)}
                if "kick_w" in artifact.files else None)
        if kick is not None:
            for name in ("tower_0", "tower_1"):
                if f"kick_{name}_w" in artifact.files:
                    kick[name] = {"w": jnp.asarray(artifact[f"kick_{name}_w"], jnp.float32),
                                  "b": jnp.asarray(artifact[f"kick_{name}_b"], jnp.float32)}
        decision = ({name: {"w": jnp.asarray(artifact[f"decision_{name}_w"], jnp.float32),
                            "b": jnp.asarray(artifact[f"decision_{name}_b"], jnp.float32)}
                     for name in DECISION_LAYERS}
                    if "decision_out_w" in artifact.files else None)
        keeper = (b50_from_leaves([jnp.asarray(artifact[f"keeper_parameter_{i}"], jnp.float32) for i in range(8)])
                  if "keeper_parameter_0" in artifact.files else None)
        if keeper is not None and "keeper_gate_w" in artifact.files:
            keeper["gate"] = {"w": jnp.asarray(artifact["keeper_gate_w"], jnp.float32),
                              "b": jnp.asarray(artifact["keeper_gate_b"], jnp.float32)}
        deadzone = (float(artifact["keeper_force_deadzone"])
                    if "keeper_force_deadzone" in artifact.files else None)
    actor = {
        "controls": {"b": leaves[0], "w": leaves[1]},
        "intent": {"b": leaves[2], "w": leaves[3]},
        "layer_0": {"b": leaves[4], "w": leaves[5]},
        "layer_1": {"b": leaves[6], "w": leaves[7]},
    }
    if kick is not None:
        actor["kick"] = kick
    if decision is not None:
        actor["decision"] = decision
    if keeper is not None:
        actor["keeper"] = keeper
    if deadzone is not None:
        actor["keeper_force_deadzone"] = jnp.float32(deadzone)
    return actor


# ---------------------------------------------------------------- keeper module
#
# Optional (present iff params has "keeper"): an independent B50-layout network
# (529 -> 256 -> 256, intent 6 + controls 7, same input normalisation) that
# replaces the shared actor's intent and controls on goalkeeper rows only.
# Field rows are untouched, so an actor without the key behaves exactly as before.
# Stored as keeper_parameter_0..7 in the B50 order.
# Optional "keeper_force_deadzone" (scalar, npz key of the same name): keeper
# force_to_ball (controls 2:4) is set to exactly 0 when its L-inf power is below
# it. Optional keeper["gate"] (256 -> 1, npz keeper_gate_w/_b): a learned force
# on/off logit; logit <= 0 sends force_to_ball exactly 0. The rule keeper sends exact 0 for hand claims/parries and the engine treats
# any power > 1e-3 as an aimed redirect, which a tanh regressor cannot hit.

_B50_ORDER = (("controls", "b"), ("controls", "w"), ("intent", "b"), ("intent", "w"),
              ("layer_0", "b"), ("layer_0", "w"), ("layer_1", "b"), ("layer_1", "w"))


def b50_from_leaves(leaves) -> dict:
    out: dict = {}
    for (name, part), leaf in zip(_B50_ORDER, leaves, strict=True):
        out.setdefault(name, {})[part] = leaf
    return out


def b50_leaves(params) -> list:
    return [params[name][part] for name, part in _B50_ORDER]


def keeper_forward(keeper, features, available):
    """Deterministic keeper intent (masked argmax) and tanh controls (force gated if a gate exists)."""
    h = actor_hidden(keeper, features)
    intent = jnp.argmax(masked_logits(dense(keeper["intent"], h), available), -1).astype(jnp.int32)
    controls = jnp.tanh(dense(keeper["controls"], h))
    if "gate" in keeper:
        on = dense(keeper["gate"], h) > 0.0
        controls = controls.at[..., 2:4].set(jnp.where(on, controls[..., 2:4], 0.0))
    return intent, controls


def route_keeper(actor, features, available, is_gk, intent, controls):
    """Replace goalkeeper rows with the keeper module's action (no-op without it)."""
    if "keeper" not in actor:
        return intent, controls
    if "keeper_on" in actor:  # league stacks: slots without a keeper module carry a dummy one, switched off
        is_gk = is_gk & actor["keeper_on"]
    k_intent, k_controls = keeper_forward(actor["keeper"], features, available)
    if "keeper_force_deadzone" in actor:
        weak = jnp.max(jnp.abs(k_controls[..., 2:4]), -1, keepdims=True) < actor["keeper_force_deadzone"]
        k_controls = k_controls.at[..., 2:4].set(jnp.where(weak, 0.0, k_controls[..., 2:4]))
    return (jnp.where(is_gk, k_intent, intent).astype(intent.dtype),
            jnp.where(is_gk[..., None], k_controls, controls))


def actor_hidden(params, features):
    h = jnp.tanh(dense(params["layer_0"], features))
    return jnp.tanh(dense(params["layer_1"], h))


# ---------------------------------------------------------------- decision tower
#
# Optional (present iff params has "decision"): a separate tanh tower from the
# actor features whose output is added to the B50 intent logits only for
# players who can kick now (PASS or SHOT available, i.e. the ball carrier at a
# decision state). The output layer starts at zero, so a fresh tower leaves the
# policy unchanged. Trained by AggreVaTe with the B50 body frozen.

DECISION_LAYERS = ("tower_0", "tower_1", "out")
_PASS, _SHOT = 2, 3


def init_decision_tower(key, width, hidden=256):
    k = jax.random.split(key, 2)
    return {"tower_0": dense_init(k[0], width, hidden), "tower_1": dense_init(k[1], hidden, hidden),
            "out": {"w": jnp.zeros((hidden, NUM_INTENTS), jnp.float32),
                    "b": jnp.zeros((NUM_INTENTS,), jnp.float32)}}


def intent_logits(params, features, h, available):
    """Intent logits (unmasked): B50 head plus the decision-tower correction
    where PASS or SHOT is available."""
    logits = dense(params["intent"], h)
    if "decision" not in params:
        return logits
    d = params["decision"]
    t = jnp.tanh(dense(d["tower_0"], features))
    t = jnp.tanh(dense(d["tower_1"], t))
    can_kick = (available[..., _PASS] | available[..., _SHOT])[..., None]
    return logits + jnp.where(can_kick, dense(d["out"], t), 0.0)


def actor_forward(params, features):
    """Return intent logits and pre-tanh control means (B50 applies tanh)."""
    h = actor_hidden(params, features)
    return dense(params["intent"], h), dense(params["controls"], h)


# ---------------------------------------------------------------- kick head
#
# Categorical kick head (optional; present iff params has "kick"). For each
# kick intent (PASS, SHOT, CLEAR) it scores a joint (direction bin, power bin)
# class plus a launch bin, with a bounded within-bin residual for each. It
# replaces the B50 regression of force_to_ball/launch for those intents only,
# because MSE regression averages multimodal kick targets (e.g. two receivers)
# and shrinks power. Directions are in the env's team attacking frame; power
# is the env's L-inf power (``linf_radial_decode``). Bin counts are experiment
# settings, not football constants.

KICK_INTENTS = (2, 3, 4)  # PASS, SHOT, CLEAR
KICK_DIR_BINS = 32
KICK_POWER_BINS = 10
KICK_LAUNCH_BINS = 8
_J = KICK_DIR_BINS * KICK_POWER_BINS
_PER_INTENT = 3 * _J + 2 * KICK_LAUNCH_BINS  # joint logits, 2 residuals, launch logits, launch residual


def init_kick_head(key, hidden=256, tower_input=None):
    """Head on the shared actor hidden layer, or, with ``tower_input`` (feature
    width), on its own two-layer tanh tower from the actor features so that
    kick training cannot change the B50 body."""
    k = jax.random.split(key, 3)
    head = dense_init(k[0], hidden, len(KICK_INTENTS) * _PER_INTENT, scale=0.01)
    if tower_input is not None:
        head["tower_0"] = dense_init(k[1], tower_input, hidden)
        head["tower_1"] = dense_init(k[2], hidden, hidden)
    return head


def kick_hidden(params, features, h):
    """Input of the kick head: its own tower if present, else the shared hidden."""
    kick = params.get("kick", {})
    if "tower_0" not in kick:
        return h
    t = jnp.tanh(dense(kick["tower_0"], features))
    return jnp.tanh(dense(kick["tower_1"], t))


def _kick_slot(intent):
    """Index into KICK_INTENTS (0 for non-kick intents; callers mask those)."""
    intent = jnp.asarray(intent, jnp.int32)
    return jnp.clip(intent - KICK_INTENTS[0], 0, len(KICK_INTENTS) - 1)


def kick_outputs(params, h, intent):
    """Head outputs for the given intent: joint logits [.., J], residuals [.., J, 2],
    launch logits [.., L], launch residual [.., L]; residuals in (-1, 1) half-bins."""
    raw = dense(params["kick"], h).reshape(h.shape[:-1] + (len(KICK_INTENTS), _PER_INTENT))
    raw = jnp.take_along_axis(raw, _kick_slot(intent)[..., None, None], axis=-2)[..., 0, :]
    j, l = _J, KICK_LAUNCH_BINS
    joint = raw[..., :j]
    residual = jnp.tanh(raw[..., j:3 * j]).reshape(raw.shape[:-1] + (j, 2))
    launch = raw[..., 3 * j:3 * j + l]
    launch_residual = jnp.tanh(raw[..., 3 * j + l:])
    return joint, residual, launch, launch_residual


_DIR_W = 2 * np.pi / KICK_DIR_BINS
_POW_W = 1.0 / KICK_POWER_BINS
_LAUNCH_W = 2.0 / KICK_LAUNCH_BINS


def kick_targets(controls):
    """Classes and half-bin residual targets from [.., 7] controls in [-1, 1]."""
    force = controls[..., 2:4]
    a = jnp.mod(jnp.arctan2(force[..., 1], force[..., 0]) + np.pi, 2 * np.pi)  # [0, 2pi)
    d = jnp.minimum(jnp.floor(a / _DIR_W).astype(jnp.int32), KICK_DIR_BINS - 1)
    d_res = jnp.clip((a - (d + 0.5) * _DIR_W) / (0.5 * _DIR_W), -1.0, 1.0)
    power = jnp.clip(jnp.max(jnp.abs(force), -1), 0.0, 1.0)
    p = jnp.minimum(jnp.floor(power / _POW_W).astype(jnp.int32), KICK_POWER_BINS - 1)
    p_res = (power - (p + 0.5) * _POW_W) / (0.5 * _POW_W)
    launch = jnp.clip(controls[..., 4], -1.0, 1.0)
    lb = jnp.minimum(jnp.floor((launch + 1.0) / _LAUNCH_W).astype(jnp.int32), KICK_LAUNCH_BINS - 1)
    l_res = (launch + 1.0 - (lb + 0.5) * _LAUNCH_W) / (0.5 * _LAUNCH_W)
    return d * KICK_POWER_BINS + p, jnp.stack([d_res, p_res], -1), lb, l_res


def kick_decode(joint_class, residual, launch_class, launch_residual):
    """Inverse of kick_targets: force_to_ball [.., 2] and launch [..]."""
    d, p = joint_class // KICK_POWER_BINS, joint_class % KICK_POWER_BINS
    angle = (d + 0.5 + 0.5 * residual[..., 0]) * _DIR_W - np.pi
    power = jnp.clip((p + 0.5 + 0.5 * residual[..., 1]) * _POW_W, 0.0, 1.0)
    unit = jnp.stack([jnp.cos(angle), jnp.sin(angle)], -1)
    force = unit * (power / jnp.maximum(jnp.max(jnp.abs(unit), -1), 1e-6))[..., None]
    launch = jnp.clip((launch_class + 0.5 + 0.5 * launch_residual) * _LAUNCH_W - 1.0, -1.0, 1.0)
    return force, launch


def kick_controls(params, h, intent, controls):
    """Deterministic (argmax) kick head override of force_to_ball and launch
    for kick intents; identity when the actor has no kick head."""
    if "kick" not in params:
        return controls
    joint, residual, launch, launch_residual = kick_outputs(params, h, intent)
    c = jnp.argmax(joint, -1)
    lc = jnp.argmax(launch, -1)
    r = jnp.take_along_axis(residual, c[..., None, None], axis=-2)[..., 0, :]
    lr = jnp.take_along_axis(launch_residual, lc[..., None], axis=-1)[..., 0]
    force, launch_value = kick_decode(c, r, lc, lr)
    is_kick = jnp.isin(intent, jnp.asarray(KICK_INTENTS))
    controls = controls.at[..., 2:4].set(jnp.where(is_kick[..., None], force, controls[..., 2:4]))
    return controls.at[..., 4].set(jnp.where(is_kick, launch_value, controls[..., 4]))


def kick_loss(params, h, intent, controls, residual_weight=1.0):
    """Mean over kick-labelled rows of joint CE + launch CE + residual MSE,
    using the head of the label intent. Returns (loss, (ce_joint, ce_launch, res, n))."""
    mask = jnp.isin(intent, jnp.asarray(KICK_INTENTS)).astype(jnp.float32)
    joint, residual, launch, launch_residual = kick_outputs(params, h, intent)
    c, r_t, lc, lr_t = kick_targets(controls)
    ce_j = -jnp.take_along_axis(jax.nn.log_softmax(joint), c[..., None], -1)[..., 0]
    ce_l = -jnp.take_along_axis(jax.nn.log_softmax(launch), lc[..., None], -1)[..., 0]
    r = jnp.take_along_axis(residual, c[..., None, None], axis=-2)[..., 0, :]
    lr = jnp.take_along_axis(launch_residual, lc[..., None], -1)[..., 0]
    res = jnp.mean(jnp.square(r - r_t), -1) * 0.5 + 0.5 * jnp.square(lr - lr_t)
    n = jnp.maximum(jnp.sum(mask), 1.0)
    mean = lambda x: jnp.sum(mask * x) / n
    loss = mean(ce_j) + mean(ce_l) + residual_weight * mean(res)
    return loss, (mean(ce_j), mean(ce_l), mean(res), jnp.sum(mask))


def legal_mask(available):
    """Available intents; an observer with none available may only MOVE."""
    fallback = jax.nn.one_hot(jnp.zeros(available.shape[:-1], jnp.int32), NUM_INTENTS) > 0
    return jnp.where(jnp.any(available, axis=-1, keepdims=True), available, fallback)


def masked_logits(logits, available):
    return jnp.where(legal_mask(available), logits, -1.0e9)


def gumbel_straight_through(key, logits, temperature):
    """Hard one-hot forward, relaxed softmax backward (biased estimator)."""
    g = -jnp.log(-jnp.log(jax.random.uniform(key, logits.shape, minval=1e-6, maxval=1 - 1e-6)))
    soft = jax.nn.softmax((logits + g) / temperature, axis=-1)
    hard = jax.nn.one_hot(jnp.argmax(soft, axis=-1), logits.shape[-1], dtype=soft.dtype)
    return hard + soft - jax.lax.stop_gradient(soft)


def consumed_control_mask(intent):
    """Controls physics can consume: MOVE uses move + force_to_ball (body
    target, docs/action-space.md); contact intents use all seven."""
    move_mask = jnp.asarray([1, 1, 1, 1, 0, 0, 0], jnp.float32)
    full = jnp.ones((NUM_CONTROLS,), jnp.float32)
    return jnp.where((intent == MOVE)[..., None], move_mask, full)


# ---------------------------------------------------------------- critic

def init_utility(key, feature_width, hidden):
    k = jax.random.split(key, 3)
    return {
        "layer_0": dense_init(k[0], feature_width + NUM_INTENTS + NUM_CONTROLS, hidden),
        "layer_1": dense_init(k[1], hidden, hidden),
        "out": dense_init(k[2], hidden, 1, scale=0.01),
    }


def utility(p, features, intent_onehot, controls):
    x = jnp.concatenate([features, intent_onehot, controls], axis=-1)
    h = jax.nn.elu(dense(p["layer_0"], x))
    h = jax.nn.elu(dense(p["layer_1"], h))
    return dense(p["out"], h)[..., 0]


def init_mixer(key, state_width, n_agents, embed, hyper_hidden):
    # Small output-layer scales start Q_tot near zero (goal rewards are +-1);
    # default Glorot scales gave |Q| ~ 1e2 at initialisation.
    k = jax.random.split(key, 7)
    return {
        "w1_0": dense_init(k[0], state_width, hyper_hidden),
        "w1_1": dense_init(k[1], hyper_hidden, n_agents * embed, scale=0.1),
        "b1": dense_init(k[2], state_width, embed),
        "w2_0": dense_init(k[3], state_width, hyper_hidden),
        "w2_1": dense_init(k[4], hyper_hidden, embed, scale=0.1),
        "b2_0": dense_init(k[5], state_width, embed),
        "b2_1": dense_init(k[6], embed, 1, scale=0.01),
    }


def mix(p, qs, state):
    """Monotonic mixing: dQ_tot/dq_i >= 0. qs [..., n], state [..., S]."""
    n = qs.shape[-1]
    w1 = jnp.abs(dense(p["w1_1"], jax.nn.relu(dense(p["w1_0"], state))))
    w1 = w1.reshape(state.shape[:-1] + (n, -1))
    hidden = jax.nn.elu(jnp.einsum("...n,...ne->...e", qs, w1) + dense(p["b1"], state))
    w2 = jnp.abs(dense(p["w2_1"], jax.nn.relu(dense(p["w2_0"], state))))
    b2 = dense(p["b2_1"], jax.nn.relu(dense(p["b2_0"], state)))[..., 0]
    return jnp.sum(hidden * w2, axis=-1) + b2


def init_critic(key, feature_width, n_agents, config):
    keys = jax.random.split(key, 4)
    return {
        name: {
            "utility": init_utility(keys[2 * i], feature_width, config.hidden),
            "mixer": init_mixer(keys[2 * i + 1], feature_width, n_agents,
                                config.mixer_embed, config.hyper_hidden),
        }
        for i, name in enumerate(("q1", "q2"))
    }


def team_q(member, features, intent_onehot, controls, active):
    """Q_tot for one twin member. features [..., n, F]; state = slot-0 view."""
    qs = utility(member["utility"], features, intent_onehot, controls) * active
    return mix(member["mixer"], qs, features[..., 0, :])


# ---------------------------------------------------------------- optimiser

def adam_init(params):
    zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
    return {"m": zeros, "v": zeros, "step": jnp.zeros((), jnp.int32)}


def adam_update(params, state, grads, lr, clip):
    leaves = jax.tree_util.tree_leaves(grads)
    norm = jnp.sqrt(sum(jnp.sum(g * g) for g in leaves))
    scale = jnp.minimum(1.0, clip / (norm + 1e-6))
    grads = jax.tree_util.tree_map(lambda g: g * scale, grads)
    step = state["step"] + 1
    m = jax.tree_util.tree_map(lambda m, g: 0.9 * m + 0.1 * g, state["m"], grads)
    v = jax.tree_util.tree_map(lambda v, g: 0.999 * v + 0.001 * g * g, state["v"], grads)
    c1 = 1 - 0.9 ** step
    c2 = 1 - 0.999 ** step
    params = jax.tree_util.tree_map(
        lambda p, m, v: p - lr * (m / c1) / (jnp.sqrt(v / c2) + 1e-8), params, m, v
    )
    return params, {"m": m, "v": v, "step": step}, norm

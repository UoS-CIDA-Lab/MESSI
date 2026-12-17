"""actor/critic (순수 JAX, 파라미터는 dict).

actor 두 종류 (파라미터 dict의 키로 구분, 기존 체크포인트도 그대로 동작):
- MLP (v1, 키 "net"): 특성 1,056 → 의도 logits 6 + 연속값 평균 7 (의도와 무관한 평균 하나).
- Attention (v2, 키 "tok_in"): 특성을 선수 토큰 22개(자기 자신, 우리 팀 10, 상대 11) + 전역 토큰 1개로 나눠
  transformer encoder(기본 2층, 128차원, 4 head)에 넣는다. 경기장에 없는 선수 토큰은 가린다.
  출력은 자기 토큰과 전역 토큰 → 의도 logits 6 + **의도별** 연속값 평균 6×7, log-std도 의도별 6×7.
두 종류 모두 actor_dist()가 (logits, 의도별 평균 [...,6,7], log-std [6,7])를 돌려준다(MLP는 같은 값을 복제).
연속값은 고른 의도의 평균/분산을 쓴다(pick). 환경에 넣을 때 [-1, 1]로 clip.

critic 두 종류:
- MLP (키 "net"): 선수 특성 → 가치.
- 중앙집중식 MAPPO (키 "g"): 전역 상태 특성(경기마다 하나) + 선수 식별(로스터 슬롯 one-hot 22 + 우리 팀 2) → 가치.
  전역 부분은 경기 단위로 한 번만 계산하고 선수 11명에게 나눠 준다.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

N_INTENT = 6
N_CONT = 7
NEG = -1e9
N_SLOTS = 22
SLOT_DIM = 39        # rl.features v2: 선수 슬롯 하나의 특성 수
GLOB_DIM = 198       # rl.features v2: 슬롯 뒤에 붙는 관측자/공/경기 특성 수
ON_PITCH_COL = 13    # 슬롯 특성 안에서 on_pitch 위치


def _dense(key, n_in, n_out, scale=1.0):
    w = jax.random.normal(key, (n_in, n_out)) * (scale / jnp.sqrt(n_in))
    return {"w": w.astype(jnp.float32), "b": jnp.zeros((n_out,), jnp.float32)}


def init_mlp(key, sizes, out_scale=0.01):
    keys = jax.random.split(key, len(sizes) - 1)
    layers = [_dense(k, a, b, jnp.sqrt(2.0)) for k, a, b in zip(keys[:-1], sizes[:-2], sizes[1:-1])]
    layers.append(_dense(keys[-1], sizes[-2], sizes[-1], out_scale))
    return layers


def mlp(layers, x):
    for layer in layers[:-1]:
        x = jax.nn.gelu(x @ layer["w"] + layer["b"])
    return x @ layers[-1]["w"] + layers[-1]["b"]


# ---------------------------------------------------------------- MLP actor (v1)
def init_actor(key, n_feat, hidden=(256, 256), log_std=-1.0):
    return {"net": init_mlp(key, (n_feat, *hidden, N_INTENT + N_CONT)),
            "log_std": jnp.full((N_CONT,), log_std, jnp.float32)}


# ---------------------------------------------------------------- Attention actor (v2)
def _ln_init(d):
    return {"g": jnp.ones((d,), jnp.float32), "b": jnp.zeros((d,), jnp.float32)}


def _ln(p, x):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / jnp.sqrt(var + 1e-5) * p["g"] + p["b"]


def init_attn_actor(key, d=128, layers=2, heads=4, head_hidden=256, log_std=-1.0):
    ks = jax.random.split(key, 6 + layers)
    blocks = []
    for i in range(layers):
        k = jax.random.split(ks[6 + i], 4)
        blocks.append({"ln1": _ln_init(d), "qkv": _dense(k[0], d, 3 * d), "o": _dense(k[1], d, d, 0.5),
                       "ln2": _ln_init(d), "f1": _dense(k[2], d, 2 * d, jnp.sqrt(2.0)), "f2": _dense(k[3], 2 * d, d, 0.5)})
    return {"tok_in": _dense(ks[0], SLOT_DIM, d), "glob_in": _dense(ks[1], GLOB_DIM, d),
            "type_emb": jax.random.normal(ks[2], (4, d)) * 0.02, "blocks": blocks, "ln_f": _ln_init(d),
            "head": init_mlp(ks[3], (2 * d, head_hidden, N_INTENT + N_INTENT * N_CONT)),
            "log_std": jnp.full((N_INTENT, N_CONT), log_std, jnp.float32), "n_heads": jnp.zeros((heads,))}


def _attn_encode(p, feat):
    """feat [..., 1056] → (자기 토큰 출력, 전역 토큰 출력) [..., d] 두 개.
    앞쪽 차원을 모두 하나(N)로 합쳐 [N, 23, d] 3차원 배열로만 계산한다.
    (12/05: 여러 앞 차원을 가진 einsum 버전이 vmap 배치 240/336에서 XLA GPU 커널 오류로 행 7/8이 틀린 값을 냄.)"""
    x = feat.astype(jnp.float32)
    lead = x.shape[:-1]
    x = x.reshape(-1, x.shape[-1])
    n = x.shape[0]
    tok = x[:, : N_SLOTS * SLOT_DIM].reshape(n, N_SLOTS, SLOT_DIM)
    glob = x[:, N_SLOTS * SLOT_DIM:]
    d = p["tok_in"]["w"].shape[1]
    nh = p["n_heads"].shape[0]
    dh = d // nh
    kind = jnp.concatenate([jnp.zeros((1,), jnp.int32), jnp.ones((10,), jnp.int32), jnp.full((11,), 2, jnp.int32)])
    t = jnp.dot(tok, p["tok_in"]["w"]) + p["tok_in"]["b"] + p["type_emb"][kind][None]
    g = (jnp.dot(glob, p["glob_in"]["w"]) + p["glob_in"]["b"] + p["type_emb"][3])[:, None, :]
    h = jnp.concatenate([g, t], 1)                                         # [n, 23, d]
    valid = jnp.concatenate([jnp.ones((n, 2), bool), tok[:, 1:, ON_PITCH_COL] > 0.5], -1)   # [n, 23]
    bias = jnp.where(valid, 0.0, NEG)[:, None, None, :]                    # [n, 1, 1, 23]
    nblk = len(p["blocks"])
    for li, blk in enumerate(p["blocks"]):
        y = _ln(blk["ln1"], h)
        if li < nblk - 1:
            qkv = jnp.dot(y, blk["qkv"]["w"]) + blk["qkv"]["b"]                # [n, 23, 3d]
            qkv = qkv.reshape(n, 23, 3, nh, dh).transpose(2, 0, 3, 1, 4)       # [3, n, nh, 23, dh]
            q, k, v = qkv[0], qkv[1], qkv[2]
            nq = 23
        else:
            # 마지막 층: 출력에 쓰는 토큰 2개(전역, 자기 자신)의 query만 계산 → 결과는 같고 계산량은 크게 줄어듦
            w, b = blk["qkv"]["w"], blk["qkv"]["b"]
            q = (jnp.dot(y[:, :2], w[:, :d]) + b[:d]).reshape(n, 2, nh, dh).transpose(0, 2, 1, 3)
            kv = (jnp.dot(y, w[:, d:]) + b[d:]).reshape(n, 23, 2, nh, dh).transpose(2, 0, 3, 1, 4)
            k, v = kv[0], kv[1]
            h = h[:, :2]
            nq = 2
        att = jnp.matmul(q, jnp.swapaxes(k, -1, -2)) / jnp.sqrt(dh) + bias  # [n, nh, nq, 23]
        att = jax.nn.softmax(att, -1)
        o = jnp.matmul(att, v).transpose(0, 2, 1, 3).reshape(n, nq, d)
        h = h + jnp.dot(o, blk["o"]["w"]) + blk["o"]["b"]
        y = _ln(blk["ln2"], h)
        h = h + jnp.dot(jax.nn.gelu(jnp.dot(y, blk["f1"]["w"]) + blk["f1"]["b"]), blk["f2"]["w"]) + blk["f2"]["b"]
    h = _ln(p["ln_f"], h)
    return h[:, 1, :].reshape(*lead, d), h[:, 0, :].reshape(*lead, d)


def is_attn(params):
    return "tok_in" in params


def actor_dist(params, feat, avail):
    """→ logits [...,6] (마스크 적용), 의도별 평균 [...,6,7], log-std [6,7]."""
    if is_attn(params):
        s, g = _attn_encode(params, feat)
        # 인코더 출력(토큰 슬라이스)과 출력 MLP가 한 커널로 합쳐지면 XLA GPU가 배치 240/336에서 틀린 값을 낸다
        # (12/05 진단: 각 단계 따로는 일치, 합치면 행 7/8 오류). 장벽으로 합치지 못하게 한다.
        s, g = jax.lax.optimization_barrier((s, g))
        out = mlp(params["head"], jnp.concatenate([s, g], -1))
        logits = out[..., :N_INTENT]
        means = out[..., N_INTENT:].reshape(*out.shape[:-1], N_INTENT, N_CONT)
        log_std = params["log_std"]
    else:
        out = mlp(params["net"], feat.astype(jnp.float32))
        logits = out[..., :N_INTENT]
        means = jnp.broadcast_to(out[..., None, N_INTENT:], (*out.shape[:-1], N_INTENT, N_CONT))
        log_std = jnp.broadcast_to(params["log_std"], (N_INTENT, N_CONT))
    return jnp.where(avail, logits, NEG), means, log_std


def pick(means, log_std, intent):
    """고른 의도의 평균 [...,7], log-std [...,7]."""
    m = jnp.take_along_axis(means, intent[..., None, None], -2)[..., 0, :]
    return m, log_std[intent]


def gauss_logp(x, mean, log_std):
    return jnp.sum(-0.5 * ((x - mean) / jnp.exp(log_std)) ** 2 - log_std - 0.5 * jnp.log(2 * jnp.pi), -1)


def action_logp(params, feat, avail, intent, cont):
    """저장된 행동의 log-prob과 분포 정보 (PPO 업데이트용)."""
    logits, means, log_std = actor_dist(params, feat, avail)
    m, s = pick(means, log_std, intent)
    logp = jnp.take_along_axis(jax.nn.log_softmax(logits), intent[..., None], -1)[..., 0] + gauss_logp(cont, m, s)
    return logp, logits, m, s


def sample_action(params, feat, avail, key, deterministic):
    """반환: intent, 연속 샘플(clip 전), logp(의도+연속)."""
    logits, means, log_std = actor_dist(params, feat, avail)
    k1, k2 = jax.random.split(key)
    intent = jnp.where(deterministic, jnp.argmax(logits, -1), jax.random.categorical(k1, logits)).astype(jnp.int32)
    m, s = pick(means, log_std, intent)
    cont = jnp.where(deterministic, m, m + jnp.exp(s) * jax.random.normal(k2, m.shape))
    logp = jnp.take_along_axis(jax.nn.log_softmax(logits), intent[..., None], -1)[..., 0] + gauss_logp(cont, m, s)
    return intent, cont, logp


def actor_forward(params, feat, avail):
    """(호환용) logits, 최빈 의도의 평균, 그 log-std."""
    logits, means, log_std = actor_dist(params, feat, avail)
    m, s = pick(means, log_std, jnp.argmax(logits, -1))
    return logits, m, s


# ---------------------------------------------------------------- critics
def init_critic(key, n_feat, hidden=(256, 256)):
    return {"net": init_mlp(key, (n_feat, *hidden, 1), out_scale=1.0)}


def critic_forward(params, feat):
    return mlp(params["net"], feat.astype(jnp.float32))[..., 0]


def init_central_critic(key, g_dim, hidden=512, mid=256):
    k = jax.random.split(key, 3)
    return {"g": init_mlp(k[0], (g_dim, hidden, mid), out_scale=1.0), "id": _dense(k[1], N_SLOTS + 2, mid),
            "head": init_mlp(k[2], (mid, mid, 1), out_scale=1.0)}


def central_trunk(params, gfeat):
    """경기 단위 전역 특성 [..., G] → [..., mid]."""
    return mlp(params["g"], gfeat.astype(jnp.float32))


def central_value(params, trunk, slots, our):
    """trunk [..., mid], slots [..., 11] int, our [...] int → 가치 [..., 11]."""
    ident = jnp.concatenate([jax.nn.one_hot(slots, N_SLOTS),
                             jnp.broadcast_to(jax.nn.one_hot(our, 2)[..., None, :], (*slots.shape, 2))], -1)
    h = jax.nn.gelu(trunk[..., None, :] + ident @ params["id"]["w"] + params["id"]["b"])
    return mlp(params["head"], h)[..., 0]


def is_central(params):
    return "g" in params


def n_params(tree):
    return sum(x.size for x in jax.tree.leaves(tree))

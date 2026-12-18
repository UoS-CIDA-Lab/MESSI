"""Teacher와 Compact 학생이 공유하는 MAPPO의 GAE/PPO 목적함수."""

import numpy as np


def generalized_advantages(transitions, last_value, gamma, lam):
    """실제 종료는 bootstrap=0, 시간 제한/cut은 다음 가치로 bootstrap한다."""
    gae, out = 0.0, []
    for t in reversed(range(len(transitions))):
        row = transitions[t]
        nv = last_value if t == len(transitions) - 1 else float(transitions[t + 1]["v"])
        done = row["d"]
        if "boot" in row:
            nv, done, gae = row["boot"], False, 0.0
        delta = row["r"] + gamma * nv * (1 - done) - float(row["v"])
        gae = delta + gamma * lam * (1 - done) * gae
        out.append(gae)
    return np.asarray(out[::-1], dtype=np.float32)


def clipped_policy_loss(logp, old_logp, advantages, clip):
    """raw latent action의 likelihood ratio에 Teacher와 동일한 PPO clipping을 적용한다."""
    import torch
    ratio = (logp - old_logp).exp()
    first = ratio * advantages
    second = ratio.clamp(1 - clip, 1 + clip) * advantages
    return -torch.minimum(first, second).mean(), ratio

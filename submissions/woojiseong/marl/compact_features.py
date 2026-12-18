"""Compact_Soccor의 선수 관측 추상화. 원시 929열과 교사 입력은 변경하지 않는다.

좌표/속도/물리 타이머/규칙 provenance는 연속값 그대로 보존한다.
시계 제거와 이력 구간화는 의도적인 정보 손실이며 Markov 충분성을 주장하지 않는다.
"""

import torch

from .kick_mdn import lane_features
from .move_model import ENT0, ENT_N, ENT_W

BALL0 = ENT0 + ENT_N * ENT_W
CONTEXT0 = BALL0 + 10
TACTICS0 = CONTEXT0 + 32
TACTICS_END = TACTICS0 + 33
OWN0 = TACTICS_END + 10
HISTORY0 = 901
# entity의 절대 기하 4, on/sent-off 2를 제외한다. 유효성은 attention mask로 전달.
ENTITY_COLUMNS = tuple(range(4, 13)) + tuple(range(15, 28))
TOKEN_DIM = 22 + 4 + 3 + 1  # 물리/규칙, 상대 위치+속도, anchor+role, capped 압박
QUERY_DIMS = {"compact": 76, "compact_period": 79, "compact_urgent": 80}


def age_levels(seconds, boundaries):
    """0/.333/.667/1. 명시적 최근성만 양자화하며 실제 동작 잠금은 건드리지 않는다."""
    return sum((seconds >= b).to(seconds.dtype) for b in boundaries) / len(boundaries)


def compact_tokens(model, x):
    n = len(x)
    raw = x[:, ENT0:BALL0].reshape(n, 22, 28)
    relative = x[:, 10:ENT0].reshape(n, 22, 5)
    valid = (raw[..., 13] > 0.5) & (raw[..., 14] < 0.5) & (relative[..., 4] > 0.5)
    entity = raw[..., ENTITY_COLUMNS].clone()
    own = x[:, OWN0:OWN0 + 28][:, ENTITY_COLUMNS].clone()
    if model.stamina_bins is not None:
        # 선택 후 stamina_long의 위치는 6-4=2. 자기 사본까지 동일하게 변환한다.
        entity[..., 2] = model.stamina_level(entity[..., 2])
        own[..., 2] = model.stamina_level(own[..., 2])
    entity = torch.where(valid[..., None], entity, torch.zeros_like(entity))
    relative = torch.where(valid[..., None], relative, torch.zeros_like(relative))
    tactics = x[:, TACTICS0:TACTICS_END].reshape(n, 11, 3)
    tactics = torch.where(valid[:, :11, None], tactics, torch.zeros_like(tactics))
    geometry = torch.cat([x[:, :10], relative.flatten(1)], -1)
    # nearest-distance 두 값과 ball_path는 원본 기하에서 재계산 가능하므로 입력하지 않는다.
    pressure = lane_features(geometry, pressure_cap=model.pressure_cap).reshape(n, 11, 3)[..., 1:2]
    tokens = torch.cat([entity, relative[..., :4],
                        torch.cat([tactics, torch.zeros_like(tactics)], 1),
                        torch.cat([pressure, torch.zeros_like(pressure)], 1)], -1)
    ball = x[:, BALL0:CONTEXT0]
    context = x[:, CONTEXT0:TACTICS0]
    # 누적 경기 tick 19와 clock 22..31을 통째로 제외한다.
    rules = torch.cat([context[:, :19], context[:, 20:22]], -1)
    score = (x[:, TACTICS_END + 3:OWN0] * x.new_tensor([-3, -2, -1, 0, 1, 2, 3])).sum(-1, keepdim=True) / 3
    # 자기 물리 특성은 별도 query에 있어 attention이 어느 선수를 제어하는지 명확하다.
    anchor = x[:, OWN0 + 28:OWN0 + 31]
    plan_hint = x[:, 869:880]  # 기존 plan 5-way와 가능 intent 6-way는 유지
    hist = x[:, HISTORY0:]
    ages = hist[:, [18, 19, 20, 21, 24, 27]] * x.new_tensor([10, 10, 10, 30, 30, 30])
    recent = age_levels(ages, model.history_age_bins)
    query = [x[:, :4], own, anchor, rules, score, plan_hint, hist[:, :6], recent, hist[:, 22:24]]
    if model.feature_profile != "compact":
        # D/PとE/Pを t/(1+t) で有限範囲に写す。実現した最終追加時間は使わない。
        extra = context[:, [25, 27]].clamp_min(0)
        query.append(torch.cat([context[:, 23:24], extra / (1 + extra)], -1))
        if model.feature_profile == "compact_urgent":
            # 後半の残り正規プレー時間10%でのみ非ゼロ。確定した終了時刻ではない。
            urgency = ((context[:, 23:24] - 0.9) / 0.1).clamp(0, 1)
            query.append(urgency * (context[:, 22:23] > 1.5).to(x.dtype))
    return tokens, torch.cat(query, -1), ball, valid

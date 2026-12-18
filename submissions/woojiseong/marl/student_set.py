"""929차원 학생 입력을 받는 SAB + 상태 조건부 PMA 정책.

선수 토큰은 위치·속도·전술·패스 경로를 함께 보존한다. 슬롯 임베딩 없이
집약하므로 자기 팀/상대 팀 내부 재정렬에 행동 분포는 불변이고 패스 대상
점수는 같은 순서로 재정렬된다. 출력 shape와 MDN 제약은 기존 학생과 같다.
"""

import math

import torch
from torch import nn

from .kick_mdn import lane_features
from .move_model import ENT0, ENT_N, ENT_W, ball_path_features
from .student import D7, X


# spec_block의 경계. 기존 numeric_features/spec_block 순서에 맞춘다.
BALL0 = ENT0 + ENT_N * ENT_W
CONTEXT0 = BALL0 + 10
TACTICS0 = CONTEXT0 + 32
TACTICS_END = TACTICS0 + 11 * 3
OWN_ENTITY0 = TACTICS_END + 3 + 7  # tactics context + score one-hot 뒤의 자기 선수 사본
STAMINA_LONG = 6
TOKEN_DIM = ENT_W + 5 + 3 + 3       # spec entity, 상대 위치/속도, 전술, 패스 경로
QUERY_DIM = 10 + 10 + 32 + (X - TACTICS_END) + 12


class AttentionBlock(nn.Module):
    """MAB: residual attention → LayerNorm → row-wise FFN → LayerNorm."""

    def __init__(self, dim, heads, ff_dim):
        super().__init__()
        self.attention = nn.MultiheadAttention(dim, heads, dropout=0.0, batch_first=True)
        self.norm_attention = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, ff_dim), nn.GELU(), nn.Linear(ff_dim, dim))
        self.norm_ff = nn.LayerNorm(dim)

    def forward(self, query, values, padding):
        attended = self.attention(query, values, values, key_padding_mask=padding, need_weights=False)[0]
        h = self.norm_attention(query + attended)
        return self.norm_ff(h + self.ff(h))


class SetStudent(nn.Module):
    def __init__(self, K=4, dim=64, heads=4, blocks=1, ff_dim=128, width=128,
                 pressure_cap=None, stamina_bins=None, drop_formation_index=False,
                 feature_profile="legacy", history_age_bins=None):
        super().__init__()
        settings = dict(K=K, dim=dim, heads=heads, blocks=blocks, ff_dim=ff_dim, width=width)
        if any(type(v) is not int or v <= 0 for v in settings.values()):
            raise ValueError("Set Transformer dimensions, block count and K must be positive integers")
        if dim % heads:
            raise ValueError("set_dim must be divisible by set_heads")
        if type(drop_formation_index) is not bool:
            raise ValueError("drop_formation_index must be a boolean")
        if feature_profile not in ("legacy", "compact", "compact_period", "compact_urgent"):
            raise ValueError("Unknown feature_profile")
        if history_age_bins is not None:
            if (not isinstance(history_age_bins, (list, tuple)) or len(history_age_bins) != 3
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in history_age_bins)
                    or not 0 < history_age_bins[0] < history_age_bins[1] < history_age_bins[2]):
                raise ValueError("history_age_bins must contain three increasing positive seconds")
            if feature_profile == "legacy":
                raise ValueError("history_age_bins requires a compact feature_profile")
        if pressure_cap is not None and (type(pressure_cap) is not int or pressure_cap <= 0):
            raise ValueError("pressure_cap must be a positive integer")
        if stamina_bins is not None:
            if (not isinstance(stamina_bins, (list, tuple)) or len(stamina_bins) != 2
                    or any(type(v) not in (int, float) for v in stamina_bins)
                    or not 0 < stamina_bins[0] < stamina_bins[1] < 1):
                raise ValueError("stamina_bins must contain two increasing boundaries between 0 and 1")
        self.pressure_cap = pressure_cap
        self.stamina_bins = None if stamina_bins is None else tuple(stamina_bins)
        self.drop_formation_index = drop_formation_index
        self.feature_profile = feature_profile
        self.history_age_bins = tuple(history_age_bins or (0.1, 1.0, 3.0))
        token_dim, ball_dim = TOKEN_DIM, 10
        self.query_dim = QUERY_DIM - int(drop_formation_index)
        if feature_profile != "legacy":
            from .compact_features import TOKEN_DIM as COMPACT_TOKEN_DIM, QUERY_DIMS
            token_dim = COMPACT_TOKEN_DIM
            self.query_dim = QUERY_DIMS[feature_profile]
        self.K = K
        self.cfg = dict(K=K, arch="set_transformer", set_dim=dim, set_heads=heads,
                        set_blocks=blocks, set_ff=ff_dim, set_width=width)
        # 기존 checkpoint는 옵션이 없으면 원래 연속 입력 처리를 유지한다.
        if pressure_cap is not None:
            self.cfg["pressure_cap"] = pressure_cap
        if stamina_bins is not None:
            self.cfg["stamina_bins"] = list(stamina_bins)
        if drop_formation_index:
            self.cfg["drop_formation_index"] = True
        if feature_profile != "legacy":
            self.cfg.update(feature_profile=feature_profile, history_age_bins=list(self.history_age_bins))
        self.entity_encoder = nn.Sequential(nn.Linear(token_dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.ball_encoder = nn.Sequential(nn.Linear(ball_dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.query_encoder = nn.Sequential(nn.Linear(self.query_dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.set_blocks = nn.ModuleList([AttentionBlock(dim, heads, ff_dim) for _ in range(blocks)])
        self.pool_values = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.pool_seed = nn.Parameter(torch.empty(1, 1, dim))
        nn.init.normal_(self.pool_seed, std=0.02)
        self.pool = AttentionBlock(dim, heads, ff_dim)
        self.fuse = nn.Sequential(nn.Linear(2 * dim, width), nn.GELU(), nn.LayerNorm(width),
                                  nn.Linear(width, width), nn.GELU())
        self.intent = nn.Linear(width, 6)
        self.move = nn.Linear(width, 4)
        self.kick = nn.Linear(width, 5 * K * (1 + 2 * D7))
        # 고정 11-way Linear 대신 모든 후보 토큰에 같은 scorer를 적용한다.
        self.receiver_query = nn.Linear(width, dim)
        self.receiver_key = nn.Linear(dim, dim)
        self.receiver_none = nn.Linear(width, 1)
        self.receiver_scale = math.sqrt(dim)

    def stamina_level(self, values):
        """장기 체력을 순서가 있는 세 범주 0/0.5/1로 변환한다. 경계는 상위 구간에 속한다."""
        low, high = self.stamina_bins
        return ((values >= low).to(values.dtype) + (values >= high).to(values.dtype)) * 0.5

    def tokens(self, x):
        """[batch,929] → 선수 tokens, query, ball, valid; profile에 따라 압축한다.

        기존 입력에서 순서가 있는 선수/전술 블록을 모두 토큰으로 옮긴다.
        파생 기하 계산 전에도 비활성 선수 값을 지워 padding의 값이 유출되지
        않게 한다. 공 토큰은 항상 유효해 전원 비활성 입력도 attention이 유한하다.
        """
        if x.ndim != 2 or x.shape[-1] != X:
            raise ValueError(f"Expected student input [batch, {X}], got {tuple(x.shape)}")
        if self.feature_profile != "legacy":
            from .compact_features import compact_tokens
            return compact_tokens(self, x)
        n = x.shape[0]
        entities = x[:, ENT0:BALL0].reshape(n, ENT_N, ENT_W)
        relative = x[:, 10:ENT0].reshape(n, ENT_N, 5)
        valid = (entities[..., 13] > 0.5) & (entities[..., 14] < 0.5) & (relative[..., 4] > 0.5)
        entities = torch.where(valid[..., None], entities, torch.zeros_like(entities))
        if self.stamina_bins is not None:
            entities = torch.cat([entities[..., :STAMINA_LONG],
                                  self.stamina_level(entities[..., STAMINA_LONG])[..., None],
                                  entities[..., STAMINA_LONG + 1:]], -1)
        relative = torch.where(valid[..., None], relative, torch.zeros_like(relative))
        geometry = torch.cat([x[:, :10], relative.flatten(1)], -1)
        tactics = x[:, TACTICS0:TACTICS_END].reshape(n, 11, 3)
        tactics = torch.where(valid[:, :11, None], tactics, torch.zeros_like(tactics))
        lanes = lane_features(geometry, pressure_cap=self.pressure_cap).reshape(n, 11, 3)
        zeros = torch.zeros_like(tactics)
        tokens = torch.cat([entities, relative, torch.cat([tactics, zeros], 1),
                            torch.cat([lanes, zeros], 1)], -1)
        ball = x[:, BALL0:CONTEXT0]
        individual = x[:, TACTICS_END:]
        if self.stamina_bins is not None:
            individual = individual.clone()
            offset = OWN_ENTITY0 - TACTICS_END + STAMINA_LONG
            individual[:, offset] = self.stamina_level(individual[:, offset])
        if self.drop_formation_index:
            # tactics_ctx의 첫 scalar만 제외한다. 역할/anchor와 감독 원본은 보존한다.
            individual = individual[:, 1:]
        query = torch.cat([x[:, :10], x[:, BALL0:TACTICS0], individual,
                           ball_path_features(geometry)], -1)
        return tokens, query, ball, valid

    def forward(self, x):
        tokens, query, ball, valid = self.tokens(x)
        encoded = torch.cat([self.entity_encoder(tokens), self.ball_encoder(ball)[:, None]], 1)
        padding = torch.cat([~valid, torch.zeros_like(valid[:, :1])], 1)
        encoded = encoded.masked_fill(padding[..., None], 0.0)
        query = self.query_encoder(query)
        if x.shape[0]:
            for block in self.set_blocks:
                encoded = block(encoded, encoded, padding).masked_fill(padding[..., None], 0.0)
            # PMA의 학습 seed에 행동 선수 query를 더한 조건부 집약이다.
            pooled = self.pool(query[:, None] + self.pool_seed, self.pool_values(encoded), padding)[:, 0]
        else:
            # PyTorch 2.5 MHA는 빈 batch의 내부 reshape를 지원하지 않는다.
            pooled = query
        h = self.fuse(torch.cat([query, pooled], -1))
        k = self.kick(h).reshape(-1, 5, self.K, 1 + 2 * D7)
        kick = (k[..., 0], torch.tanh(k[..., 1:1 + D7]) * 1.05, k[..., 1 + D7:].clamp(-6.0, 1.0))
        scores = (self.receiver_query(h)[:, None] * self.receiver_key(encoded[:, :11])).sum(-1)
        # 기존 soft-label 증류 손실은 12개 logits 모두를 사용한다. 비활성/self
        # 후보의 실행 마스킹은 기존 policy의 mate_dirs/on 경로를 그대로 쓴다.
        receiver = torch.cat([scores / self.receiver_scale, self.receiver_none(h)], -1)
        return self.intent(h), torch.tanh(self.move(h)) * 1.05, kick, receiver

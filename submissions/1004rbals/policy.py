"""MESSI 리그 제출 정책 (1004rbals).

선수 토큰 attention actor (자기 자신 / 우리 팀 / 상대 22명 + 경기 전역 토큰, 2층 transformer),
의도별 연속값 출력. 규칙 정책 모방학습(BC, DAgger) → PPO → 상대 pool + self-play 자동 리그로 학습.
결정적으로 행동한다(가장 확률 높은 의도와 그 의도의 평균 연속값).

- 입력/출력: submissions/README.md "코드 형식" (자기 팀 11명 관측 dict → 11명 행동 dict).
- 학습 때와 같은 특성 인코딩(messi_features.py)과 신경망(messi_model.py)을 쓴다.
- 감독이 정한 포메이션(on_tactics)은 학습 때처럼 정규화해 특성에 넣는다.
- 가중치: actor.pkl (numpy 배열, 약 1.5MB).
"""
from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("JAX_THREEFRY_PARTITIONABLE", "0")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from footballworld import FootballWorld  # noqa: E402
from footballworld.contest import contract_sample  # noqa: E402
from footballworld.environment.normalization import normalize_player_tactics  # noqa: E402
from footballworld.submission import from_numpy  # noqa: E402

import messi_features as F  # noqa: E402
import messi_model as M  # noqa: E402

N_SLOTS = 22


class Policy:
    def __init__(self, directory: str) -> None:
        ck = pickle.load(open(Path(directory) / "actor.pkl", "rb"))
        self.actor = jax.tree.map(jnp.asarray, ck["actor"])
        self.env = FootballWorld()
        ctx = self.env.normalization_context()
        sample = contract_sample()
        self._obs_t, self._roster_t, self._tactics_t = sample.observations[0], sample.roster, sample.tactics[0]
        env, actor = self.env, self.actor

        def decide(obs, roster, anchor, role):
            feats, avail, _ = F.encode(env, obs, roster, F.Tactics(anchor, role))
            intent, cont, _ = M.sample_action(actor, feats, avail, jax.random.key(0), True)
            return intent, jnp.clip(cont, -1.0, 1.0)

        def tactics_fn(tactics, roster, anchor, role):
            n = normalize_player_tactics(tactics, ctx)
            team = jnp.clip(jnp.asarray(n.team, jnp.int32).reshape(-1)[0], 0, 1)
            own = roster.team_id == team
            a = jnp.where(own[:, None], jnp.asarray(n.formation_anchor, jnp.float32).reshape(N_SLOTS, 2), 0.0)
            r = jnp.where(own, jnp.asarray(n.formation_role, jnp.int32).reshape(N_SLOTS), -1)
            valid = jnp.asarray(n.valid).reshape(-1)[0]
            return (jnp.where(valid, anchor.at[team].set(a), anchor), jnp.where(valid, role.at[team].set(r), role))

        self._decide = jax.jit(decide)
        self._tactics = jax.jit(tactics_fn)
        self._clear()

    def _clear(self):
        self.anchor = jnp.zeros((2, N_SLOTS, 2), jnp.float32)
        self.role = jnp.full((2, N_SLOTS), -1, jnp.int32)

    def reset(self, team: int, observation: dict, roster: dict) -> None:
        self._clear()

    def act(self, observation: dict, roster: dict) -> dict:
        obs = from_numpy(self._obs_t, observation)
        ros = from_numpy(self._roster_t, roster)
        intent, cont = jax.device_get(self._decide(obs, ros, self.anchor, self.role))
        cont = np.asarray(cont, np.float32)
        return {
            "intent": np.asarray(intent, np.int32),
            "move": cont[:, 0:2],
            "force_to_ball": cont[:, 2:4],
            "launch": cont[:, 4],
            "spin": cont[:, 5:7],
        }

    def on_roster_change(self, observation, previous_roster, roster) -> None:
        pass  # 포메이션 위치/역할은 슬롯 기준이라 교체 후에도 유지된다

    def on_tactics(self, tactics: dict, roster: dict) -> None:
        self.anchor, self.role = self._tactics(from_numpy(self._tactics_t, tactics), from_numpy(self._roster_t, roster),
                                               self.anchor, self.role)

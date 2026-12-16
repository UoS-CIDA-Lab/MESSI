"""우리 전술 (12/5): MESSI 규칙 정책의 전술 값을 우리가 정해서 쓴다 (조교 확인: 대회에서 내장 전술을 써도 되고, 전술을 직접 짜도 된다).

MESSI 의 전술 하나 = 수 19개
  TacticalProfile 14개 (공격 전진·폭, 수비 깊이·폭, 수비 라인 이동, 역압박 세기, 피벗 내려오기, 풀백 전진, 하프스페이스,
  오버래핑, 측면 대인 마크, 정돈된 수비의 압박 인원 등. footballworld/policies/rule_based/tactical_plan.py)
  + 공격 패턴 사전확률 5개 (전진 드리블, 3자 패스, 측면 과부하, 전환 패스, 뒷공간 침투. attack_pattern.py)
내장 전술 5종은 이 수들의 미리 정한 값이고, MESSI 주석에 따르면 보정하지 않은 설계값이다.

작동 방식
  규칙 정책은 팀마다 전술 번호(0~4)를 기억(memory.team_tactical_plan)에 두고, 결정마다
  gather_tactical_profile(번호), select_attack_pattern(키, 번호)로 값을 꺼낸다 (policy.py 가 이름으로 가져다 쓴다).
  install() 이 policy 모듈의 그 두 이름을 "번호 5 = 우리 전술"을 아는 판으로 바꾼다. 번호 0~4 의 계산은 원래 함수
  그대로라 내장 전술(상대)은 바뀌지 않는다. 우리 팀의 번호를 5 로 두는 일은 MessiEnv(our_rule_plan="custom")가 한다.

  우리 전술의 값은 두 가지로 넣는다.
  - set_values(v): 고정값. 그 뒤에 추적(trace)하는 함수에 상수로 들어간다 (대회 정책, 하이브리드 학습).
  - with dynamic(v_tracer): jit 안에서 v 를 인자로 받아 그 문맥 안에서 경기를 추적하면, 값이 상수가 아니라 입력이 된다.
    후보마다 다시 컴파일하지 않고 같은 컴파일로 값만 바꿔 경기를 돌린다 (전술 탐색, scripts/search_tactic.py).

  상대도 찾은 전술로 둘 수 있다 (12/5, 번호 6 = '상대 전술'): set_opponent_plan(st, 상대 팀, "custom_opp") 로 상대의
  번호를 6 으로 두고, 값은 set_opp_values(v) 또는 with dynamic_opp(v) 로 넣는다. 우리 전술(번호 5)과 따로라서
  T1 대 T1 같은 거울 경기, 'T1 을 이기는 전술' 탐색(최선 응답), 찾은 전술끼리의 맞대결을 할 수 있다.
  번호 0~5 의 계산은 바뀌지 않는다 (jnp.where 의 다른 쪽 값을 그대로 돌려준다).
"""
from __future__ import annotations

import contextlib
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from footballworld.policies.rule_based import attack_pattern as _ap
from footballworld.policies.rule_based import policy as _policy
from footballworld.policies.rule_based import tactical_plan as _tp

CUSTOM_CODE = 5
OPP_CODE = 6                                    # 상대 쪽 찾은 전술 (set_opponent_plan(..., "custom_opp"))
OPP_PLAN = "custom_opp"
PROFILE_FIELDS = tuple(f.name for f in dataclasses.fields(_tp.TacticalProfile))
PATTERN_NAMES = tuple(p.name.lower() for p in _ap.AttackPattern)
PARAM_NAMES = PROFILE_FIELDS + tuple(f"pattern_{p}" for p in PATTERN_NAMES)
N_PARAMS = len(PARAM_NAMES)                     # 14 + 5 = 19
BUILTIN = tuple(p.value for p in _tp.TacticalPlan)

# 탐색 범위: 내장 5종의 범위를 양쪽으로 넓힌 상자. 순서는 PARAM_NAMES.
BOUNDS = np.array([
    [0.00, 0.30],    # progressive_pass_gain       (내장 0.09~0.16)
    [0.00, 0.30],    # wide_pass_gain              (0.03~0.16)
    [0.90, 1.25],    # attack_depth_scale          (1.03~1.10)
    [0.90, 1.30],    # attack_width_scale          (1.02~1.16)
    [0.65, 1.05],    # defend_depth_scale          (0.76~0.92)
    [0.65, 1.05],    # defend_width_scale          (0.78~0.90)
    [-10.0, 8.0],    # defend_line_shift_m         (−6~2.5)
    [0.20, 2.50],    # counterpress_gain           (0.42~1.45)
    [0.00, 8.00],    # pivot_drop_m                (0~5)
    [0.00, 8.00],    # fullback_advance_m          (0~4.5)
    [0.00, 1.00],    # halfspace_gain              (0.15~0.72)
    [0.00, 14.0],    # overlap_run_m               (0~10)
    [0.00, 1.00],    # mixed_wide_mark_gain        (0~0.62)
    [0.50, 4.00],    # settled_pressure_count      (1~3)
    [0.02, 1.00], [0.02, 1.00], [0.02, 1.00], [0.02, 1.00], [0.02, 1.00],   # 공격 패턴 가중치 (합으로 나눠 확률로 쓴다)
], dtype=np.float64)
assert BOUNDS.shape == (N_PARAMS, 2)

_ORIG_GATHER = _tp.gather_tactical_profile
_ORIG_SELECT = _ap.select_attack_pattern
_STATE = {"values": None, "opp_values": None, "installed": False}


def builtin_values(plan: str) -> np.ndarray:
    """내장 전술 하나의 수 19개 (PARAM_NAMES 순서)."""
    prof = _tp.tactical_profile(plan)
    prior = np.asarray(_ap._TACTICAL_PATTERN_PRIOR[_tp.tactical_plan_code(plan)], np.float64)
    return np.concatenate([[float(getattr(prof, f)) for f in PROFILE_FIELDS], prior / prior.sum()])


def to_unit(values) -> np.ndarray:
    """수 19개 → 탐색 상자 안의 [0, 1] 좌표."""
    return (np.asarray(values, np.float64) - BOUNDS[:, 0]) / (BOUNDS[:, 1] - BOUNDS[:, 0])


def from_unit(u) -> np.ndarray:
    return BOUNDS[:, 0] + np.clip(np.asarray(u, np.float64), 0.0, 1.0) * (BOUNDS[:, 1] - BOUNDS[:, 0])


def describe(values) -> dict:
    v = np.asarray(values, np.float64)
    out = {n: round(float(x), 4) for n, x in zip(PARAM_NAMES, v)}
    w = v[len(PROFILE_FIELDS):]
    for n, p in zip(PATTERN_NAMES, w / w.sum()):
        out[f"pattern_{n}"] = round(float(p), 4)
    return out


def _custom(slot="values"):
    v = _STATE[slot]
    return None if v is None else jnp.asarray(v, jnp.float32)


def _gather(plan_code):
    code = jnp.asarray(plan_code, dtype=jnp.int32)
    base = _ORIG_GATHER(code)                                   # 0~4 는 원래 표 (5·6 은 잘려서 4 가 되지만 아래에서 덮는다)
    out = {f: getattr(base, f) for f in PROFILE_FIELDS}
    for slot, c in (("opp_values", OPP_CODE), ("values", CUSTOM_CODE)):
        v = _custom(slot)
        if v is not None:
            out = {f: jnp.where(code == c, v[i], out[f]) for i, f in enumerate(PROFILE_FIELDS)}
    if _STATE["values"] is None and _STATE["opp_values"] is None:
        return base
    return _tp.TacticalProfile(**out)


def _select(episode_key, tactical_plan_code):
    if _STATE["values"] is None and _STATE["opp_values"] is None:
        return _ORIG_SELECT(episode_key, tactical_plan_code)
    code = jnp.asarray(tactical_plan_code, dtype=jnp.int32)
    row = jnp.clip(code, 0, _tp.TACTICAL_PLAN_COUNT - 1)
    probability = _ap._prior_table()[row]
    for slot, c in (("opp_values", OPP_CODE), ("values", CUSTOM_CODE)):
        v = _custom(slot)
        if v is not None:
            w = jnp.maximum(v[len(PROFILE_FIELDS):], 1e-6)
            probability = jnp.where(code == c, w / jnp.sum(w), probability)
    # 아래 두 줄은 원래 select_attack_pattern 과 같은 난수 흐름 (번호 0~4 에서는 결과가 원래와 같다)
    key = jax.random.fold_in(episode_key, _ap._PATTERN_DRAW_STREAM)
    draw = jax.random.uniform(key, dtype=jnp.float32)
    return jnp.sum(draw >= jnp.cumsum(probability)[:-1]).astype(jnp.int32)


def set_opponent_plan(st, opp_team: int, plan: str):
    """이미 초기화한 경기 상태(EnvState)에서 상대 팀의 전술 번호만 바꾼다 (jit 밖).

    규칙 정책은 전술 번호를 기억에서 읽으므로, 상대 전술마다 따로 컴파일하지 않고 자리마다 한 번 컴파일한 함수로
    모든 상대를 뛸 수 있다 (11v11 탐색에서 메모리와 컴파일 시간을 줄인다. scripts/check_tactics.py 가 같은 경기임을 확인한다).
    plan="custom_opp" 이면 번호 6 (상대 쪽 찾은 전술. 값은 set_opp_values / dynamic_opp).
    """
    code = OPP_CODE if plan == OPP_PLAN else _tp.tactical_plan_code(plan)
    put = lambda mem: mem._replace(team_tactical_plan=mem.team_tactical_plan.at[opp_team].set(code))
    st = st._replace(opp_memory=put(st.opp_memory))
    if getattr(st, "our_memory", None) is not None:      # 우리 팀 몫 정책(rule_config.py)도 상대 전술 번호를 같게 안다
        st = st._replace(our_memory=put(st.our_memory))
    return st


def install() -> None:
    """policy 모듈의 두 이름을 바꿔 끼운다 (여러 번 불러도 한 번만)."""
    if _STATE["installed"]:
        return
    _policy.gather_tactical_profile = _gather
    _policy.select_attack_pattern = _select
    _STATE["installed"] = True


def set_values(values) -> None:
    """우리 전술의 고정값 (수 19개). None 이면 끈다. 이 뒤에 추적하는 함수에 상수로 들어간다."""
    install()
    _STATE["values"] = None if values is None else np.asarray(values, np.float32)


@contextlib.contextmanager
def dynamic(values):
    """jit 안에서: with dynamic(v): ... 로 경기를 추적하면 v(추적 중인 값)가 우리 전술이 된다."""
    install()
    prev = _STATE["values"]
    _STATE["values"] = values
    try:
        yield
    finally:
        _STATE["values"] = prev


def set_opp_values(values) -> None:
    """상대 쪽 찾은 전술(번호 6)의 고정값. None 이면 끈다."""
    install()
    _STATE["opp_values"] = None if values is None else np.asarray(values, np.float32)


@contextlib.contextmanager
def dynamic_opp(values):
    """dynamic 과 같되 상대 쪽 찾은 전술(번호 6)의 값."""
    install()
    prev = _STATE["opp_values"]
    _STATE["opp_values"] = values
    try:
        yield
    finally:
        _STATE["opp_values"] = prev

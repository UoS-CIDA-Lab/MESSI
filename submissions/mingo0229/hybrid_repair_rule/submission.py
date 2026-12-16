"""대회 제출용 정책 (12/5 준비): MESSI 정책 규격(PlayerPolicy)을 따르는 '규칙 정책 + 우리 전술'.

왜 이렇게 만드나
  - MESSI 의 선수 정책 규격은 두 함수다 (MESSI/src/footballworld/policies/player.py).
      initialize(관측, 로스터) -> 상태
      step(관측, 로스터, 상태, match_key) -> (전원 행동 IntentAction, 다음 상태)
    대회 제출 형식이 아직 발표되지 않았으므로(12/5) 이 규격에 맞춰 둔다. 수업 자료의 HEART 처럼 파일로 내보내는(export)
    형식이어도 step 을 jax 로 내보내면 된다 (전술 값은 상수로 박힌다).
  - RuleBasedPolicy 를 상속하고 상태도 RulePolicyState 그대로 쓴다. MESSI 의 감독(교체·포메이션)을 잇는 함수
    (footballworld.rollout.refresh_policy_state, apply_management_tactics)가 RuleBasedPolicy 와 RulePolicyState 만 받기 때문이다.
  - 전술 번호: 우리 팀은 5 (messi_rl/tactics.py 의 우리 전술). 대회 쪽이 우리 팀 번호를 알려 주지 않을 수 있어서,
    team=None (기본)이면 양 팀 모두를 우리 전술로 계산하고 대회 쪽이 우리 팀 줄만 가져간다고 본다.
    team 을 주면 상대 팀 번호는 opponent_guess (기본 gegenpress)로 둔다.
  - 전술 값 19개는 step 을 추적(trace)하는 동안만 tactics.dynamic 으로 넣는다. 그래서 같은 프로세스의 다른 규칙 정책
    (상대 팀의 내장 전술)은 영향을 받지 않는다 (번호 0~4 의 계산은 원래 함수 그대로. scripts/check_tactics.py).
  - step 마다 상태의 전술 번호를 우리 번호로 다시 써 둔다 (감독 쪽 함수가 상태를 고쳐도 우리 전술이 유지되게).

사용:
    from messi_rl.submission import make_tactic_policy, load_values
    policy = make_tactic_policy(fw_env, load_values("results/tactic_search_2026-12/s11v11/best.json"))
    state = policy.initialize(fw_env.observe_all_si(rollout), roster)
    step = policy.step(fw_env.observe_all_si(rollout), roster, state, match_key)   # step.action, step.state

점검: python scripts/check_submission.py
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from footballworld.policies.rule_based import RulePolicyConfig, TacticalPlan, make_rule_based_policy
from footballworld.policies.rule_based import tactical_plan as _tp
from footballworld.policies.rule_based.policy import RuleBasedPolicy

from . import tactics as T


@dataclasses.dataclass(frozen=True)
class TacticPolicy(RuleBasedPolicy):
    """MESSI 규칙 정책 + 우리 전술 값. team_tactical_plan 에 5 가 들어 있는 팀이 우리 전술로 뛴다."""

    tactic_values: tuple = ()

    def _values(self):
        return jnp.asarray(self.tactic_values, jnp.float32)

    def _codes(self, state):
        return state._replace(team_tactical_plan=jnp.asarray(self.team_tactical_plan,
                                                             dtype=state.team_tactical_plan.dtype))

    def step(self, observations, roster, state, match_key=None):
        with T.dynamic(self._values()):
            return super().step(observations, roster, self._codes(state), match_key)

    def step_with_event_receipt(self, observations, roster, state, match_key=None):
        with T.dynamic(self._values()):
            return super().step_with_event_receipt(observations, roster, self._codes(state), match_key)

    def step_with_pass_diagnostic(self, observations, roster, state, match_key=None):
        with T.dynamic(self._values()):
            return super().step_with_pass_diagnostic(observations, roster, self._codes(state), match_key)

    def __call__(self, observations, roster):
        with T.dynamic(self._values()):
            return super().__call__(observations, roster)


@dataclasses.dataclass(frozen=True, eq=False)
class HybridPolicy(TacticPolicy):
    """우리 전술(규칙 정책) 위에 학습한 스위치·신경망을 얹은 정책 (E13·E14 하이브리드의 탐욕 행동).

    선수마다 스위치 logit > 0 (σ > 0.5) 이면 신경망의 행동 (의도 = 마스크 안에서 확률이 가장 높은 것, 연속값 = tanh(평균)),
    아니면 규칙 정책의 행동. 학습·평가 코드(messi_rl/ppo.py make_chunk_fn 의 greedy)와 같은 계산이다.
    신경망 입력은 step 이 받는 SI 관측·로스터에서 만든다 (MessiEnv 와 같은 식):
      관측 = flatten(normalize_observation(SI 관측)), 로스터 특징 = normalize_roster_metadata(SI 로스터),
      의도 마스크 = intent_availability_hint(SI 관측, SI 로스터) 에서 MOVE 는 늘 허용.
    대회 실행기(footballworld.rollout)는 정책의 step 만 부른다. step_with_event_receipt 등 다른 진입점은 규칙 행동만 낸다.
    eq=False: 신경망 가중치를 비교·해시하지 않는다 (해시는 TacticPolicy 의 필드로만).
    """

    nn: object = None          # _NNPart

    def step(self, observations, roster, state, match_key=None):
        out = super().step(observations, roster, state, match_key)
        return out._replace(action=self.nn.merge(observations, roster, out.action))


@dataclasses.dataclass(frozen=True, eq=False)
class _NNPart:
    actor: object              # flax 모듈 (nets.make_actor)
    params: object
    spec: object               # entity.EntitySpec (n_decisions = 경기 길이: '남은 시간' 칸의 분모)
    ctx: object                # 환경의 NormalizationContext
    flatten: object            # fw_env.flatten_observation
    rows: tuple                # 스위치를 쓸 슬롯 [2n] bool (team=None 이면 전원)

    def outputs(self, observations, roster):
        """→ (의도 [P], 연속값 [P, 7] (tanh 뒤), 스위치 열림 [P] bool). 전원(양 팀) 몫을 계산한다."""
        from footballworld.environment import intent_availability_hint
        from footballworld.environment.normalization import normalize_observation, normalize_roster_metadata

        from . import nets as N
        from .entity import ABILITIES, Roster, make_entities

        flat, _ = self.flatten(normalize_observation(observations, self.ctx))
        x = jnp.concatenate([flat.float32, flat.int32.astype(jnp.float32), flat.boolean.astype(jnp.float32)], axis=-1)
        mask = intent_availability_hint(observations, roster).at[:, 0].set(True)
        r = normalize_roster_metadata(roster, self.ctx)
        ro = Roster(r.is_goalkeeper, jnp.stack([getattr(r, a) for a in ABILITIES], axis=-1).astype(jnp.float32))
        ent = make_entities(x, ro, self.spec)
        out = self.actor.apply(self.params, ent.tokens, ent.common, ent.mask, ent.self_slot)
        intent = jnp.argmax(N.masked_logits(out.logits, mask), axis=-1).astype(jnp.int32)
        gate = out.gate > 0.0 if out.gate is not None else jnp.ones(intent.shape, bool)   # 스위치가 없으면 신경망이 전부
        return intent, jnp.tanh(N.select_row(out.mean, intent)), gate

    def merge(self, observations, roster, full):
        """규칙 정책이 낸 전원 행동에서 스위치가 열린 선수만 신경망 행동으로 (MessiEnv._merge 와 같은 변환)."""
        from .env_wrapper import N_INTENTS

        intent, cont, use = self.outputs(observations, roster)
        u = use & jnp.asarray(self.rows, bool)
        intent = jnp.clip(intent, 0, N_INTENTS - 1).astype(full.intent.dtype)
        c = jnp.clip(cont, -1.0, 1.0).astype(full.move.dtype)
        pick = lambda old, new: jnp.where(u.reshape(u.shape + (1,) * (new.ndim - 1)), new, old)
        return full._replace(intent=pick(full.intent, intent), move=pick(full.move, c[:, 0:2]),
                             force_to_ball=pick(full.force_to_ball, c[:, 2:4]), launch=pick(full.launch, c[:, 4]),
                             spin=pick(full.spin, c[:, 5:7]))


def make_hybrid_policy(fw_env, ckpt_path, team_size: int, minutes: float, values=None, team: int | None = None,
                       opponent_guess: str = "gegenpress", config: RulePolicyConfig | None = None,
                       require_gate: bool = True) -> HybridPolicy:
    """하이브리드 체크포인트(--rule-gate 로 학습한 actor.npz) → 제출용 정책.

    fw_env: footballworld.FootballWorld (MessiEnv 라면 .env). minutes: 경기 길이 (신경망의 '남은 시간' 칸, 결정 10개/초).
    values: 규칙 쪽 전술 값 19개. None 이면 체크포인트에 적힌 것 (our_rule_plan: 내장 전술 이름이면 그 값, custom 이면 tactic_values).
    team: None 이면 양 팀 모두 우리 정책으로 계산한다 (대회 쪽이 우리 팀 줄만 가져간다고 본다). 0/1 이면 그 팀만.
    require_gate=False 면 스위치가 없는 체크포인트(E4 처럼 신경망만 뛰는 정책)도 받는다. 그때는 신경망이 모든 행동을 낸다
    (학습·평가 때 MessiEnv 가 우리 자리 전부를 신경망 행동으로 바꾼 것과 같다. 규칙 정책은 상태만 이어 간다).
    """
    import jax

    from . import nets as N
    from .entity import make_entity_spec
    from .env_wrapper import MessiEnv

    actor, params, meta = N.load_checkpoint(ckpt_path)
    if require_gate and not N.NetConfig(**meta["net"]).rule_gate:
        raise ValueError(f"{ckpt_path}: 스위치(rule_gate)가 없는 체크포인트다")
    if values is None:
        extra = meta.get("extra", {})
        plan = extra.get("our_rule_plan") or "gegenpress"
        values = extra["tactic_values"] if plan == "custom" else T.builtin_values(plan)
    base = make_tactic_policy(fw_env, values, team=team, opponent_guess=opponent_guess, config=config)
    # 관측 배치(layout)는 팀 인원으로만 정해진다. 경기 길이(결정 수)는 MessiEnv 와 같은 식, 카운터 배율은 대회 환경의 것
    ref = MessiEnv(team_size, minutes)
    st0 = ref.reset(jax.random.key(0), jax.random.key(1))
    _, layout = ref.env.flatten_observation(ref.env.observe_all(st0.rollout))
    ctx = fw_env.normalization_context()
    spec = make_entity_spec(layout, team_size, ref.n_decisions, float(getattr(ctx, "counter_scale_ticks", 2 ** 22)))
    rows =tuple(True for _ in range(2 * team_size)) if team is None else \
        tuple(bool(i // team_size == team) for i in range(2 * team_size))
    nn = _NNPart(actor, params, spec, ctx, fw_env.flatten_observation, rows)
    fields = {f.name: getattr(base, f.name) for f in dataclasses.fields(TacticPolicy)}
    return HybridPolicy(**fields, nn=nn)


def load_values(path_or_name) -> np.ndarray:
    """best.json (search_tactic.py 결과) 경로 또는 내장 전술 이름 → 전술 값 19개."""
    s = str(path_or_name)
    if s.endswith(".json"):
        return np.asarray(json.loads(Path(s).read_text())["values"], np.float64)
    return T.builtin_values(s)


def load_config(path) -> dict:
    """후보 json 의 "config" ({설정값 이름: 값}, messi_rl/rule_config.py 의 칸). 없으면 빈 dict (= MESSI 기본 설정)."""
    s = str(path)
    if not s.endswith(".json"):
        return {}
    return dict(json.loads(Path(s).read_text()).get("config") or {})


def make_tactic_policy(fw_env, values, team: int | None = None, opponent_guess: str = "gegenpress",
                       config: RulePolicyConfig | None = None, config_overrides: dict | None = None) -> TacticPolicy:
    """fw_env: footballworld.FootballWorld (MessiEnv 라면 .env). values: 전술 값 19개 (tactics.PARAM_NAMES 순서).

    team=None: 양 팀 모두 우리 전술 (팀 번호를 몰라도 된다). team=0/1: 그 팀만 우리 전술, 상대는 opponent_guess.
    config_overrides: 우리 정책의 규칙 정책 설정값 {이름: 값} (load_config). 평가(MessiEnv(our_config=True))에서
    우리 팀 몫을 계산하는 정책과 같은 설정이 된다. RulePolicyConfig 의 검사를 그대로 거친다.
    """
    T.install()
    v = np.asarray(values, np.float64)
    if v.shape != (T.N_PARAMS,):
        raise ValueError(f"전술 값은 {T.N_PARAMS}개여야 한다: {v.shape}")
    if config is None:
        config = RulePolicyConfig(team_tactical_plans=(TacticalPlan(opponent_guess), TacticalPlan(opponent_guess)))
    if config_overrides:
        config = dataclasses.replace(config, **{k: float(x) for k, x in config_overrides.items()})
    base = make_rule_based_policy(fw_env, config)
    if team is None:
        codes = (T.CUSTOM_CODE, T.CUSTOM_CODE)
    else:
        guess = _tp.tactical_plan_code(opponent_guess)
        codes = tuple(T.CUSTOM_CODE if t == team else guess for t in (0, 1))
    fields = {f.name: getattr(base, f.name) for f in dataclasses.fields(RuleBasedPolicy)}
    fields["team_tactical_plan"] = codes
    return TacticPolicy(**fields, tactic_values=tuple(float(x) for x in v))

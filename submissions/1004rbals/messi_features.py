"""선수 관측 → 신경망 입력 벡터.

- 입력은 정책 step이 받는 SI 관측(observe_all_si, 관측자 축 22)과 SI roster.
  `normalize_observation`으로 정규화한 뒤 쓴다 (스케일은 환경 설정에서만 나온다).
- 같은 신경망을 team0/team1 양쪽에서 쓰도록 **우리 팀 기준**으로 바꾼다.
  - 위치/속도는 이미 관측자의 공격 방향 좌표계다.
  - 선수 슬롯 순서: **자기 자신** → 우리 팀 나머지(슬롯 번호 순) → 상대 팀 슬롯.
    (v1은 자기 자신이 우리 팀 11칸 중 자기 슬롯 위치에 있어서 MLP가 자기 역할을 찾기 어려웠다.
     BC 정책의 골키퍼가 거의 움직이지 않았던 원인으로 보고 v2에서 바꿨다.)
  - 팀 id(점유 팀, 재개 팀 등)는 [우리, 상대, 없음] one-hot, 점수는 (우리, 상대, 차이).
- 범주형 정수는 작은 one-hot (값 -1 = 없음 → 0번 칸).
- 역할 정보: 감독이 정한 포메이션 위치(anchor)와 역할(GK/CB/FB/CM/WM/CF/WF), 선수 능력치.
  포메이션 정보는 정책 state에 들고 있다가 전술 변경/교체 때 갱신한다 (tactics_for_team).
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from footballworld.environment.action_availability import intent_availability_hint
from footballworld.environment.normalization import normalize_observation, normalize_roster_metadata

FEATURE_VERSION = "rl.features/2"
CAT = 16   # 범주형 one-hot 크기 (값+1을 [0, CAT-1]로 자름)
ROLES = 8  # 역할 7종 + 없음


class Tactics(NamedTuple):
    """팀별 포메이션 정보. anchor [2, 22, 2], role [2, 22] (자기 팀 슬롯만 유효, 나머지 -1)."""
    anchor: jax.Array
    role: jax.Array


def tactics_for_team(env, rollout, management, roster) -> Tactics:
    outs = []
    for t in (0, 1):
        observer = jnp.argmax(roster.team_id == t).astype(jnp.int32)
        outs.append(env.observe_player_tactics(rollout, management, observer))
    return Tactics(jnp.stack([o.formation_anchor for o in outs]).astype(jnp.float32),
                   jnp.stack([o.formation_role for o in outs]).astype(jnp.int32))


def empty_tactics(n: int = 22) -> Tactics:
    return Tactics(jnp.zeros((2, n, 2), jnp.float32), jnp.full((2, n), -1, jnp.int32))


def _cat(x, size=CAT):
    return jax.nn.one_hot(jnp.clip(jnp.asarray(x, jnp.int32) + 1, 0, size - 1), size)


def _team_rel(team, own):
    """팀 id → [우리, 상대, 없음/기타]."""
    team = jnp.asarray(team, jnp.int32)
    return jnp.stack([team == own, (team == 1 - own) & (team >= 0), (team != own) & (team != 1 - own)],
                     -1).astype(jnp.float32)


def _f(x):
    return jnp.asarray(x, jnp.float32)


def encode_one(n_obs, roster_n, team_id, tactics: Tactics, own):
    """한 관측자(정규화 관측, 관측자 축 없음) → 1D 특성."""
    p = n_obs.players
    nslots = team_id.shape[0]
    me = n_obs.self_state.player_index
    order_key = jnp.where(jnp.arange(nslots) == me, 0, jnp.where(team_id == own, 1, 2))
    perm = jnp.argsort(order_key, stable=True)  # 자기 자신 → 우리 팀 → 상대 팀
    is_self = jnp.arange(nslots) == me
    own_slot = team_id == own
    slot = jnp.concatenate([
        _f(p.relative_position), _f(p.relative_velocity),
        _f(p.facing_sin)[:, None], _f(p.facing_cos)[:, None],
        _f(p.stamina_long)[:, None], _f(p.stamina_short)[:, None],
        _f(p.challenge_recovery_substeps)[:, None], _f(p.contact_lock_substeps)[:, None],
        _f(p.aerial_recovery_substeps)[:, None], _f(p.possession_loss_lock_substeps)[:, None],
        _f(p.yellow_cards)[:, None],
        jnp.stack([_f(p.on_pitch), _f(p.sent_off), _f(p.offside), _f(p.possessor), _f(p.restart_taker),
                   _f(p.release_taker), _f(p.last_actor), _f(p.contact_may_occur_this_frame),
                   _f(is_self), _f(own_slot)], -1),
        jnp.stack([_f(roster_n.max_speed), _f(roster_n.height), _f(roster_n.reach_height),
                   _f(roster_n.ball_control), _f(roster_n.endurance_factor), _f(roster_n.is_goalkeeper)], -1),
        tactics.anchor[own] * own_slot[:, None],
        _cat(jnp.where(own_slot, tactics.role[own], -1), ROLES),
    ], -1)[perm]

    m, lc, rs, rr = n_obs.match, n_obs.possession.last_contact, n_obs.restart, n_obs.restart_release
    c = m.clock
    score = _f(m.score)
    own_score, opp_score = score[own], score[1 - own]
    glob = jnp.concatenate([
        _f(n_obs.self_state.position), _f(n_obs.self_state.velocity),
        _f(n_obs.ball.relative_state), _f(n_obs.ball.live)[None],
        _f(n_obs.possession.control_ticks)[None],
        _team_rel(n_obs.possession.previous_team, own),
        _cat(lc.mechanism), _cat(lc.intent), _cat(lc.intent_source), _cat(lc.outcome),
        _cat(lc.restart_kind), _cat(lc.law11_effect), _f(lc.kick_applied)[None],
        _cat(rs.kind), _team_rel(rs.team, own), _f(rs.indirect)[None], _f(rs.substeps_remaining)[None],
        _f(rr.active)[None], _f(rr.untouched)[None], _cat(rr.kind), _f(rr.indirect)[None],
        _f(rr.law11_direct_exempt)[None], _cat(rr.release_mechanism),
        jnp.stack([own_score, opp_score, own_score - opp_score]) / 5.0,
        _team_rel(m.offside_direct_exempt_team, own), _team_rel(m.gk_handling_restricted_team, own),
        _cat(c.period, 8), _f(c.added_time_active)[None],
        jnp.stack([_f(c.period_regulation_progress), _f(c.match_regulation_progress),
                   _f(c.dead_ball_accrued_fraction), _f(c.added_time_elapsed_fraction),
                   _f(c.added_time_remaining_fraction), _f(c.period_dead_ball_counter),
                   _f(c.added_time_elapsed_counter), _f(c.added_time_remaining_counter)]),
    ])
    feat = jnp.concatenate([slot.reshape(-1), glob])
    return jnp.where(n_obs.valid, feat, 0.0)


def encode(env, obs_si, roster, tactics: Tactics, observers=None):
    """관측자 → [K, F] 특성, [K, 6] 의도 가용 마스크, [K] 행동 가능 여부.
    observers=None이면 22명 전부, 아니면 그 관측자 슬롯들만 계산한다(계산량 절약)."""
    if observers is not None:
        obs_si = jax.tree.map(lambda x: x[observers], obs_si)
    ctx = env.normalization_context()
    n_obs = normalize_observation(obs_si, ctx)
    roster_n = normalize_roster_metadata(roster, ctx)
    me = jnp.asarray(obs_si.self_state.player_index, jnp.int32)
    own = jnp.asarray(roster.team_id, jnp.int32)[jnp.clip(me, 0, roster.team_id.shape[0] - 1)]
    feats = jax.vmap(encode_one, in_axes=(0, None, None, None, 0))(n_obs, roster_n, roster.team_id, tactics, own)
    avail = intent_availability_hint(obs_si, roster, ball=env.ball, stadium=env.stadium, reach=env.reach,
                                     scale=env.action_scale, body=env.body)
    k = jnp.arange(me.shape[0])
    safe = jnp.clip(me, 0, roster.team_id.shape[0] - 1)
    active = obs_si.valid & obs_si.players.on_pitch[k, safe] & ~obs_si.players.sent_off[k, safe]
    avail = avail.at[:, 0].set(True)  # MOVE는 항상 가능 (마스크가 전부 False가 되는 것을 막음)
    return feats, avail, active


def make_global_encoder(env, sample_rollout):
    """MAPPO critic용 전역 상태 인코더. rollout → [G] float32.
    global_state_view를 평탄화하고: 실수 블록 그대로, 불리언 블록 0/1, 정수 블록은 선수 고유번호(player_id)를
    빼고 작은 one-hot(값+1을 [0,15]로 자름). 팀 id는 절대값(0/1)이라 critic에 우리 팀 one-hot을 따로 준다."""
    import numpy as np
    view = env.global_state_view(sample_rollout)
    _, layout = env.flatten_global_state(view)
    keep = []
    for leaf in layout.leaves:
        if str(leaf.dtype) == "int32" and "player_id" not in leaf.path:
            keep += list(range(leaf.offset, leaf.offset + leaf.size))
    keep = np.asarray(keep, np.int32)

    def encode_global(rollout):
        flat, _ = env.flatten_global_state(env.global_state_view(rollout))
        ints = jnp.asarray(flat.int32)[keep]
        return jnp.concatenate([jnp.asarray(flat.float32, jnp.float32), jnp.asarray(flat.boolean, jnp.float32),
                                jax.nn.one_hot(jnp.clip(ints + 1, 0, CAT - 1), CAT).reshape(-1)])

    return encode_global

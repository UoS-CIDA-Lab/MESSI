# MESSI 리그 정책 제출 가이드

강화학습 수업의 MESSI 11대11 리그에 학습한 정책을 제출하는 방법입니다.
제출물은 파이썬 코드가 아니라 `jax.export`로 내보낸 계산 그래프입니다.
평가 쪽은 학생 코드를 import하지 않고 이 그래프만 실행합니다.

## 한눈에 보기

1. 한 팀(11명)을 조종하는 정책을 만듭니다(아래 "정책 규약").
2. `footballworld.save_submission`으로 `submissions/<GitHub 핸들>/`에 `entry.bin`과 `entry.toml`을 만듭니다.
3. `python submissions/validate.py submissions/<GitHub 핸들>/entry.bin --play 1`로 로컬에서 검사하고 한 경기를 돌려 봅니다.
4. `UoS-CIDA-Lab/MESSI`를 Fork해서 그 폴더만 커밋하고, **`hw` 브랜치**로 Pull Request를 올립니다.
5. CI의 `League entries` 작업이 통과해야 합니다. 다시 제출하려면 같은 폴더의 파일을 덮어써서 PR을 올립니다.

명령어까지 포함한 자세한 절차는 아래 "단계별 제출 방법"을 따라 하세요.

## 단계별 제출 방법

아래에서 `<id>`는 본인의 GitHub 아이디(소문자)입니다. 예: `hong-gildong`

### 1단계. 저장소 Fork

1. https://github.com/UoS-CIDA-Lab/MESSI 에서 오른쪽 위 **Fork**를 누릅니다.
2. **"Copy the `newenv` branch only" 체크를 반드시 해제**합니다.
   저장소의 기본 브랜치가 `newenv`라서, 체크된 채로 두면 `hw` 브랜치가 복사되지 않습니다.
3. **Create fork**를 누릅니다.

### 2단계. 내려받기와 설치 (Python 3.10 이상)

```bash
git clone https://github.com/<id>/MESSI.git
cd MESSI
git checkout hw
git remote add upstream https://github.com/UoS-CIDA-Lab/MESSI.git
git pull upstream hw                  # 최신 hw 반영 (이미 Fork한 사람도 실행)

python -m venv .venv
source .venv/bin/activate             # Windows: .venv\Scripts\activate
pip install -e '.[contest]'
export JAX_THREEFRY_PARTITIONABLE=0   # Windows PowerShell: $env:JAX_THREEFRY_PARTITIONABLE="0"
```

`JAX_THREEFRY_PARTITIONABLE=0`이 없으면 FootballWorld가 바로 오류를 냅니다. 새 터미널을 열 때마다 설정하세요.

### 3단계. 정책 저장

[`examples/league_submission.py`](../examples/league_submission.py)가 템플릿입니다.
- `MyTeamPolicy`를 학습한 정책으로 바꾸고, 학습한 가중치를 불러오도록 고칩니다.
- 그다음 아래처럼 실행합니다.

```bash
python examples/league_submission.py <id> --name "팀 이름" --description "한 줄 설명"
```

- 실행하면 `submissions/<id>/entry.bin`과 `entry.toml`이 생깁니다.
- 절차만 먼저 시험해 보려면 `--rule`을 붙입니다. 내장 규칙 정책이 저장됩니다.
- 직접 저장하려면 `footballworld.save_submission(정책, "submissions/<id>", name=..., description=...)`을 부릅니다.
- 저장 전에 아래 "제한"의 검사를 모두 하므로, 실패하면 이유가 출력되고 파일은 만들어지지 않습니다.

### 4단계. 로컬 검사와 시험 경기

```bash
python submissions/validate.py submissions/<id>/entry.bin --play 1
```

- CI와 같은 검사를 한 뒤, 내장 규칙 정책과 90분 경기를 한 판 치르고 스코어를 출력합니다.
- 노트북 CPU에서 2~3분 걸립니다.
- `--play 2`로 하면 진영을 바꿔 두 판을 치릅니다.

### 5단계. 커밋과 push

**자기 폴더만** 커밋합니다.

```bash
git checkout -b submit-<id>
git add submissions/<id>
git commit -m "Submit <id>"
git push origin submit-<id>
```

### 6단계. Pull Request

1. GitHub의 본인 Fork 페이지에서 **Compare & pull request**를 누릅니다.
2. 비교 대상을 다음과 같이 맞춥니다.
   - **base repository: `UoS-CIDA-Lab/MESSI`, base: `hw`**
   - head repository: `<id>/MESSI`, compare: `submit-<id>`
3. 제목은 `Submit <id>` 정도로 쓰고 PR을 만듭니다.

GitHub CLI를 쓴다면 다음 명령으로도 됩니다.

```bash
gh pr create --repo UoS-CIDA-Lab/MESSI --base hw --title "Submit <id>" --body "MESSI league entry"
```

### 7단계. CI 확인

- PR 아래의 **League entries** 검사가 통과(초록색)해야 합니다. 실패하면 로그에 거부 이유가 나옵니다.
- 통과한 PR은 조교가 병합합니다.

### 다시 제출하기

- 같은 `submissions/<id>/` 파일을 새로 저장해서 덮어씁니다.
- PR이 아직 열려 있으면 같은 브랜치에 commit·push만 하면 PR에 반영됩니다.
- 이미 병합되었으면 `git pull upstream hw` 후 4~6단계를 반복합니다.
- **마감: 12월 18일(금) 23:59.** 마감 시각까지 PR에 올라온 마지막 커밋(League entries 통과)이 최종 제출물입니다.

## 정책 규약

제출 정책은 **한쪽 팀의 관측을 보고 그 팀 11명의 행동만 결정**합니다.
같은 제출물이 0팀으로도, 1팀으로도 뛸 수 있습니다.

| 입력/출력 | 내용 |
|---|---|
| `observations` | 자기 팀 11명의 관측 행. `env.observe_all_si(rollout)`에서 자기 팀 슬롯만 잘라 낸 것으로, 각 leaf의 맨 앞 축이 11입니다. 각 행은 그 선수의 공격 방향 좌표계로 경기장 전체(22명, 공, 점수, 시계 등)를 담습니다. |
| `roster` | 22명 전원의 SI 로스터 표(`team_id`, `player_id`, `is_goalkeeper`, 능력치 등) |
| `state` | 자유롭게 정하는 순환 상태(PyTree). **구조·shape·dtype이 경기 내내 고정**이어야 합니다. |
| `match_key` | 경기마다 고정된 JAX PRNG 키. 무작위성이 필요하면 여기서 파생합니다. |
| 반환 | `PlayerPolicyStep(action=IntentAction(...), state=...)`. 행동의 맨 앞 축은 11(자기 팀 선수 순서)입니다. |

- 0팀은 슬롯 0~10, 1팀은 슬롯 11~21을 경기 내내 사용합니다(교체도 같은 슬롯에서 일어남).
  자기 팀 번호는 `observations.self_state.player_index`나 `roster.team_id`로 알 수 있습니다.
- 관측은 이미 자기 팀 공격 방향 기준이므로, 진영(홈/원정)이나 하프타임 진영 교체를 따로 처리할 필요가 없습니다.
- 정규화된 관측이 필요하면 정책 안에서 변환합니다(`docs/model-output.md` 참고).
- 22행 전체 관측이 필요하면 `footballworld.contest.expand_team_observation(observations)`로 자기 팀 관측에서 상대 팀 행을 복원할 수 있습니다.

정책은 다음 형태의 객체입니다.

```python
from footballworld.policies.player import PlayerPolicyStep

class MyTeamPolicy:
    def initialize(self, observations, roster):
        return state0                       # 고정 shape PyTree

    def step(self, observations, roster, state, match_key):
        ...
        return PlayerPolicyStep(action=action, state=next_state)

    # 선택: 교체(로스터 변경) 직후 / 감독의 포메이션 변경 직후 상태 갱신
    def refresh_roster(self, observations, previous_roster, roster, state):
        return state
    def apply_tactics(self, tactics, roster, state):
        return state
```

`refresh_roster`와 `apply_tactics`는 없어도 됩니다. 없으면 상태를 그대로 둡니다.
학습한 가중치는 `save_submission` 시점의 값이 그래프 상수로 저장됩니다.

### 규칙 정책 활용

내장 규칙 정책(`make_rule_based_policy`)을 그대로 제출할 수도 있고, 일부 상황에만 섞어 쓸 수도 있습니다
(`footballworld.contest.RuleTeamPolicy`가 규칙 정책을 한 팀 정책으로 감쌉니다).
규칙 정책 코드를 활용해도 됩니다.

### 다른 사람의 제출 모델

**다른 사람의 제출 모델(`entry.bin`)을 내려받거나 확인·활용해서는 안 됩니다.**
상대로 학습하거나, 증류하거나, 자기 정책 안에 넣어 쓰는 것 모두 해당합니다. 각자 자기 정책을 직접 만들어 제출해 주세요.

### 감독(교체·포메이션)

감독 정책은 제출하지 않습니다. 리그 평가에서는 양 팀 모두 내장 규칙 기반 감독이 교체·포메이션·세트피스 키커를 정합니다.

## 저장

```python
import footballworld as fw

submission = fw.save_submission(
    MyTeamPolicy(...),               # 또는 make_rule_based_policy(env)
    "submissions/<GitHub 핸들>",
    name="우리 팀 이름",              # 한 줄, 64자 이하
    description="한 줄 설명",         # 한 줄, 200자 이하
)
print(submission.flops_per_decision, submission.decision_memory_bytes)
```

`save_submission`은 그래프를 내보낸 뒤 아래 검사를 모두 통과해야 파일을 씁니다.

## 제한

| 항목 | 상한 | 참고: 내장 규칙 정책 |
|---|---|---|
| `entry.bin` 크기 | 16 MB | 0.46 MB |
| 결정 1회(11명 `step` 한 번)의 연산량 | 2,000만 flops | 약 218만 flops |
| 결정 1회의 작업 메모리 | 64 MB | 약 0.25 MB |
| 순환 상태 크기 | 256 KiB | 1.9 KB |
| `entry.toml` 크기 | 16 KiB | |

연산량과 작업 메모리는 XLA가 컴파일한 `step` 그래프의 비용 분석값(CPU, 배치 1)입니다.
한 경기는 팀마다 약 54,000번 결정하고 리그는 여러 경기를 CPU에서 돌리므로, 정책 비용이 시뮬레이션 비용을 크게 넘지 않도록 정했습니다.
참고로 Apple M1 CPU에서 환경 한 스텝은 약 0.55 ms이고, 선수별 MLP로 약 1,700만 flops인 정책은 결정 1회에 약 0.25 ms가 걸렸습니다.

그 밖의 검사:
- 그래프 4개(`initialize`, `step`, `refresh`, `tactics`)의 입출력 shape·dtype이 규약과 일치해야 합니다.
- CPU용으로 내보내야 합니다(기본값).
- XLA 밖을 호출하면 안 됩니다(`pure_callback`, `io_callback` 등의 custom call 금지).
- 양 팀 위치에서 시험 실행한 출력이 모두 유한값이어야 합니다.

## 제출 폴더 규칙

```
submissions/
  <GitHub 핸들>/        # 소문자 GitHub 아이디 그대로 (예: hong-gildong)
    entry.bin
    entry.toml
```

- 폴더명이 곧 팀입니다. 한 사람(팀)당 폴더 하나이며, 다시 제출하면 같은 폴더를 덮어씁니다.
- 심볼릭 링크는 허용하지 않습니다.
- PR에는 자기 폴더만 포함합니다.

## 리그 평가

- 경기 설정: 11대11, 전·후반 각 45분(하프타임 15분, 추가시간 포함). 정책 결정은 10Hz입니다.
- 선수 능력치는 경기마다 양 팀 모두 확률적으로 정해집니다. 그래서 대규모 병렬 시뮬레이션으로 승률·레이팅을 계산합니다.
- 각 제출물은 자기 팀 관측만으로 자기 팀만 조종하며, 두 제출물은 서로 독립적으로 실행됩니다.
- 마지막 날 진행 방식(레이팅 공개, 대표 경기 시연 등)은 따로 공지합니다.

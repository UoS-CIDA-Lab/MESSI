# MESSI 리그 정책 제출 가이드

강화학습 수업의 MESSI 11대11 리그에 학습한 정책을 제출하는 방법입니다.
제출물은 **파이썬 코드**입니다. 아래 "코드 형식"에 맞춘 `policy.py`를 제출하면
평가와 시연 때 조교가 그 코드를 직접 실행합니다.
PyTorch, JAX, Hugging Face 모델(LLM 포함) 등 어떤 프레임워크를 써도 됩니다.

- **마감: 12월 18일(금) 23:59**. 마감 시각까지 PR에 올라온 마지막 커밋(League entries 통과)이 최종 제출물입니다.
- 최종 발표: 12월 21일(월)

## 한눈에 보기

1. `examples/submission_template/` 폴더를 `submissions/<GitHub 아이디>/`로 복사합니다.
2. `policy.py`의 `Policy` 클래스를 학습한 정책으로 바꿉니다(아래 "코드 형식").
3. `python submissions/validate.py submissions/<GitHub 아이디> --play 1`로 형식을 검사하고 규칙 정책과 한 경기를 치러 봅니다.
4. 저장소를 Fork해서 그 폴더만 커밋하고, **`hw` 브랜치**로 Pull Request를 올립니다.
5. PR의 **League entries** 검사(형식 검사)가 통과해야 합니다.

## 코드 형식

### 폴더 구성

```
submissions/
  <GitHub 아이디>/        # 소문자 GitHub 아이디 그대로 (예: hong-gildong)
    submission.toml       # 필수: 팀 정보와 외부 링크 파일 목록
    policy.py             # 필수: class Policy
    requirements.txt      # 선택: 추가로 필요한 pip 패키지
    (그 밖의 코드, 작은 가중치 파일 등)
```

- 폴더명이 곧 팀입니다. 한 사람(팀)당 폴더 하나이며, 다시 제출하면 같은 폴더를 고칩니다.
- 저장소에 커밋하는 파일은 **각 16MB 이하**여야 합니다. 더 큰 파일은 아래 "큰 파일(외부 링크)"로 제출합니다.
- 심볼릭 링크는 허용하지 않습니다. PR에는 자기 폴더만 포함합니다.

### `submission.toml`

```toml
name = "우리 팀 이름"          # 한 줄, 64자 이하
description = "한 줄 설명"     # 한 줄, 200자 이하
format = 2                     # 반드시 2

# 16MB가 넘는 파일마다 하나씩 (없으면 생략)
[[weights]]
path = "model.pt"              # 이 폴더 기준 경로. 코드에서 이 경로로 읽습니다.
url = "https://github.com/<id>/MESSI/releases/download/v1/model.pt"
sha256 = "0f1e...(64자리 소문자 16진수)"
```

이 밖의 키는 허용하지 않습니다.

### `policy.py`

`policy.py`는 `Policy` 클래스를 정의해야 합니다. 모든 입출력은 NumPy 배열입니다.

```python
class Policy:
    def __init__(self, directory: str) -> None:
        """경기마다 한 번. directory는 이 제출 폴더의 절대 경로입니다.
        가중치는 여기서 읽습니다(예: Path(directory) / "model.pt")."""

    def reset(self, team: int, observation: dict, roster: dict) -> None:
        """킥오프 직전 한 번. team은 0 또는 1입니다."""

    def act(self, observation: dict, roster: dict) -> dict:
        """경기 시간 0.1초마다 한 번(10Hz). 자기 팀 11명의 행동을 돌려줍니다."""

    # 아래 두 메서드는 선택입니다(없으면 호출하지 않습니다).
    def on_roster_change(self, observation: dict, previous_roster: dict, roster: dict) -> None:
        """교체로 로스터가 바뀐 직후."""

    def on_tactics(self, tactics: dict, roster: dict) -> None:
        """감독이 포메이션을 바꾼 직후."""
```

- 정책이 기억해야 할 것(RNN 은닉 상태 등)은 `self`에 저장합니다. 상태의 모양이나 크기 제한은 없습니다.
- `policy.py`와 같은 폴더의 다른 파이썬 파일은 그대로 import할 수 있습니다.
- `print` 출력은 표준 오류로 보내지며, 경기 진행에는 영향을 주지 않습니다.
- 예외가 나면 그 경기는 실패로 처리되고 traceback이 출력됩니다.

### 입력: `observation`

자기 팀 11명의 관측입니다. 모든 배열의 맨 앞 축은 11이고, 자기 팀 슬롯 순서를 따릅니다.
- 0팀은 슬롯 0~10, 1팀은 슬롯 11~21을 경기 내내 씁니다. 교체도 같은 슬롯에서 일어납니다.
- 각 행은 그 선수 기준으로 경기장 전체(22명, 공, 점수, 시계 등)를 담습니다.
- 좌표는 늘 **자기 팀 공격 방향 기준**입니다. 그래서 같은 코드가 0팀으로도 1팀으로도 뛰고, 하프타임 진영 교체도 따로 처리할 필요가 없습니다.

| 키 | 모양 | 내용 |
|---|---|---|
| `valid` | (11,) bool | 그 슬롯에 경기 중인 선수가 있는지 |
| `self_state` | `player_index` (11,), `position` (11,2), `velocity` (11,2) | 자기 슬롯 번호, 위치(m), 속도(m/s) |
| `players` | 대부분 (11,22) 또는 (11,22,2) | 22명 각각의 상대 위치·속도, 방향, 체력, 카드, 경기장 안 여부, 공 소유 여부 등 |
| `ball` | `relative_state` (11,9), `live` (11,) | 공의 상대 위치·높이·상대 속도·스핀, 인플레이 여부 |
| `possession`, `restart`, `restart_release` | (11,) | 소유 팀, 마지막 접촉, 세트피스 종류·팀 등 |
| `match` | `score` (11,2), `clock` 등 | 점수(자기 팀 먼저), 경기 시간 |

정확한 키 목록은 템플릿의 `player_features`처럼 dict를 순회하면 볼 수 있습니다.
각 값의 의미는 `docs/model-output.md`에 있습니다.

### 입력: `roster`, `tactics`

- `roster`: 22명 전원의 정보(배열 길이 22)입니다. `team_id`, `player_id`, `is_goalkeeper`가 있고, 능력치로 `max_speed`, `reach_height`, `height`, `ball_control`, `endurance_factor`가 있습니다.
- `tactics`: 자기 팀 포메이션입니다. `formation_anchor`(22,2), `formation_role`(22,) 등이 들어 있습니다.

### 출력: `act`의 반환값

다음 다섯 키를 가진 dict를 돌려줍니다. 행 순서는 `observation`과 같습니다.

| 키 | 모양 | 값 |
|---|---|---|
| `intent` | (11,) 정수 | 0 MOVE, 1 CONTROL, 2 PASS, 3 SHOT, 4 CLEAR, 5 CHALLENGE |
| `move` | (11,2) | 이동 방향과 크기 |
| `force_to_ball` | (11,2) | 공에 가할 힘의 방향과 크기 |
| `launch` | (11,) | 띄우는 정도 |
| `spin` | (11,2) | 옆·뒤 회전 |

- 연속값은 `[-1, 1]` 범위이며, 범위를 벗어나면 잘라 냅니다.
- 다음 경우에는 오류로 처리합니다: 키가 다를 때, 모양이 다를 때, NaN이나 무한대가 있을 때, `intent`가 0~5 밖일 때.
- 각 행동의 의미는 `docs/action-space.md`를 참고하세요.

### 실행 환경

- 각 팀의 코드는 **별도 프로세스**에서 실행됩니다.
- 설치 환경은 Python 3.12, `footballworld`(`hw` 브랜치), 그리고 `requirements.txt`의 패키지입니다.
- `requirements.txt`에는 패키지 버전을 고정해 적어 주세요(예: `torch==2.5.1`).
- **GPU 메모리(VRAM)는 팀당 8GB 이하**입니다. 두 팀의 정책이 시연 장비 한 대에서 함께 실행되기 때문입니다.
- 결정 시간에는 따로 제한이 없습니다. 한 경기에 팀마다 약 57,000번 결정하며, `validate.py --play`가 결정 1회 평균 시간을 보여 줍니다.
- **경기 중 인터넷 접속과 외부 API 호출(OpenAI, Claude 등)은 금지**합니다. 시연 장비에서 직접 실행되는 모델만 쓸 수 있습니다.

### 큰 파일(외부 링크)

16MB가 넘는 파일(모델 가중치 등)은 커밋하지 말고 외부에 올린 뒤 `[[weights]]`에 적습니다.

- `url`은 **HTTPS GET 한 번으로 파일 자체가 내려받아지는 주소**여야 합니다. 예를 들면 다음과 같습니다.
  - 본인 Fork의 GitHub Release 첨부 파일: Release 페이지에서 파일을 올리면 `.../releases/download/<태그>/<파일>` 주소가 생깁니다(파일당 2GB까지).
  - Hugging Face 파일의 `.../resolve/main/<파일>` 주소
- Google Drive 공유 링크처럼 확인 페이지가 뜨는 주소는 해시가 맞지 않아 거부됩니다.
- `sha256` 값은 다음 명령으로 구합니다.

  ```bash
  python -c "from footballworld.submission import file_sha256; print(file_sha256('submissions/<id>/model.pt'))"
  ```

- 링크의 파일은 최종 발표 때까지 지우거나 바꾸지 마세요. 해시가 맞지 않으면 제출로 인정되지 않습니다.
- `validate.py --play`는 폴더에 없는 `[[weights]]` 파일을 내려받고 모든 해시를 확인합니다. 이미 있는 파일은 내려받지 않고 해시만 확인합니다.

### 규칙 정책 활용

규칙 정책 코드를 활용해도 됩니다. `footballworld.submission.RulePolicy`는 내장 규칙 정책을 위 형식으로 감싼 클래스입니다.

```python
from footballworld.submission import RulePolicy

class Policy:
    def __init__(self, directory):
        self.rule = RulePolicy()
    def reset(self, team, observation, roster):
        self.rule.reset(team, observation, roster)
    def act(self, observation, roster):
        action = self.rule.act(observation, roster)
        # 필요한 부분만 바꿉니다.
        return action
```

`RulePolicy`의 `on_roster_change`, `on_tactics`도 함께 불러 주면 규칙 정책이 교체와 포메이션 변경을 반영합니다.
규칙 정책을 그대로 제출하는 예제는 `examples/submission_rule/`에 있습니다.

### 다른 사람의 제출 모델

**다른 사람의 제출 모델과 가중치를 내려받거나 확인·활용해서는 안 됩니다.**
상대로 학습하거나, 증류하거나, 자기 정책 안에 넣어 쓰는 것 모두 해당합니다. 각자 자기 정책을 직접 만들어 제출해 주세요.

### 감독(교체·포메이션)

감독 정책은 제출하지 않습니다. 리그 평가에서는 양 팀 모두 내장 규칙 기반 감독이 교체·포메이션·세트피스 키커를 정합니다.

## 단계별 제출 방법

아래에서 `<id>`는 본인의 GitHub 아이디(소문자)입니다. 예: `hong-gildong`

### 1단계. 저장소 Fork

1. https://github.com/UoS-CIDA-Lab/MESSI 에서 오른쪽 위 **Fork**를 누릅니다.
2. **"Copy the `newenv` branch only" 체크를 반드시 해제**합니다.
   저장소의 기본 브랜치가 `newenv`라서, 체크된 채로 두면 `hw` 브랜치가 복사되지 않습니다.
3. **Create fork**를 누릅니다.

### 2단계. 내려받기와 설치 (Python 3.10 이상, 평가 환경은 3.12)

```bash
git clone https://github.com/<id>/MESSI.git
cd MESSI
git checkout hw
git remote add upstream https://github.com/UoS-CIDA-Lab/MESSI.git
git pull upstream hw                  # 최신 hw 반영 (이미 Fork한 사람도 실행)

python -m venv .venv
source .venv/bin/activate             # Windows: .venv\Scripts\activate
pip install -e .
export JAX_THREEFRY_PARTITIONABLE=0   # Windows PowerShell: $env:JAX_THREEFRY_PARTITIONABLE="0"
```

`JAX_THREEFRY_PARTITIONABLE=0`이 없으면 FootballWorld가 바로 오류를 냅니다. 새 터미널을 열 때마다 설정하세요.

### 3단계. 정책 작성

```bash
cp -r examples/submission_template submissions/<id>
```

- `submissions/<id>/policy.py`의 `Policy`를 학습한 정책으로 바꿉니다.
- `submission.toml`의 `name`과 `description`을 고칩니다.
- 필요한 패키지는 `requirements.txt`에 적습니다.

### 4단계. 로컬 검사와 시험 경기

```bash
python submissions/validate.py submissions/<id> --play 1 --steps 600   # 1분짜리 빠른 확인
python submissions/validate.py submissions/<id> --play 1               # 90분 한 경기
```

- 형식 검사를 한 뒤, 내장 규칙 정책과 경기를 치르고 결과를 출력합니다. 출력에는 스코어, 결정 1회 평균 시간, (PyTorch로 GPU를 쓰면) GPU 메모리 최대 사용량이 나옵니다.
- `--play 2`로 하면 진영을 바꿔 두 판을 치릅니다.
- 내장 규칙 정책끼리 한 경기는 노트북 CPU에서 몇 분 걸립니다.

### 5단계. 커밋과 push

**자기 폴더만** 커밋합니다. `[[weights]]`에 적은 큰 파일은 커밋하지 않습니다.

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
- CI는 폴더 이름, `submission.toml`, 파일 크기만 검사하고 코드는 실행하지 않습니다. 코드가 실제로 도는지는 4단계에서 꼭 직접 확인하세요.
- 통과한 PR은 조교가 병합합니다.

### 다시 제출하기

- 같은 `submissions/<id>/` 폴더를 고칩니다.
- PR이 아직 열려 있으면 같은 브랜치에 commit·push만 하면 PR에 반영됩니다.
- 이미 병합되었으면 `git pull upstream hw` 후 4~6단계를 반복합니다.
- 가중치 파일을 바꿨다면 새 링크와 새 `sha256`을 적어 주세요.

## 리그 평가

- 경기 설정: 11대11, 전·후반 각 45분(하프타임 15분, 추가시간 포함). 정책 결정은 10Hz입니다.
- 선수 능력치는 경기마다 양 팀 모두 무작위로 정해지며, 팀이 정할 수 없습니다. 그래서 여러 경기를 시뮬레이션해 승률과 레이팅을 계산합니다.
- 각 제출물은 자기 팀 관측만으로 자기 팀만 조종하며, 두 제출물은 서로 다른 프로세스에서 독립적으로 실행됩니다.
- MESSI는 HEART보다 학습 난이도가 높다는 점을 고려해 평가합니다.
- 마지막 날 진행 방식(레이팅 공개, 대표 경기 시연 등)은 따로 공지합니다.

# rl_pd — 초기 프롬프트 (컨텍스트)

루트 `rl_pd`는 **메쉬 분할 파트 디컴포지션(part decomposition)용 강화학습 환경**을 새로 짤 때 사용하는 패키지/앱 디렉터리입니다. 기존 `pointmae/pointmae/pointmae/reinforcement_pd/` 코드는 참고·이식 대상으로만 두고, 여기서 **컴팩트하게 리팩터링**합니다.

## 범위

- Gymnasium 호환 `Env`(또는 그 래퍼): `reset` / `step`, `observation_space`, `action_space`.
- 분할 실행은 기존 `decomposition`(또는 `recursive_decomposition` 등)과의 **명확한 경계**(어디까지가 환경, 어디부터가 PD 엔진)를 둔다.
- 관찰 벡터 조립 로직은 상위 디렉터리 `observation/` 모듈로 이전한다(순환 import 방지 위해 인터페이스만 의존).

## 비목표 (초기 단계)

- Point‑MAE/학습 코드 전체 이전 불필요. 필요 시 `pointmae` 쪽 인코더를 **옵션 의존성**으로 연결한다.
- TensorBoard/SB3 트레이닝 스크립트는 두 번째 단계에서 `rl_pd/train/` 등으로 분리 검토.

## 디렉터리 구조 (권장, 점진적)

```
rl_pd/
  PROMPT.md          # 이 파일
  engine.py          # split_mesh_plane → cut_face_subdivision (earcut_only_rl)
  envs/              # Gymnasium 환경 (다음 단계)
  configs/           # YAML/JSON (선택)
  tests/             # Env 스모크 테스트
```

분할 백엔드: `from rl_pd import split_mesh_plane, DEFAULT_GEOM_OPTS`  
관찰: `observation.build_compact_observation` + `docs/observation/observation_new.md`

필요해지면 `README.md`(사용법)와 `SPEC.md`(액션/종료 조건 표)를 추가한다.

## 작업 시 지시문 (복사용)

```
rl_pd 규칙을 따른다.
- 새 환경 코드는 프로젝트 루트의 rl_pd/ 아래에만 추가한다.
- observation 벡터는 ../observation (또는 패키지 observation)의 명세/빌더를 통해 생성한다—Env 안에 거대한 _get_state 를 두지 않는다.
- 레거시 reinforcement_pd 와 행동/보상 호환 필요 시 해당 파일명과 클래스명을 SPEC에 명시하고, 동작 차이가 있으면 CHANGELOG 형태로 남긴다.
- 최소 스코프부터: 빈 Env 스켈통 + 더미 분할 + observation 연동 + pytest 1개.
```

## 레거시 매핑 (참고)

| 레거시 | 역할 |
|--------|------|
| `reinforcement_pd/rl_environment*.py` | Env 변형별 구현 |
| `reinforcement_pd/recursive_decomposition.py` | 분할 백엔드 |
| `reinforcement_pd/reward_system*.py` | 보상 |
| 형제 디렉터리 `observation/` | 새 관찰 전담 모듈 |

이 문서와 `observation/PROMPT.md`는 세션 시작 시 에이전트/사람에게 붙여 **일관된 방향**을 맞추기 위한 것이다.

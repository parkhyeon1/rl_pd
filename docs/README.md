# rl_pd 리팩토링 문서

`rl_pd`는 기존 `pointmae/pointmae/pointmae/reinforcement_pd`를 정리해서 새로 구성할 대상 디렉터리다.

단, 현재 최우선 목표는 깔끔한 재구성이 아니라 **1일 내 학습 run 성공**이다. 따라서 이번 phase에서는 이미 검증된 레거시 구현을 최대한 보존하고, 꼭 필요한 부분만 얇게 정리한다.

## 이번 Phase 전략

- 레거시 Env / reward / train 흐름을 최대한 유지한다.
- Quality reward와 semantic reward는 구현 의미를 바꾸지 않는다.
- 관찰값은 레거시 Point-M2AE observation 뒤에 GNN graph embedding을 concat한다. 현재 config 기준 shape은 893D다.
- Graph/GNN observation은 다음 phase로 미루고, 이번 run에서는 기본 off로 둔다.
- 한 번의 split은 정확히 2개 child만 생성하도록 binary split을 강제한다.
- 대규모 재구성보다 wrapper / config / output 경로 정리를 우선한다.

장기적으로는 역할 경계를 분명히 나눠 다시 만들되, 지금은 성공 확률이 높은 학습 경로를 먼저 확보한다.

## 문서 맵

| 문서 | 내용 |
|------|------|
| [MIGRATION_PLAN.md](MIGRATION_PLAN.md) | 레거시 `reinforcement_pd`에서 `rl_pd`로 옮기는 순서 |
| [ENVIRONMENT_PLAN.md](ENVIRONMENT_PLAN.md) | Gymnasium Env 구조, 상태 소유권, episode 흐름 |
| [ACTION_PLAN.md](ACTION_PLAN.md) | cut action 설계와 decomposition 연동 |
| [ACTION_SPACE_VERSIONS.md](ACTION_SPACE_VERSIONS.md) | V1 origin-normal과 V2 three-point action의 버전·호환성 계약 |
| [OBSERVATION_PLAN.md](OBSERVATION_PLAN.md) | 레거시 관찰값과 graph/GNN 관찰값 계획 |
| [REWARD_PLAN.md](REWARD_PLAN.md) | reward 전체 구조 |
| [REWARD_CLEANUP_20260805.md](REWARD_CLEANUP_20260805.md) | 2026-08-05 단순화된 현재 보상 구조와 종료 정책 메모 |
| [QUALITY_REWARD_SPEC.md](QUALITY_REWARD_SPEC.md) | 적층제조성 quality 보상 상세 명세 |
| [SEMANTIC_REWARD_SPEC.md](SEMANTIC_REWARD_SPEC.md) | RISurConv 기반 semantic 보상 상세 명세 |
| [TRAINING_PLAN.md](TRAINING_PLAN.md) | 1일 학습 run 우선 전략 |
| [ASSET_AND_DATA_CHECKLIST.md](ASSET_AND_DATA_CHECKLIST.md) | 가중치, 데이터셋, binary split 검증 |

## 현재 코드 기준점

| 영역 | 경로 |
|------|------|
| 새 RL 패키지 | `rl_pd/` |
| 레거시 RL 메인 | `pointmae/pointmae/pointmae/reinforcement_pd/` |
| 레거시 semantic 패키지 | `pointmae/pointmae/pointmae/rl_semantic_reward/` |
| RISurConv | `pointmae/pointmae/RISurConv/` |
| observation 패키지 | `observation/` |
| decomposition 연구 코드 | `decomposition/decomposition/` |

## 가까운 구현 순서

1. 레거시 `reinforcement_pd` 학습 경로 중 가장 안정적인 Env/train 조합을 고른다.
2. `rl_pd`에는 우선 legacy wrapper와 config/output 정리만 추가한다.
3. 관찰값은 레거시 Point-M2AE observation으로 유지한다.
4. Quality + semantic reward를 그대로 활성화한다.
5. binary split smoke rollout 후 바로 SAC 학습을 시작한다.
6. Graph/GNN observation과 compact 768D Env는 학습 run 이후 phase로 미룬다.

# 마이그레이션 계획

## 출발점과 목표

레거시 출발점:

```text
pointmae/pointmae/pointmae/reinforcement_pd/
```

새 목표:

```text
rl_pd/
```

장기 목표는 `rl_pd`에서 Env, action, observation, reward, train을 역할별로 나눠 재구성하는 것이다. 하지만 현재 목표는 1일 학습 run을 바로 성공시키는 것이므로, 이번 phase에서는 레거시 구현을 최대한 유지한다.

## 이번 Phase 원칙

- 재작성보다 import wrapper를 우선한다.
- 이미 의미 있게 설계된 reward 코드는 그대로 쓴다.
- graph/GNN observation은 기본 학습 경로에서 제외한다.
- legacy Point-M2AE observation 뒤에 GNN graph embedding을 concat한다. 현재 config 기준 shape은 893D다.
- 한 번의 action은 정확히 2개 child part만 생성한다.
- 산출물 경로와 실행 진입점만 정리한다.

## 우선 사용할 것

| 레거시 영역 | 이번 phase 처리 | 원칙 |
|-------------|----------------|------|
| `rl_environment_simple.py` 또는 `rl_environment_semantic_only.py` | wrapper로 사용 | 직접 재작성하지 않음 |
| `recursive_decomposition.py` | 레거시 사용 | 새 decomposition 교체는 다음 phase |
| `reward_system_simple.py` | 그대로 사용 | quality reward 의미 변경 금지 |
| `semantic_reward_integration.py` | 그대로 사용 | semantic reward 의미 변경 금지 |
| `orientation_wrapper.py` | 그대로 사용 | overhang/roughness 계산 유지 |
| `config_default.yaml`, `config_semantic_only.yaml` | 필요한 값만 복사 | 기존 안정값 우선 |
| `train_sac*.py`, `train_from_config.py` | wrapper에서 호출 | train flow 유지 |

## 이번 Phase에서 하지 않을 것

- 레거시 `_get_state()` 제거.
- compact 768D graph observation으로 교체.
- legacy observation + graph 384D hybrid observation 적용.
- `cut_face_subdivision`을 기본 decomposition backend로 교체.
- reward 수식 재작성.
- semantic point carrier를 resampling으로 대체.

## 단계

### Phase 0: 문서와 스켈레톤

- action, observation, reward, env, training 계획 문서 작성.
- 구현용 하위 디렉터리 생성.
- 단기 학습용 legacy wrapper 계획 문서화.

### Phase 1: 1일 학습용 Legacy Wrapper

- `pointmae/pointmae/pointmae/reinforcement_pd`를 `sys.path`에 추가하는 wrapper를 만든다.
- 기존 Env, reward, recursive decomposition, semantic manager를 그대로 import한다.
- 관찰값은 레거시 Point-M2AE observation을 유지한다.
- Quality + semantic reward를 그대로 켠다.
- `force_binary_split=True`로 한 action당 child 2개를 강제한다.
- 짧은 smoke rollout만 확인하고 바로 SAC 학습을 시작한다.

### Phase 2: Stabilized Refactor

- 학습 run 이후 안정된 레거시 조합을 `rl_pd` 내부로 옮긴다.
- reward 계산식은 바꾸지 않는다.
- 산출물 경로, config, logging만 정리한다.

### Phase 3: GNN Observation

- graph dataset 생성과 GNN pretrain 마무리.
- `observation.gnn.checkpoint.load_gnn_forward`로 checkpoint 로드.
- legacy observation + graph 384D hybrid를 먼저 검토한다.
- compact 768D는 이후 비교 대상으로 둔다.

### Phase 4: Full Env Rebuild

- Env에서 `_get_state()`를 제거하고 `observation` 패키지로 관찰값 생성을 분리한다.
- decomposition backend를 `cut_face_subdivision` 기반으로 교체할지 검토한다.
- semantic point membership / lineage를 명시적으로 관리한다.

## 단기 완료 기준

- 레거시 Env wrapper로 reset / step 1회 성공.
- observation shape은 레거시 shape 그대로 유지.
- Quality + semantic reward가 `info` 또는 log에 기록됨.
- SAC 학습이 시작되고 최소 수천 step 이상 crash 없이 진행.
- 산출물은 지정 output 디렉터리에 저장.

## 장기 완료 기준

- `python -m pytest rl_pd/tests` 통과.
- Env reset이 선택한 observation mode에 맞는 `float32` observation 반환.
- split 실패가 crash가 아니라 안정적인 `info`로 반환.
- graph/GNN observation은 optional mode로 검증.

# Action Plan

> Action 계약의 버전별 기준은
> [ACTION_SPACE_VERSIONS.md](ACTION_SPACE_VERSIONS.md)를 참조한다.
> 이 문서의 기존 `origin + normal` 내용은 V1 계약이다. 관찰에 사용한
> 2048개 Point-M2AE 입력점 중 세 점을 선택하는 방식은 V2로 분리한다.

## 현재 우선순위

이번 1일 학습 런에서는 action space를 새로 설계하지 않는다. 이미 observation graph dataset을 만들 때 사용한 더미 분할 정책을 그대로 차용해서, 학습 전 smoke test와 deterministic fallback action으로 사용한다.

즉, 현재 action 관련 목표는 다음 두 가지다.

1. 기존 legacy RL Env의 action 해석은 최대한 유지한다.
2. 실패 없이 decomposition loop를 검증해야 할 때는 observation 더미 정책을 사용한다.

## Observation 더미 정책 차용

원본 구현 위치:

- `observation/split_policy.py`
- `observation/decomposition/runner.py`
- `observation/scripts/build_graph_dataset.py`

정책:

```text
parts
-> AABB diagonal이 가장 큰 part 선택
-> 선택 part의 AABB center를 cut origin으로 사용
-> 선택 part의 가장 긴 AABB axis를 cut normal로 사용
-> rl_pd.engine.split_mesh_plane 실행
```

고정 분할 횟수:

```text
DEFAULT_NUM_CUTS = 7
step 0 = 1 part
step 7 = up to 8 parts
```

따라서 사용자가 말한 “모델을 8번 분할”은 구현상 `7 cuts + initial state`로 이해한다. 성공적으로 모두 이분할되면 최종 파트 수가 최대 8개가 된다.

## 현재 구현 방침

`rl_pd/actions/dummy_policy.py`는 observation 쪽 함수를 재사용하는 얇은 wrapper로 둔다.

```python
selected_idx, origin, normal = dummy_action_for_parts(parts, rng)
```

이 모듈의 역할:

- 학습 전 smoke episode에서 안정적인 split sequence 생성
- reward/observation/decomposition 연결 검증
- legacy Env와 새 `rl_pd` 구조 사이의 action reference 제공

이 모듈의 역할이 아닌 것:

- SAC policy action을 대체하지 않는다.
- action space를 compact하게 재설계하지 않는다.
- origin/normal 학습 구조를 새로 만들지 않는다.

## Legacy RL Action과의 관계

기존 `reinforcement_pd`에는 여러 Env 변형이 있었다.

- `rl_environment.py`: origin + normal 계열 6DoF action
- `rl_environment_simple.py`: 단순화된 normal 중심 action
- `rl_environment_semantic_only.py`: semantic reward 중심 Env

이번 런에서는 legacy Env가 이미 기대하는 action contract를 유지한다. 더미 정책은 Env/action 설계의 새 기준이 아니라, decomposition/reward loop가 정상 동작하는지 확인하기 위한 안전한 scripted action이다.

## Decomposition Backend Contract

Action layer는 최종적으로 다음 호출로 수렴한다.

```python
parts, report = split_mesh_plane(mesh, origin, normal)
```

Env가 우선 사용하는 report 필드:

- `split_success`
- `reason`
- 반환된 part 개수
- cap / loop 실패 관련 diagnostic 필드

RL에서 1차 성공 기준은 완벽한 CAD repair가 아니라 사용 가능한 transition이다. `earcut_only_rl` preset을 우선 사용하고, 다음 step에서 사용할 수 있는 part가 만들어지면 non-manifold warning은 우선 `info`로만 보낸다.

## Bisection을 유지하는 이유

Action이 실행하는 decomposition은 semantic reward와 직접 연결된다. Semantic reward는 원본 mesh vertex에서 추출한 semantic point가 최종 part들에 어떻게 배분되는지를 본다. 따라서 decomposition은 가능한 한 원본 mesh carrier와 part lineage를 유지해야 한다.

보존해야 할 것:

- parent part id
- child part ids
- cut origin / normal
- 원본 vertex 또는 semantic point membership을 추적할 수 있는 lineage
- semantic point set과 child part의 overlap / IoU 계산 가능성

즉 action은 단순히 mesh를 예쁘게 자르는 요청이 아니라, semantic reward가 해석할 수 있는 방식으로 원본 carrier를 나누는 요청이다.

## Binary Split Contract

현재 가장 중요한 action/decomposition 계약:

```text
one action
-> selected parent part 1개
-> child part 정확히 2개
```

기존 legacy 구현은 slice 후 connected component를 모두 분리했기 때문에, 한 번의 action에서 3개 이상의 part가 생길 수 있었다. 이는 현재 decomposition 연구 방향과 semantic point lineage에 맞지 않는다.

따라서 `RecursiveDecomposer`는 `force_binary_split=True`를 기본값으로 갖는다.

동작:

- positive side 전체를 child 1로 유지한다.
- negative side 전체를 child 2로 유지한다.
- 한 side가 여러 connected component여도 part 수로 풀지 않는다.
- 유효한 child가 정확히 2개가 아니면 split 실패로 처리한다.
- smoke 기준 part count는 한 step마다 정확히 +1이어야 한다.

## 실패 처리

Invalid 또는 failed action은 episode를 crash시키지 않는다.

규칙:

- split 실패 시 기존 part state를 유지한다.
- step count는 증가시킨다.
- failure reward를 반환한다.
- `info["split_success"] = False`를 넣는다.
- report에 reason이 있으면 `info["split_reason"]`으로 넣는다.

## 이후 확장 후보

학습이 안정화된 뒤에만 action을 확장한다.

Version A:

```text
Box(low=-1, high=1, shape=(3,), dtype=float32)
normal only
origin = selected/largest part center
```

Version B:

```text
normal only + discrete origin policy
```

Version C:

```text
Box(low=-1, high=1, shape=(6,), dtype=float32)
origin offset + normal
```

현재 런에서는 위 확장을 진행하지 않는다.

# Quality Reward 상세 명세

## 의미

Quality reward는 **적층제조성(additive manufacturability)** 을 평가한다. 목표는 분할된 part들이 3D printing 관점에서 더 출력 가능하고, 덜 오목하며, overhang과 roughness가 낮은 상태가 되도록 학습시키는 것이다.

## 레거시 구현 위치

| 역할 | 파일 |
|------|------|
| Reward 계산 | `pointmae/pointmae/pointmae/reinforcement_pd/reward_system_simple.py` |
| Overhang/Roughness 계산 | `pointmae/pointmae/pointmae/reinforcement_pd/orientation_wrapper.py` |
| Orientation 정보 저장 | `pointmae/pointmae/pointmae/reinforcement_pd/recursive_decomposition.py` |
| Env 전달 | `pointmae/pointmae/pointmae/reinforcement_pd/rl_environment_simple.py` |
| 완료 문서 | `REWARD_V3_COMPLETE.md`, `REWARD_V3_METRICS.md` |

## 전체 점수 구조

Episode 종료 시 quality를 10점 만점으로 평가한다.

```text
quality_total =
    printability_score  # 0 ~ 4
  + concavity_score     # 0 ~ 2
  + overhang_score      # 0 ~ 2
  + roughness_score     # 0 ~ 2
```

최종 반영:

```text
quality_reward = quality_total * quality_weight
```

## Printability

출력 가능성은 AABB diagonal 기준이다.

```text
part_diagonal = norm(part.bounds[1] - part.bounds[0])
threshold = original_diagonal * target_diagonal_ratio
is_printable = part_diagonal <= threshold
```

기본값:

```text
target_diagonal_ratio = 0.5
```

점수:

```text
printable_ratio = num_printable_parts / total_parts
printability_score = printable_ratio * 4.0
```

## Concavity

단일 part:

```text
convex_volume = ConvexHull(part.vertices).volume
concavity = (convex_volume - part.volume) / convex_volume
concavity = clip(concavity, 0, 1)
```

전체:

```text
current_concavity = mean(part_concavity for all parts)
```

점수:

```text
concavity_score = (1.0 - current_concavity) * 2.0
```

낮은 concavity가 높은 점수를 만든다.

## Build Orientation

Overhang과 roughness는 orientation 이후 mesh 기준으로 계산한다.

흐름:

```text
new split parts
-> Tweaker3 orientation
-> oriented mesh
-> face normal / face area 계산
-> overhang_value, roughness_value 저장
-> reward_system_simple.calculate_reward(..., orientation_infos)
```

`recursive_decomposition.py`는 orientation 결과를 다음 필드로 저장한다.

```text
self.last_orientation_infos = orientation_infos
```

Semantic reward 복원을 위해 transformation도 추적한다.

```text
self.transformation_history[new_part_id] = accumulated_transform
```

## Overhang

레거시 구현은 `mesh_objective.py`의 수식을 따른다.

Build direction:

```text
b = [0, 0, 1]
base_normal = -b
```

Face별 계산:

```text
theta_ov = arccos(dot(n_f, -b))
tau_ov = 45 degrees

E_OV(f) =
    abs(cos(theta_ov)) if 0 <= theta_ov <= tau_ov
    0 otherwise
```

면적 가중합:

```text
overhang_value = sum(E_OV(f) * A(f))
overhang_area = sum(A(f) for E_OV(f) > 0)
overhang_ratio = overhang_area / total_area
```

Reward에서 사용하는 raw:

```text
normalized_overhang = sum(overhang_value) / sum(total_area)
```

점수:

```text
overhang_score = (1.0 - min(1.0, normalized_overhang)) * 2.0
overhang_score = max(0.0, overhang_score)
```

해석:

- `overhang_value_raw`는 낮을수록 좋다.
- `overhang_score`는 높을수록 좋다.

## Roughness

Build direction:

```text
b = [0, 0, 1]
```

Face별 계산:

```text
theta_sr = arccos(dot(n_f, b))

E_SR(f) =
    abs(cos(theta_sr)) if 0 < theta_sr < pi
    0 otherwise
```

면적 가중합:

```text
roughness_value = sum(E_SR(f) * A(f))
```

Reward에서 사용하는 raw:

```text
normalized_roughness = sum(roughness_value) / sum(total_area)
```

점수:

```text
roughness_score = (1.0 - min(1.0, normalized_roughness)) * 2.0
roughness_score = max(0.0, roughness_score)
```

해석:

- `roughness_value_raw`는 낮을수록 좋다.
- `roughness_score`는 높을수록 좋다.

## Size Deviation

Size deviation은 quality total에는 직접 포함되지 않는 보조 penalty지만, 학습 안정에 중요하다.

```text
part_ratio = part_diagonal / original_diagonal
deviation = abs(part_ratio - optimal_size_ratio)
avg_deviation = mean(deviation)
size_deviation_penalty = -avg_deviation * size_deviation_weight
```

기본값:

```text
optimal_size_ratio = 0.8
size_deviation_weight = 1.0
```

## Step Efficiency

성공 시 빠를수록 보너스가 붙는다.

```text
steps_saved = max_episode_steps - current_step
step_efficiency_reward = steps_saved * step_efficiency_multiplier
```

최대 step에 도달하면:

```text
max_step_penalty = -10.0
```

## Info / Logging 필드

반드시 유지할 필드:

```text
quality_reward
quality_total_raw
printable_ratio
current_concavity
overhang_score
roughness_score
overhang_value_raw
roughness_value_raw
size_deviation_penalty
avg_size_deviation
step_efficiency_reward
max_step_penalty
```

TensorBoard 해석:

| 필드 | 방향 |
|------|------|
| `Quality/OverhangScore` | 높을수록 좋음 |
| `Quality/RoughnessScore` | 높을수록 좋음 |
| `Quality/OverhangValue_Raw` | 낮을수록 좋음 |
| `Quality/RoughnessValue_Raw` | 낮을수록 좋음 |
| `Quality/Concavity` | 낮을수록 좋음 |
| `Quality/Printability` | 높을수록 좋음 |

## 리팩토링 보존 조건

- Overhang/Roughness는 oriented mesh face normal과 face area로 계산한다.
- `total_area`로 정규화한 raw value를 유지한다.
- score와 raw value를 모두 기록한다.
- Orientation 실패 시 default info를 반환하되 reward pipeline을 중단하지 않는다.
- `quality_weight = 0`은 실험 설정일 뿐, quality 구현 삭제를 의미하지 않는다.

# 보상 계획

## 핵심 전제

레거시 `reinforcement_pd`의 reward는 단순 부가 기능이 아니라 학습 목표 그 자체다. `rl_pd` 리팩토링에서는 reward를 축소하거나 의미를 바꾸면 안 된다.

메인 reward 축은 두 개다.

1. **Quality reward**: 적층제조성(additive manufacturability). Mesh 상태에서 면 normal, 면적, AABB, concavity 등을 계산한다.
2. **Semantic reward**: 의미론적 적합성. 원본 mesh의 vertex 기반 point cloud를 RISurConv로 semantic segmentation하고, 최종 part가 semantic label을 얼마나 잘 보존하는지 보상으로 계산한다.

Split success, time penalty, size deviation, step efficiency는 보조 신호다. 이들은 학습을 안정화하지만, 최종 목표는 quality와 semantic이다.

## 레거시 구현 기준

| 역할 | 레거시 파일 |
|------|-------------|
| Quality reward v3 | `pointmae/pointmae/pointmae/reinforcement_pd/reward_system_simple.py` |
| Semantic-only reward wrapper | `pointmae/pointmae/pointmae/reinforcement_pd/reward_system_semantic_only.py` |
| Semantic manager | `pointmae/pointmae/pointmae/reinforcement_pd/semantic_reward_integration.py` |
| Orientation / overhang / roughness | `pointmae/pointmae/pointmae/reinforcement_pd/orientation_wrapper.py` |
| Transformation tracking | `pointmae/pointmae/pointmae/reinforcement_pd/recursive_decomposition.py` |
| Env integration | `rl_environment_simple.py`, `rl_environment_semantic_only.py` |
| Standalone semantic pipeline | `pointmae/pointmae/pointmae/rl_semantic_reward/semantic_reward_pipeline.py` |

## Reward Composition

최신 설계의 큰 구조:

```text
total_reward =
    step_reward
  + size_deviation_penalty
  + terminal_quality_reward
  + step_efficiency_reward
  + max_step_penalty
  + terminal_semantic_reward
```

단, semantic reward는 episode 종료 시 추가된다.

```text
if terminated or truncated:
    reward += semantic_reward
```

## Step-Level 보조 신호

Step reward:

```text
split_success_reward = +1.0
split_failure_penalty = -0.5
time_penalty = -0.1
```

No-op 처리:

```text
split_successful but no part increase -> partial failure penalty
```

Size deviation:

```text
part_ratio = part_diagonal / original_diagonal
deviation = abs(part_ratio - optimal_size_ratio)
avg_deviation = mean(deviation over parts)
size_deviation_penalty = -avg_deviation * size_deviation_weight
```

기본값:

```text
optimal_size_ratio = 0.8
target_diagonal_ratio = 0.5
size_deviation_weight = 1.0
```

## Quality Reward

Quality reward는 episode 종료 시 계산한다. 세부 명세는 [QUALITY_REWARD_SPEC.md](QUALITY_REWARD_SPEC.md)에 둔다.

구성:

```text
quality_reward =
    printability_score
  + concavity_score
  + overhang_score
  + roughness_score
```

점수 범위:

```text
printability_score: 0 ~ 4
concavity_score:    0 ~ 2
overhang_score:     0 ~ 2
roughness_score:    0 ~ 2
total:              0 ~ 10
```

Quality weight:

```text
quality_reward = quality_total * quality_weight
```

주의: 레거시 `config_semantic_only.yaml`에서는 semantic-only 실험을 위해 `quality_weight = 0`으로 둔 설정이 있다. 이는 quality 구현 제거가 아니라 실험별 비활성화다.

## Semantic Reward

Semantic reward는 episode 종료 시 계산한다. 세부 명세는 [SEMANTIC_REWARD_SPEC.md](SEMANTIC_REWARD_SPEC.md)에 둔다.

핵심:

```text
semantic_reward = semantic_weight * avg_score
semantic_weight = 10.0
avg_score = mean(part semantic purity scores)
```

Part score:

```text
score = (sum(p_i^2) - 1/n) / (1 - 1/n)
```

여기서 `p_i`는 한 part 안에 포함된 semantic label 비율이고, `n`은 해당 category의 semantic label 개수다. Airplane은 `n=4`다.

## Env Integration Contract

`rl_pd` Env는 step 종료 시 다음 값을 `info`에 남겨야 한다.

```text
split_success
split_reason
num_parts
reward_components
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
semantic_reward
avg_score
avg_penalty
part_scores
part_distributions
episode_reward
```

TensorBoard로 옮길 때도 score와 raw value를 구분한다.

- score: 높을수록 좋음.
- raw value: 낮을수록 좋음.

## 리팩토링 원칙

- Quality와 semantic 계산식을 단순화하지 않는다.
- Semantic은 원본 mesh vertex 기반 point cloud를 유지한다. 새 `rl_pd`에서는 resampling으로 대체하지 않는다.
- RISurConv model loading은 singleton/cache 구조를 유지한다.
- Build orientation의 transformation history는 semantic 보상 복원에 필요하므로 제거하지 않는다.
- Reward 계산 실패는 crash가 아니라 `info`에 남기고 보상 0 fallback을 반환한다.
- Experiment별로 reward weight를 0으로 둘 수는 있지만, 구현 자체를 제거하지 않는다.

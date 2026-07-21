# Semantic Reward 상세 명세

## 의미

Semantic reward는 분할 결과가 의미론적으로 적합한지를 평가한다. 좋은 분할은 하나의 part 안에 여러 semantic label이 섞이지 않고, RISurConv가 예측한 의미 단위와 잘 맞아야 한다.

Quality reward가 제조 가능성을 본다면, semantic reward는 **분할된 part가 의미 있는 부품 단위인가**를 본다.

## 레거시 구현 위치

| 역할 | 파일 |
|------|------|
| Env 통합 manager | `pointmae/pointmae/pointmae/reinforcement_pd/semantic_reward_integration.py` |
| Semantic-only Env | `pointmae/pointmae/pointmae/reinforcement_pd/rl_environment_semantic_only.py` |
| Semantic-only wrapper reward | `pointmae/pointmae/pointmae/reinforcement_pd/reward_system_semantic_only.py` |
| Standalone 검증 pipeline | `pointmae/pointmae/pointmae/rl_semantic_reward/semantic_reward_pipeline.py` |
| RISurConv model | `pointmae/pointmae/RISurConv/` |

## 핵심 원칙

`rl_pd` 리팩토링에서는 semantic 기준 point cloud를 **원본 mesh vertex 기반**으로 유지한다. Resampling으로 대체하지 않는다.

이 원칙 때문에 decomposition은 bisection 형태를 고집한다. Bisection decomposition은 원본 mesh의 vertex와 geometry carrier를 추적 가능한 형태로 유지한다. Semantic reward는 새로 생성한 surface sample에 label을 다시 붙이는 문제가 아니라, **원본 mesh에서 추출한 semantic point들이 최종 part들에 어떻게 배분되었는지**를 평가하는 문제다.

레거시 standalone pipeline과 일부 integration 코드에는 2048 surface sampling 흐름이 남아 있다. 이는 과거 검증/실험 흐름으로 문서화하고, 새 `rl_pd` semantic reward의 보존 조건은 다음으로 둔다.

```text
original mesh vertices
-> RISurConv 입력 크기에 맞게 vertex point 제거/선택
   (surface resampling 아님)
-> vertex normals 또는 face-derived normals 정합
-> RISurConv semantic prediction
-> semantic point set 생성
-> bisection으로 분할된 part가 semantic point들을 포함
-> part와 semantic point set의 IoU / overlap 계산
-> part별 semantic score / reward
```

RISurConv 입력 차원 요구 때문에 점 개수를 줄여야 하는 경우에도, 이는 원본 vertex set에서 점을 제거/선택하는 과정이어야 한다. 보상 기준이 되는 semantic carrier는 원본 vertex에서 온 point여야 하며, 새 surface resampling point로 바꾸면 안 된다.

## Semantic과 Observation의 Point Source 차이

Semantic reward와 observation embedding은 point source가 다르다.

Semantic reward:

```text
original mesh vertices
-> vertex subset / point removal
-> RISurConv
-> semantic point labels
-> part-semantic IoU / overlap reward
```

Observation embedding:

```text
current part mesh
-> resampled point cloud
-> Point-M2AE
-> 384D part embedding
-> graph node feature
```

Point-M2AE observation은 representation을 얻기 위한 것이므로 resampling을 허용한다. Semantic reward는 원본 semantic correspondence를 보존해야 하므로 resampling을 허용하지 않는다.

## Episode 초기화

Episode 시작 시 원본 mesh에 대해 한 번 semantic segmentation을 수행한다.

```text
original mesh
-> vertices 추출
-> RISurConv 입력 크기에 맞게 vertex subset 구성
-> normals 구성
-> normalization
-> RISurConv inference
-> semantic_labels 저장
-> optional instance_labels 저장
```

레거시 manager 필드:

```text
original_2048_points
semantic_labels
instance_labels
```

`rl_pd`에서는 이름을 더 일반화한다.

```text
original_semantic_points
semantic_labels
instance_labels
```

`original_semantic_points`는 원본 mesh vertex에서 온 점이어야 한다. 고정 길이가 필요한 경우에도 `mesh.sample(...)`로 새 표면점을 만들지 않고, 원본 vertex를 deterministic하게 선택/제거하여 구성한다.

## RISurConv 로딩

레거시 `SemanticRewardManager`는 singleton으로 RISurConv 모델을 공유한다.

```text
SemanticRewardManager._shared_model
SemanticRewardManager._model_initialized
```

이 구조는 유지한다. Vectorized env나 다중 Env에서 모델을 반복 로드하면 학습 속도와 GPU memory가 무너진다.

기본 checkpoint:

```text
pointmae/pointmae/RISurConv/log/partseg/pretrained/checkpoints/best_model.pth
```

Category label:

```text
Airplane: 0
Bag: 1
Cap: 2
Car: 3
Chair: 4
...
Table: 15
```

Category part labels:

```text
Airplane: [0, 1, 2, 3]
Chair:    [12, 13, 14, 15]
Car:      [8, 9, 10, 11]
Table:    [47, 48, 49]
```

## Segmentation

입력:

```text
points_with_normals: [N, 6] = xyz + normal
category one-hot: [1, 16]
```

추론:

```text
seg_pred, _ = model(points_with_normals, category_one_hot)
```

Category에 해당하는 part logits만 선택한다.

```text
category_pred = seg_pred[:, category_parts]
pred_label = argmax(category_pred) + category_parts[0]
```

## Instance Segmentation

같은 semantic label이라도 공간적으로 떨어진 영역은 DBSCAN으로 분리할 수 있다.

기본값:

```text
eps = 0.08
min_samples = 15
```

이 값은 `rl_semantic_reward` 문서에서 최적 파라미터로 기록되어 있다.

Instance label은 semantic reward 자체보다 분석과 시각화, future reward shaping에 유용하다.

## Episode 종료 시 Semantic Reward

Semantic reward는 episode 종료 시 계산한다.

```text
if terminated or truncated:
    semantic_result = semantic_manager.calculate_semantic_reward(...)
    reward += semantic_result["semantic_reward"]
```

입력:

```text
current parts
transformation_history
part_ids
```

레거시에서는 Build Orientation을 적용한 part를 조립 위치로 되돌리기 위해 inverse transform을 적용한다.

```text
T = transformation_history[part_id]
T_inv = inverse(T)
restored_part = oriented_part.apply_transform(T_inv)
```

이 복원 과정은 semantic reward에서 매우 중요하다. Semantic label은 원본 mesh 좌표계에 붙어 있으므로, oriented part 상태로 바로 비교하면 label distribution이 틀어진다.

## Part-Label Distribution

각 최종 part마다 원본 semantic point가 그 part에 포함되는지 판단한다. 여기서 semantic point는 원본 mesh vertex에서 온 점이다.

레거시 surface-proximity 방식:

```text
closest_pts, distances, _ = part.nearest.on_surface(original_points)
matched_mask = distances < 0.01
matched_indices = where(matched_mask)
part_labels = semantic_labels[matched_indices]
```

`rl_pd` 보존 방향:

```text
original_points = original mesh vertices 기반
semantic_points = RISurConv label이 붙은 original vertex subset
part_points = semantic_points 중 현재 part에 포함/근접한 점
```

가능한 matching 기준:

```text
1. bisection decomposition이 보존하는 vertex membership / lineage 사용
2. lineage가 없으면 part surface 또는 volume proximity 사용
3. tolerance는 mesh scale-aware 값으로 둠
```

가장 선호하는 방식은 1번이다. Semantic reward의 목적은 bisection으로 분배된 원본 semantic point set을 평가하는 것이므로, geometric proximity fallback은 lineage를 잃은 경우에만 사용한다.

각 part의 label distribution:

```text
dist[label] = {
    count: count(label in matched part points),
    ratio: count / matched_count
}
```

IoU / overlap:

```text
P_k = semantic point set assigned to part k
S_l = original semantic point set with label l

intersection(k, l) = |P_k ∩ S_l|
union(k, l) = |P_k ∪ S_l|
iou(k, l) = intersection(k, l) / union(k, l)
```

Reward는 part 내부 label purity와 semantic IoU/overlap을 함께 볼 수 있어야 한다. 레거시 purity score 수식은 유지하되, `rl_pd` 문서와 구현에서는 semantic point IoU가 계산 가능한 형태로 carrier를 보존한다.

## Semantic Score

각 part score는 label purity와 semantic overlap의 기술적 요약이다. 레거시 핵심 수식은 label distribution의 purity를 측정한다.

```text
score = (sum(p_i^2) - 1/n) / (1 - 1/n)
```

여기서:

- `p_i`: part 내부 semantic label i의 비율.
- `n`: 전체 semantic label 개수.
- Airplane은 `n = 4`.

해석:

- 한 label이 part를 거의 독점하면 score가 1에 가까움.
- 여러 label이 균등하게 섞이면 score가 0에 가까움.
- IoU/overlap 관점에서는 part가 하나의 semantic set과 강하게 대응할수록 높은 보상을 받아야 함.

Episode score:

```text
avg_score = mean(part_scores)
avg_penalty = 1.0 - avg_score
semantic_reward = semantic_weight * avg_score
```

기본값:

```text
semantic_weight = 10.0
```

## Info / Logging 필드

반드시 유지할 필드:

```text
semantic_reward
avg_score
avg_penalty
part_scores
part_distributions
```

TensorBoard:

```text
Semantic/Reward
Semantic/Score
Semantic/Penalty
Episode/SemanticReward
Episode/SemanticScore
```

## 저장 산출물

레거시 Env는 episode 종료 시 semantic data를 저장한다.

```text
semantic_data.npz
  original_2048_points
  semantic_labels
```

`rl_pd`에서는 vertex 기반으로 이름을 바꾼다.

```text
semantic_data.npz
  original_semantic_points
  semantic_labels
  semantic_point_vertex_indices
  instance_labels optional
```

## 실패 처리

RISurConv 로딩 실패, segmentation 실패, nearest matching 실패는 학습을 crash시키지 않는다.

Fallback:

```text
semantic_reward = 0.0
avg_score = 0.0
avg_penalty = 1.0
part_scores = []
part_distributions = []
```

단, 실패 reason은 `info` 또는 log에 남겨야 한다.

## 리팩토링 보존 조건

- Semantic reward는 episode 종료 시 추가한다.
- 원본 semantic label은 원본 좌표계에서 계산하고 유지한다.
- Build Orientation을 쓰는 경우 transformation history를 통해 조립 좌표계로 복원한 뒤 비교한다.
- RISurConv 모델은 singleton/cache로 공유한다.
- Category part label mapping을 유지한다.
- Part purity score 수식을 바꾸지 않는다.
- 원본 mesh vertex 기반 semantic carrier를 사용하며, resampling 기반 carrier로 대체하지 않는다.
- RISurConv 입력을 맞추기 위한 점 수 감소는 원본 vertex 제거/선택으로만 수행한다.
- Bisection decomposition이 semantic point membership을 추적할 수 있도록 part lineage를 유지한다.
- Part와 semantic point set의 IoU/overlap을 계산할 수 있는 자료구조를 보존한다.

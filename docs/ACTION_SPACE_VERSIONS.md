# Action Space Versions

이 문서는 `rl_pd`의 action 계약을 버전별로 고정한다. 기존 체크포인트와
실험의 의미가 바뀌지 않도록 V1은 수정하지 않고, 3-point plane action을
V2로 추가한다.

## 호환성 원칙

- action version은 config에 명시한다.
- version이 다른 checkpoint는 resume하지 않는다.
- action version, sampling seed, sampler 구현 버전은 run config에 저장한다.
- V2를 추가해도 `split_mesh_plane(mesh, origin, normal)` 백엔드 계약은 유지한다.
- V1 config와 checkpoint의 action 해석은 변경하지 않는다.

## V1: Origin + Normal

Config:

```json
{
  "action_version": "v1_origin_normal",
  "action_mode": "origin_normal"
}
```

Action:

```text
[origin_x, origin_y, origin_z, normal_x, normal_y, normal_z]
```

- origin은 selected part AABB 안의 `[0, 1]^3` 좌표다.
- normal은 `[-1, 1]^3`에서 unit vector로 정규화한다.
- 복원된 origin은 분할 평면의 점이자 loop set 선택 기준이다.

## V2: Three Sampled Points

Config 초안:

```json
{
  "action_version": "v2_three_sample_points",
  "action_mode": "three_sample_points",
  "action_point_count": 2048,
  "action_point_sampler": "point_m2ae_uniform_v1"
}
```

정책은 selected part에서 Point-M2AE 관찰을 만들 때 사용한 동일한 2048개
표면 점 중 서로 다른 세 점의 index를 선택한다.

```text
action = [i, j, k]
p0 = sampled_points[i]
p1 = sampled_points[j]
p2 = sampled_points[k]

origin = (p0 + p1 + p2) / 3
normal = normalize(cross(p1 - p0, p2 - p0))
```

계산된 `origin`과 `normal`은 기존 국소 평면 이분할 백엔드에 그대로 전달한다.
특히 `origin`은 교차 loop들 중 국소 분할에 사용할 loop set을 선택하는
거리 기준이다.

세 점의 순열은 같은 기하 평면을 중복 표현하고 일부 순열은 normal 부호만
뒤집는다. 두 side의 이름이 학습 의미에 영향을 주지 않는다면 `i < j < k`
같은 canonical index 규칙으로 중복 action을 제거한다.

또한 세 표면점의 중심은 세 점의 convex hull 안에는 있지만, concave mesh의
내부라는 보장은 없다. 따라서 V1의 origin-validity 지표를 V2에서도 유지하고
`origin_inside`, surface distance, 선택된 loop distance를 별도로 기록한다.

## Point Sampling Contract

V2에서는 384차원 Point-M2AE embedding만 반환해서는 안 된다. Env가 다음
두 값을 한 번의 sampling 결과로 함께 받아야 한다.

```text
sampled_points_local: float32[2048, 3]
point_m2ae_embedding: float32[384]
```

필수 규칙:

- 두 값은 반드시 같은 2048점에서 생성한다.
- 한 RL step에서 observation 생성부터 action 해석까지 점의 순서가 고정된다.
- selected part가 바뀌거나 split으로 새 child가 생성되면 새로 sampling한다.
- 실패한 split 뒤 selected part가 같으면 같은 point set을 유지한다.
- 평가 시 sampling seed와 sampler version을 고정할 수 있어야 한다.
- point index는 현재 selected part의 point set만 참조한다.

## Invalid Action Contract

다음은 invalid action이다.

- 중복 index
- 범위를 벗어난 index
- 세 점이 거의 일직선인 경우
- 삼각형 면적 또는 cross product norm이 임계값보다 작은 경우
- 비정상 좌표가 포함된 경우

권장 scale-independent 판정:

```text
area2 = norm(cross(p1 - p0, p2 - p0))
invalid if area2 / max(selected_part_aabb_diagonal^2, eps) < min_triangle_area_ratio
```

invalid action은 기존 split failure 계약을 따른다.

- mesh와 part graph를 변경하지 않는다.
- step count는 증가한다.
- failure/no-split reward를 적용한다.
- `info["split_success"] = false`
- `info["split_reason"] = "invalid_three_point_plane"`

## Learning Algorithm Constraint

현재 SAC는 Gymnasium `MultiDiscrete([2048, 2048, 2048])` action을 직접
지원하지 않는다. 따라서 V2 구현 전에 정책 표현을 하나 선택해야 한다.

### 권장: 순차 categorical 정책

```text
i ~ Categorical(mask=all points)
j ~ Categorical(mask=all except i)
k ~ Categorical(mask=all except i,j and degenerate candidates)
```

- action space 의미와 정확히 일치한다.
- 중복 선택을 mask할 수 있다.
- 세 번째 선택에서 퇴화 평면 후보를 mask할 수 있다.
- PPO/A2C 또는 custom actor-critic처럼 discrete policy를 지원하는 학습기가 필요하다.

### 대안: 연속 action을 index로 양자화

```text
Box([0,1]^3) -> floor(action * 2048) -> [i,j,k]
```

SAC를 유지할 수 있지만 index 순서와 공간적 근접성이 일치하지 않아 작은
action 변화가 무관한 점으로 점프한다. 학습 geometry가 좋지 않으므로
baseline 이상의 주 방식으로 권장하지 않는다.

## Recommended Implementation Order

1. 현재 `origin_normal` 동작과 config를 V1로 고정한다.
2. Point-M2AE sampler가 ordered 2048 points와 embedding을 함께 반환하게 한다.
3. Env에 V2 plane decoder와 invalid-action 검증을 추가한다.
4. deterministic three-point smoke policy로 backend와 loop selection을 검증한다.
5. 순차 categorical policy와 action mask를 연결한다.
6. V1과 V2를 동일 mesh split-success, threshold-success, P/AM/SEM 지표로 비교한다.

## Logging

V2 run은 최소한 다음을 기록한다.

```text
action_version
sample_indices
sample_triangle_area_ratio
plane_origin
plane_normal
selected_part_id
selected_part_diag
selected_loop_distance
split_success
split_reason
```

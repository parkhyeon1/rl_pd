# Environment Plan

## 현재 선택

새 Env를 처음부터 재작성하지 않고, 검증된 legacy Env를 `rl_pd` wrapper로 실행한다.

```text
pointmae/pointmae/pointmae/reinforcement_pd/rl_environment_simple.py
```

이유:

```text
reward, semantic pipeline, Point-M2AE, Tweaker3, SAC train path가 이미 연결되어 있음
2일 안에 binary vs multi-component 비교 학습과 테스트가 필요함
```

## Step 흐름

```text
reset
-> mesh 선택
-> RecursiveDecomposer 초기화
-> RISurConv semantic carrier 초기화
-> legacy state + Point-M2AE + GNN graph embedding 관찰 생성

step(action)
-> action [origin_normalized(3), normal(3)]
-> largest active part 선택
-> origin을 selected part bounds로 변환
-> RecursiveDecomposer.split_largest_part 호출
-> quality/semantic reward 계산
-> graph embedding 포함 next observation 생성
```

## Split Mode

`split_mode`는 wrapper config에서 선택한다.

```text
binary          -> force_binary_split=True
multi_component -> force_binary_split=False
```

Binary:

```text
한 행동은 반드시 selected parent를 2개 child로만 바꾼다.
connected component는 child 수를 늘리는 데 사용하지 않는다.
```

Multi-component:

```text
기존 legacy 방식처럼 slice 결과를 connected component로 나눈다.
한 행동에서 child가 2개, 3개, 4개 이상이 될 수 있다.
```

## Observation

현재 학습 관찰:

```text
basic part feature: max_parts 25 * 5 = 125D
Point-M2AE feature: 384D
GNN graph feature: 384D
total: 893D
```

GNN graph는 현재 활성 part만 node로 갖는다.

```text
split 전: 1 node, 0 edge
5번 binary split 후: 6 active part node + split sibling edges
multi-component split 후: 같은 split에서 나온 active child들 사이 clique edge
```

## Reward

Reward 구현은 legacy를 그대로 사용한다.

주요 축:

```text
quality reward: additive manufacturing quality, mesh face angle/printability/overhang/roughness/concavity/size
semantic reward: original mesh vertices 기반 RISurConv semantic labels와 decomposed parts의 적합성
```

중요 제약:

```text
semantic carrier는 original mesh vertex 기반이다.
semantic 입력은 resampling이 아니라 vertex subset/point removal이다.
Point-M2AE observation 입력은 resampled point cloud이다.
```

## Info/Logging

현재 legacy info에서 확인 가능한 값:

```text
num_parts
quality_reward
semantic_reward / avg_score at episode end
printable_ratio
concavity
overhang_score
roughness_score
size_deviation_penalty
success
```

두 실험 비교 시 최소 비교 지표:

```text
episode reward
num_parts
success rate
printable_ratio
quality_reward
semantic score/reward
final decomposed part count
checkpoint test visualization
```

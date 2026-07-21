# 관찰 계획

## 현재 방향

가장 최근 진행 축은 `observation` 패키지와 GNN이다. 이 GNN은 policy가 아니라 policy가 볼 관찰값을 만드는 encoder다.

현재 1일 학습 run에서는 GNN graph embedding을 바로 사용한다. 다만 기존 관찰값을 버리지 않고 뒤에 concat한다.

이번 run 기본값:

```text
observation_mode = legacy_point_m2ae_plus_gnn
```

현재 실제 legacy config는 `max_parts=25`이므로 관찰값은 다음과 같다.

```text
25 * 5 basic state + 384 Point-M2AE = 509D
GNN graph embedding = 384D
total observation = 893D
```

이전에 언급한 464D는 `max_parts=16`일 때의 값이다.

최종 observation:

```text
obs = [selected_part_embedding, graph_embedding]
obs shape = (768,)
```

구성:

```text
selected_part_embedding = 384D
graph_embedding = 384D
```

## Graph 의미

현재 존재하는 각 part가 graph node다.

```text
node_i = current part_i
node feature = part embedding, 384D
```

같은 cut에서 생성된 sibling part 사이에 edge를 둔다.

```text
edge(i, j) = parts i and j came from the same cut
edge feature = [origin_norm(3), normal_norm(3)]
```

GNN은 node embedding을 갱신한다.

```text
H = GNN(X, edge_index, edge_attr)
```

Graph-level summary는 node embedding max pooling으로 만든다.

```text
graph_embedding = max_pool(H)
```

현재 max pooling 구현은 존재한다.

```text
observation/part_graph.py::max_pool_graph_embedding
observation/build_observation.py::build_compact_observation
```

이번 day-1 run에는 다음 GNN checkpoint를 연결한다.

```text
observation/outputs/gnn_checkpoints_full_v2/part_decomp_gnn_epoch_050.pt
```

## Semantic Reward와의 Point Source 차이

Observation embedding과 semantic reward는 point cloud를 쓰는 목적이 다르다.

Observation의 Point-M2AE 입력:

```text
current part mesh
-> resampled point cloud
-> Point-M2AE
-> 384D embedding
```

여기서는 resampling이 허용된다. 목적은 현재 part 형상을 고정 길이 latent vector로 표현하는 것이다.

Semantic reward의 RISurConv 입력:

```text
original mesh vertices
-> vertex subset / point removal
-> RISurConv
-> semantic point labels
```

여기서는 resampling을 허용하지 않는다. 목적은 원본 mesh의 semantic point carrier를 유지하고, bisection decomposition 이후 각 part가 어떤 semantic point들을 포함하는지 평가하는 것이다.

따라서 `observation`의 node embedding 생성과 `reward`의 semantic point 생성은 같은 point cloud pipeline을 공유하지 않는다.

## 구현 기준점

| 항목 | 경로 |
|------|------|
| 차원 상수 | `observation/spec.py` |
| graph state | `observation/part_graph.py` |
| observation builder | `observation/build_observation.py` |
| GNN checkpoint loader | `observation/gnn/checkpoint.py` |
| 메인 명세 | `docs/observation/observation_new.md` |

## Env 연동

Env는 거대한 `_get_state()`를 다시 만들지 않는다.

대신 다음을 호출한다.

```python
obs = build_compact_observation(
    graph=part_graph_state,
    selected_part_id=selected_part_id,
    gnn_forward=optional_gnn_forward,
)
```

Env가 소유할 것:

- 현재 part mesh들
- part id들
- selected part id
- graph 갱신에 필요한 cut history

`observation` 패키지가 소유할 것:

- graph tensor layout
- max-pool fallback
- GNN forward contract
- 최종 768차원 vector 조립

## GNN 학습 상태

의도한 pretraining loop:

```text
1. decomposition trajectory에서 graph snapshot 생성
2. 일부 true sibling edge mask
3. masked graph를 GNN에 입력
4. edge 존재 여부와 cut plane attribute 예측
5. checkpoint 저장
6. RL observation에서 checkpoint 로드
```

예상 checkpoint:

```text
observation/outputs/gnn_checkpoints_full_v2/part_decomp_gnn_epoch_050.pt
```

## 유지할 baseline

이번 학습:

```text
Baseline 0:
legacy 509D + pretrained GNN graph embedding 384D = 893D
```

다음 phase:

Baseline 1:

```text
gnn_forward = None
graph_embedding = max_pool(raw node embeddings)
```

Baseline 2:

```text
gnn_forward = pretrained GNN
graph_embedding = max_pool(GNN node embeddings)
```

Env는 action/reward logic 변경 없이 둘 다 지원해야 한다.

## Hybrid Observation 후보

현재 적용 방식은 기존 관찰값에 graph embedding만 추가하는 것이다.

```text
legacy_observation = 125D basic part state + 384D Point-M2AE pooled feature = 509D
graph_embedding = 384D
hybrid_observation = 893D
```

장점:

- 기존 학습 신호를 버리지 않는다.
- graph embedding은 추가 정보로만 동작한다.
- GNN 품질이 낮아도 legacy 관찰값이 fallback 역할을 한다.

이번 1일 run에 바로 적용한다.

## 구현상 주의

GNN graph embedding은 active part 각각을 Point-M2AE로 인코딩한 뒤 GNN에 넣는다. 기존 legacy 관찰값은 largest part 1개만 Point-M2AE로 인코딩했으므로, GNN을 켜면 step당 인코딩 비용이 증가한다.

현재 구현은 part id별 embedding cache를 사용한다. split 이후 새 child part만 새로 인코딩하고, 이전 active part embedding은 재사용한다.

## 열린 질문

- selected part embedding은 frozen Point-M2AE resampled point embedding을 기본값으로 둘 것인가?
- 실패한 split attempt도 graph history에 넣을 것인가, 성공한 split만 넣을 것인가?
- 성공/실패 종료 직후 final graph state를 observation으로 반환할 것인가?
- RL 첫 단계에서는 GNN을 freeze하고, 이후 fine-tune을 실험할 것인가?

# Asset and Data Checklist

## Point-M2AE

역할:

```text
part mesh -> resampled point cloud -> frozen Point-M2AE -> 384D feature
```

확인 경로:

```text
pointmae/pointmae/pointmae/Point-M2AE/ckpt/pre-train.pth
pointmae/pointmae/pointmae/Point-M2AE/cfgs/pre-training/bunny-test.yaml
```

상태:

```text
WSL pointm2ae 환경에서 full smoke 로드 성공
```

## GNN Observation

역할:

```text
active part nodes
+ current split sibling edges
-> pretrained GNN
-> node embeddings
-> max pooling
-> 384D graph embedding
```

현재 RL observation:

```text
legacy basic part state: 25 * 5 = 125D
legacy Point-M2AE global part feature: 384D
GNN graph embedding: 384D
total: 893D
```

확인 경로:

```text
observation/part_graph.py
observation/gnn/checkpoint.py
observation/outputs/gnn_checkpoints_full_v2/part_decomp_gnn_epoch_050.pt
```

그래프 규칙:

```text
현재 활성 part만 node로 사용
이전 parent/비활성 part는 node로 넣지 않음
split record의 현재 활성 child들 사이에 bidirectional sibling edge 생성
no-split 상태는 1 node, 0 edge로 처리
multi-component split은 child clique edge로 처리
```

## RISurConv Semantic Reward

역할:

```text
original mesh vertices
-> point removal / subset selection, not resampling
-> RISurConv part segmentation
-> semantic point labels
-> decomposed parts와 semantic point overlap/IoU/purity 기반 reward
```

확인 경로:

```text
pointmae/pointmae/RISurConv/log/partseg/pretrained/checkpoints/best_model.pth
```

상태:

```text
Airplane full smoke 로드 성공
semantic initialization 성공
```

주의:

```text
pointops_cuda extension warning은 발생하지만 smoke/dry-run은 통과
```

## Mesh Dataset

전체 후처리 완료 모델 데이터는 decomposition test catalog에 존재한다.

```text
observation/outputs/graph_dataset_full_v2: 505 unique models
decomposition_test/all_models.json: 513 post-processed models
```

이번 run은 `Airplane` RISurConv semantic reward를 켠 airplane-only 실험이다. 따라서 전체 pool에서 category를 섞어 30개를 뽑지 않고, 후처리 완료 airplane synset인 `02691156`에서만 뽑는다.

검색된 경로:

```text
ShapeNetCore_single_component/02691156: 8개
ShapeNetCore_watertight/02691156: 10개
ShapeNetCore_extracted/02691156: 10개
```

wrapper는 같은 model id를 중복으로 세지 않고, 다음 순서로 최대한 채운다.

```text
decomposition_test/batch_result_latest.json
decomposition_test/all_models.json
ShapeNetCore_single_component/<synset>
ShapeNetCore_watertight/<synset>
ShapeNetCore_extracted/<synset>
```

금지:

```text
ShapeNetCore/<synset>.zip 원본 사용 금지
rl_pd/outputs/materialized_shapenet 원본 materialized OBJ 사용 금지
```

현재 `--category-dataset airplane --num-models 30` 실행 시:

```text
후처리 완료 airplane mesh만 사용
30개 미만이면 warning 출력 후 사용 가능한 clean mesh만 사용
```

현재 학습 실행 기준:

```text
--category-dataset airplane --num-models 5
class당 clean 10개 중 5개 train, 5개 test로 보존
```

주의:

```text
원본 ShapeNet OBJ는 watertight/volume mesh가 아닐 수 있으므로 RL 학습에서 제외
quality reward 안정성을 위해 decomposition test 후처리 완료 모델만 사용
```

## Dependencies

필수 추가 dependency:

```text
rtree>=1.3.0
```

이유:

```text
trimesh.slice_plane(cap=True)가 polygon enclosure 계산에서 rtree를 요구하는 케이스가 있음
rtree 없이는 multi-component split이 실패할 수 있음
```

반영 파일:

```text
rl_pd/configs/requirements-legacy-rl.txt
```

## Split Constraints

Binary mode:

```text
RecursiveDecomposer(force_binary_split=True)
positive side 전체 = child 1
negative side 전체 = child 2
child가 정확히 2개가 아니면 split 실패
```

Multi-component mode:

```text
RecursiveDecomposer(force_binary_split=False)
positive/negative side를 connected component로 다시 분리
유효 component를 모두 child part로 유지
1 action에서 child 2개 이상 가능
```

검증:

```text
binary full smoke: parts 1 -> 2
multi-component full smoke: parts 1 -> 4
```

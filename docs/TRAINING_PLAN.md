# 학습 계획

## 현재 목표

이번 단계의 주제는 `airplane` class를 대상으로 두 분할 전략을 같은 RL 구성에서 비교하는 것이다.

```text
A. binary bisection
   1 action -> selected parent 1개 -> child 정확히 2개

B. legacy multi-component split
   1 action -> selected parent 1개 -> child 2개 이상 가능
   기존 slice side connected components를 모두 part로 유지
```

두 실험 모두 가능한 한 같은 조건을 유지한다.

```text
legacy SimplePartDecompositionEnv
+ legacy Point-M2AE observation
+ pretrained GNN graph embedding
+ quality reward
+ RISurConv semantic reward
+ SAC
```

관찰 shape는 현재 legacy 설정 기준 `25 * 5 + 384 + 384 = 893D`이다.

## 실험 우선순위

시간이 2일 이하이므로 새 Env를 크게 재작성하지 않는다. 검증된 legacy 구현을 유지하고, `rl_pd` wrapper에서 다음만 통제한다.

- dataset 선택
- output directory 분리
- GNN checkpoint 주입
- split mode 선택
- smoke/dry-run 실행

현재 GNN checkpoint:

```text
observation/outputs/gnn_checkpoints_full_v2/part_decomp_gnn_epoch_050.pt
```

## 실행할 두 Run

Binary run:

```bash
bash rl_pd/train/run_airplane_binary_wsl.sh
```

직접 실행:

```bash
python -m rl_pd.train.legacy_train_from_config \
  --run-name airplane_binary_day1 \
  --category-dataset airplane \
  --num-models 5 \
  --n-envs 5 \
  --split-mode binary
```

Multi-component run:

```bash
bash rl_pd/train/run_airplane_multi_component_wsl.sh
```

직접 실행:

```bash
python -m rl_pd.train.legacy_train_from_config \
  --run-name airplane_multi_component_day1 \
  --category-dataset airplane \
  --num-models 5 \
  --n-envs 5 \
  --split-mode multi_component
```

데이터 기준은 원본 ShapeNet이 아니라 decomposition test에 사용된 후처리 완료 모델이다. 여기서 중요한 구분은 `observation output`은 학습 산출물이고, RL 학습에는 decomposition test의 clean mesh catalog를 써야 한다는 점이다.

```text
observation/outputs/graph_dataset_full_v2: 505 unique models
decomposition_test/all_models.json: 513 post-processed models
```

이번 실험은 `Airplane` semantic reward를 쓰는 airplane-only 비교이므로, 전체 모델 30개를 섞지 않는다. RL wrapper는 다음 후처리 완료 경로에서만 airplane mesh를 찾는다.

```text
ShapeNetCore_single_component/02691156
ShapeNetCore_watertight/02691156
decomposition_test/*.json에 기록된 clean mesh path
```

원본 ShapeNet zip이나 `model_normalized.obj` materialized fallback은 사용하지 않는다.

```text
ShapeNetCore/02691156.zip 사용 금지
```

현재 decomposition test clean catalog 기준 airplane은 class당 10개 수준으로 확인된다. 이번 학습은 그중 5개만 사용하고, 나머지 5개는 테스트용으로 남긴다.

```text
train: first 5 clean airplane meshes
test: remaining 5 clean airplane meshes
```

## 병렬 Env 의미

`n_envs=5`는 하나의 SAC policy를 5개 Env rollout으로 학습하는 구조이다. 즉 5개 Env가 서로 다른 checkpoint를 만드는 것이 아니라 하나의 shared policy를 더 빠르게 학습한다.

class별 독립 모델이 필요하면 class별로 별도 process/run을 실행해야 한다. 이번 비교에서는 airplane 하나만 대상으로 두 split mode의 checkpoint를 분리한다.

## OOM 대응

기본은 `n_envs=5`로 시작한다. OOM이 나면 같은 명령에서 `--n-envs`만 낮춘다.

권장 순서:

```text
5 -> 3 -> 2 -> 1
```

다른 조건은 바꾸지 않는다. OOM 대응 중 split mode, reward, observation을 함께 바꾸면 비교가 흐려진다.

## 검증 상태

완료된 검증:

```text
syntax check 통과
airplane config prepare 통과
binary fast smoke 통과
multi-component fast smoke 통과
binary full smoke 통과, obs shape 893, parts 1 -> 2
multi-component full smoke 통과, obs shape 893, parts 1 -> 4
binary SAC 10-step dry-run 통과, final_model.zip 저장
multi-component SAC 10-step dry-run 통과, final_model.zip 저장
```

중요 dependency:

```text
rtree
```

`rtree`가 없으면 `trimesh.slice_plane(cap=True)`가 일부 mesh에서 실패하며, 특히 multi-component split 검증이 실패할 수 있다.

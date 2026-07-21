# Day-1 RL Runbook

## 목표

airplane class에서 두 decomposition 전략을 비교한다.

```text
binary bisection vs legacy multi-component split
```

공통 구성:

```text
legacy SimplePartDecompositionEnv
+ Point-M2AE pretrained encoder
+ GNN graph embedding checkpoint epoch 050
+ quality reward
+ RISurConv semantic reward
+ SAC
```

## WSL 환경

사용 환경:

```bash
wsl -d Ubuntu-24.04
conda activate pointm2ae
```

Codex/Windows에서 실행할 때:

```powershell
wsl -d Ubuntu-24.04 -- bash -lc 'cd /mnt/c/project/pd && source /home/park/miniconda3/etc/profile.d/conda.sh && conda activate pointm2ae && <command>'
```

## 사전 검증 명령

Syntax:

```powershell
python -c "from pathlib import Path; files=['observation/part_graph.py','pointmae/pointmae/pointmae/reinforcement_pd/rl_environment_simple.py','pointmae/pointmae/pointmae/reinforcement_pd/train_from_config.py','rl_pd/train/legacy_train_from_config.py','rl_pd/train/legacy_smoke.py']; [compile(Path(p).read_text(encoding='utf-8'), p, 'exec') for p in files]; print('syntax ok')"
```

Prepare:

```bash
python -m rl_pd.train.legacy_train_from_config \
  --prepare-only \
  --run-name verify_airplane5_binary \
  --category-dataset airplane \
  --num-models 5 \
  --n-envs 5 \
  --split-mode binary
```

현재 결과:

```text
Airplane mesh: clean 10개 중 train 5개 사용
semantic_category: Airplane
observation_mode: legacy_point_m2ae_plus_gnn
split_mode: binary 또는 multi_component
```

## Smoke

Fast smoke:

```bash
python -m rl_pd.train.legacy_smoke --fast --steps 3 --category-dataset airplane --num-models 1 --split-mode binary --run-name smoke_airplane_binary_fast
python -m rl_pd.train.legacy_smoke --fast --steps 3 --category-dataset airplane --num-models 1 --split-mode multi_component --run-name smoke_airplane_multi_fast
```

Full smoke:

```bash
python -m rl_pd.train.legacy_smoke --steps 1 --category-dataset airplane --num-models 1 --split-mode binary --run-name smoke_airplane_binary_full
python -m rl_pd.train.legacy_smoke --steps 1 --category-dataset airplane --num-models 1 --split-mode multi_component --run-name smoke_airplane_multi_full
```

확인된 결과:

```text
binary full: obs shape 893, parts 1 -> 2
multi full:  obs shape 893, parts 1 -> 4
```

## Dry-Run

```bash
python -m rl_pd.train.legacy_train_from_config --run-name dry_airplane_binary_10 --category-dataset airplane --num-models 1 --n-envs 1 --timesteps 10 --split-mode binary
python -m rl_pd.train.legacy_train_from_config --run-name dry_airplane_multi_10 --category-dataset airplane --num-models 1 --n-envs 1 --timesteps 10 --split-mode multi_component
```

두 dry-run 모두 `final_model.zip` 저장까지 통과했다.

## 본 학습

Binary:

```bash
bash rl_pd/train/run_airplane_binary_wsl.sh
```

Multi-component:

```bash
bash rl_pd/train/run_airplane_multi_component_wsl.sh
```

OOM 발생 시 동일 명령에서 `--n-envs 5`를 `3`, `2`, `1` 순서로 낮춘다.

테스트는 학습에 쓰지 않은 나머지 5개 clean airplane mesh로 수행한다.

## 주의

`rtree`는 필수다. 없으면 `trimesh.slice_plane(cap=True)`가 일부 mesh에서 실패할 수 있다.

RISurConv `pointops_cuda` warning은 현재 smoke와 dry-run을 막지 않았다.

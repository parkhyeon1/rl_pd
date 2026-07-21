# Blackwell Transfer Pack

이 pack은 다른 PC의 repo root에 그대로 풀어서 airplane binary RL 학습을 시작하기 위한 묶음이다. `minimal` zip은 기존 repo가 이미 있는 PC에 얹는 asset pack이고, `full` zip은 학습 경로에 필요한 source code까지 함께 포함한다. 둘 다 전체 ShapeNet 데이터셋은 포함하지 않는다.

## Included Assets

Mesh data:

```text
ShapeNetCore_single_component/02691156/10155655850468db78d106ce0a280f87/model_watertight.obj
ShapeNetCore_single_component/02691156/1021a0914a7207aff927ed529ad90a11/model_watertight.obj
ShapeNetCore_single_component/02691156/1026dd1b26120799107f68a9cb8e3c/model_watertight.obj
ShapeNetCore_single_component/02691156/103c9e43cdf6501c62b600da24e0965/model_watertight.obj
ShapeNetCore_single_component/02691156/105f7f51e4140ee4b6b87e72ead132ed/model_watertight.obj
```

Catalog:

```text
decomposition_test/batch_result_airplane_train5_minimal.json
```

Checkpoints:

```text
pointmae/pointmae/pointmae/Point-M2AE/ckpt/pre-train.pth
observation/outputs/gnn_checkpoints_full_v2/part_decomp_gnn_epoch_050.pt
pointmae/pointmae/RISurConv/log/partseg/pretrained/checkpoints/best_model.pth
```

Run support:

```text
rl_pd/docs/BLACKWELL_ENV_GUIDE.md
rl_pd/docs/BLACKWELL_TRANSFER_PACK.md
rl_pd/configs/requirements-legacy-rl.txt
rl_pd/train/run_airplane_binary_blackwell_minimal_wsl.sh
```

Full source pack 추가 포함:

```text
decomposition/decomposition/                 # cut_face_subdivision backend
rl_pd/
observation/
pointmae/pointmae/pointmae/reinforcement_pd/
pointmae/pointmae/pointmae/Point-M2AE/      # source + ckpt/pre-train.pth
pointmae/pointmae/RISurConv/                # source + partseg pretrained checkpoint
pointmae/pointmae/pointmae/rl_semantic_reward/
pointmae/pointmae/pointmae/Tweaker-3/       # Python API source only
```

Full source pack에서 제외하는 것:

```text
full ShapeNet dataset
old TensorBoard logs
old SAC model checkpoints
old visualization HTML/STL artifacts
old build/dist binaries for CUDA extensions
Python __pycache__
```

## Extract

PowerShell:

```powershell
cd C:\project\pd
Expand-Archive C:\path\to\rl_pd_blackwell_airplane_minimal_YYYYMMDD_HHMMSS.zip -DestinationPath C:\project\pd -Force
```

WSL:

```bash
cd /mnt/c/project/pd
unzip -o /mnt/c/path/to/rl_pd_blackwell_airplane_minimal_YYYYMMDD_HHMMSS.zip
```

## Train

```bash
cd /mnt/c/project/pd
source /home/park/miniconda3/etc/profile.d/conda.sh
conda activate pointm2ae-bw
bash rl_pd/train/run_airplane_binary_blackwell_minimal_wsl.sh
```

직접 실행할 경우:

```bash
python -m rl_pd.train.legacy_train_from_config \
  --run-name airplane_binary_blackwell_minimal_env1_100k \
  --category-dataset airplane \
  --num-models 5 \
  --dataset-json decomposition_test/batch_result_airplane_train5_minimal.json \
  --n-envs 1 \
  --split-mode binary \
  --save-freq 1000 \
  --timesteps 100000
```

# Blackwell Environment Guide

이 문서는 RTX 50-series / Blackwell PC에서 `rl_pd` 학습을 재현하기 위한 환경 구축 가이드다. 목표는 전체 ShapeNet 데이터셋을 옮기지 않고, 현재 airplane binary 학습에 필요한 최소 mesh와 가중치만 옮겨 실행하는 것이다.

## 결론

Blackwell 자체가 불가능한 것은 아니다. NVIDIA 기준 Blackwell의 첫 CUDA Toolkit 지원은 CUDA 12.8이고, PyTorch 2.7은 CUDA 12.8 Blackwell wheel을 제공한다.

참고:

- NVIDIA CUDA Toolkit / Driver / Architecture Matrix: https://docs.nvidia.com/datacenter/tesla/drivers/latest/cuda-toolkit-driver-and-architecture-matrix.html
- PyTorch 2.7 release: https://pytorch.org/blog/pytorch-2-7/

문제는 PyTorch가 아니라 Point-M2AE 주변의 custom CUDA extension이다.

```text
Point-M2AE inference runtime:
  required: pointnet2_ops
  required: knn_cuda
  currently imported: chamfer_dist
  mostly not needed for RL inference: emd

Semantic reward runtime:
  required or partially required: RISurConv pointops
```

따라서 Blackwell 이식은 "CUDA 12.8 + PyTorch 2.7+" 위에서 custom extension을 하나씩 살리는 작업이다. 현재 1-2일 학습 실험은 기존 WSL `pointm2ae` 환경에서 계속 진행하고, Blackwell 환경은 별도 PC/별도 env에서 검증한다.

## Transfer Pack

생성한 zip은 다음 구조로 repo root에 풀도록 만든다.

```text
ShapeNetCore_single_component/02691156/<model_id>/model_watertight.obj
decomposition_test/batch_result_airplane_train5_minimal.json
observation/outputs/gnn_checkpoints_full_v2/part_decomp_gnn_epoch_050.pt
pointmae/pointmae/pointmae/Point-M2AE/ckpt/pre-train.pth
pointmae/pointmae/RISurConv/log/partseg/pretrained/checkpoints/best_model.pth
rl_pd/docs/BLACKWELL_ENV_GUIDE.md
rl_pd/train/run_airplane_binary_blackwell_minimal_wsl.sh
```

이 pack은 source code 전체가 아니다. 다른 PC에는 이 repo의 코드가 먼저 있어야 한다. 그 다음 zip을 repo root에 풀면 경로가 맞는다.

Windows PowerShell:

```powershell
cd C:\project\pd
Expand-Archive C:\path\to\rl_pd_blackwell_airplane_minimal_20260527.zip -DestinationPath C:\project\pd -Force
```

WSL:

```bash
cd /mnt/c/project/pd
unzip -o /mnt/c/path/to/rl_pd_blackwell_airplane_minimal_20260527.zip
```

## Minimal Mesh Catalog

전체 `decomposition_test/batch_result_latest.json` 대신 다음 파일을 사용한다.

```text
decomposition_test/batch_result_airplane_train5_minimal.json
```

포함된 train mesh는 5개다.

```text
02691156/10155655850468db78d106ce0a280f87/model_watertight.obj
02691156/1021a0914a7207aff927ed529ad90a11/model_watertight.obj
02691156/1026dd1b26120799107f68a9cb8e3c/model_watertight.obj
02691156/103c9e43cdf6501c62b600da24e0965/model_watertight.obj
02691156/105f7f51e4140ee4b6b87e72ead132ed/model_watertight.obj
```

이들은 원본 ShapeNet OBJ가 아니라 decomposition test에 사용하던 후처리 완료 watertight/single-component mesh다.

## Recommended Base

WSL2 Ubuntu 24.04 기준을 권장한다.

```bash
wsl -d Ubuntu-24.04
cd /mnt/c/project/pd
```

GPU 확인:

```bash
nvidia-smi
```

Blackwell compute capability 확인:

```bash
python - <<'PY'
import torch
print(torch.__version__)
print(torch.version.cuda)
print(torch.cuda.get_device_name(0))
print(torch.cuda.get_device_capability(0))
PY
```

RTX 50-series는 보통 `sm_120`, 즉 capability `(12, 0)`이다. B200/GB200 계열은 다를 수 있으므로 반드시 위 명령으로 확인한다.

## Conda Environment

새 환경 이름은 기존과 분리한다.

```bash
source /home/park/miniconda3/etc/profile.d/conda.sh
conda create -n pointm2ae-bw python=3.10 -y
conda activate pointm2ae-bw
python -m pip install --upgrade pip setuptools wheel ninja packaging
```

PyTorch CUDA 12.8 wheel:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

검증:

```bash
python - <<'PY'
import torch
assert torch.cuda.is_available()
print("torch:", torch.__version__)
print("cuda:", torch.version.cuda)
print("gpu:", torch.cuda.get_device_name(0))
print("capability:", torch.cuda.get_device_capability(0))
x = torch.randn(1024, 1024, device="cuda")
print(float((x @ x).mean()))
PY
```

RL 기본 dependency:

```bash
pip install -r rl_pd/configs/requirements-legacy-rl.txt
```

## Custom CUDA Extensions

먼저 architecture 값을 잡는다.

```bash
export TORCH_CUDA_ARCH_LIST="12.0"
```

Blackwell server GPU가 capability `(10, 0)`으로 잡히면 `"10.0"`으로 바꾼다.

### pointnet2_ops

Point-M2AE FPS에 필요하다.

```bash
pip install "git+https://github.com/erikwijmans/Pointnet2_PyTorch.git#egg=pointnet2_ops&subdirectory=pointnet2_ops_lib"
```

실패하면 source clone 후 `TORCH_CUDA_ARCH_LIST`를 지정한 상태에서 build한다. Blackwell에서는 오래된 `setup.py`가 CUDA arch를 제대로 넘기지 못할 수 있으므로 build log에 `sm_120` 또는 `compute_120`이 들어가는지 확인한다.

검증:

```bash
python - <<'PY'
import torch
from pointnet2_ops import pointnet2_utils
x = torch.randn(2, 2048, 3, device="cuda").contiguous()
idx = pointnet2_utils.furthest_point_sample(x, 128)
print(idx.shape, idx.dtype)
PY
```

### knn_cuda

Point-M2AE grouping에 필요하다.

```bash
pip install knn_cuda
```

wheel이 맞지 않으면 source build가 필요하다. 검증:

```bash
python - <<'PY'
import torch
from knn_cuda import KNN
knn = KNN(k=32, transpose_mode=True)
x = torch.randn(1, 2048, 3, device="cuda")
c = x[:, :64].contiguous()
dist, idx = knn(x.contiguous(), c)
print(dist.shape, idx.shape)
PY
```

### chamfer_dist / emd

현재 RL은 Point-M2AE를 `eval=True`로만 사용하므로 reconstruction loss는 쓰지 않는다. 하지만 `Point_M2AE.py`가 import/initialization 시점에 `ChamferDistanceL2().cuda()`를 만든다. Blackwell에서 여기서 막히면 정면 빌드보다 먼저 eval-only patch가 낫다.

권장 방향:

```text
1. Point_M2AE.py에서 chamfer import를 lazy import로 변경
2. eval=True inference일 때 self.rec_loss 생성 생략
3. training/reconstruction 경로에서만 ChamferDistanceL2 로드
4. EMD는 RL inference 경로에서 제외
```

즉 Blackwell migration의 첫 패치는 "CD/EMD를 살리기"가 아니라 "RL inference가 CD/EMD에 묶이지 않게 하기"다.

### RISurConv pointops

Semantic reward가 RISurConv part segmentation 결과를 사용하므로 최종 학습에는 RISurConv도 검증해야 한다. 현재 기존 환경에서는 pointops warning이 떠도 모델 로드는 진행됐지만, Blackwell에서는 실제 kernel 실행 시 실패할 수 있다.

검증 우선순위:

```text
1. RISurConv checkpoint load
2. airplane mesh vertex subset 입력
3. semantic label output 생성
4. semantic reward scalar 계산
```

## Asset Verification

zip을 repo root에 푼 뒤 WSL에서 확인한다.

```bash
test -f decomposition_test/batch_result_airplane_train5_minimal.json
test -f ShapeNetCore_single_component/02691156/10155655850468db78d106ce0a280f87/model_watertight.obj
test -f pointmae/pointmae/pointmae/Point-M2AE/ckpt/pre-train.pth
test -f observation/outputs/gnn_checkpoints_full_v2/part_decomp_gnn_epoch_050.pt
test -f pointmae/pointmae/RISurConv/log/partseg/pretrained/checkpoints/best_model.pth
```

Config 생성만 먼저 확인:

```bash
python -m rl_pd.train.legacy_train_from_config \
  --run-name blackwell_prepare_check \
  --category-dataset airplane \
  --num-models 5 \
  --dataset-json decomposition_test/batch_result_airplane_train5_minimal.json \
  --n-envs 1 \
  --split-mode binary \
  --timesteps 1000 \
  --prepare-only
```

준비된 config의 `environment.mesh_path`가 위 5개 relative mesh에서 절대경로로 변환되어 있으면 정상이다.

## Training Command

처음에는 반드시 `n_envs=1`로 시작한다.

```bash
bash rl_pd/train/run_airplane_binary_blackwell_minimal_wsl.sh
```

직접 실행:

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

TensorBoard:

```bash
tensorboard --logdir rl_pd/outputs/airplane_binary_blackwell_minimal_env1_100k/tensorboard --port 6006
```

## Failure Triage

우선순위는 다음 순서다.

```text
1. torch CUDA unavailable
   -> driver / WSL GPU / cu128 torch 문제

2. pointnet2_ops import/build failure
   -> Point-M2AE FPS 불가, encoder 실행 불가

3. knn_cuda import/build failure
   -> Point-M2AE grouping 불가, encoder 실행 불가

4. chamfer import failure
   -> RL inference에는 불필요하므로 eval-only lazy patch로 우회

5. RISurConv pointops failure
   -> semantic reward 검증 실패, semantic path 별도 patch 필요

6. RL step extremely slow
   -> n_envs=1 유지, GNN/Point-M2AE/RISurConv 각각 단독 timing 측정
```

이번 프로젝트 기준으로 가장 중요한 것은 `pointnet2_ops`와 `knn_cuda`다. 이 둘이 Blackwell에서 동작하면 Point-M2AE observation의 핵심은 살아난다.

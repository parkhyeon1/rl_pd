#!/usr/bin/env bash
set -euo pipefail

cd /mnt/c/qkrgustjr/pd

source /home/park/miniconda3/etc/profile.d/conda.sh
conda activate pointm2ae_rtx5090

export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"
export MAX_JOBS="${MAX_JOBS:-8}"

python -u rl_pd/visualization_scripts/airplane_mitsuba_risurconv.py \
  --mesh ShapeNetCore_single_component/02691156/10155655850468db78d106ce0a280f87/model_watertight.obj \
  --checkpoint pointmae/pointmae/RISurConv/log/partseg/pretrained/checkpoints/best_model.pth \
  --output-dir rl_pd/outputs/mitsuba_airplane_semantic \
  --category Airplane \
  --num-points 2048 \
  --seed 42

#!/usr/bin/env bash
set -eo pipefail

cd /mnt/c/project/pd
source /home/park/miniconda3/etc/profile.d/conda.sh
conda activate "${CONDA_ENV:-pointm2ae-bw}"

python -m rl_pd.train.legacy_train_from_config \
  --run-name "${RUN_NAME:-airplane_binary_blackwell_minimal_env1_100k}" \
  --category-dataset airplane \
  --num-models 5 \
  --dataset-json decomposition_test/batch_result_airplane_train5_minimal.json \
  --n-envs "${N_ENVS:-1}" \
  --split-mode binary \
  --save-freq "${SAVE_FREQ:-1000}" \
  --timesteps "${TIMESTEPS:-100000}"

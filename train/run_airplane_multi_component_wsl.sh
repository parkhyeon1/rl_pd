#!/usr/bin/env bash
set -eo pipefail

cd /mnt/c/project/pd
source /home/park/miniconda3/etc/profile.d/conda.sh
conda activate pointm2ae

python -m rl_pd.train.legacy_train_from_config \
  --run-name airplane_multi_component_day1 \
  --category-dataset airplane \
  --num-models 5 \
  --n-envs 1 \
  --split-mode multi_component

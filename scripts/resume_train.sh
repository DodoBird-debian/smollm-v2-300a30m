#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

.venv/bin/python scripts/run_train.py \
  --run runs/smollm2_300m \
  --config configs/smollm2_300m.json \
  --data data/fineweb_edu_16k \
  --tokens 1000000000 \
  --lr-horizon-tokens 1000000000 \
  --milestone-every 25000000 \
  --save-every-steps 15 \
  --microbatch 4 \
  --sequences-per-update 32 \
  --sequence 1024 \
  --lr 3e-4 \
  --resume "$@" 2>&1 | tee -a runs/smollm2_300m/train.log

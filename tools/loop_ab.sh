#!/usr/bin/env bash
# Three arms, same data, same seed, 3000 steps each: baseline, pass attention, random depth.
set -euo pipefail
cd "$(dirname "$0")/.."
for arm in base passattn randdepth; do
  rm -rf "runs/ab_${arm}"
  echo "=== ${arm} ==="
  DORMOUSE_LOSS_CHUNK=256 PYTHONPATH=src:../core/src:../dormouse-kernels/src \
    ../app/.venv-cuda/bin/python -m dormouse_train.cli train \
    --config "configs/ab_${arm}.toml" --steps 3000
done

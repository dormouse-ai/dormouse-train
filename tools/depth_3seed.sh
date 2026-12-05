#!/usr/bin/env bash
# The one claim: at equal compute and equal tokens, does sharing depth beat stacking it?
set -euo pipefail
cd "$(dirname "$0")/.."
for name in 18x2 6x6 3x12; do
  for seed in 7 17 27; do
    rm -rf "runs/depth_${name}_s${seed}"
    echo "=== ${name} seed ${seed} ==="
    DORMOUSE_LOSS_CHUNK=256 PYTHONPATH=src:../core/src:../dormouse-kernels/src \
      ../app/.venv-cuda/bin/python -m dormouse_train.cli train \
      --config "configs/depth_${name}_s${seed}.toml" --steps 2000
  done
done

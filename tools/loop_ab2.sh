#!/usr/bin/env bash
# Three arms against the 1.8854 baseline: mixing, modulation, both.
set -euo pipefail
cd "$(dirname "$0")/.."
for arm in mix film mixfilm; do
  rm -rf "runs/ab_${arm}"
  echo "=== ${arm} ==="
  DORMOUSE_LOSS_CHUNK=256 PYTHONPATH=src:../core/src:../dormouse-kernels/src \
    ../app/.venv-cuda/bin/python -m dormouse_train.cli train \
    --config "configs/ab_${arm}.toml" --steps 3000
done

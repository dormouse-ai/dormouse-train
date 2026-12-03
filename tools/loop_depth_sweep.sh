#!/usr/bin/env bash
# Loop-depth sweep at fixed parameters and fixed data: loop3 then loop4 to 5,199 steps
# (42.6M tokens), evaluated on the same held-out split as the loop2 flagship.
# The GPU is single-tenant, so the arms run one after another, not in parallel.
set -euo pipefail
cd /home/sehaxe/dormouse2/train
export PYTHONPATH=src:../core/src:../dormouse-kernels/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=../app/.venv-cuda/bin/python

for arm in l3 l4; do
  cfg="configs/train_100m_loop${arm#l}.toml"
  echo "=== $(date -Is) starting $cfg"
  $PY -m dormouse_train.cli train --config "$cfg" --steps 5199
  echo "=== $(date -Is) finished $cfg"
done
echo "=== sweep done"

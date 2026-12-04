#!/usr/bin/env bash
# Fail loudly when the training journal stops moving. Run from a systemd timer.
set -uo pipefail
RUN=${1:-/home/sehaxe/dormouse2/train/runs/tsct_scratch}
cd /home/sehaxe/dormouse2/train || exit 1
PYTHONPATH=src:../core/src:../dormouse-kernels/src ../app/.venv/bin/python \
  -m dormouse_train.cli health --dir "$RUN" --max-age "${2:-900}"

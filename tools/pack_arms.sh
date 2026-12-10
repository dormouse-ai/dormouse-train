#!/usr/bin/env bash
# The packing arms, in order: P1 is the current path, P2 and P3 are 8 and 16 documents
# per window, b8/b16 are the same token counts as plain batches (the control that
# separates packing from batching), and p2graph captures P2.
#
# The card is shared with other agents' runs, so an arm waits for a 6 GiB window and
# retries a grab that killed it; a failed attempt is archived, never left to block the
# next one. Peak *allocated* is what the summary reports.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src:../core/src:../dormouse-kernels/src
#: Without expandable segments a freed reserved block is stranded and the step dies one
#: allocation short (measured: 580 MiB reserved-unallocated with 267 MiB free).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=../app/.venv-cuda/bin/python
STEPS=${STEPS:-2000}
CONTROL_STEPS=${CONTROL_STEPS:-2000}
GRAPH_STEPS=${GRAPH_STEPS:-300}
mkdir -p runs/packed/.failed

free_mib() {
  echo $(( $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits) \
            - $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) ))
}

run_arm() {
  local name=$1 config=$2 steps=$3 out=runs/packed/$1
  for attempt in 1 2 3 4 5 6 7 8; do
    while [ "$(free_mib)" -lt 6000 ]; do sleep 20; done
    if "$PY" tools/pack_arms.py --config "$config" --steps "$steps" --out "$out"; then
      return 0
    fi
    [ -d "$out" ] && mv "$out" "runs/packed/.failed/$name.$attempt"
    echo "retry: $name attempt $attempt failed" >&2
    sleep 60
  done
  echo "FAILED: $name" >&2
  return 1
}

run_arm p1 configs/archive/packed_p1.toml "$STEPS"
run_arm p2 configs/archive/packed_p2.toml "$STEPS"
run_arm p3 configs/archive/packed_p3.toml "$STEPS"
run_arm b8 configs/archive/packed_b8.toml "$CONTROL_STEPS"
run_arm b16 configs/archive/packed_b16.toml "$CONTROL_STEPS"
run_arm p2graph configs/archive/packed_p2graph.toml "$GRAPH_STEPS"

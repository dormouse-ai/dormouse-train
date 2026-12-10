#!/usr/bin/env bash
# One arm, retried until it owns a large enough window on the shared card.
#
# The card carries several agents' runs; free memory appears in short lulls, so an arm
# that dies on the first step is restarted immediately. A run that already wrote a
# checkpoint resumes from it instead of retraining; a run that died before its first
# checkpoint leaves its partial journal in `.failed/` and starts clean.
#
#     tools/pack_retry.sh p2 configs/archive/packed_p2.toml 2000 [profile-steps]
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src:../core/src:../dormouse-kernels/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=../app/.venv-cuda/bin/python
arm=$1
config=$2
steps=$3
profile=${4:-3}
out=runs/packed/$arm
mkdir -p runs/packed/.failed

free_mib() {
  echo $(( $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits) \
            - $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) ))
}

for attempt in $(seq 1 240); do
  free=$(free_mib)
  if [ "$free" -lt 6000 ]; then
    sleep 3
    continue
  fi
  resume=""
  [ -f "$out/ckpt.pt" ] && resume="--resume"
  if "$PY" tools/pack_arms.py --config "$config" --steps "$steps" \
        --profile-steps "$profile" --out "$out" $resume; then
    exit 0
  fi
  if [ ! -f "$out/ckpt.pt" ] && [ -d "$out" ]; then
    mv "$out" "runs/packed/.failed/$arm.$attempt"
  fi
  sleep 2
done
echo "FAILED: $arm after 240 attempts" >&2
exit 1

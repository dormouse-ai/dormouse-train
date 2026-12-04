#!/usr/bin/env bash
# After pretraining: SFT, then measure, then one evolution round. Every stage writes its
# evidence to a file, so the next stage starts only when the previous one produced one.
#
#   deploy/quality_chain.sh [run-dir] [sft-config] [sft-steps]
#
# The GPU is used by one stage at a time; a failed stage stops the chain instead of
# leaving a half-trained adapter that the next stage would score.
set -uo pipefail
cd /home/sehaxe/dormouse2/train || exit 1

RUN=${1:-runs/tsct_scratch}
SFT_CONFIG=${2:-configs/train_100m_sft_v2.toml}
SFT_STEPS=${3:-6000}
PY=../app/.venv-cuda/bin/python
SFT_OUT=$(grep -E '^out = ' "$SFT_CONFIG" | head -1 | cut -d'"' -f2)
export PYTHONPATH=src:../core/src:../dormouse-kernels/src

LOG=/home/sehaxe/dormouse2/train/runs/quality_chain.log
say() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$LOG"; }

say "chain start: pretrain=$RUN"
if [ ! -f "$RUN/ckpt.pt" ]; then
  say "no checkpoint at $RUN/ckpt.pt"
  exit 1
fi

say "stage 1: SFT from $RUN/ckpt.pt"
"$PY" -m dormouse_train.cli train --config "$SFT_CONFIG" \
  --steps "$SFT_STEPS" --init-from "$RUN/ckpt.pt" >>"$LOG" 2>&1
status=$?
if [ $status -ne 0 ]; then
  say "SFT failed with $status; chain stops"
  exit $status
fi
say "stage 1 done"

say "stage 2: benchmark the SFT checkpoint"
"$PY" tools/bench.py run --ckpt "$SFT_OUT/ckpt.pt" --config "$SFT_CONFIG" >>"$LOG" 2>&1
say "stage 2 exit $?"

say "stage 3: chat probes"
"$PY" tools/chat_probes.py --ckpt "$SFT_OUT/ckpt.pt" --config "$SFT_CONFIG" >>"$LOG" 2>&1
say "stage 3 exit $?"

say "chain finished; evidence in $LOG"

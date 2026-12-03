#!/usr/bin/env bash
# Run SFT, score it, then hand the GPU back to pretraining. Detached with setsid.
set -uo pipefail
cd /home/sehaxe/dormouse2/train
export PYTHONPATH=src:../core/src:../dormouse-kernels/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=../app/.venv-cuda/bin/python
R=/tmp/opencode/sft_report.md
echo "# SFT report $(date -Is)" > "$R"
systemctl --user stop dormouse-flagship-loop2 || true
sleep 3
$PY -m dormouse_train.cli train --config configs/train_100m_sft_v2.toml >> /tmp/opencode/sft_v2.log 2>&1
echo "sft exit $?" >> "$R"
if [ -f runs/sft_v2/ckpt.pt ]; then
  $PY tools/eval_ckpt.py --ckpt runs/sft_v2/ckpt.pt --config configs/train_100m_sft_v2.toml --limit 100 >> "$R" 2>&1
  $PY tools/chat_probes.py --ckpt runs/sft_v2/ckpt.pt --config configs/train_100m_sft_v2.toml --out /tmp/opencode/chat_probes.md >> "$R" 2>&1
fi
systemctl --user start dormouse-flagship-loop2 || true
echo "resumed $(date -Is)" >> "$R"

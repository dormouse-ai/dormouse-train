#!/usr/bin/env bash
# Night run: wait for the pretrain checkpoint, fine-tune on the SFT mix, score the result,
# then give the GPU back to pretraining. Writes one markdown report.
set -euo pipefail
cd /home/sehaxe/dormouse2/train
export PYTHONPATH=src:../core/src:../dormouse-kernels/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=../app/.venv-cuda/bin/python
REPORT=/tmp/opencode/night_report.md
TARGET_STEP=${TARGET_STEP:-30000}

say() { echo "[$(date -Is)] $*" | tee -a "$REPORT"; }

say "# night report"
say "waiting for pretrain step >= ${TARGET_STEP}"

for _ in $(seq 1 36); do
  step=$($PY - <<'EOF'
import json
rows=[json.loads(l) for l in open('runs/flagship_100m_loop2/run.jsonl')]
steps=[r for r in rows if r.get('step_s')]
print(steps[-1]['step'] if steps else 0)
EOF
)
  if [ "$step" -ge "$TARGET_STEP" ]; then break; fi
  sleep 300
done
say "pretrain at step ${step}; stopping it for SFT"

systemctl --user stop dormouse-flagship-loop2 || true
sleep 5

say "## SFT"
if $PY -m dormouse_train.cli train --config configs/train_100m_sft_v2.toml >> /tmp/opencode/sft_v2.log 2>&1; then
  say "SFT finished"
else
  say "SFT failed; see /tmp/opencode/sft_v2.log"
  tail -20 /tmp/opencode/sft_v2.log | sed 's/^/    /' >> "$REPORT"
fi

if [ -f runs/sft_v2/ckpt.pt ]; then
  say "## held-out and benchmarks after SFT"
  $PY tools/eval_ckpt.py --ckpt runs/sft_v2/ckpt.pt --config configs/train_100m_sft_v2.toml --limit 100 \
     >> "$REPORT" 2>&1 || say "eval_ckpt failed"
  $PY tools/chat_probes.py --ckpt runs/sft_v2/ckpt.pt --config configs/train_100m_sft_v2.toml \
     --out /tmp/opencode/chat_probes.md >> "$REPORT" 2>&1 || say "chat probes failed"
fi

say "## resuming pretrain"
systemctl --user start dormouse-flagship-loop2 || true
sleep 30
systemctl --user is-active dormouse-flagship-loop2 >> "$REPORT" 2>&1 || true
say "done"

#!/usr/bin/env bash
# Wait for the rebalanced corpus to finish, then restart pretraining on it.
# The old run keeps the GPU busy until the new bins pass the doctor.
set -uo pipefail
cd /home/sehaxe/dormouse2/train
export PYTHONPATH=src:../core/src:../dormouse-kernels/src
PY=../app/.venv-cuda/bin/python
BIG=/mnt/e43497ab-0ff2-45b4-b45f-28de3339a53e
OUT=$BIG/dormouse-data-100m-v2
LOG=/tmp/opencode/v2mix_switch.log
say() { echo "[$(date -Is)] $*" >> "$LOG"; }

say "waiting for $OUT/train.bin"
for _ in $(seq 1 120); do
  if [ -f "$OUT/train.bin" ] && [ -f "$OUT/heldout.bin" ] && [ -f "$OUT/train.bin.json" ]; then
    if ! pgrep -f 'tools/build_100m_mix.py' >/dev/null; then break; fi
  fi
  sleep 120
done

if [ ! -f "$OUT/train.bin" ]; then say "build never produced train.bin"; exit 1; fi
say "build finished: $(du -sh "$OUT" | cut -f1)"

# The manifest carries the real bytes-per-token of this stream; the reported BPB is
# only comparable to itself if the config uses it.
BPB=$($PY - "$OUT/train.bin.json" <<'EOF'
import json, sys
print(json.load(open(sys.argv[1]))["bytes_per_token"])
EOF
)
say "bytes_per_token $BPB"
sed -i "s#^bytes_per_token = .*#bytes_per_token = $BPB#" configs/train_100m_v2mix.toml

LINES=$($PY - "$OUT/train.bin.json" <<'EOF'
import json, sys
print(json.load(open(sys.argv[1]))["tokens"])
EOF
)
say "corpus tokens $LINES"
sed -i -e "s#^tokens = .*#tokens = $LINES#" configs/train_100m_v2mix.toml

if ! $PY -m dormouse_train.cli doctor --config configs/train_100m_v2mix.toml >> "$LOG" 2>&1; then
  say "doctor refused the new corpus; leaving the old run in place"
  exit 1
fi
say "doctor ok"

systemctl --user stop dormouse-flagship-loop2
sleep 5
systemctl --user start dormouse-v2mix-loop2
sleep 60
say "new run: $(systemctl --user is-active dormouse-v2mix-loop2)"
tail -3 runs/flagship_100m_v2mix/run.jsonl >> "$LOG" 2>/dev/null || true

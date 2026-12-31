#!/bin/bash
set -u
cd /home/sehaxe/dormouse2/wt-v3
export DORMOUSE_SG_CTRL=sign
export DORMOUSE_SIGN_ETA=0.05
export DORMOUSE_ROUTER_MEAN_BETA=0.2

wait_free() {
  while true; do
    mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    if [ "${mem:-99999}" -lt 2500 ]; then return 0; fi
    sleep 8
  done
}

run_one() {
  tag="$1"; shift
  log="research/noise/${tag}.log"
  while true; do
    wait_free
    if .venv/bin/python research/noise_run.py \
        --config research/latentmoe/dense_e64_l192.toml \
        --out "research/noise/runs/${tag}" \
        --json "research/noise/${tag}.json" \
        --steps 1000 "$@" > "$log" 2>&1; then
      echo "DONE ${tag} $(date +%H:%M:%S)"
      return 0
    fi
    if grep -q "card is held\|the claim" "$log"; then
      echo "LOCKED ${tag} $(date +%H:%M:%S)"
      sleep 8
      continue
    fi
    echo "FAILED ${tag} $(date +%H:%M:%S)"
    tail -20 "$log"
    return 1
  done
}

run_one base_s0_a --seed 0 --save-state research/noise/states/base_s0_a.pt || exit 1
run_one base_s0_b --seed 0 --save-state research/noise/states/base_s0_b.pt || exit 1
run_one base_s1 --seed 1 || exit 1
run_one base_s2 --seed 2 || exit 1
run_one base_s3 --seed 3 || exit 1
run_one base_s4 --seed 4 || exit 1

#!/usr/bin/env bash
set -uo pipefail
cd /home/sehaxe/dormouse2/train
export PYTHONPATH=src:../core/src:../dormouse-kernels/src
OUT=${1:-../wt/arch-csa-hca/data-sft-v3-sample}
TOKENS=${2:-10000000}
rm -rf "$OUT"
exec ../app/.venv/bin/python tools/build_sft_mix.py --tokens "$TOKENS" --out "$OUT"

#!/usr/bin/env bash
# Native multimodal OCR smoke (research/NATIVE-MULTIMODAL.md): arms B (image) vs A (blank).
# Queue-ready for night_supervisor2; also runnable directly when the GPU is free.
# Data must exist first: python3 tools/gen_ocr_smoke.py  (system python has PIL)
set -u
cd "$(dirname "$0")/../.." || exit 1
[ -f data-ocr-smoke/train_images.npy ] || python3 tools/gen_ocr_smoke.py || exit 1
exec .venv/bin/python tools/vision_smoke.py --steps "${STEPS:-500}" --batch 16 --arms B,A

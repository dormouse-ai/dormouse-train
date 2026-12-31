#!/usr/bin/env python3
"""Static host-sync census for the training hot path (CPU only, stdlib only).

Classifies every suspicious call site by path/pattern rule:
  EVERY-STEP    - executes per optimizer step on the production path
  CONDITIONAL   - per step only when an optional arm is enabled
  EVERY-EVAL    - eval / checkpoint / gate cadence (boundary, allowed)
  BOUNDARY-ONLY - startup, capture, decode-prefill, save/load
Run: python3 tools/sync_audit.py [--root src/dormouse_train]
Exit 1 if any EVERY-STEP hit appears in a file listed in HOT below
(so CI can gate new syncs in the step composition); census mode otherwise.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (".item()", re.compile(r"\.item\(\)")),
    (".cpu()/.numpy()", re.compile(r"\.(cpu|numpy)\(\)")),
    (".tolist()", re.compile(r"\.tolist\(\)")),
    ("float(tensor)/int(tensor)", re.compile(r"\b(float|int)\((?![\"'])[^)]*\)")),
    ("bool(tensor)", re.compile(r"\bbool\([^)]*\)")),
    ("cuda.synchronize/stream.sync", re.compile(r"synchronize\(\)")),
    ("fsync", re.compile(r"os\.fsync")),
    ("journal.write open-per-line", re.compile(r"\.open\(\"a\"")),
]

# Files whose every-step execution is the production step (graph or eager).
HOT = {
    "train/step.py", "train/graph.py", "train/trainer.py",
    "train/gradclip.py", "train/ema.py", "train/paramtail.py",
    "optim/eightbit.py", "optim/eightbit_triton.py", "optim/muon.py",
    "model/clamp.py", "data/bin.py",
}
# Sites verified by hand to be eval/boundary (file:line substrings).
BOUNDARY = {
    "clamp.py": "eval-only read (trainer gate)",
    "decode.py": "capture/prefill boundary",
    "checkpoint.py": "ckpt_every save boundary",
}


def classify(rel: str, line: str) -> str:
    name = Path(rel).name
    if any(k in name for k in BOUNDARY) and name in BOUNDARY:
        return "BOUNDARY-ONLY"
    if "checkout" in line or "eval" in rel:
        return "EVERY-EVAL"
    if rel in ("model/decode.py",):
        return "BOUNDARY-ONLY"
    return "EVERY-STEP?"  # hand-classify in ENGINE-PRO.md; script only censuses


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="src/dormouse_train")
    ap.add_argument("--gate", action="store_true", help="exit 1 on hot EVERY-STEP hits")
    args = ap.parse_args()
    root = Path(args.root)
    hits = 0
    hot_hits = 0
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        for lineno, line in enumerate(path.read_text(errors="ignore").splitlines(), 1):
            for label, pat in PATTERNS:
                if pat.search(line) and not line.lstrip().startswith("#"):
                    hits += 1
                    tag = classify(rel, line)
                    if rel in HOT and tag.startswith("EVERY"):
                        hot_hits += 1
                    print(f"{tag:14s} {label:28s} src/dormouse_train/{rel}:{lineno}: {line.strip()[:110]}")
    print(f"TOTAL {hits} candidate sites; HOT-file EVERY-STEP candidates: {hot_hits}")
    print("NOTE: '?' = needs hand classification (cadence guards live in trainer.py).")
    return 1 if (args.gate and hot_hits) else 0


if __name__ == "__main__":
    sys.exit(main())

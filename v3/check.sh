#!/usr/bin/env bash
# v3 gate: the spec, the Lean lemmas, the reference tests, then kernel vs reference.
# CPU only. Any failure exits non-zero.
set -euo pipefail

V3="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$V3")"
OPENSPEC=(bunx --bun @fission-ai/openspec)

echo "==> 1/4 openspec validate (the spec is the source)"
cd "$ROOT"
OPENSPEC_TELEMETRY=0 "${OPENSPEC[@]}" validate --all --strict --no-interactive

echo "==> 2/4 lean build"
cd "$V3/lean"
lake build

echo "==> 3/4 reference tests"
cd "$ROOT"
python3 -m unittest discover -s v3/reference/tests -t v3 -v

echo "==> 4/4 kernel vs reference"
python3 v3/compare/run.py all

echo "==> v3 gate: PASS"

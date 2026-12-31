#!/usr/bin/env python3
"""Dtype census + ban-gate checker for the dormouse train engine.

Stdlib only, CPU only, reads source text (never imports the engine).

Hierarchy being enforced (owner, 2026-12-12, final):
  FP4 default for bulk storage; INT8/FP8 secondary; BF16 rare ledgered
  exception; FP32 storage banned except <=1e6-element scalar ledger and
  in-kernel registers (tl.float32 tiles); FP16 banned outright.

Counts code lines only: a regex hit on a line that carries no code token
(comment-only or inside a docstring/string) is classified non-code and is
reported separately, because the CI gate must not force comment rewrites
for words like "bf16" in prose -- except that the gate patterns below are
deliberately code-shaped (torch.bfloat16, .float(), ...) so prose rarely hits.

Hot = executed per optimizer step (model forward/backward, optim step
kernels, train/step|graph|gradclip|paramtail*|ema) or persistent per-step
storage. Cold = config load/validate, checkpoint/resume, eval, decode,
data, posttrain. The classification is a module rule, stated here so the
report's hot/cold split is reproducible from this file alone.

Usage:
  python tools/dtype_audit.py                 # census of engine src
  python tools/dtype_audit.py --scope tools   # also/only tools/ (not banned)
  python tools/dtype_audit.py --json          # machine-readable
  python tools/dtype_audit.py --gate [--allowlist research/NO-BF16.allowlist]
      exit 1 if any banned hit is outside the allowlist (file:line per line)
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: (class, regex). FP32_REGISTER is counted, never banned: tl.float32 tiles
#: are in-kernel accumulation registers, which the owner rule allows.
PATTERNS: dict[str, re.Pattern[str]] = {
    "fp32_storage": re.compile(r"torch\.float32|\.float\s*\(|dtype\s*=\s*torch\.float32"),
    "fp32_string": re.compile(r"""['"]fp32['"]"""),
    "fp32_register": re.compile(r"tl\.float32"),
    "fp16": re.compile(r"torch\.float16|\.half\s*\(|torch\.half\b|tl\.float16|['\"]fp16['\"]"),
    "bf16": re.compile(r"torch\.bfloat16|\.bfloat16\s*\(|tl\.bfloat16|['\"]bf16['\"]"),
    "autocast_bf16": re.compile(r"autocast\([^)]*bfloat16"),
}

#: Classes the gate bans outright (no allowlist possible except fp32 scalars,
#: which live in the allowlist as ledger entries with element counts).
BANNED_OUTRIGHT = ("fp16",)
BANNED_UNLESS_LEDGER = ("fp32_storage", "fp32_string", "bf16", "autocast_bf16")

HOT_FILES = {
    "train/step.py", "train/graph.py", "train/gradclip.py", "train/ema.py",
    "train/trainer.py", "train/paramtail.py", "train/paramtail_triton.py",
}
HOT_PREFIXES = ("model/", "optim/")
COLD_FILES = {
    "model/decode.py", "model/generate.py",
}


def code_lines(path: Path) -> set[int]:
    """Line numbers carrying at least one real code token."""
    src = path.read_bytes()
    lines: set[int] = set()
    try:
        for tok in tokenize.tokenize(io.BytesIO(src).readline):
            if tok.type in (
                tokenize.COMMENT, tokenize.STRING, tokenize.NL, tokenize.NEWLINE,
                tokenize.INDENT, tokenize.DEDENT, tokenize.ENCODING, tokenize.ENDMARKER,
            ):
                continue
            for n in range(tok.start[0], tok.end[0] + 1):
                lines.add(n)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return set(range(1, len(src.splitlines()) + 1))
    return lines


def classify(rel: str) -> str:
    if rel in COLD_FILES:
        return "cold"
    if rel in HOT_FILES or rel.startswith(HOT_PREFIXES):
        return "hot"
    return "cold"


def scan(scope_root: Path, base: Path) -> list[dict]:
    hits: list[dict] = []
    for path in sorted(scope_root.rglob("*.py")):
        rel = path.relative_to(base).as_posix()
        scope_rel = path.relative_to(scope_root).as_posix()
        lines = path.read_text(errors="ignore").splitlines()
        code = code_lines(path)
        for i, line in enumerate(lines, 1):
            for cls, pat in PATTERNS.items():
                if pat.search(line):
                    hits.append({
                        "file": rel, "line": i, "class": cls,
                        "code": i in code, "hotness": classify(scope_rel),
                        "text": line.strip()[:160],
                    })
    return hits


def allowlist(path: Path | None) -> set[tuple[str, int]]:
    out: set[tuple[str, int]] = set()
    if path is None or not path.exists():
        return out
    for raw in path.read_text().splitlines():
        m = re.match(r"\s*([\w./-]+):(\d+)\b", raw)
        if m:
            out.add((m.group(1), int(m.group(2))))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scope", choices=["engine", "tools", "tests", "all"], default="engine")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--gate", action="store_true", help="exit 1 on unallowlisted banned hits")
    ap.add_argument("--allowlist", type=Path, default=None)
    ap.add_argument("--root", type=Path, default=ROOT)
    args = ap.parse_args()

    scopes = {
        "engine": args.root / "src" / "dormouse_train",
        "tools": args.root / "tools",
        "tests": args.root / "tests",
    }
    todo = scopes.values() if args.scope == "all" else [scopes[args.scope]]
    hits: list[dict] = []
    for s in todo:
        hits += scan(s, args.root)

    code_hits = [h for h in hits if h["code"]]
    by_class: dict[str, int] = {}
    by_file: dict[str, int] = {}
    for h in code_hits:
        by_class[h["class"]] = by_class.get(h["class"], 0) + 1
        by_file[h["file"]] = by_file.get(h["file"], 0) + 1
    hot = sum(1 for h in code_hits if h["hotness"] == "hot")
    cold = len(code_hits) - hot

    if args.json:
        print(json.dumps({"by_class": by_class, "by_file": by_file,
                          "hot_code": hot, "cold_code": cold, "hits": hits}, indent=1))
        return 0

    print(f"code hits: {len(code_hits)} (hot {hot} / cold {cold}); "
          f"non-code hits: {len(hits) - len(code_hits)}")
    for cls in PATTERNS:
        print(f"  {cls:16s} {by_class.get(cls, 0)}")
    print("per file (code hits):")
    for f, n in sorted(by_file.items(), key=lambda kv: -kv[1]):
        print(f"  {n:3d}  {f}")

    if args.gate:
        allowed = allowlist(args.allowlist)
        bad = [h for h in code_hits
               if h["class"] in BANNED_OUTRIGHT + BANNED_UNLESS_LEDGER
               and h["class"] != "fp32_register"
               and (h["file"], h["line"]) not in allowed]
        for h in bad:
            print(f"BAN {h['class']:16s} {h['file']}:{h['line']}: {h['text']}")
        print(f"gate: {len(bad)} unallowlisted banned hits")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())

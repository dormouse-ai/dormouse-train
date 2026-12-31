#!/usr/bin/env python3
"""Dumb old-vs-new structural compare harness (no training, no import of engines).

Reads two repo roots as plain trees and emits one JSON + one Markdown table.
Old side should be a COMMITTED snapshot (git archive export), never a dirty
working tree, so the numbers are reproducible. Bench and checkpoint rows are
NOT_RUN by default; optional --bench-json / --ckpt-json evidence inputs
(see SWAP GATE below) fill them, and missing/invalid evidence leaves them
NOT_RUN with a reason -- never a fabricated PASS.

Run (from train repo root, package installed or not -- stdlib only):
    python tools/compare_engines.py --old-root /tmp/compare-old-<sha> \\
        --new-root /home/sehaxe/dormouse2/wt-v3 --out runs/compare/<ts>
    python -m tools.compare_engines --old-root ... --new-root ... --out ...   # same file

Counters (identical both sides, deliberately dumb):
  LOC        code lines = lines that are neither blank nor pure-comment
             (stripped line empty or starting with '#'); docstring lines count.
             raw_lines (splitlines count) is also reported.
  Sync census  regex occurrence counts over the whole file text (comments and
             strings included -- dumb on purpose, same both sides):
               float(                r"\\bfloat\\s*\\("
               .item()               r"\\.item\\s*\\("
               torch.cuda.synchronize r"torch\\.cuda\\.synchronize"
               .to("cpu")            r"\\.to\\(\\s*['\\\"]cpu['\\\"]"
  Dtype      per-root invocation of that root's tools/dtype_audit.py --json
             (fallback: sibling dtype_audit.py next to this file) with
             --root <root>; headline by_class code-hit counts are embedded.
  Tests      existence + static `def test_` count of the targeted test file.
             No suite is run by this harness; last-known pass counts are NOT
             claimed (null) unless recorded in docs by a human.

Verdict per pair (single defining metric, no composite):
  file missing either side -> ABSENT (defining: file existence)
  else compare sync_total (defining metric): lower/new-better, higher/new-worse,
  equal -> EQUAL.  LOC delta is reported but never drives the verdict.
Bench metrics (tok/s, step ms, peak VRAM, BPB@fixed-steps) are NOT_RUN
unless supplied via --bench-json (schema in load_bench_json); see
BENCH_CONTRACT for how the supplying runner must measure them.

SWAP GATE (owner delivery model 2026-12-13: old frozen oracle, main swapped
in one go only when new beats old on EVERY required row):
  required rows must ALL pass or the decision is NOT-READY (never ready on
  structural rows alone; any bench NOT_RUN/ABSENT blocks it):
    pair present (both sides), per-pair sync new<=old, dtype no-worse
    (fp32_storage and bf16 headline counts new<=old -- dtype_audit counts
    are the elems proxy), tests green new>=old per paired file when counts
    are supplied via --green-counts (harness never runs suites; otherwise
    NOT_RUN),
    checkpoint round-trip in new runtime (filled only by --ckpt-json:
    result PASS, side new, all evidence paths exist; otherwise NOT_RUN),
    all 4 bench rows (filled only by --bench-json, presence-only: both
    sides OK = valid numeric + existing evidence; values never compared).
    Cross-compat (old ckpt loads in new runtime) is a
    SEPARATE non-required row; see CHECKPOINT_CROSS_COMPAT_RECOMMENDATION.
  whole-src LOC total is REPORTED, non-blocking per user directive
  2026-12-13: sum of measure().code_loc over ALL src/dormouse_train/**/*.py
  per side, with file counts and delta printed; paired-total and per-pair
  LOC are informational because the registry subset is not a size measure
  -- quant/lowbit resolves to one 32-line file while the real module is
  ~2031 lines.
  Shared-sibling pairs (registry flag shared_sibling, e.g. journal(core)):
  core is a separate frozen-API repo shared by both engines, so comparing
  its presence/sync across train snapshots is a category error. Their
  present/loc_delta/sync rows are emitted as N/A-SHARED, required=false and
  never counted as PASS, with evidence: core source path used both sides,
  core repo commit/tag, test_journal green counts. Only the pair's test
  suite is compared (tests_green stays required).
Oracle freeze: --old-ref (default f9c22f5) names the frozen old commit. When
--old-root is omitted the harness git-archives that ref from --old-repo
(default: this repo) into /tmp/compare-old-<ref> and reads only that snapshot;
the dirty working tree is never read as old.

Evidence inputs (optional; defaults preserve the historical NOT_RUN rows):
  --bench-json <path.json>  {"old": {tok_s, step_ms, peak_gib, bpb,
    evidence:[paths]}, "new": {...same}}. Per metric, a side is OK iff the
    value is present and numeric (tok_s/step_ms >0, peak_gib/bpb >=0,
    finite, non-bool) and evidence is a non-empty list whose paths all
    exist. The gate rule is unchanged and presence-only: PASS iff both
    sides OK; new-vs-old values are NOT compared (no new>=old rule).
  --ckpt-json <path.json>  {"result": "PASS"|"FAIL", "evidence": [...],
    "side": "new"}. checkpoint_roundtrip_new PASS iff result==PASS,
    side==new, and every evidence path exists (os.path.exists). Choice:
    a PASS claim with a missing evidence file is NOT_RUN with detail
    "evidence missing: ..." (unverifiable claim = not run, not FAIL).
    result==FAIL is reported FAIL. Unknown keys are ignored.
"""

from __future__ import annotations

import argparse
import difflib
import io
import json
import math
import os
import re
import subprocess
import sys
import tarfile
from datetime import UTC, datetime
from pathlib import Path

SYNC_PATTERNS: dict[str, str] = {
    "float(": r"\bfloat\s*\(",
    ".item()": r"\.item\s*\(",
    "torch.cuda.synchronize": r"torch\.cuda\.synchronize",
    '.to("cpu")': r"\.to\(\s*['\"]cpu['\"]",
}
SYNC_RE = {k: re.compile(v) for k, v in SYNC_PATTERNS.items()}

#: (name, old candidates, new candidates, old/new test rel) -- new candidates are
#: ordered guesses: clean-slate v3/ locations first, then the src/ path committed
#: in the new root (which may be inherited old code; new_origin labels which hit).
REGISTRY: list[dict] = [
    {
        "name": "step",
        "old": ["src/dormouse_train/train/step.py"],
        "new": ["v3/engine/step.py", "v3/step.py", "src/dormouse_train/train/step.py"],
        "test": "tests/test_step.py",
    },
    {
        "name": "graph",
        "old": ["src/dormouse_train/train/graph.py"],
        "new": ["v3/engine/graph.py", "v3/graph.py", "src/dormouse_train/train/graph.py"],
        "test": "tests/test_graph.py",
    },
    {
        "name": "trainer",
        "old": ["src/dormouse_train/train/trainer.py"],
        "new": ["v3/engine/trainer.py", "v3/trainer.py", "src/dormouse_train/train/trainer.py"],
        "test": "tests/test_trainer.py",
    },
    {
        "name": "eightbit",
        "old": ["src/dormouse_train/optim/eightbit.py"],
        "new": [
            "v3/engine/eightbit.py",
            "v3/kernel/eightbit.py",
            "src/dormouse_train/optim/eightbit.py",
        ],
        "test": "tests/test_eightbit.py",
    },
    {
        "name": "gradclip",
        "old": ["src/dormouse_train/train/gradclip.py"],
        "new": ["v3/engine/gradclip.py", "v3/gradclip.py", "src/dormouse_train/train/gradclip.py"],
        "test": "tests/test_gradclip.py",
    },
    {
        "name": "kda",
        "old": ["src/dormouse_train/model/kda.py"],
        "new": [
            "v3/engine/kda.py",
            "v3/kernel/kda.py",
            "v3/reference/kda.py",
            "src/dormouse_train/model/kda.py",
        ],
        "test": "tests/test_kda.py",
    },
    {
        "name": "quant/lowbit",
        "old": ["src/dormouse_train/model/quant.py"],
        "new": [
            "v3/kernel/ternary.py",
            "v3/engine/quant.py",
            "v3/kernel/quant.py",
            "src/dormouse_train/model/quant.py",
        ],
        "test": "tests/test_quant.py",
    },
    {
        "name": "checkpoint",
        "old": ["src/dormouse_train/train/checkpoint.py"],
        "new": [
            "v3/engine/checkpoint.py",
            "v3/checkpoint.py",
            "src/dormouse_train/train/checkpoint.py",
        ],
        "test": "tests/test_checkpoint.py",
    },
    {
        "name": "journal(core)",
        "old": ["src/dormouse_core/journal.py", "../core/src/dormouse_core/journal.py"],
        "new": [
            "v3/engine/journal.py",
            "src/dormouse_core/journal.py",
            "../core/src/dormouse_core/journal.py",
        ],
        "test": "tests/test_journal_kinds.py",
        "shared_sibling": True,
    },
    {
        "name": "config",
        "old": ["src/dormouse_train/config.py"],
        "new": ["v3/engine/config.py", "v3/config.py", "src/dormouse_train/config.py"],
        "test": "tests/test_config.py",
    },
]

DEFAULT_OLD_REF = "f9c22f5"
CHECKPOINT_CROSS_COMPAT_RECOMMENDATION = (
    "NOT required for swap: require new-checkpoint round-trip in the new "
    "runtime (save, load, reproduce loss); treat old-ckpt-loads-in-new as a "
    "separate labelled row, required only if swap must resume old runs "
    "in-place -- otherwise ship a converter or archive old checkpoints."
)
BENCH_METRICS = ["tok/s", "step ms", "peak VRAM", "BPB@fixed-steps"]
BENCH_CONTRACT = [
    "Old-side invocation shape (tools/phase1_bench.py:63-82): "
    "`python tools/phase1_bench.py --config configs/train138m.toml --device cuda:1 "
    "--steps 200 --out <dir>`; drives Trainer(config, steps=N, device).run(), then "
    "train.rate() over <out>/run.jsonl.",
    "New runner CLI must accept the equivalent: `train --config <toml> --steps N "
    "--device <dev> --out <dir>` (same config file both sides, seed fixed in config).",
    "Journal: <out>/run.jsonl, one JSON row per step with kind='step' and fields "
    "tokens, step_s, tok_s -- the exact fields train/rate.py:26-34 sums/medians.",
    "tok/s := rate(rows)['run'] (total tokens / total step_s); step ms := "
    "1000 * total step_s / steps, from the same rows.",
    "Peak VRAM: runner must expose torch.cuda.max_memory_allocated() (MiB) at end "
    "of run (journaled event or stdout line naming it); NOT_RUN until it does.",
    "BPB@fixed-steps: runner/eval must emit a named eval/bpb journal event on a "
    "fixed window after exactly N steps; field name is the runner's to state in docs.",
    "Guard parity: like phase1_bench.py (FOREIGN_LIMIT_MIB=2048), refuse or mark "
    "NOT MEASURED when foreign processes hold >2 GiB on the pinned device.",
]

BENCH_FIELD: dict[str, str] = {
    "tok/s": "tok_s",
    "step ms": "step_ms",
    "peak VRAM": "peak_gib",
    "BPB@fixed-steps": "bpb",
}


def _evidence_check(evidence) -> tuple[bool, str]:
    """Evidence must be a non-empty list of paths existing on disk.

    Missing-evidence choice (bench and checkpoint PASS claims): NOT_RUN
    with detail "evidence missing: ...", not FAIL/PASS -- an unverifiable
    claim counts as not run, never as passed.
    """
    if not isinstance(evidence, list) or not evidence:
        return False, "evidence missing: need non-empty evidence list"
    if not all(isinstance(p, str) and p for p in evidence):
        return False, "evidence missing: evidence entries must be non-empty strings"
    missing = [p for p in evidence if not os.path.exists(p)]
    if missing:
        return False, f"evidence missing: {', '.join(missing)}"
    return True, ""


def _load_json_object(path: Path) -> tuple[dict | None, str | None]:
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"invalid/unreadable JSON ({exc})"
    if not isinstance(data, dict):
        return None, "top-level must be a JSON object"
    return data, None


def load_bench_json(path: Path | None) -> tuple[dict | None, str | None]:
    """Load --bench-json; per-side/metric validation is in build_bench_rows.

    Schema: {"old": {"tok_s":..,"step_ms":..,"peak_gib":..,"bpb":..,
    "evidence":[paths]}, "new": {...same}}. Unknown keys ignored.
    """
    if path is None:
        return None, None
    data, err = _load_json_object(path)
    if err:
        return None, f"--bench-json {path}: {err}"
    return data, None


def _bench_value(side_data, metric: str) -> tuple[float | int | None, str | None]:
    key = BENCH_FIELD[metric]
    if not isinstance(side_data, dict):
        return None, "side missing/invalid (need old/new object)"
    if key not in side_data:
        return None, f"missing key {key!r}"
    v = side_data[key]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return None, f"{key} not a finite number: {v!r}"
    if metric in ("tok/s", "step ms") and not v > 0:
        return None, f"{key} must be >0: {v!r}"
    if v < 0:
        return None, f"{key} must be >=0: {v!r}"
    return v, None


def build_bench_rows(
    bench_data: dict | None, bench_error: str | None, bench_path: Path | None
) -> list[dict]:
    """Evidence-driven bench rows preserving the gate's presence-only rule.

    Existing gate criterion (unchanged): PASS iff both sides' status is OK.
    OK here means a valid numeric value (tok_s/step_ms >0; peak_gib/bpb
    >=0; finite, non-bool) plus a non-empty evidence list whose paths all
    exist. Values are never compared new-vs-old (no new>=old rule).
    """
    rows: list[dict] = []
    for metric in BENCH_METRICS:
        row = {
            "metric": metric,
            "old_status": "NOT_RUN",
            "new_status": "NOT_RUN",
            "old_value": None,
            "new_value": None,
            "verdict": "NOT_RUN",
        }
        if bench_path is None:
            rows.append(row)
            continue
        if bench_error or bench_data is None:
            row["detail"] = bench_error or f"--bench-json {bench_path}: invalid"
            rows.append(row)
            continue
        reasons: list[str] = []
        for side in ("old", "new"):
            side_data = bench_data.get(side)
            value, err = _bench_value(side_data, metric)
            if err:
                reasons.append(f"{side}: {err}")
            ev_ok, ev_err = _evidence_check(
                side_data.get("evidence") if isinstance(side_data, dict) else None
            )
            if not ev_ok:
                reasons.append(f"{side}: {ev_err}")
            if value is not None and ev_ok:
                row[f"{side}_status"] = "OK"
                row[f"{side}_value"] = value
        if row["old_status"] == "OK" and row["new_status"] == "OK":
            row["verdict"] = "PASS"
            row["detail"] = (
                "both sides OK (presence-only; values not compared): "
                f"old={row['old_value']} new={row['new_value']}; "
                f"--bench-json {bench_path}"
            )
        else:
            row["detail"] = "; ".join(reasons) or "bench evidence incomplete"
        rows.append(row)
    return rows


def load_ckpt_json(path: Path | None) -> dict:
    """Validate --ckpt-json {"result":"PASS"|"FAIL","evidence":[...],"side":"new"}.

    PASS iff result==PASS, side==new, and every evidence path exists.
    result==FAIL -> FAIL (a FAIL claim never fabricates PASS). A PASS
    claim with a missing evidence file is NOT_RUN ("evidence missing:
    ..."), not FAIL and never PASS. Unknown keys ignored. No input
    (None) -> the historical NOT_RUN row.
    """
    info = {
        "status": "NOT_RUN",
        "result": None,
        "evidence": None,
        "detail": "requires new runner: new ckpt loads in new runtime and reproduces loss",
    }
    if path is None:
        return info
    data, err = _load_json_object(path)
    if err:
        info["detail"] = f"--ckpt-json {path}: {err}"
        return info
    result, side = data.get("result"), data.get("side")
    evidence = data.get("evidence")
    info["result"] = result if result in ("PASS", "FAIL") else None
    info["evidence"] = evidence if isinstance(evidence, list) else None
    if result not in ("PASS", "FAIL"):
        info["detail"] = f"--ckpt-json {path}: invalid, result must be PASS|FAIL, got {result!r}"
    elif side != "new":
        info["detail"] = f"--ckpt-json {path}: invalid, side must be 'new', got {side!r}"
    elif (
        not isinstance(evidence, list)
        or not evidence
        or not all(isinstance(p, str) and p for p in evidence)
    ):
        info["detail"] = "evidence missing: ckpt-json needs non-empty evidence list of paths"
    elif result == "FAIL":
        info["status"] = "FAIL"
        info["detail"] = (
            f"--ckpt-json {path}: checkpoint round-trip FAIL in new runtime, evidence={evidence}"
        )
    else:
        ev_ok, ev_err = _evidence_check(evidence)
        if not ev_ok:
            info["detail"] = ev_err
        else:
            info["status"] = "PASS"
            info["detail"] = (
                f"--ckpt-json {path}: checkpoint round-trip PASS "
                f"in new runtime, evidence={evidence}"
            )
    return info


def measure(path: Path) -> dict:
    text = path.read_text(errors="ignore")
    lines = text.splitlines()
    code_loc = sum(1 for ln in lines if ln.strip() and not ln.strip().startswith("#"))
    sync = {k: len(rx.findall(text)) for k, rx in SYNC_RE.items()}
    return {
        "raw_lines": len(lines),
        "code_loc": code_loc,
        "sync": sync,
        "sync_total": sum(sync.values()),
    }


def src_loc_total(root: Path) -> dict:
    """Whole-src size measure: every src/dormouse_train/**/*.py, code_loc summed.

    The registry pair subset is not a size measure: membership is hand-picked,
    most of the engine tree is excluded, and one pair can resolve to a tiny
    guess (quant/lowbit -> v3/kernel/ternary.py, 32 code LOC, while the real
    module is ~2031 lines). Uses the same measure() as every LOC number here.
    """
    files = sorted(p for p in (root / "src" / "dormouse_train").glob("**/*.py") if p.is_file())
    return {"code_loc": sum(measure(p)["code_loc"] for p in files), "files": len(files)}


def resolve(root: Path, candidates: list[str]) -> tuple[str | None, Path | None]:
    for rel in candidates:
        p = root / rel
        if p.is_file():
            return rel, p
    return None, None


def _repo_root_of(path: Path) -> Path:
    for parent in path.parents:
        if (parent / ".git").exists():
            return parent
    return path.parent


def _git_field(repo: Path, *args: str) -> tuple[str | None, str | None]:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=60, check=False
        )
    except OSError as exc:
        return None, str(exc)
    if out.returncode != 0:
        return None, (out.stderr.strip() or f"git exited {out.returncode}")
    return out.stdout.strip() or None, None


def resolve_shared(old_root: Path, new_root: Path, pair: dict) -> Path | None:
    """Resolve a sibling-shared module ONCE for both sides, never per snapshot.

    Only '../' candidates are workspace-relative guesses. The shared checkout
    sits next to the repos, so try the new root, old root, then this harness's
    repo root; first existing file wins.
    """
    rels = [c for c in dict.fromkeys([*pair["old"], *pair["new"]]) if c.startswith("..")]
    for base in (new_root, old_root, Path(__file__).resolve().parent.parent):
        for rel in rels:
            p = (base / rel).resolve()
            if p.is_file():
                return p
    return None


def shared_sibling_evidence(
    old_root: Path, new_root: Path, pair: dict, green_counts: dict | None
) -> dict:
    """Evidence for a pair living in a sibling repo shared by both engines.

    One shared checkout is resolved for both sides (so the same core source
    path is used old and new); commit/tag are read from the core repo itself;
    test green counts come from --green-counts like every other test row.
    """
    path = resolve_shared(old_root, new_root, pair)
    g = (green_counts or {}).get(pair["name"])
    green = (
        {"old": g.get("old"), "new": g.get("new")}
        if isinstance(g, dict)
        else {"old": None, "new": None}
    )
    ev = {
        "core_source_both_sides": None,
        "core_repo": None,
        "core_commit": None,
        "core_tag": None,
        "test_journal_green": green,
    }
    if path is None:
        ev["error"] = "shared sibling module not found next to new root, old root, or this repo"
        return ev
    repo = _repo_root_of(path)
    commit, commit_err = _git_field(repo, "rev-parse", "HEAD")
    tag, tag_err = _git_field(repo, "describe", "--tags", "--always")
    ev.update(
        {
            "core_source_both_sides": str(path),
            "core_repo": str(repo),
            "core_commit": commit,
            "core_tag": tag,
        }
    )
    if commit_err:
        ev["core_commit_error"] = commit_err
    if tag_err:
        ev["core_tag_error"] = tag_err
    return ev


def shared_detail(shared: dict) -> str:
    green = shared.get("test_journal_green") or {}
    detail = (
        "N/A-SHARED: core is a separate frozen-API repo shared by both "
        "engines (presence/sync across train snapshots is a category "
        "error; the test suite is compared): "
        f"core_source={shared.get('core_source_both_sides')} "
        f"core_repo={shared.get('core_repo')} "
        f"core_commit={shared.get('core_commit')} "
        f"core_tag={shared.get('core_tag')} "
        f"test_journal green old={green.get('old')} new={green.get('new')}"
    )
    if shared.get("error"):
        detail += f" error={shared['error']}"
    return detail


def test_info(root: Path, rel: str) -> dict:
    p = root / rel
    if not p.is_file():
        return {
            "path": rel,
            "exists": False,
            "test_fns_present": None,
            "last_known_pass_count": None,
            "source": "existence checked by harness; no suite run",
        }
    n = len(re.findall(r"^\s*def test_", p.read_text(errors="ignore"), re.M))
    return {
        "path": rel,
        "exists": True,
        "test_fns_present": n,
        "last_known_pass_count": None,
        "source": "static def test_ count; no suite run by harness",
    }


def dtype_census(root: Path) -> dict:
    sibling = Path(__file__).resolve().parent / "dtype_audit.py"
    script = root / "tools" / "dtype_audit.py"
    if not script.is_file():
        script = sibling
    if not script.is_file():
        return {
            "status": "NOT AVAILABLE",
            "reason": "no tools/dtype_audit.py under root and no sibling audit script",
        }
    try:
        out = subprocess.run(
            [sys.executable, str(script), "--root", str(root), "--json"],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        data = json.loads(out.stdout)
    except (subprocess.TimeoutExpired, json.JSONDecodeError, OSError) as exc:
        return {"status": "NOT AVAILABLE", "reason": f"dtype_audit invocation failed: {exc}"}
    by = data.get("by_class", {})
    code_hits = [
        {"file": h["file"], "line": h["line"], "class": h["class"]}
        for h in data.get("hits", [])
        if h.get("code") and h.get("class") in DTYPE_GATE_CLASSES
    ]
    scope_missing = not (root / "src" / "dormouse_train").is_dir()
    return {
        "status": "OK",
        "script": str(script),
        "by_class_code_hits": by,
        "code_hits": code_hits,
        "fp32_storage": by.get("fp32_storage", 0),
        "bf16": by.get("bf16", 0),
        "violations_fp16_banned_outright": by.get("fp16", 0),
        "banned_unless_ledger_total": sum(
            by.get(c, 0) for c in ("fp32_storage", "fp32_string", "bf16", "autocast_bf16")
        ),
        "hot_code": data.get("hot_code"),
        "cold_code": data.get("cold_code"),
        "scope_note": (
            "empty scope: src/dormouse_train absent under root; "
            "untracked v3/ code is not covered by dtype_audit engine scope"
            if scope_missing
            else "scope: src/dormouse_train only (dtype_audit engine scope); "
            "untracked v3/ code not covered"
        ),
    }


#: Dtype classes the SWAP dtype row counts; the ledger must account for both.
DTYPE_GATE_CLASSES = ("fp32_storage", "bf16")

#: Classifications the amended dtype_no_worse rule understands.
LEDGER_CLASSES = (
    "moved",
    "non-storage",
    "accumulator",
    "negligible-scalar",
    "justified-storage",
    "needs-fix",
)
#: The ledger's own class letters (its Method section): i/ii/iii.
LEDGER_LETTERS = {"i": "moved", "ii": "justified-storage", "iii": "non-storage"}

LEDGER_ROW_RE = re.compile(r"^\|\s*`?([\w./-]+\.py):(\d+)`?\s*\|(.*)\|(.*)\|(.*)\|\s*$")
#: A justified-storage entry needs a named parity test or a numeric derivation.
LEDGER_TEST_RE = re.compile(r"\btest_\w+\.py(?::\d+)?")
LEDGER_NUMBER_RE = re.compile(
    r"\d+(?:\.\d+)?[eE][-+]?\d+"  # 1.2e-7
    r"|\d+(?:\.\d+)?\s*(?:x|X)\b"  # 29k x
    r"|\b\d+(?:\.\d+)?\s*%"  # 0.1 %
    r"|=\s*\d+(?:\.\d+)?"  # = 0.028
)


def _ledger_class(raw: str, text: str) -> str:
    """Map one ledger row to the amended rule's vocabulary.

    The ledger writes i/ii/iii (see its Method section) plus prose. Explicit
    words win over the letter: an "accumulation dtype" row is accumulator, a
    "negligible scalar" row is not treated as storage.
    """
    letter = raw.strip().strip("`*_ ").lower()
    low = text.lower()
    if "needs-fix" in low or "needs fix" in low:
        return "needs-fix"
    if letter in LEDGER_CLASSES:
        return letter
    base = LEDGER_LETTERS.get(letter)
    if base is None:
        return next((c for c in LEDGER_CLASSES if c in low), "needs-fix")
    if base == "moved":
        return "moved"
    if "negligible scalar" in low:
        return "negligible-scalar"
    if "accumulat" in low:
        return "accumulator"
    return base


def load_dtype_ledger(path: Path) -> dict:
    """Parse DTYPE-LEDGER.md into {(engine-rel file, line): entry} + lines.

    Unreadable/empty ledger returns entries={} and an error string; the SWAP
    row then fails with that reason instead of guessing.
    """
    out: dict = {"path": str(path), "entries": {}, "lines": [], "error": None}
    try:
        text = Path(path).read_text()
    except OSError as exc:
        out["error"] = f"{path}: {exc}"
        return out
    lines = text.splitlines()
    out["lines"] = lines
    for line in lines:
        m = LEDGER_ROW_RE.match(line)
        if not m:
            continue
        site, raw_line, hit, raw_class, evidence = m.groups()
        key = (site, int(raw_line))
        row_text = f"{hit} {evidence}".strip()
        cls = _ledger_class(raw_class, row_text)
        entry = out["entries"].get(key)
        if entry is None:
            out["entries"][key] = {"classification": cls, "text": row_text}
        else:
            entry["text"] += " " + row_text
            if entry["classification"] != "needs-fix" and cls == "needs-fix":
                entry["classification"] = cls
    if not out["entries"]:
        out["error"] = f"{path}: no `| file.py:line | hit | class | evidence |` rows parsed"
    return out


def _ledger_mentions(lines: list[str], site: str, line: int) -> str:
    """Prose about one site: its table row plus later bullets naming it again."""
    needles = (f"{site}:{line}", f"{Path(site).name}:{line}")
    chunks = []
    for idx, text in enumerate(lines):
        if not any(n in text for n in needles):
            continue
        chunk = [text]
        for nxt in lines[idx + 1 :]:
            stripped = nxt.strip()
            if not stripped or stripped.startswith(("- ", "#", "|")):
                break
            chunk.append(nxt)
        chunks.append(" ".join(chunk))
    return " ".join(chunks)


def dtype_extras(old_root: Path, new_root: Path, old: dict, new: dict) -> list[dict]:
    """New-side fp32/bf16 hits not exactly mapped from an old hit line.

    Same method the ledger documents: per-file difflib line mapping old->new;
    a hit is "extra" when its line is not the image of an old hit line. Files
    with no old counterpart are entirely extra.
    """
    prefix = "src/dormouse_train/"
    extras: list[dict] = []
    for dtype_class in DTYPE_GATE_CLASSES:
        old_hits: dict[str, set[int]] = {}
        new_hits: dict[str, set[int]] = {}
        for hit in old.get("code_hits", []):
            if hit["class"] == dtype_class:
                old_hits.setdefault(hit["file"], set()).add(hit["line"])
        for hit in new.get("code_hits", []):
            if hit["class"] == dtype_class:
                new_hits.setdefault(hit["file"], set()).add(hit["line"])
        for rel in sorted(old_hits.keys() | new_hits.keys()):
            old_path, new_path = old_root / rel, new_root / rel
            old_lines = (
                old_path.read_text(errors="ignore").splitlines() if old_path.is_file() else []
            )
            new_lines = (
                new_path.read_text(errors="ignore").splitlines() if new_path.is_file() else []
            )
            mapping: dict[int, int] = {}
            if old_lines and new_lines:
                matcher = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
                for a, b, size in matcher.get_matching_blocks():
                    for k in range(size):
                        mapping[a + k + 1] = b + k + 1
            mapped = {mapping[ln] for ln in old_hits.get(rel, set()) if ln in mapping}
            for ln in sorted(new_hits.get(rel, set()) - mapped):
                site = rel[len(prefix) :] if rel.startswith(prefix) else rel
                extras.append({"file": site, "line": ln, "class": dtype_class})
    return extras


def evaluate_dtype_ledger(ledger: dict, extras: list[dict]) -> dict:
    """Apply the amended dtype_no_worse rule to the current extra hits."""
    res: dict = {
        "path": ledger["path"],
        "status": "FAIL",
        "entries": len(ledger["entries"]),
        "extras": len(extras),
        "unlisted": [],
        "needs_fix": [],
        "unjustified": [],
        "reason": ledger["error"],
    }
    if ledger["error"]:
        return res
    for hit in extras:
        label = f"{hit['file']}:{hit['line']} ({hit['class']})"
        entry = ledger["entries"].get((hit["file"], hit["line"]))
        if entry is None:
            res["unlisted"].append(label)
        elif entry["classification"] == "needs-fix":
            res["needs_fix"].append(label)
        elif entry["classification"] == "justified-storage":
            text = entry["text"] + " " + _ledger_mentions(ledger["lines"], hit["file"], hit["line"])
            if not (LEDGER_TEST_RE.search(text) or LEDGER_NUMBER_RE.search(text)):
                res["unjustified"].append(label)
    if not (res["unlisted"] or res["needs_fix"] or res["unjustified"]):
        res["status"] = "PASS"
    return res


def origin_cat(matched_rel: str | None) -> str:
    if matched_rel is None:
        return "absent"
    if matched_rel.startswith("v3/"):
        return "v3"
    if matched_rel.startswith("../"):
        return "sibling"
    return "src"


def origin_of(matched_rel: str | None) -> str | None:
    cat = origin_cat(matched_rel)
    return {
        "absent": None,
        "v3": "v3/ clean-slate (untracked in wt-v3 at inventory)",
        "sibling": "sibling ../core checkout relative to root",
        "src": "src/ committed in root (may be inherited old code)",
    }[cat]


def resolve_ref(repo: Path, ref: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", f"{ref}^{{commit}}"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else None
    except OSError:
        return None


def export_old_snapshot(repo: Path, ref: str) -> Path:
    """git-archive `ref` from `repo` into /tmp/compare-old-<ref> (reused if present)."""
    dest = Path("/tmp") / f"compare-old-{re.sub(r'[^A-Za-z0-9._-]', '_', ref)}"
    if (dest / "src").is_dir():
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["git", "-C", str(repo), "archive", ref], capture_output=True, timeout=300, check=False
    )
    if proc.returncode != 0:
        raise SystemExit(
            f"git archive {ref} from {repo} failed: {proc.stderr.decode(errors='ignore')[:400]}"
        )
    with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as tf:
        try:
            tf.extractall(dest, filter="data")
        except TypeError:  # older Python without extraction filters
            tf.extractall(dest)
    return dest


def build_swap_gate(
    rows: list[dict],
    dtype: dict,
    bench_rows: list[dict],
    green_counts: dict | None,
    ckpt: dict | None = None,
    src_totals: dict | None = None,
) -> dict:
    gate: list[dict] = []

    def add(row, scope, required, old, new, status, detail="", evidence=None):
        entry = {
            "row": row,
            "scope": scope,
            "required": required,
            "old": old,
            "new": new,
            "status": status,
            "detail": detail,
        }
        if evidence is not None:
            entry["evidence"] = evidence
        gate.append(entry)

    paired = [r for r in rows if r["old"] and r["new"]]
    paired_loc_old = sum(r["old"]["code_loc"] for r in paired)
    paired_loc_new = sum(r["new"]["code_loc"] for r in paired)
    paired_sync_old = sum(r["old"]["sync_total"] for r in paired)
    paired_sync_new = sum(r["new"]["sync_total"] for r in paired)
    green_counts = green_counts or {}
    green_all = bool(paired) and all(
        isinstance(green_counts.get(r["name"]), dict)
        and isinstance(green_counts[r["name"]].get("old"), int)
        and isinstance(green_counts[r["name"]].get("new"), int)
        for r in paired
    )
    for r in rows:
        n = r["name"]
        shared = r.get("shared")
        if shared:
            detail = shared_detail(shared)
            add(
                f"present:{n}",
                f"pair:{n}",
                False,
                r["old"] is not None,
                r["new"] is not None,
                "N/A-SHARED",
                detail,
                evidence=shared,
            )
            add(
                f"loc_delta:{n}",
                f"pair:{n}",
                False,
                r["old"]["code_loc"] if r["old"] else None,
                r["new"]["code_loc"] if r["new"] else None,
                "N/A-SHARED",
                detail,
                evidence=shared,
            )
            add(
                f"sync:{n}",
                f"pair:{n}",
                False,
                r["old"]["sync_total"] if r["old"] else None,
                r["new"]["sync_total"] if r["new"] else None,
                "N/A-SHARED",
                detail,
                evidence=shared,
            )
        elif r["old"] and r["new"]:
            add(
                f"present:{n}",
                f"pair:{n}",
                True,
                True,
                True,
                "PASS",
                f"old={r['old_matched_rel']} new={r['new_matched_rel']}",
            )
            loc_s = (
                "PASS"
                if r["new"]["code_loc"] < r["old"]["code_loc"]
                else "EQUAL"
                if r["new"]["code_loc"] == r["old"]["code_loc"]
                else "FAIL"
            )
            add(
                f"loc_delta:{n}",
                f"pair:{n}",
                False,
                r["old"]["code_loc"],
                r["new"]["code_loc"],
                loc_s,
                "informational per-module; gate is paired total <0 "
                f"(delta_pct={r['loc_delta_pct']})",
            )
            add(
                f"sync:{n}",
                f"pair:{n}",
                True,
                r["old"]["sync_total"],
                r["new"]["sync_total"],
                "PASS" if r["new"]["sync_total"] <= r["old"]["sync_total"] else "FAIL",
                "sync_total new<=old",
            )
        else:
            add(
                f"present:{n}",
                f"pair:{n}",
                True,
                r["old"] is not None,
                r["new"] is not None,
                "ABSENT",
                f"old={r['old_matched_rel']} new={r['new_matched_rel']}",
            )
            add(
                f"loc_delta:{n}",
                f"pair:{n}",
                False,
                r["old"]["code_loc"] if r["old"] else None,
                r["new"]["code_loc"] if r["new"] else None,
                "ABSENT",
                "pair not found both sides",
            )
            add(
                f"sync:{n}",
                f"pair:{n}",
                True,
                r["old"]["sync_total"] if r["old"] else None,
                r["new"]["sync_total"] if r["new"] else None,
                "ABSENT",
                "pair not found both sides",
            )
        g = green_counts.get(n) if isinstance(green_counts.get(n), dict) else {}
        if isinstance(g.get("old"), int) and isinstance(g.get("new"), int):
            add(
                f"tests_green:{n}",
                f"pair:{n}",
                True,
                g["old"],
                g["new"],
                "PASS" if g["new"] >= g["old"] else "FAIL",
                "from --green-counts",
            )
        else:
            add(
                f"tests_green:{n}",
                f"pair:{n}",
                True,
                None,
                None,
                "NOT_RUN",
                "no green counts supplied (--green-counts); harness does not run suites",
            )
    src_old = (src_totals or {}).get("old") or {}
    src_new = (src_totals or {}).get("new") or {}
    so, sn = src_old.get("code_loc"), src_new.get("code_loc")
    src_delta = sn - so if so is not None and sn is not None else None
    if src_delta is None:
        src_detail = "whole-src code LOC: measurement missing on a side"
    else:
        pct = src_delta / so * 100.0 if so else 0.0
        src_detail = (
            f"whole-src code LOC over src/dormouse_train/**/*.py: old={so} "
            f"({src_old.get('files')} files) new={sn} ({src_new.get('files')} files) "
            f"delta={src_delta:+d} ({pct:+.1f}%)"
        )
    add(
        "loc_src_total",
        "total",
        False,
        so,
        sn,
        "REPORTED (non-blocking per user directive 2026-12-13)",
        src_detail,
    )
    add(
        "loc_total_paired",
        "total",
        False,
        paired_loc_old,
        paired_loc_new,
        "PASS" if paired_loc_new < paired_loc_old else "FAIL",
        f"informational (required=false), raw numbers kept: paired code LOC "
        f"(both-sides pairs only); pairs={len(paired)}; paired membership is not "
        "a size measure (quant/lowbit resolves to one 32-line file while the real "
        "module is ~2031 lines)",
    )
    add(
        "sync_total_paired",
        "total",
        True,
        paired_sync_old,
        paired_sync_new,
        "PASS" if paired_sync_new <= paired_sync_old else "FAIL",
        "paired sync_total new<=old",
    )
    do_, dn_ = dtype.get("old"), dtype.get("new")
    if do_ and dn_ and do_.get("status") == "OK" and dn_.get("status") == "OK":
        o_fp32, o_bf16 = do_["fp32_storage"], do_["bf16"]
        n_fp32, n_bf16 = dn_["fp32_storage"], dn_["bf16"]
        old_ok = n_fp32 <= o_fp32 and n_bf16 <= o_bf16
        old_rule = (
            f"old-rule {'PASS' if old_ok else 'FAIL'} "
            f"{n_fp32}{'<=' if n_fp32 <= o_fp32 else '>'}{o_fp32} / "
            f"{n_bf16}{'<=' if n_bf16 <= o_bf16 else '>'}{o_bf16}"
        )
        detail = (
            f"raw fp32_storage old={o_fp32} new={n_fp32}; "
            f"bf16 old={o_bf16} new={n_bf16}; {old_rule}"
        )
        ledger = dtype.get("ledger") or {}
        if old_ok:
            status = "PASS"
            detail += "; ledger not needed (counts already no-worse)"
        elif ledger.get("status") == "PASS":
            status = "PASS-LEDGERED"
            detail += (
                f"; ledger {ledger['path']}: {ledger['entries']} entries, "
                f"{ledger['extras']} extras all listed, 0 needs-fix, "
                "justified-storage justified"
            )
        else:
            status = "FAIL"
            reasons = []
            if ledger.get("reason"):
                reasons.append(f"ledger unparseable: {ledger['reason']}")
            for key in ("unlisted", "needs_fix", "unjustified"):
                found = ledger.get(key) or []
                if found:
                    shown = ", ".join(found[:20])
                    more = f" (+{len(found) - 20} more)" if len(found) > 20 else ""
                    reasons.append(f"{key.replace('_', '-')}: {shown}{more}")
            detail += "; " + ("; ".join(reasons) if reasons else "ledger check unavailable")
        add(
            "dtype_no_worse",
            "total",
            True,
            {"fp32_storage": o_fp32, "bf16": o_bf16},
            {"fp32_storage": n_fp32, "bf16": n_bf16},
            status,
            detail,
        )
    else:
        add(
            "dtype_no_worse",
            "total",
            True,
            None,
            None,
            "NOT_AVAILABLE",
            "dtype census NOT AVAILABLE on a side",
        )
    if green_all:
        go = sum(green_counts[r["name"]]["old"] for r in paired)
        gn = sum(green_counts[r["name"]]["new"] for r in paired)
        add(
            "tests_green_total",
            "total",
            True,
            go,
            gn,
            "PASS" if gn >= go else "FAIL",
            "sum over paired files from --green-counts",
        )
    else:
        add(
            "tests_green_total",
            "total",
            True,
            None,
            None,
            "NOT_RUN",
            "green counts incomplete/absent (--green-counts)",
        )
    if ckpt is None:
        add(
            "checkpoint_roundtrip_new",
            "engine",
            True,
            None,
            None,
            "NOT_RUN",
            "requires new runner: new ckpt loads in new runtime and reproduces loss",
        )
    else:
        add(
            "checkpoint_roundtrip_new",
            "engine",
            True,
            None,
            ckpt.get("result"),
            ckpt.get("status", "NOT_RUN"),
            ckpt.get("detail", ""),
        )
    add(
        "checkpoint_cross_compat_old_in_new",
        "engine",
        False,
        None,
        None,
        "NOT_RUN",
        CHECKPOINT_CROSS_COMPAT_RECOMMENDATION,
    )
    for b in bench_rows:
        add(
            f"bench:{b['metric']}",
            "engine",
            True,
            b["old_status"],
            b["new_status"],
            "PASS" if b["old_status"] == "OK" and b["new_status"] == "OK" else b["new_status"],
            b.get("detail") or "NOT_RUN/ABSENT blocks swap; never ready on structural rows alone",
        )
    passing = ("PASS", "PASS-LEDGERED")
    failing = [g["row"] for g in gate if g["required"] and g["status"] not in passing]
    return {
        "decision": "SWAP-READY" if not failing else "NOT-READY",
        "failing_rows": failing,
        "required_row_count": sum(1 for g in gate if g["required"]),
        "passed_required_count": sum(1 for g in gate if g["required"] and g["status"] in passing),
        "rows": gate,
        "rules": {
            "loc_src_total": "REPORTED, non-blocking per user directive "
            "2026-12-13 (required=false): new<old was the Phase-4 LOC target; "
            "the row still prints old/new code LOC, file counts and delta over "
            "ALL src/dormouse_train/**/*.py summed per side, but does not gate "
            "the swap",
            "loc_total_paired": "informational only (required=false): paired pairs "
            "only; the registry subset is not a size measure",
            "sync": "per-pair and paired-total new<=old",
            "dtype": "plain PASS iff fp32_storage and bf16 code-hit counts are "
            "new<=old; otherwise PASS-LEDGERED iff every extra fp32/bf16 new-side "
            "hit is in DTYPE-LEDGER.md with file:line + classification, none "
            "needs-fix, and every justified-storage entry has a named parity "
            "test or numeric derivation (criterion amended 2026-12-13; the old "
            "verdict is still printed in the row detail)",
            "tests": "per-pair and total green new>=old when runnable/supplied",
            "shared_sibling": "journal(core): core is a separate frozen-API repo "
            "shared by both engines; present/loc_delta/sync rows are N/A-SHARED "
            "(required=false, never PASS) with core source path used both sides, "
            "core repo commit/tag and test_journal green counts as evidence; "
            "only its test suite is compared",
            "checkpoint_roundtrip_new": "required; PASS only via --ckpt-json "
            "result=PASS side=new with all evidence paths existing "
            "(missing evidence => NOT_RUN); NOT_RUN without --ckpt-json",
            "checkpoint_cross_compat_old_in_new": CHECKPOINT_CROSS_COMPAT_RECOMMENDATION,
            "bench": "all 4 required; PASS iff both sides OK via --bench-json "
            "(presence-only: valid numeric + existing evidence, values not "
            "compared); NOT_RUN/ABSENT => NOT-READY",
        },
    }


def build(
    old_root: Path,
    new_root: Path,
    old_method: str,
    new_method: str,
    oracle: dict | None = None,
    green_counts: dict | None = None,
    skip_dtype: bool = False,
    bench_json: Path | None = None,
    ckpt_json: Path | None = None,
) -> dict:
    rows = []
    for pair in REGISTRY:
        old_rel, old_path = resolve(old_root, pair["old"])
        new_rel, new_path = resolve(new_root, pair["new"])
        old_m = measure(old_path) if old_path else None
        new_m = measure(new_path) if new_path else None
        delta = None
        if old_m and new_m and old_m["code_loc"]:
            delta = (new_m["code_loc"] - old_m["code_loc"]) / old_m["code_loc"] * 100.0
        if old_m is None or new_m is None:
            verdict, defining = "ABSENT", "file existence"
        elif new_m["sync_total"] < old_m["sync_total"]:
            verdict, defining = "NEW-BETTER", "sync_total"
        elif new_m["sync_total"] > old_m["sync_total"]:
            verdict, defining = "NEW-WORSE", "sync_total"
        else:
            verdict, defining = "EQUAL", "sync_total"
        rows.append(
            {
                "name": pair["name"],
                "old_candidates": pair["old"],
                "new_candidates": pair["new"],
                "old_matched_rel": old_rel,
                "new_matched_rel": new_rel,
                "new_origin": origin_of(new_rel),
                "old": old_m,
                "new": new_m,
                "loc_delta_pct": delta,
                "verdict": verdict,
                "defining_metric": defining,
                "tests": {
                    "old": test_info(old_root, pair["test"]),
                    "new": test_info(new_root, pair["test"]),
                },
            }
        )
        if pair.get("shared_sibling"):
            rows[-1]["shared"] = shared_sibling_evidence(old_root, new_root, pair, green_counts)

    def tot(key, side):
        return sum(r[side][key] for r in rows if r[side])

    if skip_dtype:
        dtype = {s: {"status": "NOT AVAILABLE", "reason": "--skip-dtype"} for s in ("old", "new")}
    else:
        dtype = {"old": dtype_census(old_root), "new": dtype_census(new_root)}
    if dtype["old"].get("status") == "OK" and dtype["new"].get("status") == "OK":
        extras = dtype_extras(old_root, new_root, dtype["old"], dtype["new"])
        dtype["extras"] = extras
        dtype["ledger"] = evaluate_dtype_ledger(
            load_dtype_ledger(new_root / "research" / "DTYPE-LEDGER.md"), extras
        )
    bench_data, bench_error = load_bench_json(bench_json)
    bench_rows = build_bench_rows(bench_data, bench_error, bench_json)
    ckpt_info = load_ckpt_json(ckpt_json)
    paired_rows = [r for r in rows if r["old"] and r["new"]]
    src_totals = {"old": src_loc_total(old_root), "new": src_loc_total(new_root)}
    swap_gate = build_swap_gate(rows, dtype, bench_rows, green_counts, ckpt_info, src_totals)
    if bench_json is None:
        bench_section = {
            "status": "NOT_RUN",
            "reason": "no new-side runner verified (see inventory in "
            "research/COMPARE-HARNESS.md); no metric claimed for a side not run",
            "rows": bench_rows,
            "not_run_count": len(BENCH_METRICS),
            "contract": BENCH_CONTRACT,
        }
    else:
        bench_passed = sum(1 for b in bench_rows if b["verdict"] == "PASS")
        bench_section = {
            "status": "OK"
            if bench_passed == len(BENCH_METRICS)
            else ("PARTIAL" if bench_passed else "NOT_RUN"),
            "reason": bench_error
            or (
                f"evidence via --bench-json {bench_json}: {bench_passed}/"
                f"{len(BENCH_METRICS)} bench rows PASS (presence-only: both "
                "sides OK; values not compared)"
            ),
            "rows": bench_rows,
            "not_run_count": len(BENCH_METRICS) - bench_passed,
            "contract": BENCH_CONTRACT,
            "source": str(bench_json),
        }
    return {
        "schema": 2,
        "generated_at": datetime.now(UTC).isoformat(),
        "old_root": str(old_root),
        "new_root": str(new_root),
        "old_method": old_method,
        "new_method": new_method,
        "oracle": oracle
        or {
            "old_ref": None,
            "old_ref_resolved": None,
            "old_repo": None,
            "frozen": False,
            "note": "no --old-ref freeze supplied",
        },
        "swap_gate": swap_gate,
        "counters": {
            "loc": "code lines: neither blank nor pure-comment (stripped startswith '#'); "
            "docstring lines count; raw_lines=splitlines count also reported",
            "sync_patterns": SYNC_PATTERNS,
            "sync_note": "regex occurrence counts over whole file text (comments/strings "
            "included), identical patterns both sides",
            "dtype": "tools/dtype_audit.py --root <root> --json per side; by_class are "
            "code-hit counts, not element counts",
        },
        "registry": rows,
        "totals": {
            "pairs": len(rows),
            "old_pairs_found": sum(1 for r in rows if r["old"]),
            "new_pairs_found": sum(1 for r in rows if r["new"]),
            "new_pairs_absent": sum(1 for r in rows if not r["new"]),
            "old_code_loc_found": tot("code_loc", "old"),
            "new_code_loc_found": tot("code_loc", "new"),
            "paired_pairs": len(paired_rows),
            "paired_code_loc_old": sum(r["old"]["code_loc"] for r in paired_rows),
            "paired_code_loc_new": sum(r["new"]["code_loc"] for r in paired_rows),
            "paired_sync_old": sum(r["old"]["sync_total"] for r in paired_rows),
            "paired_sync_new": sum(r["new"]["sync_total"] for r in paired_rows),
            "old_raw_lines_found": tot("raw_lines", "old"),
            "new_raw_lines_found": tot("raw_lines", "new"),
            "old_sync_total": tot("sync_total", "old"),
            "new_sync_total": tot("sync_total", "new"),
            "new_code_loc_by_origin": {
                c: sum(
                    r["new"]["code_loc"]
                    for r in rows
                    if r["new"] and origin_cat(r["new_matched_rel"]) == c
                )
                for c in ("v3", "src", "sibling")
            },
        },
        "dtype": dtype,
        "bench": bench_section,
    }


def fmt(v) -> str:
    return "-" if v is None else str(v)


def render_md(d: dict) -> str:
    t = d["totals"]
    L = [
        f"# Old vs new compare -- {d['generated_at']}",
        "",
        f"- old root: `{d['old_root']}` ({d['old_method']})",
        f"- new root: `{d['new_root']}` ({d['new_method']})",
        f"- pairs: {t['pairs']} | old found {t['old_pairs_found']} | "
        f"new found {t['new_pairs_found']} | new ABSENT {t['new_pairs_absent']}",
        f"- code LOC found: old {t['old_code_loc_found']} vs new {t['new_code_loc_found']} | "
        f"sync total: old {t['old_sync_total']} vs new {t['new_sync_total']}",
        f"- oracle (frozen old): ref={fmt(d.get('oracle', {}).get('old_ref'))} "
        f"resolved={fmt(d.get('oracle', {}).get('old_ref_resolved'))} "
        f"repo={fmt(d.get('oracle', {}).get('old_repo'))} "
        f"frozen={d.get('oracle', {}).get('frozen')}",
        f"- SWAP DECISION: {d['swap_gate']['decision']} "
        f"(required passed {d['swap_gate']['passed_required_count']}/"
        f"{d['swap_gate']['required_row_count']}; "
        f"failing: {', '.join(d['swap_gate']['failing_rows']) or 'none'})",
        "",
        "| pair | old file | new file (origin) | LOC old/new (delta %) | "
        "sync old/new | verdict (defining) | tests old/new (def test_ present) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in d["registry"]:
        o, n = r["old"], r["new"]
        loc = (
            f"{o['code_loc']}/{n['code_loc']} ({r['loc_delta_pct']:+.1f}%)"
            if o and n and r["loc_delta_pct"] is not None
            else f"{fmt(o['code_loc'] if o else None)}/{fmt(n['code_loc'] if n else None)}"
        )
        sync = f"{fmt(o['sync_total'] if o else None)}/{fmt(n['sync_total'] if n else None)}"
        L.append(
            f"| {r['name']} | {fmt(r['old_matched_rel'])} | "
            f"{fmt(r['new_matched_rel'])} ({fmt(r['new_origin'])}) | {loc} | {sync} | "
            f"{r['verdict']} ({r['defining_metric']}) | "
            f"{fmt(r['tests']['old']['test_fns_present'])}/"
            f"{fmt(r['tests']['new']['test_fns_present'])} |"
        )
    sg = d["swap_gate"]
    L += [
        "",
        f"## SWAP GATE: {sg['decision']}",
        "",
        "SWAP-READY only if every required row passes; NOT_RUN/ABSENT bench blocks it "
        "(never ready on structural rows alone).",
        "",
        "| gate row | required | old | new | status |",
        "|---|---|---|---|---|",
    ]
    for g in sg["rows"]:
        status = g["status"]
        if status == "PASS-LEDGERED":
            status += " (criterion amended 2026-12-13)"
        L.append(
            f"| {g['row']} | {'yes' if g['required'] else 'no'} | "
            f"{fmt(g['old'])} | {fmt(g['new'])} | {status} |"
        )
    L += ["", f"Failing required rows: {', '.join(sg['failing_rows']) or 'none'}"]
    for name in ("loc_src_total", "loc_total_paired"):
        row = next((g for g in sg["rows"] if g["row"] == name), None)
        if row and row.get("detail"):
            L.append(f"{name} detail: {row['detail']}")
    dtype_row = next((g for g in sg["rows"] if g["row"] == "dtype_no_worse"), None)
    if dtype_row and dtype_row.get("detail"):
        L += [f"dtype_no_worse detail: {dtype_row['detail']}"]
    shared_rows = [g for g in sg["rows"] if g["status"] == "N/A-SHARED"]
    if shared_rows:
        ev = shared_rows[0].get("evidence", {})
        green = ev.get("test_journal_green") or {}
        L += [
            "",
            "### Shared sibling (N/A-SHARED, not required, never PASS)",
            "",
            "core is a separate frozen-API repo shared by both engines; comparing "
            "its presence/sync across train snapshots is a category error, while "
            "its test suite is compared.",
            "",
            f"- rows: {', '.join(g['row'] for g in shared_rows)}",
            f"- core source (same path both sides): `{fmt(ev.get('core_source_both_sides'))}`",
            f"- core repo: `{fmt(ev.get('core_repo'))}` "
            f"commit `{fmt(ev.get('core_commit'))}` tag `{fmt(ev.get('core_tag'))}`",
            f"- test_journal green: old {fmt(green.get('old'))} / new {fmt(green.get('new'))}",
            "",
        ]
    L += [f"Cross-compat recommendation: {CHECKPOINT_CROSS_COMPAT_RECOMMENDATION}", ""]
    L += ["", "## Dtype census (tools/dtype_audit.py per root, code-hit counts)", ""]
    for side in ("old", "new"):
        x = d["dtype"][side]
        if x["status"] == "OK":
            L.append(
                f"- {side}: fp32_storage={x['fp32_storage']} bf16={x['bf16']} "
                f"fp16_violations={x['violations_fp16_banned_outright']} "
                f"banned_unless_ledger={x['banned_unless_ledger_total']} "
                f"hot={x['hot_code']} cold={x['cold_code']} -- {x['scope_note']}"
            )
        else:
            L.append(f"- {side}: NOT AVAILABLE ({x['reason']})")
    bench_all_not_run = all(
        b["old_status"] == "NOT_RUN" and b["new_status"] == "NOT_RUN" for b in d["bench"]["rows"]
    )
    L += [
        "",
        "## Bench rows (NOT RUN)" if bench_all_not_run else "## Bench rows",
        "",
        "| metric | old | new | verdict |",
        "|---|---|---|---|",
    ]
    for b in d["bench"]["rows"]:
        old_disp = fmt(b["old_value"]) if b["old_status"] == "OK" else b["old_status"]
        new_disp = fmt(b["new_value"]) if b["new_status"] == "OK" else b["new_status"]
        L.append(f"| {b['metric']} | {old_disp} | {new_disp} | {b['verdict']} |")
    L += ["", "New-side runner contract:"] + [f"- {c}" for c in BENCH_CONTRACT] + [""]
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--old-root",
        type=Path,
        default=None,
        help="committed snapshot root; omit to auto-export --old-ref "
        "via git archive into /tmp/compare-old-<ref>",
    )
    ap.add_argument(
        "--old-ref",
        default=DEFAULT_OLD_REF,
        help=f"frozen oracle commit (default {DEFAULT_OLD_REF})",
    )
    ap.add_argument(
        "--old-repo",
        type=Path,
        default=None,
        help="repo to archive --old-ref from (default: this harness's repo)",
    )
    ap.add_argument(
        "--green-counts",
        type=Path,
        default=None,
        help="JSON {pair:{old:int,new:int}} test green counts; harness never runs suites itself",
    )
    ap.add_argument(
        "--bench-json",
        type=Path,
        default=None,
        help='JSON {"old":{"tok_s":n,"step_ms":n,"peak_gib":n,"bpb":n,'
        '"evidence":[paths]},"new":{...}}; missing/invalid '
        "evidence leaves bench rows NOT_RUN (presence-only gate)",
    )
    ap.add_argument(
        "--ckpt-json",
        type=Path,
        default=None,
        help='JSON {"result":"PASS"|"FAIL","evidence":[paths],'
        '"side":"new"}; PASS requires existing evidence files',
    )
    ap.add_argument("--new-root", type=Path, required=True)
    ap.add_argument(
        "--out",
        type=Path,
        required=True,
        help="output base path; writes <out>.json and <out>.md "
        "(a trailing .json/.md suffix is stripped)",
    )
    ap.add_argument("--old-method", default=None)
    ap.add_argument("--new-method", default="caller-provided root, read-only")
    ap.add_argument("--skip-dtype", action="store_true")
    args = ap.parse_args(argv)
    old_repo = args.old_repo or Path(__file__).resolve().parent.parent
    resolved_ref = resolve_ref(old_repo, args.old_ref)
    if args.old_root is None:
        old_root = export_old_snapshot(old_repo, args.old_ref)
        frozen = True
        method = args.old_method or (
            f"frozen oracle: git archive {resolved_ref or args.old_ref} from "
            f"{old_repo} exported to {old_root} (committed tree only; "
            "dirty working tree never read)"
        )
    else:
        old_root = args.old_root
        frozen = False
        method = args.old_method or (
            f"caller-provided --old-root asserted to be a git-archive snapshot "
            f"of --old-ref {args.old_ref}; harness did not export it"
        )
    oracle = {
        "old_ref": args.old_ref,
        "old_ref_resolved": resolved_ref,
        "old_repo": str(old_repo),
        "frozen": frozen,
        "note": "oracle never drifts with dirty tree when frozen=True",
    }
    green_counts = None
    if args.green_counts:
        green_counts = json.loads(Path(args.green_counts).read_text())
    base = str(args.out)
    for suf in (".json", ".md"):
        if base.endswith(suf):
            base = base[: -len(suf)]
    data = build(
        old_root,
        args.new_root,
        method,
        args.new_method,
        oracle=oracle,
        green_counts=green_counts,
        skip_dtype=args.skip_dtype,
        bench_json=args.bench_json,
        ckpt_json=args.ckpt_json,
    )
    out_base = Path(base)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    out_base.with_suffix(".json").write_text(json.dumps(data, indent=1) + "\n")
    out_base.with_suffix(".md").write_text(render_md(data))
    print(
        f"wrote {out_base.with_suffix('.json')} and {out_base.with_suffix('.md')} "
        f"(pairs={data['totals']['pairs']} new_found={data['totals']['new_pairs_found']} "
        f"bench_NOT_RUN={data['bench']['not_run_count']} "
        f"SWAP={data['swap_gate']['decision']} "
        f"failing={len(data['swap_gate']['failing_rows'])})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

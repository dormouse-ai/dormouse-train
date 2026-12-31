# V3 M10 conveyor — optimizer audit (measurements + queue, no code edited)

Date: 2026-12-13. Scope: wt/v3-m10-conveyor conveyor package + tests only
(read-only audit; re-debuggers A/B running in parallel — no wt edits).
Inputs: M10-DEBUGGER-A/B.md, M10-FIX.md, implementer report (this session).

## Baseline rows (measured this audit)

| row | measured | claim check |
|---|---|---|
| wc LOC pkg | core.py 466 + manifest.py 274 + __main__.py 108 + __init__.py 33 = **881** | matches post-fix claim 881 ✓ |
| wc LOC tests | tests/test_conveyor.py **294** | matches ✓ |
| nonblank/noncomment approx (pkg) | 782 (docstring lines counted; blueprint counter differs — Debugger-B counted 758 pre-fix) | approx label only |
| dry-run wall (CLI, /tmp, threads≤2) | **1.74 s**, exit 0, 10/10 done, under loadavg 39.75–41.89 on 20 cores (label: heavily loaded, ~2× oversubscribed; protocol threshold load<60 met) | ECOSYSTEM acceptance <10 min: PASS with 300× margin |
| validate_run recompute | **0.007 s**, errors [], over 33,270 run bytes (stub outputs) | sha cost is a stream pass, see Q2 |
| shell greps pkg | `shell=True` 0, `os.system` 0, `systemctl` 0 | ✓ (subprocess: 7 hits, all argv-list: core.py:195 Popen, manifest.py:134 git argv) |
| network greps pkg | socket 0, urllib 0, requests 0, http.client 0 | ✓ |
| sync greps pkg | fsync 0, os.sync 0 (atomic_write = tmp+os.replace, no fsync) | see Q6 |

## Queue (ranked)

### Q1 — manifest schema trim: nothing deletable without spec amendment

Consumer grep (literal hits, package / tests; "write-only" = constructed in
core.py doc dict, never read by validator or tests, except presence checks):

| field group | pkg/test hits | reader? | class |
|---|---|---|---|
| schema_version, producer.config/tree/dirty/git_head | checked manifest.py:200-215 | yes (validate) | SPEC-REQUIRED keep (ECOSYSTEM.md:158-164) |
| producer.entry, producer.deps | 2/1, 2/1 | presence only (F2) | SPEC-REQUIRED keep (:161,165) |
| inputs/outputs rows (path/sha/bytes) | 5/3, 3/1 | yes, recomputed (:221-226) | SPEC-REQUIRED keep (:167,177) |
| gates[].result/evidence | 3/0, 5/0 | yes (:228-232) | SPEC-REQUIRED keep (:175-176) |
| gates[].name/threshold | 2/0 each | write-only (core.py:215,228) | SPEC-REQUIRED keep (:175) — human evidence text |
| data.mix_manifest_sha256 | 1/1 | write-only in pkg, asserted in tests | SPEC-REQUIRED keep (:168); real consumer = future tokenize stage |
| data.tokens/tokenizer_sha256/vocab/bytes_per_token(_from) | 1-2/0-1 | write-only stub zeros (core.py:414-418) | SPEC-REQUIRED keep (:169-170); G1-G9 manifest gates (ECOSYSTEM.md:196) are the future consumer — trim would break build+load gates |
| topology.device_class/world/caps | 1/0 each (core.py:422) | write-only | SPEC-REQUIRED keep (:173); caps probe is Wave2 dependency (Q4) |
| parent_manifests | 2/0 | write-only, **never verified** by validate_manifest | SPEC-REQUIRED keep (:174); queue: verify sha chain in validator (cost trivial) or accept audit-only |
| created_at | 2/0 | write-only | SPEC-REQUIRED keep (:178) |
| counters, seed | 6/1, 5/3 | yes (worker stdout parse core.py:396; worker argv) | SPEC-REQUIRED keep (:171-172) |

Verdict: every field is SPEC-REQUIRED by ECOSYSTEM 3.1 schema (:156-180);
zero fields are honestly DELETABLE now. Only spec amendment could trim
write-only groups, and each maps to a named future consumer (tokenize
G-gates, topology probe, gate evidence). Do not trim.

### Q2 — sha256 cost: already streaming; intrinsic pass only

`file_sha256` (manifest.py:49-54) streams 1 MiB chunks — never whole-file.
`tree_sha256` (:63-70) reads whole package .py files (881 lines total pkg,
negligible). Recompute cost at real scale = one sequential read+SHA pass per
output/input, unavoidable for tamper evidence (measured 0.007 s / 33 KB stub).
Queue: NONE for algorithm; only note validate_run re-hashes prev outputs as
next stage inputs (chain inputs, core.py:353) — O(2×bytes) total, inherent.

### Q3 — merged.jsonl (manifest.py:252-274)

Holds every journal row in memory (list) then one atomic write; stub = 20
rows (2/stage). Cost today negligible (inside 1.74 s dry-run). At real scale
(million-row journals) memory grows linearly — queue streaming write when
real stages land; duplicate-key set also grows. Not now (YAGNI at stub scale).

### Q4 — poll_fn default-none GPU wait: DEPENDENCY, not a deletion

`poll_fn=None` (core.py) + CLI never passes one → gpu1 stages proceed with no
window wait (Debugger-B MED, disclosed). Real implementation = ECOSYSTEM 3.3
watcher (~150 LOC: free-VRAM ≥ requirement, no foreign process >2 GiB,
per-device locks, loud refusal on timeout, ECOSYSTEM.md:233-240) — belongs to
Wave2 scalers. Dependency: queue behind GPU-window work; deleting the seam
now would force a rewrite later. Also registry `cpu|gpu1` only (core.py) vs
spec `cpu|gpu1|gpuN` (:232) — extends with the same Wave2 work.

### Q5 — LOC deletions toward 600 lower bound (881 → 600 needs −281)

Realistic deletions ranked by saving × risk:

1. `walls` dead dict (core.py:285,400 — written, never read): −2, zero risk. Only true dead code found.
2. core module docstring F1–F6 block (core.py:1-16): compress −8, loses audit trail (keep in research doc instead — already in M10-FIX.md).
3. `plan_text` + CLI `plan` subcommand (core.py:135-145 + __main__ branch): −19, drops FATE-list analog (status covers listing). Spec-adjacent, medium value.
4. `deadline_epoch` HH:MM/ISO branches (manifest.py:94-113, 20 lines): −14 if epoch/seconds-only accepted; breaks sup2 deadline spec — defer.
5. Re-export layers (`__all__` core.py + wrappers validate_run/merge_journals core.py:104-109 + __init__): −30 if callers/tests import from manifest directly; API-break risk, mechanical.
6. `worker_argv` (27 lines) / `_stages` subset (10): keep — argv discipline + FATE subsets are load-bearing semantics, not fat.

Honest total without spec/API breaks: ≈ −40 → ~840. Reaching 600 requires
dropping spec'd features (plan, deadline formats, re-export API) — ECOSYSTEM
budget itself is driver 600–900 + ~150 CLI + ~150 watcher, cut-back only
>1200 (ECOSYSTEM.md:262-266; Debugger-B:21). 881 pkg is inside the combined
envelope; do not chase 600 by amputating semantics.

### Q6 — atomic_write without fsync (LOW, durability)

`atomic_write` (manifest.py:156-160): tmp write + os.replace, no fsync of
file or directory. Power-loss could lose a just-committed marker/manifest
(ext4 delayed allocation) — resume would rerun a stage (safe direction).
Queue: fsync file before replace + fsync dir after, cost per marker trivial
(≤20/run in stub; per-shard in real stages).

## Stage registry simplification (trace, no action)

10-entry `STAGES` dataclass tuple (core.py) + `_stages` subset sort
(__main__.py:36-45, registry order preserved, unknown rejected) +
`worker_argv` builder shared by plan/run. Already minimal: one data table,
no per-stage code paths in the driver. Worker stub is one function for all
10 stages. Nothing to simplify without losing subset/gate semantics.

## Deferred protocol (if load ≥60 next audit)

Dry-run: `OMP_NUM_THREADS=2 … python -m dormouse_train.conveyor run --out
/tmp/<run>` (expect <10 min; measured 1.74 s at load ~40), then
`validate_run` timing via API. Else grep-only audit per guard.

## edit pass (2026-12-13, safe subset only, uncommitted on v3-m10-conveyor)

Implemented: Q6 fsync in `atomic_write` (manifest.py:156-180: file fsync
before replace + parent-dir fsync after) and Q5 item 1 dead `walls` dict
removal (core.py, −2). Diffstat: 3 files, +40/−3; package 899 LOC (≤900),
tests 313.

Fsync policy: RAISE OSError on any fsync failure, never swallowed —
justified in the docstring: markers/manifests are authoritative truth (F2),
so silent continuation after a failed fsync could record unpersisted state.
OSError instead of LoudError because the package is stdlib-only by design;
the sole derived-data caller (merged.jsonl) already suppresses OSError
explicitly in core. A failed file fsync leaves the previous destination
untouched; a failed dir fsync raises after rename committed (disk-derived
state remains truth, resume safe).

Mock test: `test_atomic_write_fsync_failure_raises_and_preserves`
(monkeypatched os.fsync raising OSError → atomic_write raises, original
file content intact) — passes on tmpfs along with the full suite.

Skipped (with reason): plan_text/CLI plan −19 (output asserted by
tests/test_conveyor.py `test_plan_and_dry_run_write_nothing`); core
docstring compression (loses in-code F1–F6 record for −8); deadline_epoch
format trim (deferred in audit, sup2 semantics); re-export layer removal
(API break); schema trims (none deletable, Q1); sha algorithm (Q2 already
streaming); merged.jsonl streaming (Q3 stub-negligible); poll_fn (Q4 Wave2).

Evidence: suite **15 passed** in 5.44s (14 prior + 1 fsync mock), threads≤2;
dry-run CLI in /tmp exit 0 10/10 done + status --config validate exit 0;
ruff check + format --check + mypy clean; greps shell=True/systemctl/network
in package: 0. No F1–F6 behaviour changed (fsync failure path is new-only).

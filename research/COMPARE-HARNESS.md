# Compare harness: old engine vs v3 rewrite

Dumb structural compare. No training, no engine imports, no composite score.
Every number is measured the same way on both sides or marked ABSENT / NOT_RUN.
First run: `runs/compare/2026-12-13-old-f9c22f5-vs-wt-v3.{json,md}`.

## Harness

- Path: `tools/compare_engines.py` (stdlib only, works as script and module).
- Actual module path from train repo root: `python -m tools.compare_engines`
  (repo-root `tools/` is a package; the canonical invocation below uses the
  script form, matching `tools/phase1_bench.py` / `tools/dtype_audit.py` style).
- Old side is the FROZEN oracle: `--old-ref` (default `f9c22f5`, resolves to
  `f9c22f567d15b569dae51d6777a52297c13ffbb0`). When `--old-root` is omitted the
  harness itself runs `git archive <old-ref>` from `--old-repo` (default: this
  repo) into `/tmp/compare-old-<ref>` (23M, reused if present) and reads only
  that snapshot, so the oracle never drifts with the dirty working tree.
  The train working tree at `f9c22f5` is dirty (dozens of modified `src/` and
  `tests/` files plus untracked configs/data); none of it is read as "old".
  Passing `--old-root` explicitly asserts (in output metadata, `frozen=false`)
  that the root is a git-archive snapshot of `--old-ref`; the harness did not
  export it in that case. Oracle ref/resolved/repo/frozen are recorded in
  JSON `oracle` and in the MD header.
- New side is `wt-v3` read-only. Nothing under wt-v3 was edited or moved.

wt-v3 inventory (2026-12-13, read-only):
- Branch `v3`, HEAD `2baf6a34aef781f5f96a0cd83dd689ca733a1425`
  ("research: the shipping stack is 9,806 lines..."). Committed `src/` is the
  inherited train tree at that HEAD: a trainer exists there, but it is not a
  distinct new-side runner (see bench rows).
- Untracked: `openspec/` (specs for rmsnorm, ternary, masked-softmax, KDA) and
  `v3/` — `v3/SPEC.md`, `v3/check.sh`, `v3/reference/` (rmsnorm, ternary +
  tests), `v3/kernel/` (rmsnorm, ternary), `v3/compare/` (spec, old_engine,
  run), `v3/lean/` (Lean proofs). No train/step/graph/trainer runner under
  `v3/` yet, so bench rows stay NOT_RUN.

## Registry (10 pairs)

New candidates are ordered guesses: clean-slate `v3/` locations first, then
the `src/` path committed in the new root. The matched path and its origin
(`v3/` clean-slate / `src/` committed-in-root / sibling `../core`) are recorded
per row, so an inherited file can never masquerade as new code. Missing
new-side file = row ABSENT, not an error.

| pair | old (committed f9c22f5 unless noted) | new guesses, in order |
|---|---|---|
| step | `src/dormouse_train/train/step.py` | `v3/engine/step.py`, `v3/step.py`, `src/dormouse_train/train/step.py` |
| graph | `src/dormouse_train/train/graph.py` | `v3/engine/graph.py`, `v3/graph.py`, `src/dormouse_train/train/graph.py` |
| trainer | `src/dormouse_train/train/trainer.py` | `v3/engine/trainer.py`, `v3/trainer.py`, `src/dormouse_train/train/trainer.py` |
| eightbit | `src/dormouse_train/optim/eightbit.py` | `v3/engine/eightbit.py`, `v3/kernel/eightbit.py`, `src/dormouse_train/optim/eightbit.py` |
| gradclip | `src/dormouse_train/train/gradclip.py` | `v3/engine/gradclip.py`, `v3/gradclip.py`, `src/dormouse_train/train/gradclip.py` |
| kda | `src/dormouse_train/model/kda.py` | `v3/engine/kda.py`, `v3/kernel/kda.py`, `v3/reference/kda.py`, `src/dormouse_train/model/kda.py` |
| quant/lowbit | `src/dormouse_train/model/quant.py` | `v3/kernel/ternary.py` (ternary-quant guess), `v3/engine/quant.py`, `v3/kernel/quant.py`, `src/dormouse_train/model/quant.py` |
| checkpoint | `src/dormouse_train/train/checkpoint.py` | `v3/engine/checkpoint.py`, `v3/checkpoint.py`, `src/dormouse_train/train/checkpoint.py` |
| journal(core) | `src/dormouse_core/journal.py`, else `../core/src/dormouse_core/journal.py` (core is a separate repo; ABSENT inside the train snapshot) | `v3/engine/journal.py`, `src/dormouse_core/journal.py`, `../core/src/dormouse_core/journal.py` |
| config | `src/dormouse_train/config.py` | `v3/engine/config.py`, `v3/config.py`, `src/dormouse_train/config.py` |

Known asymmetry, stated plainly: journal(core) resolves on the new side via
the sibling `../core` checkout (172 code LOC) but is ABSENT on the old side
inside `/tmp/compare-old-f9c22f5`, because core is not part of the train repo
archive. Its new-side LOC inflates the new total; the JSON breaks new LOC down
by origin (`v3` / `src` / `sibling`) so this is visible, not hidden.

## Counter definitions (identical both sides)

- LOC: code lines = lines neither blank nor pure-comment (stripped line empty
  or starting with `#`). Docstring lines count. `raw_lines` (splitlines count,
  the `wc -l` analogue) is reported alongside. Delta % = (new-old)/old*100.
- Sync census: regex occurrence counts over the whole file text (comments and
  strings included; dumb on purpose). Patterns:
  `float(` = `\bfloat\s*\(`; `.item()` = `\.item\s*\(`;
  `torch.cuda.synchronize` = `torch\.cuda\.synchronize`;
  `.to("cpu")` = `\.to\(\s*['"]cpu['"]`. `sync_total` sums the four.
- Dtype census: each root's `tools/dtype_audit.py --root <root> --json` is
  invoked (fallback: the sibling audit next to the harness) and its headline
  `by_class` code-hit counts are embedded: `fp32_storage`, `bf16`, and fp16
  (banned outright in that tool, reported here as violations). These are
  code-hit counts, not element counts. Scope is `src/dormouse_train` only;
  untracked `v3/` code is not covered. Missing audit script => NOT AVAILABLE
  with reason, never a guessed number.
- Tests: per-pair targeted test file existence plus static `def test_` count
  present in the file. No suite is run by the harness; last-known pass counts
  are recorded as null (source label in JSON). Do not read them as pass counts.
- Verdict per pair, one defining metric only: file missing either side =>
  ABSENT (file existence); else `sync_total` decides NEW-BETTER / NEW-WORSE /
  EQUAL. LOC delta is shown but never drives the verdict. No composite score.

## SWAP GATE (delivery model 2026-12-13)

Old engine is frozen as oracle; the rewrite lives on clean-slate v3; main is
swapped in one go only when new beats old on EVERY required row. The harness
emits a `swap_gate` section (JSON) and a `## SWAP GATE` table plus a final
decision line (JSON `swap_gate.decision`, MD header and section):
`SWAP-READY` only if every required row passes, else `NOT-READY` with the
failing required row names listed. No composite score.

Required rows:

- `present:<pair>` per pair: module found on BOTH sides (else ABSENT, fails).
- `sync:<pair>` per pair and `sync_total_paired`: sync census new <= old.
- `loc_src_total`: whole-src size, the sum of `measure().code_loc` over ALL
  `src/dormouse_train/**/*.py` on each side, new < old. This is the required
  LOC row (rationale below). Per-pair `loc_delta:<pair>` rows are emitted but
  informational (`required=false`).
- `loc_total_paired`: informational only (`required=false`), raw numbers
  kept: paired code LOC (pairs found on both sides only). The registry subset
  is not a size measure, so it no longer gates.
- `dtype_no_worse`: fp32_storage new <= old AND bf16 new <= old. Counts are
  dtype_audit headline code-hit counts, used as the elems proxy (that tool
  reports no element counts; swap in ledger elem counts if they appear).
  NOT AVAILABLE on either side => required row fails as NOT_AVAILABLE.
- `tests_green:<pair>` per pair and `tests_green_total`: new-side green >=
  old-side green for paired test files, when runnable. The harness never runs
  suites (parent spec); supply counts via `--green-counts <json>` shaped
  `{"step": {"old": 2, "new": 2}, ...}`. Without them these rows are NOT_RUN
  and block swap. Static `def test_` presence counts are NOT green counts.
- `checkpoint_roundtrip_new`: required; NOT_RUN by default, filled only by
  `--ckpt-json` evidence (see Evidence inputs below): new checkpoint loads
  in the new runtime and reproduces loss, attested by an external probe.
- Bench `tok/s`, `step ms`, `peak VRAM`, `BPB@fixed-steps`: all required,
  NOT_RUN by default, filled only by `--bench-json` evidence (below).
  While any bench row is NOT_RUN or ABSENT the decision is NOT-READY, never
  ready on structural rows alone.

Separate, non-required row `checkpoint_cross_compat_old_in_new` (old
checkpoint loads in new runtime): NOT_RUN, labelled, not required for swap.
Recommendation: do NOT require cross-compat at swap. Require the new-runtime
round-trip instead, and handle old checkpoints by an explicit converter or
by archiving them readable by the frozen oracle. Make cross-compat required
only if the swap must resume old runs in place, by an explicit owner decision
recorded here; the harness emits it as its own row either way.

### Evidence inputs: `--bench-json` and `--ckpt-json` (optional)

The harness never runs training, benches, or checkpoints itself. It only
consumes evidence files written by external probes/runners. With neither
input supplied, output is unchanged from the historical runs (all bench and
checkpoint rows NOT_RUN; `bench.status=NOT_RUN`, `not_run_count=4`).
Unknown keys in either JSON are ignored (synthetic fixtures may carry a
`_label: TEST-ONLY` field; that label is ignored by the harness and such
fixtures must never be used as swap evidence).

- `--bench-json <path.json>`: `{"old": {"tok_s": n, "step_ms": n,
  "peak_gib": n, "bpb": n, "evidence": [paths]}, "new": {...same}}`.
  Provenance (contract in the Bench rows section below): `tok_s` :=
  `rate(rows)["run"]`, `step_ms` := 1000 * sum(step_s) / steps
  (`rate.py:26-34`), `peak_gib` := peak allocated VRAM reported by the
  runner (`torch.cuda.max_memory_allocated()` MiB / 1024, e.g. the
  trainer's mem_mb/peak_gib fields), `bpb` := the eval/BPB journal event
  at fixed steps on a fixed window. Gate criterion is the pre-existing
  presence-only rule, preserved exactly: a bench row PASSes iff both
  sides' status is OK, where OK means a present, finite, non-bool number
  (`tok_s`/`step_ms` > 0, `peak_gib`/`bpb` >= 0) plus a non-empty evidence
  list whose paths all exist on disk. Values are NOT compared new-vs-old
  (no new>=old rule on speed, VRAM, or BPB); per-row values are recorded
  in `bench.rows[].old_value/new_value`. Missing/invalid/unreadable input
  leaves the affected row(s) NOT_RUN with the reason in the swap-gate row
  detail and `bench.rows[].detail` -- never a fabricated PASS, never a
  crash. A missing evidence file is NOT_RUN ("evidence missing: ..."),
  same choice as checkpoint below. `bench.status` becomes OK/PARTIAL/
  NOT_RUN and `not_run_count` counts non-PASS bench rows when supplied.
- `--ckpt-json <path.json>`: `{"result": "PASS"|"FAIL", "evidence": [paths],
  "side": "new"}`. `checkpoint_roundtrip_new` PASS iff result==PASS,
  side==new, and every evidence path exists (`os.path.exists`).
  result==FAIL is reported as a FAIL row. Choice for unverifiable PASS
  claims: a PASS with a missing evidence file (or missing/empty/invalid
  evidence list) is NOT_RUN with detail "evidence missing: ...", not
  FAIL and never PASS. Missing side/result, unreadable or non-object
  JSON likewise yields NOT_RUN with a reason. The harness cannot itself
  verify loss reproduction; it trusts only the probe's stated result
  plus existence of its evidence files.

Manual checkpoint probe spec (what a real `--ckpt-json` must attest;
no probe script ships in this harness): (1) save a checkpoint from the
new runtime at a stated step/config; (2) load it into a fresh new-runtime
process; (3) reproduce the loss on the probe's stated fixed eval window/
batch and compare against the pre-save loss within the probe's stated
tolerance; (4) write the evidence files (probe log/manifest naming
checkpoint, config, window, both losses, tolerance) and emit
`{"result": "PASS", "side": "new", "evidence": [<those paths"]}`. Only
then may `--ckpt-json` be passed for a swap decision.

Current verdict (structural-only rerun, vs wt-v3 @2baf6a3): NOT-READY,
19/39 required rows pass. Passing: paired LOC 3633 -> 3290 (<0),
dtype_no_worse (fp32_storage 122<=122, bf16 38<=39), 9 pair-present rows
and 8 pair-sync rows. Failing: sync:quant/lowbit, sync:journal(core) ABSENT,
sync_total_paired (39 -> 40), present:journal(core), all tests_green rows
(NOT_RUN, no counts supplied), checkpoint_roundtrip_new (NOT_RUN), all 4
bench rows (NOT_RUN). Output:
`runs/compare/2026-12-13-old-f9c22f5-vs-wt-v3-swap.{json,md}` (schema 2).

## Bench rows: NOT RUN (4)

tok/s, step ms, peak VRAM, BPB@fixed-steps are emitted with status NOT_RUN
for both sides. No number is claimed for a side that was not run. They stay
NOT_RUN until a distinct new-side runner exists (wt-v3 `src/` is committed
inherited code at `2baf6a3`; clean-slate `v3/` has no train runner yet).

Interface contract a new-side runner must satisfy to fill these rows,
derived from the existing old-side bench (`tools/phase1_bench.py:63-82`,
`src/dormouse_train/train/rate.py:26-34`):

- Invocation shape (old side): `python tools/phase1_bench.py --config
  configs/train138m.toml --device cuda:1 --steps 200 --out <dir>`; drives
  `Trainer(config, steps=N, device).run()`, then `train.rate()` over
  `<out>/run.jsonl`. It refuses (exit 2, "NOT MEASURED") when foreign
  processes hold >2 GiB on the pinned device (`FOREIGN_LIMIT_MIB=2048`).
- New runner must accept the equivalent CLI: `train --config <toml> --steps N
  --device <dev> --out <dir>`, same config file both sides, seed fixed in the
  config (identical for old and new runs being compared).
- Journal: `<out>/run.jsonl`, one JSON row per step with `kind="step"` and
  fields `tokens`, `step_s`, `tok_s` — exactly what `rate()` sums/medians.
  tok/s := `rate(rows)["run"]` (total tokens / total step_s); step ms :=
  1000 * total step_s / steps, from the same rows.
- Peak VRAM: runner must expose `torch.cuda.max_memory_allocated()` (MiB) at
  end of run, as a journaled event or a named stdout line.
- BPB@fixed-steps: runner/eval must emit a named eval/bpb journal event on a
  fixed window after exactly N steps; the runner states its field name in docs.
- Guard parity: refuse or mark NOT MEASURED when foreign processes hold
  >2 GiB on the pinned device, as phase1_bench does.

## First real run

```bash
cd /home/sehaxe/dormouse2/train
# Frozen oracle: harness git-archives --old-ref (default f9c22f5) itself into
# /tmp/compare-old-f9c22f5; the dirty working tree is never read as old.
# (Equivalent manual form: git archive f9c22f5 | tar -x -C /tmp/compare-old-f9c22f5)
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python3 tools/compare_engines.py \
  --old-ref f9c22f5 \
  --new-root /home/sehaxe/dormouse2/wt-v3 \
  --out runs/compare/<ts>
# writes runs/compare/<ts>.json and runs/compare/<ts>.md (schema 2, swap_gate)
```

When the v3 runner lands, point `--new-root` at its tree, fill the bench rows
under the contract above (separate measured runs, same config/seed/steps),
and only then replace NOT_RUN — never by inference from structural rows.

## First-run headline (2026-12-13, vs wt-v3 @2baf6a3)

- Pairs found: old 9/10 (journal ABSENT in train snapshot, see asymmetry
  above), new 10/10 of which 8 matched inherited `src/` files in wt-v3, 1
  matched clean-slate `v3/kernel/ternary.py` (quant/lowbit guess, 32 code
  LOC), 1 matched sibling core journal (172 code LOC).
- code LOC found: old 3633 vs new 3462 (by origin: v3 32, src 3258,
  sibling 172). Sync total: old 39 vs new 40. Per-pair verdicts are 8x EQUAL
  (sync_total), 1x NEW-WORSE (quant/lowbit vs ternary guess, sync 0/1), 1x
  ABSENT (journal, file existence). The near-identity of the src/ rows is
  expected: wt-v3 `src/` is the inherited tree near f9c22f5, so this run
  mostly proves the harness reads both roots correctly.
- Dtype (code hits, `src/dormouse_train` scope): old fp32_storage=122
  bf16=39 fp16 violations=11; new fp32_storage=122 bf16=38 fp16=11.
- Bench: 4 rows NOT_RUN / NOT_RUN. No training was run for this harness.
- SWAP GATE (amended run `...-vs-wt-v3-swap`): NOT-READY, 19/39 required rows
  pass. Structural passes (paired LOC <0, dtype no-worse) do not make it
  ready: bench x4, checkpoint round-trip, all tests_green, sync:quant/lowbit,
  present/sync:journal(core) ABSENT, and sync_total_paired all fail/block.

## SWAP bench evidence (2026-12-13, tools/swap_bench.py)

Runner: `tools/swap_bench.py` (new; orchestrator + per-side child, phase1_bench
protocol). Evidence: `runs/compare/swap-bench-evidence.json`; per-side logs,
journals and summaries under `runs/compare/swap-bench/` (`old.log`/`new.log`,
`old/run.jsonl`/`new/run.jsonl`, `old.json`/`new.json`, 300K total).

Protocol, identical both sides: each side's own `configs/train138m.toml`
(byte-identical across old snapshot, wt-v3 and main tree; seed 7, batch 1,
pack 4, seq 2048, 8192 tokens/step, `cuda_graph=true` production path driven
through the real `Trainer`), 20 warmup steps discarded then 200 measured
steps (220 total). `tok_s`/`step_ms` are medians over the measured window
(run-rate over the same window is recorded in the side summaries: old
14122.96 tok/s, new 14481.86 tok/s). `peak_gib` is the child's
`torch.cuda.max_memory_allocated()` after the run (journal peak_gib agrees
rounded). `bpb` is the trainer's held-out `kind=eval` event at the final
step (BPB@220; the production `eval_every=200` also fired an eval at step
200, recorded in the side summaries). Env per side: main train venv python,
`PYTHONPATH=<side>/src:<core>/src:<dormouse-kernels>/src`, cwd = side root,
CPU threads 4, `PYTHONDONTWRITEBYTECODE=1`. Physical device cuda:1 (RTX
5060 Ti) pinned with `CUDA_VISIBLE_DEVICES=1` and logical cuda:0: both
trainers capture graphs on the current device, so a bare cuda:1 fails in
Triton during capture (verified on the old side). Foreign processes held
0 MiB on cuda:1 at both side starts (limit 2048 MiB; the runner polls up to
900 s and never kills). Old side ran the frozen `/tmp/compare-old-f9c22f5`
snapshot; new side ran wt-v3 at HEAD `669b1f2` plus its pre-existing dirty
`model/block.py` + `train/steering.py` (untouched by the bench). Each side's
final checkpoint (1097.2 MiB) was sized, recorded and deleted.

| metric | old (f9c22f5) | new (wt-v3) |
|---|---|---|
| tok/s (median, measured 200) | 14403.9 | 14515.15 |
| step ms (median) | 568.75 | 564.4 |
| peak VRAM GiB | 3.036259174346924 | 3.069333553314209 |
| BPB@220 steps | 2.982236 | 2.926436 |

Wall: old 175.1 s orchestrator (168.9 s trainer), new 179.6 s (175.6 s).

Validation: `swap_bench` re-loads the evidence through this harness's own
`load_bench_json` + `build_bench_rows` (all 4 rows PASS, recorded under
`_meta.validation`), and the harness CLI with `--bench-json` reports
`bench_NOT_RUN=0`, bench status OK, all 4 bench rows PASS (CLI output kept
outside the repo at `/tmp/opencode/swap-validate/harness-check.{json,md}`).
SWAP decision stays NOT-READY on the non-bench rows (17 failing: tests_green,
checkpoint round-trip, sync rows); the 4 bench rows are closed.
Queued rerun (same commands, either side or both):
`train/.venv/bin/python tools/swap_bench.py --device cuda:1 --warmup 20
--measure 200 --poll-seconds 900 [--side old|new]` from the train repo root
(`--print-queued` in the runner prints the exact forms).

## SWAP final recount (2026-12-13, wt-v3 @2b11033)

New-side snapshot: wt-v3 HEAD `2b11033a381c2febdaa04734f968b41816fe4c04`
("v3 tests: restore config-defaults parametrized test (SWAP tests_green
config)") git-archived to
`/tmp/opencode/wt-v3-2b11033a381c2febdaa04734f968b41816fe4c04`. Tests are
committed, so the snapshot and the wt-v3 working tree hold the same test files;
the final validate CLI still reads the wt-v3 working tree (read-only), because
the untracked `v3/` tree is part of the registry's new-side rows.

### journal(core): resolved with the same sibling core on both sides

The old side was ABSENT only because the frozen train snapshot does not contain
the sibling core repo. Core is a separate frozen-API repo shared by both
engines, so the honest run is the same registry test file on both sides with
the same core source (`/home/sehaxe/dormouse2/core/src`):

- old (`/tmp/compare-old-f9c22f5`): 4 passed in 2.57s.
- new (snapshot above): 4 passed in 0.93s.
- Both import `dormouse_core.journal` from
  `/home/sehaxe/dormouse2/core/src/dormouse_core/journal.py` (verified on the
  old side; the new side has no `src/dormouse_core` either).

Counts old 4 = new 4, both green: `tests_green:journal(core)` PASS with note
"same sibling core both sides" (counts written to
`runs/compare/swap-green-counts.json`; logs
`runs/compare/swap-green-logs/journal-core-{old,new}-rerun.log`).

The structural rows `present:journal(core)` and `sync:journal(core)` remain
ABSENT: the registry resolves module candidates under each root only, so it
cannot express a module shared from a sibling checkout. Documented here as
N/A-with-evidence (manager note), not silently dropped: the row stays in the
gate output and this note carries the evidence. No change to
`tools/swap_evidence.py` was needed; the suites were run with the same
environment its `run_suite` uses (CPU threads 2, CUDA hidden, side `src` then
shared core then kernels on PYTHONPATH).

### config: new-side recount

The old monolith `tests/test_config.py` has 253 green on the oracle. The v3
tree split the config tests; the manager-named trio on the new snapshot gives
79 (`test_config.py`) + 194 (`test_config_m8.py`) + 189
(`test_config_defaults.py`, restored at 2b11033) = 462 passed in 4.72s. Old
side unchanged at 253. `tests_green:config` PASS (462 >= 253); paired green
total 384 -> 599, `tests_green_total` PASS. Caveat: old is one file, new is
three (the old snapshot has no `test_config_m8.py`/`test_config_defaults.py`),
so this follows the manager's named trio rather than a same-file-set run. Log:
`runs/compare/swap-green-logs/config-new-rerun.log`.

### Final SWAP verdict

Validate CLI:

```bash
cd /home/sehaxe/dormouse2/train && OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python3 tools/compare_engines.py \
  --old-ref f9c22f5 --new-root /home/sehaxe/dormouse2/wt-v3 \
  --green-counts runs/compare/swap-green-counts.json \
  --ckpt-json runs/compare/swap-ckpt-evidence.json \
  --bench-json runs/compare/swap-bench-evidence.json \
  --out runs/compare/swap-validate-old-f9c22f5-vs-wt-v3
# SWAP=NOT-READY failing=5
```

Output: `runs/compare/swap-validate-old-f9c22f5-vs-wt-v3.{json,md}`.

| status | all rows (50) | required rows (39) |
|---|---|---|
| PASS | 37 | 34 |
| FAIL | 9 | 3 |
| ABSENT | 3 | 2 |
| NOT_RUN | 1 | 0 |

Decision: **NOT-READY**, 34/39 required rows pass. Remaining non-PASS
required rows:

- `sync:trainer` FAIL: new 6 > old 3 sync-pattern hits
  (`src/dormouse_train/train/trainer.py`, inherited src tree on the new side).
- `sync:quant/lowbit` FAIL: new 1 > old 0 (the v3 `v3/kernel/ternary.py`
  guess has one `float(`; old `quant.py` has none).
- `present:journal(core)` ABSENT: registry cannot resolve a sibling-shared
  module under the old root (N/A-with-evidence above; tests green 4=4).
- `sync:journal(core)` ABSENT: same registry limitation.
- `dtype_no_worse` FAIL: fp32_storage 140 > 122 and bf16 41 > 39 (code hits,
  `src/dormouse_train` scope; fp16 violations improved 11 -> 10).

Non-required rows: 6 informational `loc_delta:*` FAILs, 1
`checkpoint_cross_compat_old_in_new` NOT_RUN (not required by the recorded
recommendation). Closed: all 4 bench rows PASS via
`swap-bench-evidence.json`, `checkpoint_roundtrip_new` PASS via
`swap-ckpt-evidence.json`, `tests_green:*` all PASS, `loc_total_paired` PASS
(3633 -> 3420), `sync_total_paired` PASS (39 -> 30).

## Shared-sibling pairs: journal(core) is N/A-SHARED, not ABSENT (2026-12-13)

Registry flag `shared_sibling` (set on the journal(core) pair) changes the
structural rows for a module that lives in a sibling repo shared by both
engines. Rationale: core is a separate frozen-API repo shared by both engines;
comparing its presence/sync across train snapshots is a category error, while
its test suite is compared.

- The shared checkout is resolved once for both sides (new root, old root,
  then this repo's parent), never per snapshot:
  `/home/sehaxe/dormouse2/core/src/dormouse_core/journal.py`.
- `present:journal(core)`, `loc_delta:journal(core)` and `sync:journal(core)`
  are emitted as `N/A-SHARED` with `required=false`: not counted as PASS, not
  counted as required, and never silently dropped. Each row's JSON `evidence`
  carries the core source path used both sides, core repo commit/tag
  (`8237d4d8d2429a7b3295cb0bcff6f71bbed049be`, `v0.1.1-2-g8237d4d`) and
  test_journal green counts (4/4 from `--green-counts`).
- `tests_green:journal(core)` stays required and PASS (4 = 4): the core test
  suite is the part that is comparable.

Re-run of the validate CLI (same inputs as the final recount above; output
kept outside the repo at `/tmp/opencode/compare-validate/` because the repo's
`runs/compare` output was not to be edited): NOT-READY, 34/37 required rows
pass (was 34/39), 3 N/A-SHARED rows. Failing required rows in this re-run:
sync:trainer, loc_total_paired, dtype_no_worse. The wt-v3 working tree drifted
since the recorded run (checkpoint LOC 468 -> 1069, quant/lowbit sync 1 -> 0),
so loc_total_paired now fails and sync:quant/lowbit passes; the journal(core)
change itself only removes the two ABSENT rows from the required set (isolated
failing set would be sync:trainer, sync:quant/lowbit, dtype_no_worse).

No tests exist for `tools/compare_engines.py` (`tests/` has none), so no test
was added; `ruff check` and `ruff format --check` are clean on the file.

## Manager decision 2026-12-13: dtype_no_worse criterion amended after measurement

The old rule (`tools/compare_engines.py`: PASS iff fp32_storage new<=old AND
bf16 new<=old) treats dtype_audit code-hit line counts as an element proxy.
Measurement showed the proxy is not a storage verdict: the wt-v3 vs f9c22f5
inventory classified the 37 fp32 extras as 17 moved/renamed, 8 new and 12
non-storage; a second independent pass found 0 parity-safe replacements for
the residual 10 -- they are compute/transient/constant hits or required
storage. Examples: `quant.py:341` as bf16 is 29k x worse and fails 3 tests;
the eightbit scale layout is load-time dtype entries, not an allocation; the
actstore bf16 scales are sanctioned and their 4 line-split hits map to the
same old tensor; `dist.py`'s 9 hits were fixed to 0 with a 200-step delta
loss of 4.2e-5.

This changes the criterion post hoc, after seeing the counts. The old verdict
is not removed: the row detail always prints the raw counts and
`old-rule FAIL 131>122 / 42>39` (or PASS), so nothing is hidden.

Amended rule (implemented in `build_swap_gate`):

- Extras are the new-side fp32_storage/bf16 hits whose line is not the exact
  difflib image of an old hit line (the ledger's own Method). A hit mapped
  from old code is not an increase and needs no ledger row.
- `DTYPE-LEDGER.md` is read from `<new-root>/research/DTYPE-LEDGER.md`; its
  `| file.py:line | hit | class | evidence |` rows are keyed by file:line.
  Class mapping: i -> moved, iii -> non-storage (accumulator or
  negligible-scalar when the row says so), ii -> justified-storage.
- PASS-LEDGERED iff every extra is listed, none is classified needs-fix, and
  every justified-storage extra carries a named parity test
  (`test_*.py[:line]`) or a numeric derivation (in its row or a later bullet
  naming the same site).
- Unparseable ledger or an unlisted hit => FAIL with the unlisted lines named.
- PASS-LEDGERED counts as PASS for the required-row tally, but renders as
  `PASS-LEDGERED (criterion amended 2026-12-13)`, never plain PASS. When the
  old counts are already no-worse the row stays plain PASS and no ledger is
  required.

## Whole-src LOC row replaces the paired subset (2026-12-13)

Why: the paired subset is not a size measure. Pair membership is a hand-picked
registry of 10 modules, so most of the engine tree is excluded, and a pair can
resolve to a tiny guess: `quant/lowbit` matches `v3/kernel/ternary.py` (32 code
LOC) while the real module is ~2031 lines. A total over that subset can move
without the engine getting smaller or larger.

Change (`tools/compare_engines.py`, `build_swap_gate`): required row
`loc_src_total` sums the harness's own `measure().code_loc` (non-blank,
non-comment) over ALL `src/dormouse_train/**/*.py` per side and PASSes iff
new < old. The row prints per-side totals, file counts and the delta. The old
paired total is kept as `loc_total_paired` with `required=false` and its raw
numbers, so nothing is hidden.

Measured at the current trees (old = frozen `/tmp/compare-old-f9c22f5`, new =
wt-v3 working tree): old 21,155 code LOC in 107 files; new 22,534 in 112 files;
delta +1,379 (+6.5%). The row currently FAILS honestly -- it is the one failing
required row in the current validate CLI run (36/37 required rows pass) -- and
will pass only after a real deletion pass that brings the new src tree below
the old one.

## Whole-src LOC row is REPORTED, non-blocking (2026-12-13, user directive)

User directive 2026-12-13 (verbatim context): "ну строки кода меня устраивают" --
line count is not a blocker. The <=10k LOC goal stays a separate Phase-4
objective, it is just no longer a swap gate.

Change (`tools/compare_engines.py`, `build_swap_gate`): `loc_src_total` is now
`required=false` with status
`REPORTED (non-blocking per user directive 2026-12-13)`. It still prints the
old/new whole-src code LOC totals, per-side file counts and the delta (same
`measure().code_loc` over ALL `src/dormouse_train/**/*.py` per side).
`loc_total_paired` stays informational (`required=false`) with its raw numbers,
so nothing is hidden. The required-row tally no longer includes either LOC row.

Why not close the LOC now: the current run measures old 21,155 code LOC in 107
files vs new 22,243 in 112 files, delta +1,088 (+5.1%). Getting under the old
total would require deleting the seven default-off mechanism scaffolds
(mod/mor/tape/scratch/vision/slots/selfcost, ~1,423-1,514 lines per the Phase-4
estimate) or the `memory_ffn` bundle (~447), which conflicts with the standing
rule to fix technologies rather than throw them away. The deletion plan
`research/V3-LOC-DELETION-PLAN.md` stays as the Phase-4 path to the <=10k goal.

Final validate CLI output (all evidence inputs):
`runs/compare/swap-validate-FINAL.{json,md}`. Required tally 35/36; the only
non-PASS required row is `dtype_no_worse` FAIL (fp32_storage 124>122, bf16
41>39; unlisted new hits `model/packed.py:75`, `model/quant.py:335`,
`model/quant.py:337`, `optim/eightbit.py:228`, `optim/eightbit.py:229` -- the
ledger rows for these sites are stale after line shifts). Decision NOT-READY
for that reason alone.

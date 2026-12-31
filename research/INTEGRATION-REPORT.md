# INTEGRATION-REPORT — v3 assembly from M1–M10 (2026-12-13)

Worktree `/home/sehaxe/dormouse2/wt-v3`, branch `v3` 2baf6a3 → **7683cb8**, pushed to origin.
10 merge commits (`--no-ff`, in mandated order) + 2 integration fix commits. No merge to main.
Pushing `v3` was the only push (`git push origin v3`: `2baf6a3..7683cb8 v3 -> v3`, exit 0);
module-branch PRs #7–#16 auto-close per manager instruction (intended, not hand-merged).

Disk guard (amendment): `df -h /home` free — start **22G**, before SWAP **58G**, at push **67–68G**.
Floor 3GiB / 5GiB trigger never hit; no cache cleanup was needed or performed.

Environment for all test runs: `CUDA_VISIBLE_DEVICES=`, `OMP/MKL/OPENBLAS_NUM_THREADS=2`,
`PYTHONPATH=wt-v3/src:/home/sehaxe/dormouse2/core/src`, python `train/.venv/bin/python`,
cwd `wt-v3`. GPU bench: **NOT_RUN** (no verified free GPU window/runner check this session;
harness bench rows are structurally NOT_RUN regardless).

## Precondition: debugger verdicts (grep of verdict lines)

No branch skipped. Two verdicts are not clean PASS lines and are flagged honestly below;
both are docs-only issues with no code finding, and neither blocks merge per the manager mapping.

| module | integrated tip (merge 2nd parent) | angle A verdict (source) | angle B verdict (source) |
|---|---|---|---|
| M8 config | b88fc36 | app/research/M8-DEBUGGER-A.md: `ISSUES A (minor: preflight not byte-identical; full 448 targeted suite DEFERRED, 255-subset run). Core loader/exceptions/coverage claims PASS.` — minor resolved by tip itself: b88fc36 subject is `v3 M8: restore preflight.py byte-identical to reference` | train/research/M8-DEBUGGER-B.md: `Verdict: PASS-B` |
| M2 data | 5cac29f | train/research/M2-DEBUGGER-A.md: `PASS A — F1/F2 closed`; `PASS A-postopt` | train/research/M2-DEBUGGER-B.md: `PASS B (attribution + escapes closed…)`; `PASS B-postopt` |
| M5 quant | 67f60cc | app/research/M5-DEBUGGER-A.md: `VERDICT PASS A-re: F1 HIGH and F2 MEDIUM closed…` | train/research/M5-DEBUGGER-B.md: `Verdict B-re: PASS` |
| M6 optim | 90b8173 | train/research/M6-DEBUGGER-A.md: `Verdict: PASS (angle A)`; `PASS A-postopt` | train/research/M6-DEBUGGER-B.md: `VERDICT PASS B (attribution closed)`; postopt: `VERDICT ISSUES B-postopt [LOW only]: … fix docs, no code issue found.` **No later clean PASS line found in file** — docs-only LOW, proceeded per manager mapping, flagged here |
| M3 attn | ebc9f94 | app/research/M3-DEBUGGER-A.md: `Verdict: PASS`; `PASS (A-postopt)` (train/research copy carries the postopt line) | research/M3-DEBUGGER-B.md: `Verdict: PASS B`; `Verdict: PASS B-postopt` |
| M4 stack | 7489d51 | app/research/M4-DEBUGGER-A.md: `Verdict: PASS-A`; train/research/M4-DEBUGGER-A.md postopt ISSUES (sentinel MEDIUM) then `Verdict: PASS A-re - MEDIUM closed` | train/research/M4-DEBUGGER-B.md: `Verdict B: PASS`; `Verdict B-postopt: PASS` |
| M9 serve | 72acf1c | research/M9-DEBUGGER-A.md final: `Verdict: **PASS** (GPU NOT_RUN retained; production checkpoint wiring outside M9 stays queued per fix report, not re-judged)` | research/M9-DEBUGGER-B.md: `VERDICT B-re2: ISSUES (MEDIUM doc-split only) — correction content a-e complete and correct in train copy; canonical file not yet corrected.` Content correct; canonical-doc split still open (manager mapping: "re-B content PASS") |
| M10 conveyor | 5cffe14 | train/research/M10-DEBUGGER-A.md: `PASS (angle A, semantics)` (F1/F2 closed); `PASS (angle A-postopt)` | train/research/M10-DEBUGGER-B.md: `Verdict angle B: PASS`; `RE-DEBUG B: PASS`; `PASS B-postopt` |
| M7 trainer | def16da | research/M7-DEBUGGER-A.md: `Verdict: PASS (semantics A)` | research/M7-DEBUGGER-B.md: `Verdict: PASS (scope/compat/delta verified)` |
| M1 step | 81b3dbf | train/research/M1-DEBUGGER-A.md: `PASS A-postopt` (orig. ISSUES for trainer ship-blocker since fixed by M7 design) | train/research/M1-DEBUGGER-B.md: `Verdict: PASS B-postopt` (also PASS B) |

Pre-existing wt-v3 dirt note: session-start claim "clean" was inaccurate — untracked
`openspec/` (88K) and `v3/` (376K) were present before checkout and remain untouched
(foreign data; no integrated branch tracks them, no collision). They ride along uncommitted.

## Merges (all `--no-ff`, zero conflicts)

Branch file sets vs base 2baf6a3 are pairwise disjoint (verified before merging), so the
conflict policy was never invoked; no side-by-side markers were needed and no branch was skipped.
Shared-semantics note: M8 `cli.py`/`config.py` landed first; no other module branch touched
`config.py`, and M4's `model.py` PassSignals call semantics are unchanged (no integration
call-semantics edit made; M8's new config fields were not wired into M4 calls — follow-up if wanted).

| # | branch (integrated tip) | merge commit | result |
|---|---|---|---|
| 1 | v3-m8-config (b88fc36) | dfe8cf7 | clean, 5 files |
| 2 | v3-m2-data (5cac29f) | 28499e2 | clean, 5 files |
| 3 | v3-m5-quant (67f60cc) | 838a5fa | clean, 9 files |
| 4 | v3-m6-optim (90b8173) | a422763 | clean, 6 files |
| 5 | v3-m3-attn (ebc9f94) | da25f99 | clean, 4 files |
| 6 | v3-m4-stack (7489d51) | a64eaf8 | clean, 3 files |
| 7 | v3-m9-serve (72acf1c) | 0fc616d | clean, 4 files |
| 8 | v3-m10-conveyor (5cffe14) | 7008b59 | clean, 5 files (new package) |
| 9 | v3-m7-trainer (def16da) | 4b10cb8 | clean, 4 files |
| 10 | v3-m1-step (81b3dbf) | 6502ac9 | clean, 7 files |

Post-integration branch-ref drift (observed at report time, NOT integrated, NOT pushed by me):
local `v3-m8-config` now 69b6bf7 (`v3 M8: lazy CLI imports (Q1)`), `v3-m5-quant` now 5059db5
(`v3 M5: actstore one-pass Triton store (Q2)`), `v3-m9-serve` now df70930
(`v3 M9: drop redundant restore zero_() (optimizer #3)`). These advanced during this session
by other agents; the merges above contain b88fc36 / 67f60cc / 72acf1c respectively.

## Cross-module CPU tests (pre-follow-up baseline, threads≤2)

Probe (`/tmp/opencode/integ_probe.py`, exit 0):
- IMPORT_SMOKE_OK (dormouse_train.cli, Trainer, DormouseModel)
- META_BUILD_OK tiny model on meta device, 26784 params
- **THE probe**: 1-step CPU train via test_trainer.tiny_config → step loss `6.558789` finite,
  grad_norm 1.722868 — no `round(tensor)` crash with M7+M1 integrated (loss identical to
  M7 debugger-A probe A value 6.558789)
- DECODE_OK: prefill (1,8,256) finite, step finite, `prefill_cached` maxdiff vs prefill 0.0

Suites (exact):

| suite | collected | result |
|---|---|---|
| tests/test_config_m8.py | 193 | passed (combined w/ checkpoint: **223 passed**) |
| tests/test_checkpoint.py | 30 | passed |
| tests/test_trainer.py | 21 | **18 passed, 3 FAILED** (below) |
| tests/test_v3_m5_quant.py + test_m2_data.py + test_conveyor.py | 10+15+15 | **40 passed** |
| tests/test_bpb.py + test_sft_bpb.py + test_serve_openai.py | 17+2+37 | **56 passed** (M9 baselines 17+2+37 exact) |
| tests/test_reference_kernels.py -k kv_cache | 2 | **2 passed** |
| tests/test_module1_zero_sync.py + test_step.py + test_step_syncs.py + test_v3_m3_attn.py + test_v3_m4_stack.py + test_m6_anchors.py | 10+2+2+11+14+8 | **47 passed** |
| conveyor dry-run CLI (`-m dormouse_train.conveyor run --config /tmp/opencode/integ-conveyor/dryrun.toml --out …/run --dry-run`) | — | exit 0, plan printed (10 stages), nothing written |

**Cross-module failure (needs manager fix; beyond my 2-commit authority):** trainer SFT tests
fail on integrated tree. Verbatim root cause (`test_mtp_trains_through_the_assistant_mask`):

```
src/dormouse_train/train/trainer.py:515: in _run_loop
    eval_bytes = heldout_bin.eval_bytes_per_token(...)
src/dormouse_train/data/sft.py:223: in eval_bytes_per_token
    return token_bytes(self._tokenizer, tokens) / tokens.size
...
E dormouse_train.data.bin._Refusal: token 40 is not in the vocabulary. Escape: encode with it
src/dormouse_train/data/sft.py:63: _Refusal
FAILED tests/test_trainer.py::test_mtp_trains_through_the_assistant_mask
FAILED tests/test_trainer.py::test_sft_run_masks_assistant_tokens_and_warm_starts
FAILED tests/test_trainer.py::test_an_sft_journal_bpb_divides_by_supervised_bytes
3 failed, 18 passed in 40.53s
```

M2's `sft.token_bytes` now loud-refuses ids absent from the fixture tokenizer; the trainer
SFT fixtures (pre-M2) feed heldout ids (40, 41, …) outside that tiny vocab. Same class as
mypy `data/sft.py:223` arg-type error below. Fix belongs to an M2/trainer-fixture follow-up
(expanded fixture vocab or scoped refusal), not made here.

Pre-existing mypy errors on integrated deps (not introduced by integration commits;
`mypy src/dormouse_train/cli.py src/dormouse_train/train/trainer.py` → 5 errors in 3 files):
`model/gqa.py:127` missing return annotation; `data/sft.py:223` token_bytes arg-type;
`model/kda.py:47,54` no-any-return; `model/kda.py:203` no-untyped-call. Ruff check/format
clean on all files touched by the two fix commits.

## Follow-up 1 — drop trainer float-fallback branches: DONE (efdb9a7)

`src/dormouse_train/train/trainer.py`: deleted graph-arm `float(result.loss)` fallback
(no `boundary_values`) and eager float arm `elif is_boundary: float(…)` — 11 lines deleted,
0 added. M1 GraphStep provides `boundary_values()` (graph.py:357) and eager `train_step`
returns tensor StepResult, so both branches were unreachable in the integrated tree.
Gate: checkpoint+trainer rerun after fix = **48 passed, 3 failed** — failure set identical
(name-for-name) to pre-fix baseline above (literal "suites pass" unmet solely by the
pre-existing M2 SFT failure; no new failures). Tensor-path probe rerun PASS (loss 6.558789).
Ruff clean on trainer.py. Commit: `efdb9a7 v3 integrate: drop trainer float-fallback branches (M1 landed)`.

## Follow-up 2 — checkpoint_id wiring: DONE (7683cb8), 6 edits / 5 files, none skipped

| site | edit |
|---|---|
| tools/serve_openai.py load (after `load_state_dict`, :285) | `self.model.checkpoint_id = str(checkpoint)` |
| tools/serve_openai.py generate (:379) | `AgentSession(…, checkpoint_id=str(getattr(self, "checkpoint_path", "")))` — plain `self.checkpoint_path` crashed the fake-Engine serve test (`AttributeError` at :381, caught by gate, fixed pre-commit); empty string falls through DecodeSession resolution to `model.checkpoint_id` |
| tools/agentic/evaluate.py `load_model` (after `warm_start` :472) | `model.checkpoint_id = str(checkpoint)` (covers AgentSession sites :347 and :599) |
| tools/chat_eval.py loader (after `warm_start` :217) | `model.checkpoint_id = str(args.checkpoint)` — :142 `AgentSession` has no checkpoint var in scope at its own function; wiring via loader attr + DecodeSession fallback (decode.py:169-173) |
| src/dormouse_train/cli.py `_evaluate` (after `load_state_dict`, integrated :121) | `model.checkpoint_id = str(checkpoint)  # type: ignore[assignment]` (ignore/comment mirrors tsct.py:166 convention; ruff B010 forbids the setattr alternative) |
| src/dormouse_train/train/trainer.py warm_start (after :206) | `model.checkpoint_id = str(initial)  # type: ignore[assignment]` — `initial` Path is in scope (trainer.py:204), so the prompt's skip contingency did not trigger |

Gate: serve/bpb/sft_bpb **56 passed**→ serve alone after getattr fix **37 passed** (baseline 37 exact);
kv_cache **2 passed**; bpb17+sft2 in-tree (M9 baseline 27 includes 8 f9c-only decode tests not in
this tree). trainer+checkpoint rerun after edits: **48 passed, 3 failed** — same baseline 3 SFT
names, no regression. `py_compile` OK on all three tools files; ruff check+format clean on all 5 files.
Commit: `7683cb8 v3 integrate: thread checkpoint_id at production callsites` (5 files, +11/−1).

## SWAP compare (harness: train/tools/compare_engines.py, stdlib structural)

Command: `python tools/compare_engines.py --old-ref f9c22f5 --new-root /home/sehaxe/dormouse2/wt-v3 --out /tmp/opencode/swap-out/v3-integrated --old-method "f9c22f5 frozen snapshot" --new-method "wt-v3 integrated v3 @7683cb8"` (exit 0; outputs `/tmp/opencode/swap-out/v3-integrated.{json,md}`, 31K+8K).

- **SWAP DECISION: NOT-READY — required passed 18/39**, failing rows: `tests_green:step, tests_green:graph, sync:trainer, tests_green:trainer, tests_green:eightbit, tests_green:gradclip, tests_green:kda, sync:quant/lowbit, tests_green:quant/lowbit, tests_green:checkpoint, present:journal(core), sync:journal(core), tests_green:journal(core), tests_green:config, dtype_no_worse, tests_green_total, checkpoint_roundtrip_new, bench:tok/s, bench:step ms, bench:peak VRAM, bench:BPB@fixed-steps` (11 of these are NOT_RUN — tests_green rows need `--green-counts`, none supplied; journal(core) rows ABSENT because the f9c oracle snapshot has no core journal file).
- Paired LOC: old **3633** vs new **3317** (paired total PASS; header code LOC 3633 vs 3489 includes journal(core) 172 new-side).
- Sync total paired: old **39** vs new **24** (PASS). Per-pair NEW-WORSE: trainer 3→6, quant/lowbit 0→1.
- Dtype gate **FAIL**: fp32_storage 122→128 (worse), bf16 39→37 (better); fp16_violations 11→10.
- Bench rows (tok/s, step ms, peak VRAM, BPB@fixed-steps): **NOT_RUN** both sides — harness emits NOT_RUN until a new-side runner exists, and no GPU window was verified/run this session.
- Checkpoint round-trip row: **NOT_RUN** in harness (no new runner). Separate CPU evidence this session: test_checkpoint.py 30/30 passed and the 1-step probe wrote/ran checkpoints — but the harness row itself stays NOT_RUN.
- Harness quirk to note: `quant/lowbit` new-side resolved to untracked `v3/kernel/ternary.py` (32 LOC, sync 1) from the pre-existing untracked `v3/` dir, **not** integrated `src/…/model/quant.py`; treat that pair's sync FAIL as harness-origin noise pending inventory fix.

## Final log (git log --oneline -15 on v3 tip 7683cb8)

```
7683cb8 v3 integrate: thread checkpoint_id at production callsites
efdb9a7 v3 integrate: drop trainer float-fallback branches (M1 landed)
6502ac9 Merge branch 'v3-m1-step' into v3
4b10cb8 Merge branch 'v3-m7-trainer' into v3
7008b59 Merge branch 'v3-m10-conveyor' into v3
0fc616d Merge branch 'v3-m9-serve' into v3
a64eaf8 Merge branch 'v3-m4-stack' into v3
da25f99 Merge branch 'v3-m3-attn' into v3
a422763 Merge branch 'v3-m6-optim' into v3
838a5fa Merge branch 'v3-m5-quant' into v3
28499e2 Merge branch 'v3-m2-data' into v3
dfe8cf7 Merge branch 'v3-m8-config' into v3
67f60cc v3 M5: quant module rewrite + F1/F2 fixes
7489d51 v3 M4: optimizer wiring + dynamic loop_end sentinel fix
90b8173 v3 M6: optimizer safe edits Q4/Q5
```

Push result: `origin/v3` == `refs/heads/v3` == `7683cb8189dfd97e72a749af84e7411de7898419`.
wt-v3 working tree clean except pre-existing untracked `openspec/` and `v3/` (untouched).

Open follow-ups for manager (not in my commit authority): (1) M2 token_bytes vs trainer SFT
fixtures — 3 red tests + sft.py:223 mypy; (2) mypy debt in gqa/kda (M3); (3) M6-B-postopt docs
LOW unclosed in file; (4) M9 canonical doc-split (B-re2 MEDIUM); (5) SWAP blockers — green-counts
supply, dtype fp32_storage +6, trainer sync 3→6, bench runner + GPU window; (6) post-integration
optimizer commits on v3-m8/m5/m9 refs (69b6bf7/5059db5/df70930) still to merge when ready.

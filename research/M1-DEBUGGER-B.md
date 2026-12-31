# M1 Debugger B (scope/freshness/budget) — wt-v3 @2baf6a3 uncommitted vs HEAD; main dirty @f9c22f5 (train/)
Scope PASS: `git diff HEAD` = step.py, graph.py, eightbit.py + tests (test_graph/test_step/test_step_syncs modified, test_module1_zero_sync.py new); trainer/checkpoint/config/kda/quant/wiring diffs empty.
openspec/ + v3/ untracked: newest source mtime 2026-12-10, newest .pyc 2026-12-12 21:41, both predate M1 edits 2026-12-13 00:54-00:59. No M1-caused change there. [info]
LOC recount (raw `wc -l`, old via `git show f9c22f5:…`): step 188->206 (HEAD also 188); graph 513->457 (HEAD 513); eightbit 652(f9c22f5)/674(HEAD)->683, both bases disclosed at V3-MODULE1-REPORT.md:16. [LOW doc: "674->683" is vs wt base]
eightbit hunk audit vs HEAD: exactly 3 hunks — __init__ coeff state (old L265, _host_coeff/_host_seed->_k64), _scalars (old L494), prepare (old L517); formulas preserved (-lr/(1-beta1**k), sqrt(1-beta2**k), 1-lr*decay, seed^(k*0x9E3779B1&0x7FFFFFFF)). No hunk outside coeff path.
Freshness step.py: vs main dirty only one run>15 lines — 18L docstring/prologue (wt step.py:109), present in HEAD:87 (base-retained). _grads_finite mask stack wt:52 (=HEAD:41), micro-batch loop wt:137-145 order-forced. No Phase1-only text.
Freshness graph.py runs>15 vs main dirty: 38L _refuse body (wt:90, =HEAD:127), 30L capture seq (wt:307, =HEAD:378), 24L set_lr (wt:162, =HEAD:209), 19L (wt:128, =HEAD:165) — all base/forced-protocol. Two 20L runs absent from HEAD: imports wt:30-49 (forced boilerplate), init/counters wt:196-215 (_nan_reported added in both trees; why-strings retained from HEAD:259). [LOW]
Freshness verdict: plausibly forced/retained, no wholesale Phase1 copy; graph "fresh rewrite" wording generous re 4 verbatim protocol blocks, but declared forced at V3-MODULE1-REPORT.md:26-31. [LOW wording]
Not-ported dx refusal: main graph.py:164-171 lowbit_backward dx branch absent in wt; `\bdx\b` grep in wt step/graph = 0 hits; wt _refuse (graph.py:88-127) has no lowbit_backward arm. PASS
Not-ported offload/bucket: main eightbit offload machinery absent in wt; only "bucket" hit wt eightbit.py:422 = pre-existing HEAD:421 comment. PASS
Bench honesty: NOT_RUN/NOT_RUN (V3-MODULE1-REPORT.md:82,136-139); 0 tok/s numbers in report; runs/compare tok/s cells all NOT_RUN (2026-12-13-old-f9c22f5-vs-wt-v3-swap.md:75,93). GPU1-free claim (report:136) unverifiable now — assertion, not evidence. [LOW]
Ruff: All checks passed on the 3 files (train/.venv ruff; wt-v3 has no .venv).
Verdict angle B: PASS — LOW notes only (eightbit base disclosed in report, graph wording, GPU1 unverifiable).
## Re-check B-postopt (optimizer edits, src mtimes 2026-12-13 01:10, report 01:11)
Scope PASS: `git diff HEAD` in wt-v3 still only step.py/graph.py/eightbit.py + tests (test_graph/test_step/test_step_syncs modified, test_module1_zero_sync.py untracked-new); optimizer edits inside same 3 src files.
Empty diffs PASS: trainer/checkpoint/config(all)/kda/quant candidate files each 0-byte diff vs HEAD (loop over ls-files matches); no config/kda/quant/trainer/checkpoint path in diff name-status.
Untracked PASS: openspec/+v3/ newest file 2026-12-10 22:25, predates optimizer window 2026-12-13 01:10-01:11; untouched by optimizer claim consistent.
LOC: code endpoints exact vs optimizer report (step 172->178, graph 400->400, eightbit 564->583; WT code 178/400/583); brief arrows mix metrics - raw prior-M1->now is step 206->215, graph 457->459, eightbit 683->707 (`wc -l`).
Sync PASS: harness regex float(/.item(/torch.cuda.synchronize/.to("cpu") over whole text (COMPARE-HARNESS.md:71-73): step1 graph1 eightbit13 trainer3; recomputed paired new sync_total=27 via compare_engines measure/resolve over REGISTRY (incl quant->v3/kernel/ternary.py:1, kda:6, gradclip:2).
Freshness step PASS: `_grads_finite` 0 hits, inlined stack step.py:188-192; masked device share :154-156, single host `float(masses.sum())` :122 + LoudError all-zero :123-125, `int(total_mass)` reuse :207.
Freshness graph PASS: boundary_values :366-372 returns tolist() floats directly (0 `float(` in file), sole torch.cuda.synchronize :301 capture setup; _refuse :88-127 contains no `float(` token - targeted removals, no rewrite beyond M1.
Freshness eightbit PASS: fp64 scratch alloc _scalars :518-520, `out=` pow/sub/div/sqrt chain :560-567 in prepare only - mechanism for alloc removal visible.
Bench honesty PASS/TRACE-DEFERRED: -30% is CPU-proxy prepare ms (469.6->330.2) labelled "NOT tok/s" (V3-M1-OPTIMIZER.md:8), timing not rerun under load; no tok/s numeric claim, `NOT_RUN both sides` verbatim :13.
M7 date logic: wt-v3 trainer.py:668 `round(result.loss,6)` still present (trainer diff empty, mtime Dec 10) so wt-v3 paired bench NOT_RUN honest; M7 boundary fix exists in wt/v3-m7-trainer since 2026-12-13 01:01 (`round(boundary_loss...)` :751-761) before optimizer report 01:11 - superseded globally, not integrated into wt-v3.
Ruff PASS: app-venv `ruff check` + `format --check` on step/graph/eightbit clean (wt-v3 has no .venv).
Verdict: PASS B-postopt - only note is brief's cross-metric LOC arrows, not an optimizer-report error.

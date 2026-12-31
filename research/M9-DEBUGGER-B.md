
## RE-DEBUGGER B (scope/budget) M9 zero_() drop — 2026-12-13, wt/v3-m9-serve vs 72acf1c
SCOPE PASS: `git diff 72acf1c` exactly 1 file `src/dormouse_train/model/decode.py` (1 insertion, 2 deletions, diffstat 3 lines): `st.k.zero_(), st.v.zero_()` line removed, `else:` line gains stale-finite-tail comment (slice copy kept); `git status` = that 1 M file only.
LOC PASS (non-blank/non-comment-only recount): decode 409->408 (raw 488->487), serve 56, bpb 114, sft 37 unchanged; total 616->615 vs 617 budget (margin 2).
QUEUE HONESTY PASS: #1 block-pool / #2 packed_hist NOT in diff — `packed_hist` count 1->1, `block_pool`/`BlockPool` 0->0, diff grep pool/packed_hist = 0 hits; V3-M9-OPTIMIZER.md:112 states queue #1/#2/#4/#5 unchanged.
BENCH LABELLED PASS: 6.44ms -> 0.056-0.069ms at V3-M9-OPTIMIZER.md:107-110 explicitly "(separate processes; treat the ratio cautiously under shared-box load...)" — accepted as labelled, not a paired claim.
TESTS PASS: `git diff 72acf1c -- tests/` empty, no test files in status.
VERDICT B-zero: PASS — scope, LOC/budget, queue honesty all verified; bench accepted only as labelled separate-process/load-cautious.

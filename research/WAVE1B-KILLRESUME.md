# WAVE1B-KILLRESUME

## pair-window fix

Integrated tree `wt-v3` (`src/dormouse_train/train/checkpoint.py` only, no commit). Chosen design: not a one-file format change. The weights payload rename is already the one atomic, self-describing unit (the payload carries its own `step`; format, keys and `VERSION = 2` unchanged), and `ckpt.step` is retained as the derived stamp `health.py` reads without loading weights. A literal single-file publish that dropped the stamp file would leave health blind and break the existing failed-stamp rollback test; instead both temporaries are written and fsynced before any publish, then weights rename, then stamp rename.

Changes:

- `save()`: stamp tmp (`.ckpt.step.tmp`, fixed name as before) is written and fsynced before the publish renames, shrinking the pair window to two renames. Exception rollback is unchanged in effect and traced under the new order: failures before publish touch neither file; a failure at either rename restores the previous pair from the `.bak` hard links.
- `save()` sweep: under the directory lock, before creating new temporaries, orphan `.{target}.*.tmp` / `.{target}.*.bak` / `.{stamp}.*.bak` files from a SIGKILLed save are unlinked (errors ignored). The fixed-name stamp tmp is exempt: next save refreshes it in place before publish, and until then its survival is the evidence below.
- `load()` (`_read_checkpoint`): a stamp lagging the payload by more than one step is still refused, unless `_stranded_by_kill` holds: stamp behind payload and a complete orphan stamp tmp naming exactly the payload step. That proves a kill between the two renames (the payload is a whole fsynced save); the new generation is accepted whole, never a mixed pair. Legacy layouts still load: exact pair, ±1 tolerance, and missing stamp file (first save killed after the weights rename). Irregular save intervals (final step, stop-signal save) are handled because acceptance keys on the evidence, not on lag == `ckpt_every`.

Residual: a second kill during the next save's brief prep (after its stamp tmp rewrite, before its weights rename) following an already-stranded publish leaves a lagging stamp with mismatched evidence; `load()` then refuses cleanly rather than loading a mixed pair. Closing that needs a persistent generation record, deliberately not added.

Verification (CPU threads ≤ 2): subprocess probe self-SIGKILLs at the stamp rename (child rc −9, stamp 3, stamp tmp 17, lag 14 ≠ `ckpt_every` 10): `load()` returns step 17 with weights filled 17.0; with the stamp tmp removed and stamp set to 59, `load()` refuses by name; planted orphans are swept by the next save (stamp 18 round-trips). Rerun: `test_checkpoint.py` + `test_loop_full_checkpoint.py` + `test_health.py` = 40 passed. Ruff check, ruff format check and mypy clean on the touched file.

## re-debug A (semantics/atomicity) — PASS
1. Rerun wt-v3 code (threads≤2, PYTHONPATH=wt-v3/src): test_checkpoint+test_loop_full_checkpoint+test_health = 40 passed, 1 warning, exact vs claim.
2. Own kill probe (/tmp/ckprobeA, 136K): setup step3 rc0; sender SIGKILLs at stamp rename (os.replace count 2, dst `ckpt.step`) rc=-9; state stamp=3, stamp-tmp=17, payload step=17 fill=17.0 (lag14≠ckpt_every10); `load()` OK step17/fill17.0, payload==weights, no mixed pair.
3. Stamp edited 3→59 + stamp-tmp removed: `load()` clean REFUSE LoudError "holds step 17 but ckpt.step says 59" (`checkpoint.py:445-450`).
4. Sweep/retention: stranded `load()` OK with `.ckpt.step.tmp` retained; planted `.ckpt.pt.orphan.{tmp,bak}`+`.ckpt.step.orphan.bak` plus kill `.bak` orphans → save18 rc0 swept all (`checkpoint.py:228-231`), dir=`[ckpt.pt,ckpt.step]`, load step18 fill18.0.
5. Legacy step10 direct probes: exact stamp10 OK, lag1 stamp9 OK, ahead1 stamp11 OK, missing stamp OK; lag2 stamp8 without tmp REFUSE.
6. Residual second-kill probed (not just traced): kill at `_backup` (`checkpoint.py:249`, after stamp-tmp rewrite 245-248, before weights rename 252) rc=-9, state stamp3/tmp27/payload17; `load()` REFUSE clean, never mixed (`_stranded_by_kill:277-290` requires tmp==payload step).
Verdict: PASS A-ckpt. No blocking/severity findings; second-kill refusal is the documented residual (not added generation record).

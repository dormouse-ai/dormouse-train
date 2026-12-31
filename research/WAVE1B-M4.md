# WAVE1B deep audit M4 — fix section

Source audit: `/home/sehaxe/dormouse2/research/WAVE1B-M4.md` (v3-m4-stack @7489d51). This file was created at the instructed `train/research/` path to hold the fix record.

## wave1b fix

Tree: integrated `wt-v3` @2d9a17f (+ unrelated pre-existing uncommitted wave changes, untouched). Env: app venv torch 2.15.0+cpu, `PYTHONPATH=wt-v3/src`, `torch.set_num_threads(2)`. No commit.

### F1/F2 — live block-kind flag properties

- `src/dormouse_train/model/model.py:314-322`: deleted frozen `__init__` assignments (old :219-220); `_is_mod_block` / `_is_plain_block` are now class `@property` (mirroring `_loop_end_at` :310-312) computing `isinstance` over the CURRENT `self.blocks` at each access. `MoDBlock` is not a `Block` subclass (mod.py:106 vs block.py:92), so the predicates are disjoint.
- Switched to flags (semantics identical for in-tree types, index-aligned):
  - `model/loops.py:157` pass_stream pure-plain branch (`model._is_plain_block[index]`, index from :129-130)
  - `model/loops.py:172` pass_stream MoD branch (`model._is_mod_block[index]`)
  - `model/loops.py:302` run_loop checkpoint-eligibility slice predicate (`any(model._is_mod_block[loop_start:loop_end])`)
  - `model/loops.py:451` run_dual pure-plain branch (`model._is_plain_block[loop_start+offset]`, new `enumerate`)
  - Removed now-unused `Block`/`MoDBlock` imports from loops.py.
- Kept live `isinstance` (dispatches on the object actually called; flag would need an index the call lacks, or would read current blocks at checkpoint-replay time instead of the captured window):
  - `model/model.py:457` `_call_block` skip_free (`run_pure` dispatch, no index param)
  - `model/model.py:466` `_call_block` MoD aux-unpack (outcome protocol of passed block)
  - `model/model.py:772` `_full_loop` segment `pure` (window snapshot inside checkpointed closure; replay-stable)
- Existing flag readers unchanged and now live: sleep-refusal `model.py:616`, skip_free `model.py:642`.

External-swap probe (appended test `test_block_kind_flags_follow_external_swap`): plain-built TINY_A seed7 flags `[True,True]/[False,False]`; `blocks[0]` swapped with the MoDBlock from a fresh native mod build (seed7, `mod_every=2, mod_capacity=0.5`), weights aligned via strict `load_state_dict`; flags became plain `[False,True]`, mod `[True,False]`; forward finite; logits vs fresh native-mod build maxerr **0.0**; swap-back restores flags and finite forward. Method: real in-tree `MoDBlock`/`Block` instances (no stubs needed).

Whole-config `replace()` probe (`test_loop_sentinel_follows_pass_mutation_and_live_config`): sentinel follows the in-tree mutation channel (`model.loop_passes` 2→1 gives `_loop_end_at=-1`, back to 2 restores `loop_end-1`); `model.config = replace(..., loop_no_skip=True)` engages the live config read at model.py:642 (forward finite, flags still correct). REPORT-ONLY frozen captures from `__init__` beyond the flags (not refactored): `loop_passes` model.py:69 (the mutation channel itself; config-only `loop_passes` replace does not move the sentinel), `loop_streams`:70, `pass_budget`:72, `adaptive_loop`/`adaptive_threshold`:73-74, `loop_start`/`loop_end`:80-83, `mod`/`mor`:84-85, `tape_read_mode`:113, `mod_aux_coef`/`mor_aux_coef`:135-136, `vision_tokens`:190, built sizes for gates/omega/anchor/signals/stream-exchange/pass_mix/pass_film/experts/blocks/selfcost. Live-from-config reads that DO follow `replace()`: `loop_no_skip` :642/:772, `loop_scan` :587/:659, `delta_balance` :823, plus loops.py config reads (`loop_form`, `loop_pass_mix`, `loop_pass_film`, `loop_contract`).

### F3 — pass_sweep restore; loops raw-index verdict

- `tools/pass_sweep.py`: `was = int(model.loop_passes)` before the sweep, restore `model.loop_passes = was` in `finally` (mirrors `eval/bpb.py:117-137`). Probe (`test_pass_sweep_restores_loop_passes_on_success_and_error`, fake model/bin): success `{1: 1.5, 2: 1.5}` with `loop_passes` back to 2; RuntimeError at passes=4 also restored to 2.
- loops.py pass_mix/film raw indexes (:256, :259-260 post-edit): **no code change**. Evidence: `run_loop` calls `gates.score(h, pass_index)` at loops.py:239 BEFORE those indexes in the same iteration, and `LoopGates.score` refuses `pass_index` outside `len(gates)` with LoudError at loops.py:80-85; selfcost `continue` skips both the score and the indexes together. Probe (`test_upward_pass_mutation_raises_loud_before_pass_mix_index`): trained passes=2 with `loop_pass_mix+loop_pass_film`, mutated to 4 → `LoudError: pass_index=1 outside 1 gates`, no IndexError. Trainer sampling stays bounded ≤max (trainer.py:553-557), unchanged.

### Gates

- `tests/test_v3_m4_stack.py tests/test_model.py`: baseline **49 passed** pre-fix; post-fix **53 passed** (49 + 4 new pins), 0 skipped.
- Adjacent: `test_adaptive.py -k "pass_mix or pass_film or loop"` 9 passed; `test_loops.py test_loop_full_checkpoint.py test_pass_signals.py test_loop_omega.py` 41 passed.
- `ruff check` clean and `ruff format --check` clean on all 4 touched files; `mypy` clean on the 3 source files.
- Seeded TINY_B spot (seed 1234, app venv): post-fix logits vs `git archive 2b8b4ec` tree maxerr **0.0** (sum 1877.167724609375 both), and vs pre-fix integrated HEAD maxerr **0.0**. Method: archive each tree to /tmp, run identical seeded build with per-tree `PYTHONPATH=src`, compare tensors.

## RE-DEBUGGER A (semantics) M4 flags-property fix — PASS (A-m4fix)
- Tests rerun (app venv torch 2.15.0+cpu, threads=2, PYTHONPATH=wt-v3/src): `test_v3_m4_stack.py + test_model.py` 53 passed/0 skipped in 13.77s (18+35; pre-fix 49). 4 new pins: test_block_kind_flags_follow_external_swap, test_loop_sentinel_follows_pass_mutation_and_live_config, test_upward_pass_mutation_raises_loud_before_pass_mix_index, test_pass_sweep_restores_loop_passes_on_success_and_error.
- Diff vs 1054289 verified for the 4 files: live `@property` flags model/model.py:314-322 over current `self.blocks`, frozen assigns deleted; loops.py:157,172,302,451 switched to flags; live isinstance kept model.py:457,466,772; pass_sweep try/finally tools/pass_sweep.py:42-53 mirrors eval/bpb.py:117,136-137. INFO(non-M4, working-tree): model.py checkpoint_id hunk also in diff vs 1054289.
- Own swap probe (seed 11, real blocks, no stubs): plain flags plain[True,True]/mod[False,False]; blocks[0]=fresh MoDBlock(mod_every=2,capacity=0.5,seed11)+strict load fresh sd -> plain[False,True]/mod[True,False], forward finite, maxerr vs fresh native mod 0.0; swap-back+original sd -> [True,True]/[False,False], finite, maxerr vs fresh plain(seed11) 0.0.
- Property vs state_dict: `_is_mod_block`/`_is_plain_block` absent from state_dict and from `__dict__` (class properties, tiny model); TINY_B state_dict keys vs `git archive 2b8b4ec` identical 90/90, empty symmetric diff.
- Sentinel/live-config probe: loop_passes 2->1->2 -> `_loop_end_at` 1->-1->1, flags unchanged [T,T]/[F,F], forward finite each step; `replace(loop_no_skip=True)` is live at model.py:642 (max|Δlogits| 12.2228, finite). Config-only `replace(loop_passes=1)` does not move frozen sentinel (fixer report-only confirmed, INFO).
- F3 loops gate own probe (pass_mix+film, passes 2->4): raised dormouse_core.errors.LoudError "pass_index=1 outside 1 gates" from loops.py:80-82 via gates.score loops.py:239 before pass_mix index loops.py:256 — not IndexError; restored passes=2 finite.
- F3 sweep own probe (was=3): success {1:2.0,2:2.0} restored 3; RuntimeError at passes=5 restored 3. In-tree sweep pin also passes (above).
- Seeded TINY_B (seed 1234) rerun vs archive 2b8b4ec (~6s old / ~4s new): maxerr 0.0, sums 1877.167724609375 both, finite.
- Ruff check + format --check clean on the 4 touched files. No wt-v3 edits by A (HEAD moved 6e071eb->9877ebc by others during audit; 4-file working diff stat vs HEAD unchanged 171+/22-).
- Findings: none blocking. INFO loops.py:157/172/451 read live-block flags while iterating a window snapshot — consistent at call/replay because loops rebuild the window (loops.py:118,446) and model.py:772 correctly keeps captured-window isinstance; a mid-forward hook swapping blocks is unsupported/pathological, not a regression vs frozen flags.
- Verdict: PASS A-m4fix

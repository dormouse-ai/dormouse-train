# WAVE1B M9 audit — v3-m9-serve @df70930 (READ-ONLY, CPU probes, tiny GQA model)

> Prior audit lives in wt/v3-m9-serve/research/WAVE1B-M9.md (findings 1-9 below were
> written there); this file carries the integrated-tree fix record.

## Findings (from prior audit, abridged)

1. **[HIGH] checkpoint_id=None the only production path; in-place swap serves stale KV.**
2. **[MED] `_restore` validate-all-then-copy false for the token tensor** (bad token shape
   corrupted state mid-copy, call uncounted).
3. **[MED] `chat_completion` malformed paths traceback instead of LoudError; cap parsed
   after generation** (serve_openai handler had zero tests).
4. **[MED] scratchpad + loop_passes>1: plain prefill/step silently diverge from forward.**
5-9. **[LOW]** NaN tail survives restore; byte budget excludes keys/token; hit/miss return
shape differs; found-but-unrestorable retained; latent API holes (pre-bind store, int32 keys).

## wave1b fix (integrated tree wt-v3 @2d9a17f + 7683cb8, uncommitted)

Wiring verified on integrated tree: `7683cb8` follow-up is present. Production setters set
`model.checkpoint_id` right after load at tools/serve_openai.py:285, tools/chat_eval.py:218,
tools/agentic/evaluate.py:473, src cli.py:179 (`_evaluate`), src trainer.py:210 (after
`warm_start`); `PrefixCache.bind` keys ownership by (checkpoint_id, weakref-or-None)
(decode.py), and tools construct `AgentSession` after the attr is set. Residual hole found
by probe: `DecodeSession` froze `checkpoint_id` in `__init__`, so an attr change after
session construction never reached `bind()` (stale hit=128 pre-fix).

1. **HIGH stale swap.** `PrefixCache.invalidate()` + `DecodeSession.invalidate_cache(cache)`
   added (entries/bytes cleared, hits/misses preserved); `prefill_cached` now re-reads the
   live `model.checkpoint_id` via `_live_checkpoint_id()` before `bind()`, so loaders that set
   the attr after session construction are detected. Docstrings state the remaining limit:
   an in-place `load_state_dict`/EMA swap that does not change `checkpoint_id` requires an
   explicit `invalidate_cache()` call by the loader (src loader sites outside this fix's
   editable scope: train/resume.py:239, train/ema.py:168 via trainer EMA eval; cli/trainer/
   tools sites already set the attr, which now binds correctly). `DormouseModel.checkpoint_id`
   declared in model.py (plain attr, not in state_dict). Probe (tiny GQA, prompt 130):
   pre-fix stale hit=128, maxdiff 0.00177 vs cold-new / 5.37 vs old (audit: 0.0018/4.85);
   post-fix attr-change-after-init hit=0; no-attr-change stays stale until `invalidate_cache()`
   then hit=0 and matches cold.
2. **MED `_restore` atomicity.** `snap.token` shape/dtype/device validated at `_restore`
   entry, before any copy; bad token returns False with zero state mutation (bitwise-equal
   probe). Counter semantics unchanged: found-but-unrestorable counts as miss in
   `prefill_cached`, hits count successful restores only.
3. **MED chat_completion validation** (src/dormouse_train/tools/serve_openai.py): request must
   be a dict; `prompt_ids` must be a non-empty list/tuple of int (bool/float/str elements
   refused, negatives refused); cap (`max_completion_tokens`/`max_tokens`) must be a
   non-negative int; temperature (if present) a finite number. All validated before
   generation; every invalid class raises LoudError, model never called. Valid path
   unchanged (tuple prompts accepted, cap truncation -> finish_reason=length).
4. **MED scratch+passes plain prefill.** `DecodeSession.prefill` now refuses
   scratchpad+passes>1 with LoudError mirroring `prefill_cached`'s form (prefill_cached still
   refuses scratch at any passes). Probe: passes=3 divergence 0.101 pre-fix; passes=1 exact 0.0
   and unchanged.
- **LOWs**: report-only. Byte-budget exclusion, NaN-tail propagation, hit/miss return shape
  noted in decode.py comments (≤3 lines each, no behavior change); unrestorable-retained,
  pre-bind store, int32 keying listed as accepted limitations in tests/test_wave1b_m9.py
  docstring.

Tests: new tests/test_wave1b_m9.py 32 passed (stale-swap both modes, counters preserved,
bad-token no-mutation bitwise + miss counting, chat matrix per input class with model-call
count 0, scratch passes 3 refused / passes 1 unchanged). Baselines rerun: test_decode.py 20
collected (19 passed; 1 pre-existing pinned failure
`test_decode_freed_owner_lookup_misses_without_rebind` fails identically on HEAD — proven by
checkout test, untracked wave file, out of scope), KV-cache subset 2 passed, test_serve_openai
37 passed, test_format_head 7 passed. ruff check + format clean on touched files; mypy clean on
the 4 touched files (4 errors in gqa.py/kda.py belong to other uncommitted wave work in wt-v3).
No commit.

## freed-owner fix note (wt-v3, no commit)

`PrefixCache.lookup` (src/dormouse_train/model/decode.py:132-138) now checks the
owner weakref before serving entries: if `_owner_ref` is present and dead
(`ref() is None`), entries are cleared via `invalidate()`, `misses` increments
by 1, and `(0, None)` is returned. `hits` is unchanged (`lookup` never counted
hits; only a successful restore in `prefill_cached` does). This matches the
existing refused-owner miss path directly below it. `store()` (decode.py:154-156)
got the aligned guard: dead owner clears entries and stores nothing. Edge cases
unchanged: no bind yet (`_owner_ref is None`) and unweakrefable-with-checkpoint
binds (`_owner_ref is None`, `_owner_ok` via checkpoint_id) skip the dead check
entirely. `PrefixCache.invalidate()` already existed in the integrated tree
(decode.py:164; counters preserved, entries+bytes cleared) with coverage in
tests/test_wave1b_m9.py (stale-swap invalidate, empty-cache noop), so no
duplicate method or test was added.

Gates (CPU, threads=2, app venv + PYTHONPATH=src:../core/src:../dormouse-kernels/src):
tests/test_decode.py 19 passed/1 failed before -> 20 passed/0 failed after
(freed-owner test unmodified and passing). tests/test_wave1b_m9.py included in
the combined run: 52 passed total (20 decode + 32 m9). Subsets: test_bpb.py 17 +
test_bpb_gate.py 3 + test_bpb_rate.py 3 + test_sft_bpb.py 2 + test_sft.py 21 +
KV2 (test_reference_kernels.py kv_cache pair) all passed; test_serve_openai.py
37 passed; test_format_head.py 7 passed. ruff check, ruff format --check, and
mypy clean on src/dormouse_train/model/decode.py.

## RE-DEBUGGER A (semantics) — combined M9 Wave1b + freed-owner, integrated wt-v3 vs 1054289 (read-only)
Counts: test_decode 20p/0f; test_wave1b_m9 32p alone; combined 52p/0f (=20+32). Subsets exact: bpb17, KV2 (kv_cache pair), serve37, format7.
Diff scope mine: decode.py invalidate/live-id/token/scratch/freed (132-138,154-156,164,245-257,378-382,430-436,491); src/dormouse_train/tools/serve_openai.py validations; model.py:55 checkpoint_id declaration ONLY.
model.py OTHER hunks (M4-fix agent, not judged): per-block attrs removed ~217, live _is_mod_block/_is_plain_block properties 315-324 (uses 616,642).
Probe(a) freed owner nn.Module: alive lookup len64 snap; del+gc -> (0,None), misses 0->1, hits 0 unchanged, len0; dead-owner store keeps len0.
Probe(b) attr swap after session init: cold hit0, warm128; mul_(0.37)+checkpoint_id=ckpt-b -> hit0 (session id re-read ckpt-b), rewarm128, maxdiff vs cold-new 1.79e-07.
Probe(c) invalidate: len2/bytes49152 hits1/misses1 -> len0/bytes0 counters preserved; reprefill cold0 len2; direct store after invalidate works len1.
Probe(3) poisoned snap.token (wrong shape and wrong dtype): _restore=False, state bit-exact unchanged (pos130, token equal); prefill_cached hit0, hits unchanged, misses+1, finite.
Probe(4) serve own spots: bool in prompt list and NaN temperature -> single-form LoudError, counting-spy calls=0 (named matrix test_wave1b_m9.py:188-238 likewise calls=0).
Probe(5) scratchpad: passes=3 LoudError; passes=1 finite, maxdiff vs full forward 0.0, shape (1,20,128) equal.
Findings: none in M9/freed-owner scope. Residual accepted: in-place swap without checkpoint_id change needs explicit invalidate_cache() (decode.py:180-183,255-257).
Verdict: PASS A-m9combined.

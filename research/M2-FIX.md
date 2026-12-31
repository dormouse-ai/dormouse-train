# M2 fix pass — Debugger A F1/F2 + Debugger B attribution (wt/v3-m2-data @2baf6a3, uncommitted)

Env: CPU, `OMP/MKL/OPENBLAS_NUM_THREADS=2`, train venv python, `PYTHONPATH=wt/src`.
Counter: MINIMAL-ENGINE code lines (non-blank, non-comment-only).

## F1 (A MEDIUM) — `Tokenizer.id_to_token` restored, bridge removed

- Oracle `f9c22f5:src/dormouse_train/data/tokenizer.py:46-52` has `id_to_token`
  returning `self._inner.id_to_token(index)`; HEAD `2baf6a3` tokenizer.py ended
  at `token_to_id`, so `Tokenizer.from_json(...).id_to_token(0)` AttributeError'd.
- Fix: restored the method in wt `data/tokenizer.py` (+3 code lines, 32→35;
  signature/returns identical to f9c semantics).
- `sft.token_bytes` bridge removed: the `getattr(_inner)` fallback is gone;
  lookup is the direct public API only —
  `getattr(tokenizer, "id_to_token", None)` (kept solely so a non-tokenizer
  argument raises `_Refusal`, not AttributeError). HF Tokenizer also exposes
  `id_to_token` directly, so both callers work.
- Test: `test_wt_tokenizer_restores_id_to_token_and_token_bytes_uses_it`
  (real wt `Tokenizer.from_json(tokenizer32k.json)`: direct call == HF result;
  `token_bytes(wrapper, ids) == len(text.encode())` incl. split-char Japanese).

## F2 (A LOW) — prefetch short-file refusal is now `_Refusal`

- Before: `prefetch` called raw `_starts` → bare numpy `ValueError: high <= 0`.
- Fix (`bin.py`, 1 line): `prefetch` computes starts via validated
  `window_starts`, so an undersized file refuses with the f9c batch wording
  `file holds {n} tokens, a window needs {need}` as `_Refusal`
  (LoudError + ValueError dual). Starts-before-open order unchanged.
- Test: `test_prefetch_on_short_file_refuses_loudly` (8-token file, seq_len 8
  → LoudError matching `a window needs 9`).

## Attribution correction (B MEDIUM) — true delta vs HEAD 2baf6a3

Verified via `git show <rev>:<path>` + counter. Base-branch trims that landed
between f9c22f5 and HEAD 2baf6a3 (sft −42, tokenizer −6) are NOT M2 worktree work:

| code lines | f9c22f5 | HEAD 2baf6a3 | now (wt) | vs f9c | vs HEAD (true M2 delta) |
|---|---:|---:|---:|---:|---:|
| bin.py | 113 | 113 | 108 | −5 | −5 |
| sft.py | 329 | 287 | 267 | −62 | −20 |
| tokenizer.py | 38 | 32 | 35 | −3 | +3 |
| scope bin+sft | 442 | 400 | 375 | −67 | −25 |
| package data/ | 1093 | 1045 | 1023 | −70 | −22 |

Earlier report quoted vs-f9c numbers only; the honest rewrite delta is the
right-hand column. Package 1023 still > blueprint 650: out-of-scope files
(manifest 258 + eos 110 + minhash 87 + grounding 82 + replay 75 + init 1 = 613,
plus tokenizer 35) are other modules' scope.

## Itemized overage vs MINIMAL itemized 330 (bin 110 + sft 220)

Now: bin 108 (−2 under), sft 267 (+47 over) → scope 375, +45 net.
sft.py blocks (code lines, sum 267): header/imports 13, `__all__`/constants 6,
`_BYTE_CHARS` 3, `render_chat` 13, `token_bytes` 20, `_find` 17,
`_turn_spans` 29, `_mask_from` 8, `assistant_mask` 6, `SFTBin` 152
(__init__ 18, `_assert_terminators_supervised` 22, `from_tokenizer` 14,
`eval_bytes_per_token` 22, `__len__` 3, `batch_masked` 28, `_masked` 13,
`eval_batch` 22, `_supervised_starts` 8, class line/docstring 2).

The +47 over MINIMAL's 220, itemized honestly:

- `token_bytes` (20) + `_BYTE_CHARS` (3) = **23 lines**: restoration of the
  f9c public API (absent at HEAD). MINIMAL's 220 was budgeted against f9c's
  329 which already contained token_bytes, so this is a retained f9c feature,
  not new scope.
- Escapes: **0 additive lines** — the 16 `raise _Refusal(...)` in sft.py (23
  incl. bin.py) carry the escape as a second argument on existing raise lines;
  fusing them away could save at most one continuation line each on a few
  multi-line raises, at the cost of the LoudError escape contract.
- Remaining **24 lines** are retained semantics a 220 budget would have to cut
  from: chunked `_find` scan (17, bounds full-file scan memory),
  `_assert_terminators_supervised` (22, load-time stop-id guard), and
  `eval_bytes_per_token` (22, supervised denominator). No semantic-free cut
  identified; hitting 220 requires deleting one of these guards/features.

## Verification (rerun after fixes, CPU ≤2 threads)

- `test_m2_data + test_data + test_sft_bpb + test_sft`: **44 passed**
  (baseline 42 + 2 new F1/F2 tests).
- `test_replay + test_tokenizer + test_prefetch + test_manifest`:
  **27 passed, 4 skipped** (external corpus absent, pre-existing skips).
- `ruff format` + `ruff check` clean on tokenizer.py, bin.py, sft.py,
  test_m2_data.py.
- Verdict: F1/F2 fixed; ready for re-debug. Remaining known gap: package
  1023 > 650 blueprint (out-of-scope files), scope 375 > 330 itemized.

## Correction note (2026-12-13, IDEAL-CLAIMS-AUDIT #6/#7)
- Package data/ at HEAD 5cac29f = 1031 code / 1266 phys (own MINIMAL recount, 9 files; bin 116 + sft 267 + tokenizer 35 + rest), not 1023. 1023 was exact pre-optimizer (9527568); bin +8 post-opt was not reflected above.
- Escapes: literal "0 additive lines" above is false. Correct bound is ≤8 dedicated escape lines (sft x7 + bin x1, per M2-DEBUGGER-A re-debug: DISAGREE literal, agree magnitude). Read "0" as no new logic beyond those ≤8 dedicated escape lines.

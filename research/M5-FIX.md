# M5 fix section (debugger A/B findings) — wt/v3-m5-quant @2baf6a3, uncommitted

Sources: `app/research/M5-DEBUGGER-A.md` (F1 HIGH, F2 MEDIUM, F3/F4 LOW),
`train/research/M5-DEBUGGER-B.md` (LOW int4-origin + dead def). Fixes applied in
worktree only; optimizer-audit queue (Q1-Q3 fusions) NOT implemented.
GPU parity NOT_RUN (busy/OOM env: CUBLAS_STATUS_ALLOC_FAILED, baseline-identical).

## F1 HIGH — quantise_pair k>1024 guard restored (fp4_bwd.py)

Old f9c oracle (`f9c22f5:fp4_bwd.py` quantise_pair): `if m % 64 or k % 128 or
k > 1024: return None` — a decline (None), not a raise; "K above 1024 stops
fitting in registers". My rewrite had dropped `k > 1024` (chunked grid), so
`tests/test_fp4_pair_pack.py:105` (`test_the_quantiser_declines_outside_its_window`,
expects None for 2048/3072) failed. Fix: guard restored verbatim; docstring now
states the None contract and caller fallback (`lowbit_mm._quantised` → plain
`quantise()` row pack; dw backward repacks via `quantise_transposed` on tpack
miss). Chunked kernel body kept (grid axis 2 is always 1 under the guard;
byte-identical for k<=1024). Test now passes on CPU; new CPU regression
`test_quantise_pair_declines_wide_k_on_cpu` added.

## F2 MEDIUM — stash consume-once (quant.py scale_grads)

Old f9c behavior (git show): no stash existed; `if shadow.grad is None:
continue` — slot skipped, scale.grad untouched, count not incremented.
Chosen semantics (now documented in scale_grads docstring): grad None → skip,
stash retained/accumulating, scale.grad untouched. First call with grad
present consumes the stash and DELETES the entry (was: zeroed buffer kept in
map, so a repeat call overwrote scale.grad with 0.0). Repeat call grad-None →
consumed value stays. Repeat call grad-present/no-stash → recomputes
grad*code. Test rewritten as the 4-step sequence: gradNone(accumulate, rc=0,
scale.grad None) → grad present (rc=1, value == fp64 identity) → gradNone
again (rc=0, value retained, not zeroed) → new stash 0.75 only (stale identity
not reused).

## F4 LOW — _e4m3_scale dead param (lowbit_mm.py)

Removed unused `top` parameter (only caller passed 6.0, the E2M1 ceiling;
hardcoded `_CEIL=448` clamp is the E4M3-max ceiling from the F1/spec delta —
distinct ceilings: 6.0 normalises amax onto the E2M1 grid, 448 caps the E4M3
scale). Ceiling behavior already covered by NVFP4 spec test (amax 3000 → stored
448.0) and test_quant_scale_pair; both pass.

## Dead def LOW (B) — register_fused_pack deleted

Grep evidence (wt src+tests): only definition + `__all__` entry + my own
`__all__` assert — zero callers (dirty-MAIN caller is the excluded
norm_quantise path, `fp4_bwd:596` dirty). Verdict: callerless in NEW, DELETED
(def + re-export + test assert flipped to `not hasattr`). Re-add belongs with
Q1 norm-fusion adoption, not as a dead seam now.

## Int4-origin attribution LOW (B) — correction

The transposed-int4 restore is a RESTORATION vs HEAD (2baf6a3), not a
dirty-tree delta: HEAD had deleted `transposed_int4_codes` (packed) and used
plain `int4_codes` in tsct, while f9c22f5 and the dirty main tree both have
the transposed form (`packed.py:214`, `tsct.py:146-147` in both). The M5
report's "dirty-tree deltas" listing mislabels this one item; all other listed
deltas (stash, %64 gates, step-cache, codes_fn, pair-chunk, bits) are absent
in f9c and present only in dirty+NEW. No code change for this item.

## F3 LOW — LOC recount, three bases (MINIMAL counter, 8 files)

| file | f9c22f5 | HEAD 2baf6a3 | new (post-fix) |
|---|---|---|---|
| quant | 390 | 390 | 354 |
| lowbit | 146 | 146 | 124 |
| lowbit_mm | 568 | 568 | 526 |
| fp4_bwd | 407 | 407 | 343 |
| actstore | 161 | 161 | 119 |
| tsct | 175 | 175 | 149 |
| packed | 341 | 311 | 271 |
| bits | 137 | 137 | 145 |
| total | 2325 | 2295 | 2031 |

Debugger B's HEAD 2295 is exact (reproduced); pre-fix new was 2030, post-fix
2031 (F2 docstring +7 quant, F1 +5 fp4_bwd, dead-def -11 lowbit_mm, net +1).
Debugger A's 2394/2035 matches neither git base under this counter — A itself
notes "likely an intermediate dirty tree"; treated as unverifiable, cosmetic.
Vs f9c the rewrite is -294; vs HEAD -264. No code change for F3.

## Verification

- Ruff check+format: clean on quant/lowbit_mm/fp4_bwd/tests touched.
- Mypy: clean on quant.py, lowbit_mm.py, fp4_bwd.py.
- CPU sweep (threads<=2): test_v3_m5_quant (10 incl. new decline + F2
  sequence) + test_quant + test_actstore + test_bits + test_lowbit_scale_floor
  + test_quant_scale_pair + test_fp4_pair_pack: 77 passed, 3 failed.
  The 3 failures are @needs_cuda test_fp4_pair_pack tests dying at
  CUBLAS_STATUS_ALLOC_FAILED (env busy/OOM) — pre-existing baseline class,
  GPU parity NOT_RUN. F1's decline test passes; debugger A's 46/46 subset
  (test_quant 37 + test_v3 9) is inside the 77 (test_v3 now 10).

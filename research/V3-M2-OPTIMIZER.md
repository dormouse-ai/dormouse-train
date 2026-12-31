# V3 M2 data — optimizer audit (AUDIT-DONE-QUEUED, no code edited)

Scope: wt/v3-m2-data `src/dormouse_train/data/{bin,sft,tokenizer}.py` after the
F1/F2 fix pass. Read-only audit; microbench CPU-only, threads≤2, no GPU/training.
Load at probe time 39.97–41.89 on 20 cores (<60 gate), so the tiny probe ran;
numbers are noisy CPU proxies, NOT tok/s and NOT GPU step time.

## Baseline rows (measured this audit)

| file | raw lines | code (MINIMAL counter) |
|---|---:|---:|
| bin.py | 133 | 108 |
| sft.py | 302 | 267 |
| tokenizer.py | 48 | 35 |
| scope bin+sft | 435 | 375 (MINIMAL itemized 330, +45) |
| package data/ (9 files) | 1258 | 1023 (blueprint 650) |

Sync grep (bin+sft+tokenizer): `.item()` 0, `float(` on tensors 0, `bool(` on
tensors 0, `cuda`/`pin_memory`/`non_blocking`/`.to(device)` 0 — data layer has
zero device-sync surface by construction (all tensors are CPU). Only hits:
`bin.py:99 starts.tolist()` (host numpy→list inside prefetch thread),
`sft.py:215 targets[mask.bool()].numpy()` (eval setup path, CPU tensors),
tokenizer `decode` passthrough. No per-step host sync additions exist to remove.

Dtype headline: storage uint16 read-only memmap (default, nanoGPT layout);
outputs int64 (x/y/mask, trainer API, same `astype(np.int64)` as nanoGPT
`get_batch`); transients: int64 index (gather) / int16 delta in `_mask_from` /
bool masks. No float32/float16/bfloat16 storage anywhere in the three files.

Microbench (synthetic 4,000,000-token uint16 bin in /tmp, warm pages, median):
32×1024 gather 0.359ms vs slice-stack 0.372ms (parity, noise); 64×4096 gather
1.119ms vs stack 0.722ms (gather 1.55× slower); `window_starts` alone
65–71µs/call. Equality of gather vs stack outputs asserted in-probe.

## Ranked optimization queue

1. **speed/mem — replace fancy-index gather with slice-copy into a preallocated
   buffer.** Basis: probe above; at 64×4096 the int64 index alone is a 2.1MB
   transient and per-element fancy indexing loses to contiguous slice copies.
   Expected gain ~1.5× host batch assembly at large shapes, 0 at small shapes.
   Risk low (identical outputs; gate: test_m2_data numpy oracle + test_data).
   Note blueprint R4's final form is pinned/GPU prebuilt indices; this is the
   interim host path only.
2. **speed — 1-entry memo of `window_starts`**. Trainer pattern prefetches
   step k+1 then batches it, drawing RNG twice (inherited from f9c; measured
   65–71µs/draw ≈ 18% of small-shape host assembly, negligible vs a GPU step).
   Keyed memo on `(step,batch,seq,seed)` inside TokenBin is safe (read-only
   memmap, fixed len). Risk low; gate: determinism tests in test_sft/test_data.
3. **speed — persistent prefetch worker instead of thread-per-step.** Basis:
   current code spawns one daemon thread per `prefetch` call plus B
   `posix_fadvise` syscalls. Gain is thread-create scale (tens of µs/step,
   ESTIMATE unmeasured). Risk medium (lifecycle/fd bugs); gate: Debugger A's
   fd probe (50 prefetches, fd delta 0) must stay green.
4. **LOC — squeeze ~13 lines safely, still >330.** Candidates: direct
   `tokenizer.id_to_token` attribute (drop getattr+None-check, −2; type says
   Tokenizer, HF has it too — loses only the object()→_Refusal nicety),
   dedup sft window validation between `batch_masked`/`eval_batch` (−~5),
   docstring trims (−~6). Total scope ≈362, still +32 over MINIMAL 330.
   Risk low; gate: full M2 suites (44 + 27p/4s).
5. **speed (eval-only) — `token_bytes` length cache.** Python loop per
   supervised token; called once at eval setup, not per step. A dict cache
   helps repeated ids but adds ~4 LOC against budget. Deferred unless
   eval-setup profiling shows it mattering.
6. **mem (load-time) — `_mask_from` full-file transients.** int16 delta +
   bool mask ≈ 3 bytes/token peak at SFTBin load (100M tokens ≈ 300MB
   transient, ESTIMATE from dtypes). Chunked build could cap this; load-time
   only, boundary-join risk. Low priority.
7. **speed — vectorize SFT `_masked`.** Per-row Python loops over turns in
   window; cost unmeasured at production shapes (only hermetic tests run).
   Needs its own microbench before touching; boundary semantics are the risk.
   Gate: naive-mask/redraw tests must stay green.

## Explicit judgments requested

- **375 vs MINIMAL 330 (+45): no safe deletion reaches 330.** Itemized in
  M2-FIX.md: token_bytes+_BYTE_CHARS = 23 (f9c API restoration), escapes = 0
  additive lines, remaining 24 = retained semantics. The only deletions that
  could reach 330 are deleting `token_bytes` (23, breaks f9c API/tests) or
  `_assert_terminators_supervised` (22, removes a load-time guard that caught
  a real stop-id bug) — both semantic losses, not recommended. Safe squeeze
  is ~13 lines (queue #4) → ≈362.
- **`window_starts` overhead:** validation itself is ~free (two comparisons);
  the 65–71µs is the RNG draw every path needs for batch identity. Real waste
  is only the inherited double-draw in prefetch→batch sequence (queue #2).
- **`prefetch` overhead:** thread spawn + B advise syscalls per step,
  inherited from f9c and already fd-clean (Debugger A probe). Persistent
  worker (queue #3) is optional polish, not a correctness issue.
- **`token_bytes` bridge remnants:** none. `_inner` fallback deleted in the
  F1 fix; remaining `._inner` hits are tokenizer.py's own legitimate internal
  delegation (encode/decode/token_to_id/id_to_token). The one getattr at
  sft.py:56 is direct-API-only (queue #4 could drop it for −2).

## Verdict

AUDIT-DONE-QUEUED. Top item is queue #1 (slice-copy vs gather, measured
1.55× at 64×4096); everything else is tens-of-µs host polish or eval/load-time
only. No sync debt exists in the data layer. Re-debuggers A/B were running
concurrently; this audit edited nothing in the worktree.

## edit pass (queue #1 + #2 only, uncommitted on v3-m2-data @9527568)

Diff: `src/dormouse_train/data/bin.py` only, 12 insertions / 4 deletions.
LOC: bin code 108→116 (+8: slice-copy loop net +2, memo field/key/check +6),
raw 133→141; scope bin+sft 375→383. Items #3–#7 not implemented.

#1 `_shifted`: fancy-index gather replaced by preallocated int64 buffer filled
row-wise with contiguous memmap slices (`out[row] = buf[start:start+need]`).
No int64 index temporary (was 2.1MB at 64×4096).

#2 `window_starts` memo: 1-entry cache keyed `(seed, step, batch_size,
seq_len)` (file/len/dtype fixed per TokenBin instance, so no other
invalidation); validation still runs before lookup; copies returned both ways
so caller mutation cannot poison the memo (probe-verified).

Bitwise probe (before vs after, sha256 of x/y bytes, 20 entries): shapes
32×1024, 64×4096, 4×1, 1×1, 3×7 at steps 0/3 plus eval_batch and
window_starts values — **BITWISE EQUAL: True**.

Microbench (same synthetic 4M-token bin, CPU≤2 threads, load 35–39/20 cores,
medians noisy; memo-miss steps varied to isolate #1):

| shape | audit gather | audit stack | now slice-copy (miss) | now (hit avg) |
|---|---:|---:|---:|---:|
| 32×1024 | 0.359ms | 0.372ms | 0.284ms | 0.326ms |
| 64×4096 | 1.119ms | 0.722ms | 0.571ms | 0.432ms |

Slice-copy beats both prior paths at both shapes in this rerun (cross-run
comparison, load-labelled); memo-hit skips the ~65µs RNG redraw.

Gates: suite1 (test_m2_data+test_data+test_sft_bpb+test_sft) **44 passed**;
adjacent (replay/tokenizer/prefetch/manifest) **27 passed, 4 skipped**
(external corpus, verbatim pre-existing skips). Ruff format+check clean;
mypy bin.py clean. Ready for re-debug.

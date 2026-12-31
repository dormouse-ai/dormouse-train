# V3 M5 optimizer audit (quant module, AUDIT ONLY — no wt edits)

2026-12-13. Scope: `wt/v3-m5-quant` @2baf6a3 + uncommitted M5 rewrite (8 files).
Sequencing: debuggers A/B launched in parallel; this audit only queues work.
Load at audit: 39.9 (20 cores) — CPU probes kept tiny/2-thread, labeled proxy.

## 1. Baseline rows (recounted this audit)

| row | old HEAD | new (M5 rewrite) | method |
|---|---|---|---|
| code LOC, 8 files | 2295 | 2030 (-265) | MINIMAL counter (non-blank, non-#-only) |
| per file | quant390 lowbit146 lowbit_mm568 fp4_bwd407 actstore161 tsct175 packed311 bits137 | 347/124/537/338/119/149/271/145 | same |
| vs MINIMAL share 1220 | 2295 | 2030 (still +810 over) | allocation, see queue Q7 |
| host-sync hits (`.item(` `.cpu(` `.tolist(` `synchronize`) | 0 | 0 | grep, 8 files — claim VERIFIED |
| bare `float(`/`bool(` tensor syncs | 0 hot | 0 hot | actstore `error_stats` float()s are cold diagnostics; tsct `float()` is a python scalar; `bool(enabled)` python |
| bfloat16 tokens | 4 | 7 (`actstore:94,115,126,133,149,154`, `lowbit_mm:351`) | CODE-only (`torch.bfloat16|tl.bfloat16`, comments/docstrings excluded, integrated wt-v3; re-debug B correction) |
| float16 standalone tokens | 1 (lowbit gate) | 0 | gate widened to any-float |
| `.float()` casts | 8 | 9 (`actstore:65,67,85,103,112,113`, `lowbit_mm:128,515`, `fp4_bwd:261`) | +1 = CPU quantise twin staging |

## 2. CPU proxy microbench (MEASURED, tiny shapes, 2 threads, median 30)

Shapes: x[128,256], w[256,128]. CPU only — eager torch-op overhead dominates;
NOT representative of CUDA Triton launches. GPU numbers: NOT_RUN (protocol in Q8).

| op | us | vs dense mm |
|---|---|---|
| dense matmul x@w | 129.7 | 1.0x |
| fp4 quantise (CPU twin) | 1180.8 | 9.1x (many eager ops; Triton = 1 launch) |
| naive dequant+matmul (CPU) | 469.6 | 3.6x |
| packed ternary CPU-ref (unpack+linear, 1 row) | 276.8 | dense read same shape 39.9us |
| actstore store+load | 1725.8 | plain clone 15.7us (110x, op-chain overhead) |

Reading: at tiny shapes every M5 CPU path is launch/opcount-bound, not math-bound.
The GPU-relevant quantities are kernel count + bytes/pass (queue below), which
this probe cannot rank. quantise_pair/packed GEMV are CUDA-only: CPU numbers
above are their torch twins/reference paths, labeled CPU proxy per brief.

## 3. Ranked queue (vs BitNet b1.58 / NVFP4 spec / torch scaled_mm references)

Q1. **norm_quantise adoption — CANDIDATE, scope change, do not implement here.**
Dirty-tree reference: `train/model/fp4_bwd.py:514+` (`_norm_quant_kernel`,
`norm_quantise`/`residual_norm_quantise`) + `train/model/fused.py:182,209`
callers. Cost: ~+180 code lines in fp4_bwd + fused wiring (against an already
over-share LOC 2030 vs 1220). Benefit (ESTIMATE at prod shapes [8192,768],
25 norm calls/step): removes norm-materialise write (bf16 12.6MB/call) + cast
pass + requantise read (12.6MB/call) ≈ 630MB/step traffic; NO-BF16 §8 puts the
whole quantise/pack cluster at ~18ms/step eager with fusion residual ~2ms.
Risks: dirty kernel is K≤1024 (whole-row RMS) — d_model 1536 configs need a
chunked-row fallback or refusal; bf16 normed write-back must match the
materialised norm bit-for-bit (kernel rounds via bf16 cast — parity gate vs
`fused.py` eager path required). Verdict: highest traffic value in queue, but
it is a fused.py/M4-scope change, not an M5-internal optimization. Queue for
owner decision with GPU parity + tok/s gate; do not fold into M5 silently.

Q2. **actstore single-pass Triton store (eliminates `actstore:65` fp32 staging).**
Current eager chain on CUDA: reshape+float() (25MB fp32 staging at prod),
amax, div, bucketize, pack, bf16 scale — ~6 passes over [8192,768] per
checkpointed segment (ESTIMATE ~150MB traffic/call vs 1-pass ~16MB). A Triton
store mirrors `quantise_pair`'s row kernel (amax+bucketize+pack in registers,
store bf16-rounded scale). Saves the largest `.float()` site class. Medium
LOC (+~40 kernel lines, -~10 python). Gate: existing actstore exactness tests
(load == level×stored-scale) must stay bit-exact.

Q3. **packed int4 pack via bucketize instead of argmin broadcast.**
`packed._int4_pack` builds [rows,32,8] abs-diff tensor per pack build (cached
per weight version, decode path only — amortized, low rank impact). Bucketize
(bounds table, as actstore) removes the allocation but flips exact-midpoint
ties (argmin→lower level, bucketize→upper): needs an explicit tie rule +
dense_int4 parity test. Low priority: build-time only, not per-token.

Q4. **int8/fp8 arm retention (deletion ruled out under current constraints).**
Production configs in wt tree: 73× `lowbit_mode="nvfp4"`, 9× `"off"`,
0× int8, 0× fp8 (grep configs/). `lowbit_backward` unset (default off) in all.
Deletion would save ~64 code lines (2 Triton kernels + matmul branches + CPU
twins) but breaks public `set_mode("int8"/"fp8")`, `config_validate.py:86`
acceptance (outside M5), and `test_the_eight_bit_weight_operand_is_exact`.
NO-BF16 keeps INT8 as named second tier. Recommendation: KEEP arms, treat as
tier-2 fallbacks; revisit only with a config-surface change in core owner.
Related: gaussian threshold mode has no src caller outside quant/packed
(cache key) — dead-ish but public; width STE is live (`trainer.py:166,521`).

Q5. **ceiling-448 branch: keep, cost negligible.** One `tl.minimum` per
row-scale in 5 kernels vs amax reductions; CPU twin one clamp_max. Removing it
reintroduces the measured overflow mis-scale (test_quant_scale_pair, amax 2700/
3000 → scale 256 vs 448). No queue action.

Q6. **Remaining `.float()` sites, disposition.** Hot: `actstore:65` (Q2),
`lowbit_mm:128` CPU-twin only (CUDA unaffected), `lowbit_mm:515` fp8-arm only
(dead in prod configs, Q4). Cold/once: `fp4_bwd:261` seed (once per call
site), actstore error_stats diagnostics (their job is host floats). No other
staging sites in the 8 files.

Q7. **LOC over-share (2030 vs 1220): where the lines are.** Forced Triton
kernel bodies ≈600 code lines (lowbit_mm quant×3+fill, fp4_bwd×4, packed
GEMV×2) — these are the "one implementation per op" kernels the blueprint
kernel/ budget (1200) also has to hold alongside RMSNorm/KDA/Adam. MINIMAL
1220 was an allocation estimate assuming deduped arms; Q4 arms + Q1 candidate
(+180) push the other way. Any LOC convergence needs an owner decision on
Q4/Q1, not silent trimming. No action proposed inside M5.

Q8. **GPU protocol (NOT_RUN).** Free-window gate: `nvidia-smi` idle + CUBLAS
alloc succeeds (today: alloc fails in this env, baseline-identical).
Ops/shapes: quantise_pair + _quant_fp4_kernel [8192,768] & [8192,3072] bf16→fp4;
packed GEMV [1,768]×[768,3072] fp32; actstore store/load [8192,768]; baselines:
torch scaled_mm fwd (483 TFLOP/s reference, SPEED-100K) and cuBLAS dense.
Metric: median us, 50 iters, same-window A/B vs HEAD kernels.

## 4. C++ carry verdict (from M5 check, unchanged)

`microsoft/BitNet:src/ggml-bitnet-mad.cpp` + `ggml-bitnet-lut.cpp` (MIT) are
ggml inference GEMV (LUT/CPU decode). No local C++ tree (`dormouse-kernels/src`
is Python/Triton, Apache-2.0). Same-shape protocol (Q8 shapes, CUDA C++ ext vs
Triton) NOT_RUN. Verdict: DEFERRED — inference-only kernels do not cover the
training quantise+STE+scaled_mm contract; revisit only if a CUDA C++ GEMV
candidate posts same-shape numbers on the Q8 protocol.

## edit Q2 (2026-12-13) — actstore 1-pass Triton store IMPLEMENTED

Implementation (wt/v3-m5-quant @67f60cc follow-up, uncommitted):
`actstore._store_fp4_kernel(X, OUT, SC, N, NG, BLOCK=1024, GROUPS=32, GB=32)`
— one program per 1024 flat elements (32 groups), amax per group via
reshape (32,32), scale = bf16(clamp(amax/6,1e-30)) then bucketise in
registers, codes packed 2/byte in-register (tl.split), bf16 scales written
directly. `store_fp4` dispatches CUDA+Triton→kernel, else the unchanged torch
path (CPU semantics/code untouched). Public API/state_dict unchanged
(actstore holds no params).

Passes before→after (CUDA prod [8192,768]): ~6 eager passes incl. fp32
staging copy (25.2MB write + amax/div reads) → 1 kernel, input read once as
bf16 (12.6MB), codes (3.1MB) + scales bf16 (0.4MB) written. No speed claim
made (no same-window bench run).

Parity gate PASSED on pinned free GPU1 (30MiB used, RTX 5060 Ti,
CUDA_VISIBLE_DEVICES=1): old torch store vs new kernel — packed bytes EQUAL,
scales EQUAL, load maxdiff 0.0 on [8192,768] bf16, [8192,3072] bf16, [4096,768]
fp32, [3,64], [2,96], [1,32] (incl. zero/tiny/3000 rows). Two bitwise traps
found and fixed during the gate: (1) torch.bucketize tie rule is strict-
boundary-lower-level, not `>=`; (2) Triton fp32 division rounds across exact
boundaries (1540/6291456 elems off-by-one), so bucketing compares |x| vs
bound*scale (exact in fp32) instead of dividing. NaN inputs diverge by
design note (comparisons→level 0 vs bucketize→top); activations finite.

Tests: CPU sweep threads<=2 (actstore+test_v3+quant+bits+lowbit-floor+
scale-pair, -k 'not gpu'): 75 passed (incl. new GPU parity test, ran here
since CUDA visible; skips on CPU-only hosts). Ruff+mypy clean
(repo-standard Triton mypy header added to actstore). Census recount
(whole-file + added-lines vs 67f60cc): host-sync patterns
(.item(/.cpu(/.tolist(/synchronize) = 0 whole-file and 0 added; float( =
13 whole-file (pre-existing, unchanged vs 67f60cc = 13) and 0 added. LOC: actstore code 119→181 (+62; kernel+
dispatch+docstring), 8-file total 2031→2093 vs HEAD-base 2295.

## 5. Summary

Baselines verified (LOC/sync/census recounts match M5 report). Top queue:
Q1 norm fusion (scope-change candidate, ~630MB/step ESTIMATE, +180 LOC) >
Q2 actstore fused store > Q3 pack bucketize. int8/fp8 and ceiling stay.
AUDIT-DONE-QUEUED.

## Correction note (2026-12-13, IDEAL-DTYPE-SYNC-AUDIT D1)
- bfloat16 tokens "3" (section 1 above; this file said lowbit_mm:364, which matches neither tree): that count was the pre-Q2 8-file token census (wt-v3/HEAD actstore:67,72 + lowbit_mm:351). Own recount in wt/v3-m5-quant dirty tree (post-Q2 Triton store): RAW bf16 occurrences 17 over the 8 quant files, CODE-only 6, torch.bfloat16 x4 (actstore.py:128,144,149 + lowbit_mm.py:351), tl.bfloat16 x2 (actstore.py:94,115). CODE/torch totals agree with the dtype audit (which quoted RAW 15 at its audit-time dirty state). `.float()` = 9 unchanged.

# Dtype ledger: wt-v3 vs f9c22f5 (SWAP `dtype_no_worse`)

2026-12-13. Scope: `src/dormouse_train/**` under `/home/sehaxe/dormouse2/wt-v3`
(new) and `/tmp/compare-old-f9c22f5` (old, f9c22f5). CPU only, threads<=2, no
commit.

## Reproduced counts (harness method)

```
python tools/dtype_audit.py --root <root> --json     # run from /home/sehaxe/dormouse2/train
```

| class | old | new | delta |
|---|---:|---:|---:|
| fp32_storage | 122 | 140 | +18 |
| bf16 | 39 | 41 | +2 |
| fp16 | 11 | 10 | -1 |
| fp32_string | 5 | 5 | 0 |
| fp32_register (allowed) | 38 | 40 | +2 |
| autocast_bf16 | 1 | 1 | 0 |

Headline gate: fp32_storage 140 > 122 FAIL, bf16 41 > 39 FAIL. The audit
counts code-hit *lines*, not elements; a line can hit two classes.

## Method

- `dtype_audit.py` (sibling of the harness) tokenizes each file and keeps only
  lines with a code token; a hit is one `(line, class)` pair.
- Per-file line mapping old->new by `difflib.SequenceMatcher` on the file lines.
  A new hit is "extra" when its line is not an exactly-mapped old hit line.
  "Dropped" is the symmetric case.
- Classes: **(i)** same old site moved/renamed/reformatted; **(ii)** genuinely
  new code; **(iii)** false positive: the hit is not storage (compute cast,
  accumulation register, dtype declaration, numeric limit, small constant).

## fp32_storage extras (37; drops 19; net +18)

| new site | hit | class | old site / evidence |
|---|---|---|---|
| model/actstore.py:169 | `scales...float()` dequant | i | old actstore.py:122, same expression inlined |
| model/decode.py:44 | `sdtype = ... float32 if bf16/fp16` | i | old decode.py:53 (`state_dtype` renamed) |
| model/decode.py:300 | `heads.float() * scale ...` | i | old decode.py:244, reformatted |
| model/decode.py:305 | `st.v.float()` | i | old decode.py:253, reformatted |
| model/fused.py:243 | `_work_dtype` returns fp32 | iii | new helper returns a dtype only; no tensor allocated (matmul accumulators) |
| model/gqa.py:33 | `freq = ... arange(float32)` | i | old gqa.py:116 |
| model/gqa.py:34 | `angle = outer(arange(float32), freq)` | i | old gqa.py:117 (`pos` merged into `outer`) |
| model/kda.py:47 | `finfo(float32).tiny` | i | old kda.py:103 (`margin` folded to 2.0) |
| model/kda.py:55 | `finfo(float32).max` | i | old kda.py:112 (`product_floor` refactor) |
| model/kda.py:244 | `work_x = x.to(float32)` | i | old kda.py:353 (`.float()` respelled) |
| model/lowbit_mm.py:114 | `torch.tensor(_BOUNDS, dtype=float32)` | iii | 7-element bucketize constant, not model storage |
| model/lowbit_mm.py:121 | fp8 -> fp32 upcast of a row scale | iii | compute before clamp; no storage |
| model/lowbit_mm.py:127 | `xf = x.contiguous().float()` | iii | transient compute copy in the CPU twin |
| model/lowbit_mm.py:461 | `torch.sum(..., dtype=float32)` | iii | accumulation dtype = allowed register class |
| model/lowbit_mm.py:465 | `torch.sum(..., dtype=float32)` | iii | accumulation dtype |
| model/lowbit_mm.py:467 | `torch.sum(..., dtype=float32)` | i | old lowbit_mm.py:534, now the `else` branch |
| model/model.py:97 | `torch.full((passes-1,), value, dtype=float32)` | ii | new per-pass scalars Parameter; negligible scalar, prod casts model to bf16 (trainer.py:199) |
| model/packed.py:75 | `torch.tensor(_SIGNED_LEVELS, dtype=float32)` | i | old packed.py:179 |
| model/quant.py:335 | `zeros_like(scale, dtype=float32)` stash | ii | new `stash_dscale`; scale-sized fp32 accumulator (cancellation guard, see its docstring) |
| model/quant.py:337 | `held[1].add_(value.to(float32))` | iii | accumulation into the stash; compute |
| optim/eightbit.py:228 | `("m_scale", torch.float32)` | iii | dtype entry of the load layout tuple, consumed by `value.to(dtype)`; allocation is old:113/114 -> new:114/115 (i) |
| optim/eightbit.py:229 | `("v_scale", torch.float32)` | iii | same |
| optim/flip.py:123 | `flips = zeros((), float32)` | i | old flip.py:194 (`parameter` renamed) |
| optim/flip.py:124 | `reversals = zeros((), float32)` | i | old flip.py:195 |
| optim/muon.py:82 | `work = x.to(float32) / spectral_bound(...)` | i | old muon.py:131 (normalization inlined) |
| optim/rowlr.py:30 | `_median` helper | i | old rowlr.py:54 and :80 collapsed into one helper (net -1) |
| optim/rowlr.py:100 | `rows = before + (after-before)*scale` | i | old rowlr.py:121 (`after` inlined) |
| train/gradclip.py:65 | `worst = ones((), float32)` | i | old gradclip.py:95 |
| train/dist.py:210 | `buf = zeros(size, dtype=float32)` | ii | new v3 file, no old counterpart; owned by another agent |
| train/dist.py:227 | `send_buf = ones(size, ...)` | ii | same |
| train/dist.py:228 | `recv_buf = empty(size, ...)` | ii | same |
| train/dist.py:318 | `zeros(sum(numel), dtype=float32)` | ii | flat-grad buffer, real storage; same owner |
| train/dist.py:321 | `self.flat = empty(0, ...)` | ii | same |
| train/dist.py:330 | `dtype=torch.float32` | ii | same |
| train/dist.py:346 | `target.copy_(p.grad...to(float32))` | iii | compute copy into the flat buffer; same owner |
| train/dist.py:363 | `flag = local_ok...to(float32)` | iii | all-reduce flag; same owner |
| train/dist.py:372 | `total + p.grad...to(float32).sum()` | iii | checksum accumulator; same owner |

## bf16 extras (10; drops 8; net +2)

| new site | hit | class | old site / evidence |
|---|---|---|---|
| config_load.py:42 | `("model", "activation_store"): "bf16"` | i | old config.py:85 default moved into the defaults table (old config_load.py:154 also rewritten) |
| model/actstore.py:94 | `sf = step.to(tl.bfloat16).to(tl.float32)` | i | old actstore.py:99, same bf16 round-trip in the Triton kernel |
| model/actstore.py:115 | `tl.store(SC+gids, step.to(tl.bfloat16))` | i | old actstore.py:104, bf16 scale write (storage pre-existed) |
| model/actstore.py:126 | `torch.empty(..., dtype=bfloat16)` | i | old actstore.py:104, empty-input scale buffer |
| model/actstore.py:133 | `scales = torch.empty(ngroups, bfloat16)` | i | old actstore.py:104, bf16 scale buffer |
| model/decode.py:44 | hits bf16 in the dtype test | i | old decode.py:53 (same line as fp32 row) |
| model/kda.py:244 | hits bf16 in the dtype test | i | old kda.py:353 (same line as fp32 row) |
| train/trainer.py:193 | `if config.train.shadow_dtype == "bf16"` | i | old trainer.py:172; trainer.py excluded (other owner) |
| train/trainer.py:199 | `"shadow_dtype='bf16' needs CUDA"` | i | old trainer.py:178; excluded |
| train/trainer.py:202 | `model = model.to(torch.bfloat16)` | i | old trainer.py:181; excluded |

The actstore bf16 scale tensor is the same storage the old torch path
produced (`.to(torch.bfloat16)` at old:104); the +4 is a line split across
the Triton kernel (allocate + store + round-trip), not a new bf16 tensor.
bf16 is the sanctioned scale format: `NO-BF16.md` section 3 (c) measured
that FP8 scales zero at small magnitudes, so scales go bf16-ledgered.

## Per-file net

fp32_storage: fused +1, lowbit_mm +5, model +1, quant +2, eightbit +1,
rowlr -1, train/dist +9. All other files net 0.
bf16: actstore +4 (line split, same storage), config -1, lowbit_mm -1,
all other files net 0.

## Ledger notes for (ii) left in place

- `model/model.py:97` - per-pass scalar Parameter. Hierarchy allows fp32 for
  negligible scalars (a handful of elements); bf16 would change training
  numerics for no storage win. In bf16-shadow prod the model cast at
  trainer.py:199 makes it bf16 steady-state.
- `model/quant.py:335,337` - stash of dense-identity scale grads. The docstring
  says fp32 is deliberate: `sum(dt*code)` on quantised dt amplifies error by
  cancellation. bf16 accumulation would weaken exactly the guarded quantity.
- `train/dist.py:210,227,228,318,321,330,346,363,372` - new v3 comm code, file
  owned by another agent. 318/321/330 are the real flat-grad storage; the rest
  are probe buffers, copies and accumulators.

## Fixes applied

None. Every extra is either a mapped old site (i), a non-storage/register hit
(iii), or a small fp32 tensor the hierarchy explicitly allows or that cannot
move to bf16/fp4 without weakening numerics (ii). No real fp32 storage in this
scope has a parity-preserving lower-precision replacement.

## Verification

- Recount after the audit: `dtype_audit.py --root wt-v3 --json` -> fp32_storage
  140, bf16 41 (unchanged; no source edits).
- Targeted tests: see the task report.

## Second-opinion pass (subagent, 2026-12-13)

Scope: the residual fp32 code-hit extras in `model/{fused,lowbit_mm,model,quant}.py`
and `optim/eightbit.py`. Method: read each hit's dataflow; (A) only where a parity
test is writable. Result: 0 A, 8 B, 1 C; no source edits.

- `fused.py:243` - B (not storage): dtype selector; the fp32 tensors it types are
  per-call work copies/matmul accumulators (`fused.py:269-275`, `294-298`) cast
  back to `x.dtype`. bf16 work rounds matmul operands: no parity.
- `lowbit_mm.py:114` - B: 7-element bucketize constant, not model storage.
- `lowbit_mm.py:121` - B: e4m3 -> fp32 upcast is exact (e4m3 is a subset of
  bf16), m-element value consumed by a division in the same call, nothing persists.
- `lowbit_mm.py:127` - B: transient CPU-twin compute copy; does not escape.
- `lowbit_mm.py:461,465,467` - B: `torch.sum` accumulation dtype; the
  m-element dscale is a register/accumulator-class result.
- `model.py:97` - B: negligible scalar Parameter, `loop_passes-1` elements;
  default `loop_passes=1` (`config.py:76`) makes it a 0-element tensor. bf16
  would round the learned gate for no storage win.
- `quant.py:335` - C: per-step accumulator for dense-identity scale grads.
  Measured (2048x4096 terms): cancellation `|sum|/sum|t|` = 0.028; fp32 rel
  error 1.2e-7 vs bf16 3.5e-3 (29k x), worst element 18x off in bf16. bf16 also
  breaks `test_v3_m5_quant.py:86` (stashed path, fp64 dense reference, rel=1e-4)
  and `:102,105` (stashed scalar, rel=1e-5).
- `quant.py:337` - B: `add_` accumulation into that stash; compute.
- `eightbit.py:228,229` - B: dtype entries of the load layout tuple, consumed by
  `value.to(dtype)` at `:318`; no tensor is allocated there. The `:114/:115`
  block scales are old-mapped storage: bf16 measures 1.6e-3 relative dequant
  error (max 1.5e-2) against the 7.9e-3 int8 code step, i.e. a systematic
  per-step moment bias -> C, not A.

Recount 2026-12-13: whole tree fp32_storage 131, bf16 42. Differs from the
140/41 snapshot because other agents edited `train/*` concurrently; the five
files above are unmodified and their hit lines are unchanged.

| train/dist.py:71 | `_COMM_DTYPE = torch.bfloat16` | non-storage | module-level comm dtype constant, no tensor allocated (flat/probe/ping-pong buffers alias it); bf16 allreduce = one sum + one mean rounding: vs fp64 (4096 grads, 2 ranks) max rel 0.0068 = 1.74 bf16 ulp on fp32 inputs and 0.0039 = one ulp on production bf16 grads; 200 identical-seed steps fp32-vs-bf16 buffer last-10 mean Δloss 4.2e-5 (max 3.3e-4) vs 0.02 gate; presence/MIN int64; checksum fp64 negligible scalar (the 1e-4 tolerance would be masked by bf16 sums) |


## sub-fp4 campaign note (2026-12-14)

Scope: `model/decode.py`, `model/actstore.py` (sub-fp4 storage campaign, no commit).

- `model/decode.py` `_GQAState.__init__` int8 arm: `ks`/`vs` are
  `torch.ones(..., dtype=torch.float32)` - one fp32 scale per 32 KV elements per
  head/position. This is real storage: at max_seq 2048, n_kv 2 it is 32 KiB
  against 512 KiB of int8 codes (6%); a bf16 scale would halve it to 3% but add
  its own 0.4% relative error on top of the code's 0.4%. The fp4 arm stores
  bf16 scales, actstore's sanctioned format.
- `model/decode.py` `_quant_int8`/`_load_int8`: `.float()`/`.to(torch.float32)`
  are compute casts inside the codec (rows are divided/multiplied by their
  scale in fp32); the exported tensor is the model dtype.
- `model/decode.py` `_gqa_step`: `heads.float()`, `k_all.float()`,
  `v_all.float()` are the pre-existing matmul operand casts (old
  decode.py:300/305), unchanged in expression.
- `model/actstore.py` `_load_fp4_kernel`: `signed * scale` is fp32 register
  math; the kernel writes the output dtype directly and replaces six eager fp32
  temporaries, so fp32_storage at this site goes down, not up.

The existing decode.py rows above moved because the state classes and the codec
helpers were added before them; the expressions they name are unchanged. Recount
with `dtype_audit.py --root wt-v3 --json` when the tree settles.

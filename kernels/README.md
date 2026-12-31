# kernels/ — pilot skeleton (not wired)

Single home for kernel implementations in the new engine: **one
implementation per op**. Nothing in `src/` imports this package yet. A
kernel is promoted by *replacing* the production path, never by coexisting
with it behind a flag. Eager/reference twins live only in the external
`verify/` harness (parity vs reference, Lean specs, sync-grep gate).

Budget: ENGINE-PRO.md `kernel/` = 1,800 LOC (research/ENGINE-PRO.md:71).
Current kernel-shaped code totals ~3.4k LOC because several ops exist
twice (torch reference + Triton) and `quantise` exists three times; the
folder fits the budget only after those duplicates collapse to one impl
each. That dedup *is* the promotion work.

## Pilot

`rmsnorm.py` — copied (not moved) from the eager fallback at
`model/fused.py:173-187` (`norm`), math `x * rsqrt(mean(x^2)+eps) * w` in
fp32. The production path (`RMSNorm` → `fused.norm` →
`dormouse_kernels.fused.rmsnorm` Triton when available) is untouched.

Parity (CPU, 2026-12-12, vs `fused.norm` with `set_fused(False)`):
fp32/bf16 × shapes (4,64), (2,3,128) — max rel err 0.0, `torch.equal`
True on all four. GPU parity: NOT MEASURED (no free GPU window; see
research/ENGINE-COMPILE.md).

## Mapping: current kernel file → kernels/ target (ENGINE-PRO budget line)

| current file | LOC | kernels/ target | ENGINE-PRO.md:71-73 line |
|---|---:|---|---|
| `model/fused.py` (switch + torch twins; Triton in external `dormouse_kernels.fused`) | 236 | `norms.py` (rmsnorm pilot here), `glu.py` | "norms/clip/EMA epilogues" |
| `model/lowbit_mm.py` (`quantise:337`, `scaled_mm` fwd/dx/dw Triton) | 741 | `lowbit_mm.py` | "`scaled_mm` (fwd/dx/dw as `lowbit_mm.py`)" |
| `model/fp4_bwd.py` (`quantise_rows/transposed/pair` Triton) | 497 | `lowbit_mm.py` (absorbed; one quantise) | "`fp4_bwd.quantise_pair`" — dedup target |
| `model/quant.py` (ternary quantise + `_foreach` scale_grads) | 608 | `quantise.py` | "`quantise`" |
| `optim/eightbit_triton.py` (bucket update kernel) | 364 | `adam8bit_bucket.py` | "`eightbit_triton.py:143-202` batched update" |
| `optim/eightbit.py` (coeff-table pattern, host loop) | ~800 | `adam8bit_bucket.py` (host parts stay in optimizer, kernel launches move) | R2 coeff-table (`eightbit.py:736-760`) |
| `train/paramtail_triton.py` (clip epilogue) | 245 | `clip_epilogue.py` | "norms/clip/EMA epilogues (`paramtail_triton.py`)" |
| `train/gradclip.py`, `train/ema.py` (fused epilogues, zero-sync) | — | `clip_epilogue.py`, `ema.py` | "PerParamClip + EMA stay as fused descriptor-table kernels" (ENGINE-PRO.md:76) |
| `model/packed.py` (packed ternary Triton helpers) | 416 | `quantise.py` (absorbed) | "`quantise`" — dedup target |

Sum of the table ≈ 3.4k LOC vs the 1,800 LOC budget: promotion deletes
the torch twins from engine core (they move to `verify/` as references)
and merges the three quantise variants into one. The Triton kernels in
`lowbit_mm.py`/`fp4_bwd.py`/`packed.py` already have the signatures
ENGINE-PRO.md:72 names as the contract; `kernels/` keeps those signatures.

# Non-GEMM kill plan, 650M step (step 1250 ms eager / 1185 ms graph)

Scope: read-only code attribution. No GPU run, no edits under `wt-v3/src`.
Data: `runs/speed_window_20261224_222428/01_profile_dense/summary.json` (dense, lowbit_backward=off,
ternary_native, nvfp4 forward, grad_checkpoint, 8192 tok/step).

## 1. Attribution of top non-GEMM ops (file:line)

| op (summary, ms) | source | why |
|---|---|---|
| pow 24.75, reduce 18.1, part of div/mul/add | `model/loops.py:97-121` `_rms`/`_vhat`/`_mix` | `_rms` uses `x.float().pow(2).mean`; `_vhat` casts `v.float()` then `_rms` casts again; 109 `_vhat`/fwd + 104 replay = 213 pow calls (matches pow kernel 213). |
| AttnRes mul/sum/cast/div, ~200-250 ms total | `model/model.py:547-575,605-681`, `model/loops.py:112-121` | 30 depth sites (3-4 candidates each) + final; fp32 hats/muls/softmax; every `read_segment` checkpointed, so backward replays all mixes. `_mix` returns fp32 then `.to(bf16)` (`loops.py:121`); `attn_out.to(running.dtype)` casts KDA fp32 output at `model.py:594,603,627-630`. |
| div 1900 calls, 68.5 ms CUDA / 270 ms CPU | `train/gradclip.py:83` (503), `model/quant.py:131` (196: 176 prepare + 20 beta), `model/loops.py:104` (213 fwd + bwd), `model/kda.py:239-240`, `model/lowbit.py:44` | CPU is per-op launch/dispatch in eager; graph replay removes it. GPU time is real. |
| mul 163 ms, copy_ 147 ms | `loops.py:104,116-120`, `lowbit_mm.py:319-321,509`, `quant.py:131-134`, `lowbit_mm.py:290-299`, `lowbit.py:42-48`, `gradclip.py:76-88`, `step.py:42-50` | AttnRes fp32 muls + casts; prepare recodes 176 weights through bf16 -> fp32/div -> int8 -> uint8 nibble -> bf16; `_Int4STE` block 0 argmin/gather on 42.8M weights every forward+recompute; per-param clip/scrub copies. |
| copy_ conversions bf16<->fp32 48.9 + 21.5 | `loops.py:99,104,108,115,121` (double cast in `_vhat`), `kda.py:243`, `dormouse-kernels/.../engine/kda_fla.py:88-91` | 695 bf16->fp32 casts: ~487 from AttnRes; KDA `work_x` fp32; FLA adapter `.float()` of q,k,v,beta and fp32 `log(alpha)`. |
| Memcpy DtoD 43.2 (1763) | `kda.py:186-188` `repeat_interleave(10)` k and v; `gqa.py:79-84` contiguous; `kda.py:236-237` conv/transpose; allocator copies | KDA materializes [1,20,2048,64] k/v 40x/step; GQA FLA transposes contiguous. |
| sum 911 calls, 28.6 ms | `loops.py:99,116`, `quant.py:90-98,334-363` | AttnRes dot/mean; `scale_grads` does full `shadow.grad * code` then `.sum()` for 176 weights (650M elems, 16.7 ms phase). |
| add_ 1436, add 533 = 55.6 ms | `loops.py:118-120`, `model.py:594,603,627-630`, `gradclip.py:84`, autograd accumulation | AttnRes weighted sums/residuals; 503 scalar `scaled +=` add_ in clip; bf16 residual adds. |
| prepare 46.7 ms | `model/lowbit_mm.py:302-329`, `quant.py:131-134`, `lowbit_mm.py:290-299` | `force=True` rebuilds 4 artifacts/weight for 176 modules every step: ternary_codes (div/round/clamp/int8), weight_codes (uint8 bitops+pack), bf16 code cast, scale table. ~10 passes/weight. |
| param_clip 71.6 / finite 21.9 / scrub 6.8 / clip_norm 5.8 | `train/gradclip.py:71-88`, `train/step.py:31-39,42-50,179-208`, same in `train/graph.py:318-335` | 503 params x ~15 scalar CUDA ops = ~7.5k launches; `abs()` allocates a full copy of each grad; finite: 503 x `isfinite(grad).all()`; scrub: `mask.to(grad.dtype)` re-cast inside loop 503x + 1006 kernels; clip_norm: 2 full passes. |
| GLU 19.8 fwd + 16.6 bwd | `model/block.py:217-219`, `dormouse-kernels/.../fused.py` | already one Triton kernel each; 60 fwd calls = 30 real + 30 checkpoint replay (9.9 ms is replay). |
| block 0 int4 dequant, hidden in mul/copy | `model/lowbit.py:31-57,82-92` | `hi_precision_blocks=1`: 15 `NativeInt4Linear`; when grad enabled, `int4_quantized` runs argmin/gather/expand every forward and every recompute (30x/step, 85.6M weight elems). No cache, no prepare hook. |
| routed expert waste, hidden | `model/moe.py:1014-1070`, `lowbit_mm.py:387-391` | config `moe_experts=1`: capacity path still sorts/gathers/scatters 8736 rows (6.6% waste) and M=8736%64=32 forces 42 `torch.cat` pads (g and xf) in fp4 backward, +0.4 GiB peak. |
| CE fallback, ~10-15 ms hidden | `model/loss.py:123-143` | `fused_ce` requires fp32 logits; factored head under autocast returns bf16 -> eager `F.cross_entropy`, log_softmax materialized 8x/step (fwd+replay). |
| KDA 71.3 ms kernels + surrounding | `model/kda.py:231-294`, `dormouse-kernels/.../kda_fla.py:88-102` | `ChunkKDAFunction` 38.9 fwd (20 calls = fwd+replay) + 32.4 bwd; fp32 FLA needed by precision; surrounding fp32 gate/alpha/normalize ops add casts/div. |

## 2. Ranked kills

| prio | mechanism | file:line | save ms | risk | batch |
|---|---|---|---|---:|---|
| 1 | Fused Triton depth-mix fwd/bwd for AttnRes `_mix` (one kernel per site: rms, dots, softmax, weighted sum; save alpha only, recompute hats in bwd); delete `checkpoint(read_segment)`; optional torch quick fix first: single cast in `_vhat`, `vf*vf` not `pow`, cache `_vhat(v0/v1)` | `loops.py:97-121`, `model.py:547-575,605-681` | 200-230 | med: fp32 association order changes ~1e-6; bf16 output parity; deterministic, graph-safe pure Triton | 1 |
| 2 | Vectorize scalar tail: one flat `reference` buffer + `seeded` mask; `peaks = stack(_foreach_norm(grads, inf))`; vector state math on [503]; `_foreach_mul_(grads, factors)`; use fused non-finite/scrub op (`_amp_foreach_non_finite_check_and_unscale_` on CUDA, or one Triton apply kernel computing finite flag + mul + nan_to_num); stage 2 multi-tensor Triton clip for <5 ms | `gradclip.py:67-89`, `step.py:31-50`, `graph.py:318-335` | 85-95 (106 -> ~12) | low-med: identical scalar equations; foreach order same; must keep post-cap finite semantics and graph capture | 1 |
| 3 | Fused weight recode kernel in prepare: read bf16 shadow once/twice, compute absmean threshold, emit fp4 nibble pack + bf16 code (and scales), drop int8 intermediate + separate casts; all 176 modules | `lowbit_mm.py:302-329`, `quant.py:124-134,263-294`, `lowbit_mm.py:290-299` | 30-35 (46.7 -> ~12) | med: must match triple rounding/clamp exactly; check all 176 tensors bit-equal vs old path | 1 |
| 4 | Fused `scale_grads` dot: Triton reads bf16 grad + int8 code, fp32 accumulate scalar; no full-size multiply/sum intermediate | `quant.py:334-363` | 12-14 (16.7 -> ~3.5) | low-med: bf16 product rounding parity; deterministic | 1 |
| 5 | `moe_experts=1` shortcut: skip sort/count/gather/slots/index_add, call expert(flat) directly at M=8192; keep router softmax weight path for grad parity | `moe.py:1014-1070,871-1012` | 20-30 + 0.4 GiB peak, kills 42 pads | low-med: bit-identical if weight=1 path kept; keeps fixed shapes/graph | 2 |
| 6 | fp4 dw backward exact: fused gradient quant pair (row pack + transposed pack from one read, chunk K>1024), fused seed amax (no `x.float()` materialization), fused identity_dscale bf16 dot (no fp32 casts), remove pad via E=1/64-aligned slots | `lowbit_mm.py:387-439`, `fp4_bwd.py:255-340`, `lowbit_mm.py:206-229` | 75-90 net (dw dense ~122 -> ~40 total) | med: dw path already armed and graph-safe; fused pack/dot changes association; quality gate on loss delta | 2 |
| 7 | fp4 dx + dw (both) with cheap scale grad: use `sum(dt_fp4 * code)` (or corrected) instead of dense `x@code^T`; removes extra dense identity GEMM and dense dx GEMM | `lowbit_mm.py:392-439` | +110-130 | high: scale-grad cancellation; needs 200-step BPB gate; dx+both refused under graph (`graph.py:132-141`), fix capture or keep eager | 3 gate |
| 8 | Devirtualize KDA: fuse adapter prologue (fp32 casts + log alpha) and remove `repeat_interleave` (fuse broadcast or keep kv heads through kernel); cache KDA `_project` fp32 work where safe | `kda.py:186-188,231-256`, `kda_fla.py:88-102` | 15-25 | med: fp32 KDA precision contract, no bf16 FLA (refuted) | 2 |
| 9 | Block 0 int4: cache dequantized bf16 weight per step in prepare via cached STE (keeps shadow grad); optional Triton group-32 E2M1 quant to replace argmin/gather; later fp4 scaled_mm changes math, gate separately | `lowbit.py:31-57,82-92`, `block.py:345-353` | 15-25 | med: ties, argmin tie-break; cache refresh each step, graph-safe | 2 |
| 10 | Fused CE for bf16 logits: extend `_ce_fwd/_ce_bwd_kernel` to load bf16 and compute fp32 (or cast chunk to fp32 before fused_ce); avoids eager log_softmax buffers | `loss.py:123-143`, `ce_fused.py:29-129` | 10-15 | low-med: kernel parity vs eager CE | 2 |
| 11 | Fuse activation quant into producers: RMSNorm+fp4 quant, GLU+fp4 quant (mirror existing `quant_rmsnorm`); prepare pair pack with dw arm | `lowbit_mm.py:206-229,270-287`, `dormouse-kernels/.../fused.py:869` | 10-20 | med: extra outputs, cache-key changes; graph shapes fixed | 3 |
| 12 | Copy/cast cleanup: KDA fp32 `attn_out` cast placement, `.contiguous()` audits, GQA RoPE, remove unused beta ternary fallback path (bias linear bypasses lowbit) | `model.py:594,603`, `kda.py:236-256`, `quant.py:396-404` | 10-20 | low-med: bf16 rounding placement can move loss | 3 |

Not a kill: norms (0.85 fwd + 1.61 bwd ms, already fused), GLU (already fused; only replay
half can go if checkpoint policy changes), optimizer 9.9, zero_grad 1.8.

## 3. Backward in fp4: why `dw` costs +94 ms now

Measured: off 1185 ms, dw 1279 ms (+94), dx 1321 eager, both 1477 eager. Micro fp4 GEMM
is 5.7-6.8x faster than bf16 at M=8192 (0.056-0.19 ms vs 0.32-1.20 ms), 0.17 TFLOP each
direction dense (10.16 TFLOP dx + 10.16 TFLOP dw) -> ~122 ms dense each.

Extra work in `dw` (`lowbit_mm.py:410-439`, `fp4_bwd.py`):
1. `quantise_transposed(g)` every backward (176 calls): `_pack_t_kernel` + `_seed` which materializes `g.float().abs().amax(dim=0)` (fp32 copy of each gradient). ~25-40 ms.
2. `take_tpack` always misses (`bwd_dw_pack: 176`, `bwd_dw_fused: 0`): forward `quantise_pair` rejects K>1024 and K%128!=0 (`fp4_bwd.py:326`), so backward repacks every activation with `quantise_transposed(xf)` plus its own `_seed`. ~20-30 ms.
3. `identity_dscale()` (`lowbit_mm.py:430-439`) in deferred mode: `sum(xf.float() * dg.float())` materializes two fp32 tensors and multiplies/sums ~2.65G elements -> ~45-60 ms and +0.4 GiB. This exact scalar is the reason `dw` exists; `sum(dt_fp4*code)` was rejected for cancellation.
4. 42 pads (`moe.py` 8736 rows -> `lowbit_mm.py:387-391` `torch.cat` for g and xf): ~5 ms, +0.4 GiB.
Net: dw GEMM saves ~100 ms, overhead adds ~190-200 ms.

Needed for both-fp4: (a) generalized `quantise_pair` for g producing row pack + transpose pack in one read, with rowmax/colmax written in-kernel (no `_seed` fp32 cast); (b) forward pair pack for x extended to K>1024 so backward takes tpack (or write x tpack in forward `_quantised`); (c) fused fp32 dot for exact dscale, or quality-gated approximate dscale from fp4 `dt` to remove dense identity GEMM; (d) M padding removal (E=1 shortcut and/or 64-aligned slots); (e) fix dx/both graph capture refusal (`graph.py:132-141`). Exact dw-only helps ~80 ms; both with approximate dscale approaches the 296 -> ~50 ms GEMM target once the quality gate passes.

## 4. First batch (<=5 edits, expected >=350 ms)

1. AttnRes fused depth-mix Triton fwd/bwd + remove `read_segment` checkpoint: ~200-230 ms.
2. PerParamClip foreach/vector rewrite + fused finite/scrub + clip_norm reuse: ~85-95 ms.
3. Fused prepare recode kernel (drop int8 intermediate): ~30-35 ms.
4. Fused scale_grads dot kernel: ~12-14 ms.
5. E=1 MoE shortcut (kills pads and 6.6% waste): ~20-30 ms + 0.4 GiB.

Sum: ~350-400 ms -> step ~0.78-0.84 s. Full table (#6-#12) adds ~150-230 ms
(0.55-0.65 s); reaching 0.35-0.45 s needs #7 both-fp4 quality gate plus KDA and
recompute/checkpoint work. Verify each edit with: bit/parity tests on kernels, 200-step
BPB against off, CUDA graph capture+replay (fixed shapes, no host reads), counters
(`bwd_dw_fp4`, `bwd_dw_packed`, `fused_*`, `ternary_ste_bwd`), peak memory, full suite.

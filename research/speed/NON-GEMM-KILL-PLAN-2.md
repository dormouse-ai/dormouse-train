# Non-GEMM kill plan 2: after batch 1, 650M eager step (1028 ms)

Data: `runs/speed_window_20261224_222428/01_profile_after_batch1/summary.json`.
Config: 15 blocks (10 KDA + 5 GQA), MoEFFN `experts=1, topk=1, shared=1, dispatch=capacity`,
AttnRes on, `loop_passes=1`, `hi_precision_blocks=1` (block 0 int4), `grad_checkpoint=true`,
`lowbit_backward=off`, 8192 tok/step. 503 params; graph capture failed (summary `graph.error`),
so every number is eager, not replay.

Model facts used below: 176 lowbit slots = 601.85M of 602.10M ternary weights; block 0 int4 =
43.05M weights; AttnRes depth mix = 31 sites, 109 candidate copies = 1.143G fp32 elems =
4.26 GiB stacked buffer per pass, run twice (forward + checkpoint replay).

## 1. Attribution of remaining non-GEMM ops

| bucket | ops (ms, calls) | source | why / calls x len |
|---|---|---|---|
| AttnRes depth mix `_MixNorm + _mix` (~85-100 ms) | gemv2T 20.5 (63); addcmul_ 17.6 (31); linalg_vector_norm ~12 of 17.6 (62 of 102); converting_copy 22.3 (213); bmm ~18-20 of 31.5; fp32 Mul ~25-30 of 52.6; mul_ ~12-15 of 32.1; direct_copy ~8-10 of 16.5 | `model/loops.py:124-162`; called from `model/model.py:553-565` | `_MixNorm` runs 62x (31 fwd + 31 checkpoint replay), backward 31x. `stacked[...,i,:].copy_(candidate)` = 2x109 bf16->fp32 casts (converting_copy 213). `linalg_vector_norm(stacked)` = 62 of 102; other 40 = KDA `F.normalize` `kda.py:239-240`. `stacked.mul_(inv)` 62 fp32. `torch.matmul(normed,qf)` = 62 gemv2T. `matmul(alpha,normed)` 62 bmm + backward `torch.bmm` 31 = 93 of 154 bmm. Backward `grad.mul(inv)` 31 fp32, `addcmul_` 31, `.to(dtype)` 109 casts. `out.contiguous()`/`.to` add more. |
| prepare 45.67 ms | copy_/mul_/div/abs/mean kernels inside phase | `model/lowbit_mm.py:321-348,531-554,313-318,194-199`; `model/quant.py:124-134` | 176 slots x 601.85M weights. Per slot: `shadow.abs()` full copy + mean (`ternary_codes` 176), `/threshold`, `round_`, `clamp_`, `.to(int8)`; `weight_codes` `t.to(uint8)` + nibble shifts/ors + view; `_dtype_codes` `t.to(bf16)` 176 copies; `_fill_scale_kernel` 176 launches. ~10 full passes over 600M bf16. |
| `_LowBitLinear` copies/quant + block 0 int4 (~55-75 ms) | Memcpy DtoD 32.5 (691); copy_ 121.0 (2632); `_quant_fp4_kernel` 21.4 (240); bf16 Mul 18.5 (601); `elementwise_kernel` 52.6 partly | `model/lowbit_mm.py:389-390,208-250,289-305,424-425`; `model/lowbit.py:31-57,82-92` | `out.clone()` when `out._base is not None` runs on up to 352 forward calls (176 modules x fwd+recompute), output ~3.25B bf16 elems/pass = ~13 GB copy, main DtoD share. `_quant_fp4_kernel` 240 quantises (352 linears; shared gate/up hits `_quantised` cache). `dx = dg * scale` 176 bf16 muls. Block 0 `NativeInt4Linear` re-quantises 43.05M int4 weights every fwd+recompute (32 calls): 8-level diff/abs/argmin/gather, ~15-25 ms hidden under elementwise/copy. |
| KDA non-FLA surrounding (~15-20 ms outside 74.7 ms FLA) | linalg_vector_norm ~4-5 of 17.6 (40); DtoD; fp32 add 17.3 (60 partly); fp32 mul/Mul partly | `model/kda.py:187-188,239-256`; `dormouse-kernels/.../engine/kda_fla.py:88-102` | 10 KDA x 2 passes: `F.normalize` q/k = 40 vector_norm; `repeat_interleave(10)` k/v = 40 DtoD copies; fp32 `_project` block = x.to(fp32), a_down/a_up lowbit with fp32 x/out (20 of 352 `_scaled_mm`, write 42 MB each), `+a_bias` (20 fp32 adds), silu/softplus/exp/clamp; `_write` fp32 rms_norm + gate mul. FLA `ChunkKDAFunction` fwd 38.6 + bwd 36.1 = 74.7 ms is the main KDA cost. |
| MoE E=1 capacity + GLU (~30-45 ms non-GEMM; +6.6% all FFN GEMMs) | bf16 add kernel 20.2 (677); add_ 16.9 (663); `_Glu` 20.7 (60); `_GluBackward` 16.9 (30); DtoD/copy | `model/moe.py:1014-1024,1045-1067`; `model/block.py:217-218`; `model/fused.py:194-220` | `_slots(8192)=8736` (+6.6%) on routed expert every layer; `flat[read_at]` gather 30x, `weight*routed` 30 bf16 muls, `out.index_add_` 30 scatters, argsort/counts/cumsum 30x. 30 SwiGLUs (shared+routed x15) x2 passes = 60 `_Glu` calls 20.7 ms; 30 `_GluBackward` 16.9 ms. Residual/adds `model.py:594,603` = 60 bf16 adds. |
| Grad tail + CE (~35-40 ms + 10-15 hidden) | scale_grads 15.26; param_clip 10.38; finite/scrub/clip 14.33/7.37/5.30 (profile mirror, see note); optimizer 10.17; zero_grad 1.81; eager CE hidden | `model/quant.py:356-390`; `train/gradclip.py:91-103`; `train/step.py:55-81,233-238`; `train/graph.py:315-325`; `model/loss.py:123-143` | scale_grads: 176 `torch.dot(grad,typed_bf16)` at `quant.py:385-386`, reads 2.4 GB at ~160 GB/s. param_clip: `_foreach_norm(inf)` + 499 `grad.nan_to_num_` loop (`gradclip.py:102-103`); `_scrub` (`step.py:61-62`, `graph.py:323-324`) repeats 499 `nan_to_num_`; profile `finite` is an 8-chunk bf16 fallback: `logits` bf16 under autocast so `loss.py:126` guard fails and `F.cross_entropy` runs (`loss.py:141-143`) instead of existing `fused_ce`. Optimizer is Triton fused (`eightbit_triton.py`), 10.17 ms is its kernel total. |

Note: `research/speed/profile_650m.py:145-183` is a mirror of the old eager step:
`finite` does 499 `isfinite(grad).all()` calls, `scrub` does `nan_to_num_ + mul_(finite)`,
`clip_norm` calls `clip_grad_norm_`. It does NOT call batch 1 `train/step.py` foreach code
(`step.py:39-81`), so the 14.33 / 7.37 / 5.30 ms phases are stale-harness numbers. Sync the
mirror (or call `train_step`) before spending edits on them; production still has the two
`nan_to_num_` loops and executing both `ParamClip` + `_scrub`.

## 2. Batch 3 ranked kills (target >= 100 ms)

| # | kill | file:line | save ms | risk | batch hint |
|---|---|---|---:|---|---|
| 1 | AttnRes fused depth-mix: one Triton autograd op for `_mix` + `_MixNorm` fwd/bwd (read bf16 candidates, compute vhat/scores/softmax/mix + backward in registers; save candidates refs + alpha only), drop `checkpoint(read_segment)` (`model.py:547-569`). Quick library fallback first: replace `_MixNorm` body with `F.rms_norm` on stacked fp32 and let autograd run fused bwd; then drop the read_segment checkpoint. | `model/loops.py:115-162`, `model/model.py:547-569` | 60-80 (quick fallback 35-45) | med: fp32 association parity ~1e-6, graph-safe, needs parity + BPB | (b/e) |
| 2 | Fused prepare recode kernel: read bf16 shadow, absmean threshold, emit fp4 packed bytes + bf16 code + scale table in one/two Triton passes; delete int8 temp and separate casts/bitops; bench all 176 tensors bit-equal. | `model/lowbit_mm.py:321-348,531-554,313-318`; `model/quant.py:124-134` | 30-35 (45.7 -> ~11) | med: exact round/clamp/nibble parity | (a) |
| 3 | Lowbit copy/int4 cleanup: (i) remove `out.clone()` (`lowbit_mm.py:389-390`, test view/grad correctness), (ii) cache block 0 int4 bf16 code in prepare with STE grad to shadow (`lowbit.py:82-92`), (iii) skip duplicate `t.to(int8)` in `_int8_codes`. | `model/lowbit_mm.py:389-390`; `model/lowbit.py:31-57,82-92` | 30-40 (clone 15-25, int4 15-20) | low-med for clone, med for int4 tie-break/STE | (b) |
| 4 | E=1 MoE shortcut: keep router softmax (zero grad on 1 logit) but call `experts_list[0](flat)` directly at M=8192; drop argsort/counts/gather/slots/index_add; keeps fixed shapes and router param. | `model/moe.py:1014-1024,1045-1067` | 12-20 + 0.4 GiB and removes 42 fp4 pads | low-med: bit-identical E=1 path, keep counters/pending_hits | (e) |
| 5 | Grad tail: fused Triton dot for `scale_grads` (read bf16 grad + int8/bf16 code, fp32 accum); delete duplicate `nan_to_num_` loops (`gradclip.py:102-103` vs `step.py:61-62`/`graph.py:323-324`); fold finite+scrub+clip into one foreach/Triton stage; sync `profile_650m.py` mirror with `step.py`. | `model/quant.py:356-390`; `train/gradclip.py:91-103`; `train/step.py:55-81`; `train/graph.py:315-325`; `research/speed/profile_650m.py:145-183` | 20-24 (scale_grads 12, tail 8-12) | low-med: accumulation parity, preserve post-cap bad semantics and graph capture | (c) |
| 6 | CE: unlock existing `fused_ce` for bf16 logits: either `logits = logits.float()` before `_fused_ce()` or extend kernel bf16 load; replaces eager `F.cross_entropy`. | `model/loss.py:123-143` | 10-15 | low-med: CE parity vs eager | (e) |
| 7 | Optional KDA prologue: remove `repeat_interleave` (broadcast kv heads or keep through kernel), fuse fp32 `_project` casts/softplus/exp, avoid extra `.float()` in adapter. | `model/kda.py:187-188,239-256`; `dormouse-kernels/.../engine/kda_fla.py:88-102` | 8-15 | med: fp32 KDA precision contract | (e) |
| 8 | GLU epilogue: only possible by replacing cublas `_scaled_mm` for gate/up with own fp4 GEMM + silu*up epilogue; saves gate/up write+read ~10-15 ms max. Already one Triton kernel per GLU fwd/bwd. Defer, high effort/risk. | `model/block.py:217-218`; `dormouse-kernels/src/dormouse_kernels/fused.py:573-...` | 0-15 | high | (d) |

Sum #1-#6: ~163-214 ms (conservative with quick `F.rms_norm` fallback for #1: ~137-190 ms).
Expected step 1028 -> ~820-870 ms eager, >= 100 ms target met with #1-#4 alone (~130-175 ms).

## 3. Existing fused paths: what can be enabled without new code

- `fused.glu_gate_up` (`model/fused.py:321-341`): NOT reachable live. `block.py:208-215`
  requires `type(gate) is nn.Linear` and bias-free, but every block linear is
  `NativeTernaryLinear` / `NativeInt4Linear`; `_GluPacked` is pure torch fp32 tiled (no
  Triton packed epilogue) and would drop lowbit/fp4. `_FactorGlu` (`block.py:189-207`)
  requires `NativeFactorLinear` rank>0 and `lowbit_mm` off; config rank=0.
- `packed.enabled_for` (`model/packed.py:85-90`): only fp32 no-grad one-row decode; returns
  False under grad; not a training switch.
- `fused.residual_scale` (`model/fused.py:344-360`): only called under `loop_passes>1`
  (`loops.py:439`) and decode; config `loop_passes=1`, so unused here.
- `DORMOUSE_TRAIN_FUSED` (`model/fused.py:55-67`): default `auto`; kernels are installed and
  already active (`glu_kernel` 20.66 ms, fused norms 0.73 ms). Nothing to turn on.
- `fused.residual_norm` (`model/fused.py:153-172`): plain `_parts` path only; AttnRes path
  uses `fused.norm` already, so enabling/changing it buys nothing in this step.
- `quant._step_prepare` hook (`model/quant.py:271-275`): only used by `_StackedExperts`
  (`model/moe.py:120`) for `dispatch=stacked/overflow`; live config uses `capacity`, so the
  hook set is empty.
- KDA FLA is already on (`wt-v3/src/dormouse_train/model/kda_fla.py` default 1, adapter
  resolves to `ChunkKDAFunction`), not an unused path.
- Ready but dtype-blocked: `model/loss.py:126` `fused_ce` check blocks bf16 training logits;
  `torch._amp_foreach_non_finite_check_and_unscale_` exists in torch but only flags/scales,
  it does not zero non-finite values; test contract before replacing `_grads_finite`+`_scrub`.

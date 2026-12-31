# RECOMPUTE-OFF-PLAN: dense 650M, 16 GiB

Config `/home/sehaxe/dormouse2/train/configs/pretrain_v3_650m.toml`: 15L d_model=1280,
d_ffn=5120, KDA:KDA:GQA, AttnRes P1, loop_passes=1, ternary_native+nvfp4, bf16,
adamw8bit, batch 1, pack_docs 4 = 8192 tok/step. Card: RTX 5070 Ti 16 GiB (torch 15.53
GiB), PCIe Gen4 x16, 125 GiB RAM (~50 GiB available). Probe mirrors `profile_650m.py::_build`
+ eager `_run_step` (code cache off), 1 warmup + 1 measured step, under `/tmp/opencode/gpu_opt.lock`.
Scripts/outputs: `research/speed/recompute_probe.py`, `selective_probe.py`, `recompute_probe*.json`.

## 1. Measured memory without recompute

"static" = allocated after warmup (weights+grads+8-bit optimizer+step caches); peaks =
`max_memory_allocated` during measured step.

| window | pack_docs | grad_ckpt | static GiB | peak alloc GiB | peak res GiB | result |
|---:|---:|:---:|---:|---:|---:|---|
| 8192 | 4 | on | 5.889 | 8.671 | 9.301 | ok, 884 ms eager (fwd 154, bwd 639) |
| 1024 | 1 (seq_len 1024) | off | 5.876 | 8.778 | 9.123 | ok, scaling check |
| 2048 | 1 | off | 5.869 | 11.642 | 12.078 | ok, 304 ms (fwd 85, bwd 130) |
| 4096 | 2 | off | - | OOM at 13.42 | 13.52 | OOM first step (asked +40 MiB) |
| 8192 | 4 | off | - | OOM at 13.31 | 13.42 | OOM first step (asked +120 MiB) |

Usable PyTorch memory in these runs: ~13.4-13.9 GiB (other processes + CUDA context
took ~1.5 GiB; OOM edge 13.42 allocated+0.1 reserved, process 13.86 GiB). No-checkpoint
activations are linear in tokens: 1024 -> 2048 adds 2.864 GiB (~2.80 MiB/token).
Extrapolated 8192: **22.9 GiB activations + 5.9 GiB static = 28.8 GiB peak allocated**
(~30.8 GiB reserved); even 4096 needs ~17.3 GiB. Verdict: **full recompute-off at 8192
cannot fit 16 GiB**, needs ~2x the card. Held tensors: KDA fp32 projections/decays
(q/k/v/g, repeat_interleave copies), AttnRes `_MixNorm` fp32 stacks (30 sites), FFN
gate/up/hidden bf16 (15 layers), residual/norm streams, per-linear activation packs.
## 2. fp8 / fp4 activation storage (quality-neutral?)

`model/actstore.py`: `store_fp4` = E2M1 4-bit codes + bf16 scale per 32 = 0.5625 B/elem
(3.56x smaller than bf16, 7.1x smaller than fp32); Triton store/load is one pass, load
peak <=2x output bytes (test). Critical: `fp4_checkpoint` **does not bank memory**, it
decodes into a full bf16 `stored = x + (decoded-x).detach()` and checkpoints that (commit
f8aef42 measured 0.89 GiB peak either way). It is also gated to `_full_loop`, which
requires loop_passes>1 and rejects attnres ("attnres (its readers are outside the
segment)"). Dense 650M has loop_passes=1 + attnres=true, so activation_store=fp4|fp8 is
dead today. Banking compressed activations needs a new checkpoint saving packed
codes+scales (old `FP4Checkpoint`, commit f8aef42^) or saved_tensors_hooks quantization.

(a) Memory @8192, splitting the 22.9 GiB activations roughly 60% fp32 / 40% bf16:
- fp8 e4m3 (1 B/elem; needs per-tensor/block scale, plain cast underflows below 2^-6):
  saved ~8-9 GiB -> peak **~14-15 GiB allocated**. OOM on this shared card (~13.4
  usable); marginal on clean 16 GiB (~15 usable), decode workspace adds more.
- fp4 E2M1 g32 + bf16 scale (0.5625 B/elem): saved ~4.5-5.5 GiB -> peak **~10.5-11.5
  GiB allocated**, fits 16 GiB. Widths not %32 (beta width 20 etc) must be skipped.

(b) Accuracy: neither is quality-neutral. Repo fp8 test (`test_loop_full_checkpoint`)
shows loss shifts and gradient cosine 0.9986, not identity. E2M1 has 8 levels/group; one
large element can zero a group's small tail (`test_actstore`). KDA contract is fp32 state
(FlashKDA study: bf16 state 3.45% final-state RMSE; full-width bf16 gate refuted at
+0.0986 BPB). Quantizing KDA fp32 operands or `_MixNorm` stacks to fp4 is high risk;
fp8 is milder but still lossy. Even fp8 only on bf16 FFN saved tensors needs a 200-step
BPB gate; 10-step checks are insufficient.

(c) Host-RAM offload: PCIe Gen4 x16 = 32 GB/s theory, ~20-25 GB/s pinned. Moving all
22.9 GiB to host and back = 49.2 GB = **2.0-2.5 s/step**. Even 10 GiB/step = 21.5 GB
round trip = **0.9-1.1 s** (0.67 s at theoretical). Recompute removal saves only
~0.12-0.19 s; offload loses by >=0.7 s even with ideal overlap (forward ~150 ms,
backward ~640 ms cannot hide it). Only <=1-2 GiB hot subset with full overlap could
break even; not worth complexity.

## 3. Selective checkpoint

Bypassed each `_attnres_block` checkpoint site (model.py:532-607) via monkeypatched
checkpoint; 2048 window, deltas vs baseline 6.686 GiB alloc / 6.988 res (additivity
within 0.01 GiB):

| skipped site | +GiB @2048 | x4 @8192 | peak @8192 pred | fits? | bwd delta @2048 |
|---|---:|---:|---:|:---:|---:|
| `read_segment` (30 AttnRes mixes) | +0.70 | +2.8 | 11.47 (measured 11.37) | yes | ~0 (noisy) |
| `attn_write` (15 KDA/GQA) | +2.16 | +8.6 | 17.3 | no | ~ -30 ms |
| `mlp_write` (15 SwiGLU) | +2.10 | +8.4 | 17.1 | no | ~ -29 ms |
| attn + mlp | +4.25 | +17.0 | ~25.7 | no | ~ -42 ms |
| all three (= no recompute) | +4.97 | +19.9 | 28.5 (fit 28.8) | no | ~ -44 ms |

Verified at 8192: skip `read_segment` = 11.372 GiB alloc / 12.461 res, step 844.9 ms vs
884.2 baseline (**-39 ms, -4.4%**), quality bit-identical. "Checkpoint only FFN" (skip
read+attn) and "checkpoint only attention" (skip read+mlp) are both ~20 GiB: OOM. Full
attn or full mlp skip ~17.1-17.3 GiB: OOM. Per FFN layer @8192 = 0.56 GiB and ~7 ms;
partial k-layer uncheckpoint is linear. k=8 warmup confirmed additive +4.41 GiB
(steady pred 13.08) but OOM'd on measured step when another process took 0.46 GiB
(usable fell to ~13.1). Budgets (reserved): shared card usable ~13.1-13.4 => read_segment
alone fits (12.46), or standalone FFN k=5-6 (12.5-13.1); clean 16 (~15 usable) =>
read+4 FFN (14.7) or standalone FFN k=10 (14.2). Quality-neutral gain is ~40-67 ms
(~5-8%), not half. Half of recompute (FLOPs) needs attention or all-FFN (+8.5 GiB): no fit.

## 4. Time gain estimate if recompute is fully off

FLOPs 44.97T -> 33.7T (-25%, removing one 11.24T extra block forward). Direct 2048-window
measurement (fits): ckpt on 375 ms vs off 304-310 ms (-17 to -19%); backward 174 -> 130 ms
(-25%); forward unchanged (~85-89 ms). At 8192 baseline eager 884 ms (fwd 154, bwd 639);
replay is ~25% of backward. Expected full-off eager ~720-740 ms (-17-19%); for the
817 ms fp4-mix/graph baseline **~630-700 ms (central ~665 ms, -120 to -190 ms, -15 to
-23%)**, floor ~615 ms if GEMM replay dominates, ceiling ~720 ms if extra live memory
or bandwidth hurts pointwise. MoE analog: 7.28T -> 5.46T (-25%); relative gain likely
similar or smaller (dispatch/pointwise heavier); measure separately. After implementing
measure: GraphStep replay median over >=5 steps, CUDA-event fwd/bwd split, profiler call
counts (GLU/attn/FFN should drop ~2x), counters `ckpt_blocks`/`attnres_msg`, peak
allocated+reserved inside graph capture, and a 200-step BPB comparison.
## 5. Recommendation and risks

1. Do not pursue full recompute-off at 8192 on 16 GiB: ~28.8 GiB required. fp4-everything
   is the only storage fit (~11 GiB peak) and is lossy/high risk; fp8 (~14-15 GiB) is
   marginal and still lossy; host offload is slower than recompute (0.9-2.5 s/step).
2. First safe change: uncheckpoint `read_segment` (AttnRes mixes). Measured 11.37/12.46
   GiB, -39 ms (-4.4%), quality identical. Only ~0.6 GiB free on this shared card (clean
   card ~2 GiB); watch other processes, expandable_segments; verify with graph medians.
3. Second: uncheckpoint `mlp_write` under a budget (standalone k=5-6 shared / k=10 clean;
   with read_segment k=0-1 shared / k=4 clean), 0.56 GiB and ~7 ms per layer, bit-identical.
   Keep `attn_write` checkpointed (8.6 GiB too big). Do not ship fp4/fp8 activation stores
   without new autograd code and a 200-step BPB gate; restrict to bf16 FFN saved tensors.

Risks: eager probe vs GraphStep pool (profile baseline 8.762 vs probe 8.671, +0.1 GiB);
single-step timings noisy (need medians); `KDA.run` bypasses hooks so `profile_650m`
misses attn_kda; allocator reserved exceeds allocated; shared-card processes (~0.7-1.5
GiB, one appeared mid-run) can erase margin; MoE differs and needs a probe; ship only
with `make check` + 200-step BPB + graph capture.

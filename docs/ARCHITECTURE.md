# Architecture

Current v3 research architecture (December 2026). Every number was measured in this
repository; source notes are named next to the claim. Historical numbers for the old
released 3-block loop model are in `CHANGELOG.md` and `research/`.

## Shipped 650M-class recipe

Reference configs: `configs/650m_moe_latent_msa2.toml` (MSA2 recipe) and
`configs/650m_moe_latent_gqa.toml` (GQA control).

| property | value |
|---|---|
| layers | 15, `d_model=1280`, `n_heads=20`, `head_dim=64`, `d_ffn=128` (shared) |
| attention | `["kda","kda","msa2"]` x5 = 10 KDA + 5 MSA2-lite |
| recurrence | `loop_passes=1`, `attnres=true` (AttnRes P1) |
| routed experts | K3 Stable LatentMoE E64, latent 192, top-1, expert width 1024 |
| router | SG-Top1: raw sigmoid gate, QB/sign selection bias, always-on shared expert |
| weights | ternary 2-bit (`weight_qat="ternary_native"`), block 0 nvfp4 per-16 E4M3 |
| activations | nvfp4 per-16 E4M3 (`lowbit_mode="nvfp4"`) |
| optimizer | AdamW8Bit, bf16 shadow, grad clip 1.0, param clip 4.0 |
| execution | CUDA graph, gradient checkpointing, `activation_store="bf16"` |
| parameters | 651.9M total (GQA), 653.6M total (MSA2); ~94.5M active (GQA) |

Sources: `configs/650m_moe_latent_*.toml`, `research/MSA2-CSA-DESIGN.md`,
`research/EXP-MSA2-650M-650m_moe_latent_msa2_msa2_200.json`,
`research/EXP-UPLOOP-RESULT.md` (checkpoint 651,914,817 parameters).

The GQA control keeps `["kda","kda","gqa"]` x5. The MSA2 recipe replaces GQA with
MSA2-lite; GQA code remains for other configs and controls.

## Attention

### KDA

10 layers are KDA (Kimi-style delta attention). Decode carries a per-layer state
`(S fp32 [20,64,64], conv last 3 packed rows)`; `S` is 327,680 B and conv 9,216 B per
layer, about 3.37 MB for 10 layers. Train uses the FLA chunked path when no state carry
is requested and the eager fp32 `_chunks` path when `state0` is passed.

### MSA2-lite

5 layers use MSA2-lite sparse block attention:

- Main branch: shared-KV MQA, Hq=5, `dh=256`, `d_R=64`, `dv=192`, one shared KV vector
  encoded as key `[RoPE(c[:64]); c[64:]]` and rotary-free value `c[64:]`.
- Indexer: `H_I=8`, `d_I=64`, 4x learned Softmax Pool (windows of 4), block score is
  max over heads and pooled keys, top-k=8 for seq<=4096, 16 above; block size 64;
  local block always included. KL alignment to group-averaged main attention; indexer
  input is stopgrad pre-MoE residual from layer n-2 (2-layer lookahead).
- 191M screen (12L, 4000 steps, 2 seeds): mean paired Delta BPB +0.0029 at 2048 and
  -0.0028 at 8192, sign flips between seeds; speed gate FAIL (0.65x at 8192 k16, 1.62x
  at 32768 k16) before fused main-attention kernels (`research/EXP-MSA2-RESULT.md`).
- 191M KDA-mix screen (20 runs): no MSA2 arm faster than control; `mix_half` on 8192
  fails the +0.01 gate on both seeds; FLOPs improve only when replacing GQA on long
  context (`research/EXP-KDA-MIX-RESULT.md`).
- 650M 200-step paired run: GQA 2.655631 BPB at 205.5 ms/step; MSA2 kl0.1 2.652368 at
  196.8 ms; MSA2 kl0 (shipped) 2.661224 at 184.8 ms (`research/EXP-MSA2-RESULT.md`).

### AttnRes P1

Depth attention over residual sources instead of plain residual adds, with
`loop_passes=1` (`attnres=true`). At P=1 only depth queries are active (19,200 active
parameters of the 4,756,224 AttnResLoop parameters in the 191M control); the control
scores 2.0042 BPB vs dense 12L ~2.07, about -0.07 BPB
(`research/EXP-ATTNRES-ALT-RESULT.md`). MSAR (`-0.0053` BPB, 10.2x slower) and mHC
(`+0.0517`, 4.4x slower) were both NO-GO on the same screen.

## Latent MoE and router

The routed path is K3 Stable LatentMoE: `z = W_down x`, top-1 expert in latent width
192, `u = sum p_i E_i(z)`, `y = shared(x) + W_up RMSNorm(u)`. The shared SwiGLU expert
stays full width (`d_ffn=128`); routed experts run at latent width 192 with width 1024.
Total parameters are 651.9M (GQA) / 653.6M (MSA2); active is ~94.5M (GQA).

SG-Top1 router: gate is raw `sigmoid(s_j)` of the chosen logit (no renormalisation);
selection uses `argmax(s_j + b_j)` where `b` is a sign-step / Quantile-Balancing
controller buffer kept in fp32 and frozen in eval. `moe_sg_controller="qb"` is the
config default; `moe_aux_alpha` enables Switch-style aux loss.

Dispatch: `moe_dispatch="stacked"` with `_MOE_COMPACT=1` (default) uses
`_forward_compact`/`_stacked_experts_compact`: assignments are compacted to
`tokens * top_k` rows with no capacity slots, so dispatch is dropless past
`moe_capacity`. `tests/test_moe_dispatch.py::test_stacked_compact_dispatch_is_dropless_past_capacity`
checks loss and gradients against eager dispatch with a tiny capacity.

Router liveness is not fully closed: in the 191M full equal-FLOPs screen e64_l192
reached dead_zero 1/128, load_max_ratio 4.19, dropped_before 0.903%, above the strict
ratio<=3 and dropped<=0.1% gates (`research/EXP-LATENTMOE-RESULT.md`).

## Quantisation and memory

- Weights: `weight_qat="ternary_native"` stores ternary codes (2-bit) with per-tensor
  absmean scale; `hi_precision_blocks=1` keeps block 0 in nvfp4 (per-16 E4M3). The
  `nvfp4` block format beat `int4_native` online error (9.54% vs 10.33% overall, offline;
  `research/rotquant/RESULT.md`).
- Activations: `lowbit_mode="nvfp4"` uses E2M1 codes with per-16 E4M3 scale
  (`lowbit_mm.py`). `lowbit_backward="both"` selects fp4 dX/dW for large matrices
  (`n*n >= 1.5M`).
- Activation checkpointing: `activation_store="fp4"` with `_FP4Checkpoint` in
  `model/actstore.py` saves packed codes plus scales and replays upcast in backward
  (288 B vs 1024 B for 512 elements). The 650M 200-step gate saw no regression:
  bf16 2.823570 BPB / peak 7.311 GiB vs fp4 2.808608 / 6.979 GiB, `fp4_act_store`
  counter 20 per 20 steps (`research/ACTSTORE-2B-2026-12-26.md`). Shipped 650M configs
  currently set `activation_store="bf16"`; `production.toml` uses `fp4`.
- Optimizer: `adamw8bit` with bf16 shadow is the production path; 8-bit moments live
  in `optim/eightbit*.py`. Muon fused Triton kernels exist (`optim/muon_triton.py`)
  but failed the BPB gate (`research/MUON-RESULT.md`).
- KV cache: `model/kvquant.py` implements IsoQuant 3-bit Lloyd-Max with SO(4)
  quaternion rotation (`iso3` K+V, `iso3k` K only). Measured storage is 52 B vs 256 B
  bf16 per (token, kv-head), 4.92x smaller (`tests/test_kvquant.py`); decode supports
  `kv_mode` in `bf16|int8|fp4|iso3|iso3k` with prefix-cache snapshots.

## Long context and state passing

`sleep_chunks` splits a long window into equal chunks and carries per-block state
between them (`model_loss._sleep_loss`):

- KDA carries `(S, conv_last3)`.
- MSA2 carries global shared-KV `[b, max_seq, 256]` bf16 plus pooled index-key
  `[b, max_seq/4, 64]`; top-k selects across past chunks, past KV slices are detached
  (truncated BPTT).
- GQA (when present) attends prefix+chunk with a causal sliding window
  (`gqa_window`, default 2048 in the 32k config).

Verified on CPU: dense 4096 full vs 2x2048 carry `hidden_max=0.0`; 128k chunked
forward finite in 3.95 s at 2.43 GiB. 128k 200-step run: 15.75 s/step median, 8320
tok/s, peak 8.521 GiB, BPB 2.7393 vs 32k GQA 2.7035 (+0.0357 worse); quality parity at
128k is not demonstrated (`research/longctx/RESULT.md`). The 128k config uses
`seq_len=131072, sleep_chunks=64` (chunk 2048), MSA2 recipe, `cuda_graph=false`.

## 2B E216 recipe

Same v6 family with `moe_experts=216`, `moe_capacity=80`, `max_file_mb=600` (packed
file 516.3 MB): exact build 1,999,638,321 total parameters, active 97,455,921. On a
16 GiB card with `DORMOUSE_STEP_CODE_CACHE=0`, `pack_docs=2`, `activation_store="fp4"`:
20 steps ran at 13.12 GiB peak, 291.6 ms/step, 4,096 tok/step, 14,049 tok/s, eval
loss 13.342 / BPB 4.194. Default step cache and `pack_docs=4` OOM on 16 GiB. Config
lives outside this repository in `train/configs/pretrain_v6_2b.toml`
(`research/ACTSTORE-2B-2026-12-26.md`).

## Performance snapshot (RTX 5070 Ti 16 GiB, 650M GQA config)

- Train graph 50-step median: 192.95 ms/step, 42.5k tok/s, peak allocated 6.634 GiB.
  Phase split: FLA attention 28.8%, our Triton 29.7%, GEMM/linear 18.2%, ATen
  elementwise/copy 11.1%, MoE grouped/ternary 5.9% (`research/KERNEL-PRIORITY.md`).
- Decode graph batch 1, max_seq 2048, prefill 1984: 2.152 ms/token (~465 tok/s) vs
  eager 40.7 ms (19x); peak still ~1094 kernel launches/token.
- MSA2 650M 200-step run: 184.8 ms/step (~44.3k tok/s), peak 7.53 GiB
  (`research/EXP-MSA2-RESULT.md`).

## Research verdicts and limits

See `docs/CURRENT-STATE.md` for the full PASS/FAIL/NO-GO table. In short: MSA2-lite
quality is at noise and its speed gate failed on 191M; AttnRes P1 and PLE passed their
screens; IsoQuant KV works with 4.92x storage reduction; state-passing works but 128k
quality parity is not shown; Muon, TetraBack, UpLoop, loops, RotQuant and 4-bit
optimizer failed their gates. The model still has no capability claim: screens report
held-out BPB on a fixed eval contract, not downstream benchmarks.

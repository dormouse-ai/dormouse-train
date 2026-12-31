# EXP-RATE-DISTORTION: 650M AttnRes weight bits vs heldout BPB

2026-12-21. Checkpoint `/home/sehaxe/dormouse2/wt-phase0-snap/runs/lr2e5/attnres_2e5n/ckpt.pt`
(step 4000), config `configs/lr2e5/attnres_2e5n.toml`, engine `wt-phase0-snap`
(`PYTHONPATH=wt-phase0-snap/src:core/src`, verified import path), CPU only.

## 1. Baseline reproduction

Journal value at step 4000: loss 6.480469 nats, BPB **3.210864** on 16 heldout batches
(16 x 2048 = 32,768 tokens from `train/data-agentic-special/heldout.bin`, denominator
`bytes_per_token=2.911783` from `heldout.bin.json`).

The same checkpoint/config on CPU through the unmodified engine gives:

| path | loss nats | BPB | delta vs journal |
|---|---:|---:|---:|
| journal, CUDA run | 6.480469 | 3.210864 | 0 |
| CPU dense path (`NativeTernaryLinear` fallback) | 6.557915 | 3.249236 | +0.038372 |
| CPU emulation of CUDA nvfp4 activation path | 6.485159 | 3.213188 | +0.002324 |

Cause of the dense CPU gap: `lowbit_mm.ternary_linear` returns `None` when `x` is not
CUDA, so every ternary linear falls back to exact `scale * ternary_codes(shadow)` dense
GEMM on CPU. The training/eval CUDA path instead quantises each activation row to E2M1
with per-row e4m3 scale and rounds the weight scale to e4m3 (`lowbit_mm._quantise_cpu`,
`_e4m3_scale`, `_fill_scale_kernel`). Emulating exactly that on CPU (all bias-free,
shape-eligible ternary linears) reproduces the journal to 0.0023 BPB; the residual is CPU
accumulation order/fused norm, not config or checkpoint drift (state dict all keys
matched, saved config equals the TOML). All numbers below use this emulated path and
delta is against 3.213188.

## 2. What the weights actually are

| bucket | params | native read |
|---|---:|---|
| blocks 1..14 ternary linears (199 modules) | 602,098,176 | `scale * ternary_codes(shadow)` per matrix, absmean threshold |
| block 0 int4 linears (16 modules) | 43,051,264 | E2M1, group 32, scale = amax/6 |
| factored embedding | 4,358,784 | bf16 factors |
| other (norms, biases, conv, gates, ...) | 10,038,799 | bf16 |
| total stored params | 659,547,023 | policy budget 200 MB, ~2.39 bits/param raw |

The checkpoint tensors are bf16 shadows, but forward never reads them directly for the
602M body: it re-derives ternary/int4 codes. Baseline policy bills the body at 2 bits per
weight (`bits.py`); the actual ternary alphabet is 3 levels (log2 3 = 1.585 bits).

Entropy of the deployed ternary codes (measured over all 602,098,176 weights):

| statistic | bits/weight |
|---|---:|
| global marginal H, p(-1)=0.2741 p(0)=0.4518 p(+1)=0.2741 | 1.5415 |
| per-matrix weighted marginal H | 1.4174 |
| joint entropy 1x8 tiles, global table (joint 11.898 bits/tile) | 1.4873 |
| joint entropy 1x8 tiles, per-matrix weighted (joint 11.299 bits/tile) | 1.4124 |
| joint entropy 4x4 tiles, global table (joint 22.483 bits/tile, 20,866,453 unique patterns) | 1.4052 |

Block 0 int4 nibble entropy is 3.8748 bits/weight; its group-32 bf16 scale adds 0.5
bits/weight (0.25 if stored e4m3), so ~4.37 bits/weight nominal for that bucket.

Shadow outlier structure (explains shadow PTQ failures below): fraction of weights beyond
5/10/20 matrix RMS is 0.357% / 0.0243% / 0.00061%; matrix max/RMS median 15.43 (p99
53.3, max 175.6); per-row max/RMS median 3.58 (p99 19.0, max 40.0); per-group-32
max/RMS median 2.52 (max 5.66).

## 3. Rate-distortion tables

Notation: `bits/w stored` is body bits per weight including side scale bits for that
quantizer (group32 fp16 scale +0.5; per-row +0.0103; per-matrix +0.000005; VQ per-matrix
scale and codebook negligible). `model bpp` applies the baseline fixed policy to the rest
of the 659.55M model (block0 4.5, embed 4, other 16 bits): `0.5637 + 0.9129 * bits/w`.
Delta is BPB against 3.213188 (16 batches, 32,768 tokens). All runs below are 16 batches.

### 3a. Effective weights (what ships), uniform symmetric grids

| method (all per-group-32 scales) | bits/w stored | model bpp | BPB | delta BPB |
|---|---:|---:|---:|---:|
| baseline native ternary, per-matrix scale | 2.0 packed (1.585 raw) | 2.389 | 3.213188 | 0 |
| int4 absmax grid, 15 levels, fine rounding | 4.5 | 4.672 | 3.213211 | +0.000023 |
| int2 symmetric 3-level {-s,0,+s}, absmax scale | 2.5 | 2.846 | 3.213250 | +0.000062 |
| ternary Gaussian optimal 3-level (0.612 sigma / 1.225 sigma) | 2.0 | 2.389 | 3.215022 | +0.001834 |
| ternary BitNet absmean scale | 2.0 | 2.389 | 3.623532 | +0.410344 |
| int2 4-level offset grid {+/-0.5d, +/-1.5d} | 2.5 | 2.846 | 46.344093 | +43.130905 |
| binary absmean scale, zeros -> +s | 1.5 | 1.933 | 47.625176 | +44.411988 |
| binary absmean per-row / per-tensor | 1.510 / 1.500 | 1.942 / 1.933 | 47.585425 / 45.008664 | +44.372 / +41.796 |
| binary absmax grid, zeros alternating sign (unbiased) | 1.5 | 1.933 | 3.934484 | +0.721296 |

Rows that preserve the zero level and use an absmax-scaled grid containing +/-s
reproduce the ternary effective weights exactly (int4, int2 3-level, 1.5-bit optimal
within 0.002 BPB). Rows with Gaussian/absmean scale fail because sparse ternary weights
have mean|w| = f*|s| (f ~ 0.55 nonzero), shrinking every nonzero; the 4-level offset
grid has no zero and maps the 45% zeros to a constant positive bias, which diverges.

### 3b. Effective weights, VQ codebooks (1x8 and 4x4 tiles, global k-means codebook, per-matrix maxabs normalization)

| tile / codebook | bits/w (log2 C / T) | model bpp | BPB | delta BPB |
|---|---:|---:|---:|---:|
| 1x8 C=16 | 0.500 | 1.020 | 4.021720 | +0.808532 |
| 1x8 C=64 | 0.750 | 1.248 | 3.792597 | +0.579409 |
| 1x8 C=256 | 1.000 | 1.477 | 3.394753 | +0.181565 |
| 1x8 C=512 | 1.125 | 1.591 | 3.298164 | +0.084976 |
| 1x8 C=1024 | 1.250 | 1.705 | 3.262332 | +0.049144 |
| 1x8 C=2048 | 1.375 | 1.819 | 3.243309 | +0.030121 |
| 1x8 C=4096 | 1.500 | 1.933 | 3.225663 | +0.012475 |
| 4x4 C=16 | 0.250 | 0.792 | 4.810683 | +1.597495 |
| 4x4 C=64 | 0.375 | 0.906 | 4.289066 | +1.075878 |
| 4x4 C=256 | 0.500 | 1.020 | 3.979938 | +0.766750 |

4x4 at higher rates was not run (C=65536 would be needed for 1 bit/weight, assignment
cost prohibitive); every measured 4x4 point is already collapsed.

### 3c. Shadow weights (bf16 checkpoint tensor quantised, native forward recomputes codes)

This is NOT the deployment rate-distortion curve: modifying the shadow changes the
absmean threshold and int4 buckets. It is what happens if one tries to compress the
stored bf16 tensors directly. Baseline shadow is FP32/BF16 exact, BPB 3.213188.

| shadow method | bits/w stored | BPB | delta BPB |
|---|---:|---:|---:|
| uniform int4 absmax g32 | 4.5 | 3.302688 | +0.089500 |
| uniform int4 absmax per-row | 4.010 | 4.168647 | +0.955459 |
| uniform int4 absmax per-tensor | 4.000 | 6.109266 | +2.896078 |
| uniform ternary absmean g32 | 2.0 | 3.358689 | +0.145501 |
| uniform ternary absmean per-row | 1.510 | 3.313186 | +0.099998 |
| uniform ternary Gaussian optimal g32 | 2.0 | 3.400760 | +0.187572 |
| uniform int2 3-level absmax g32 | 2.5 | 4.039363 | +0.826175 |
| uniform int2 4-level offset g32 | 2.5 | 3.505115 | +0.291927 |
| uniform binary absmean g32 | 1.5 | 3.466573 | +0.253385 |
| VQ 1x8 C=16 rms | 0.500 | 19.328755 | +16.115567 |
| VQ 1x8 C=64 rms | 0.750 | 10.117420 | +6.904232 |
| VQ 1x8 C=256 rms | 1.000 | 5.256863 | +2.043675 |
| VQ 1x8 C=1024 rms | 1.250 | 3.690112 | +0.476924 |
| VQ 4x4 C=64 rms | 0.375 | 19.042562 | +15.829374 |
| VQ 4x4 C=256 rms | 0.500 | 10.575396 | +7.362208 |

Naive shadow PTQ already exceeds the 0.02 BPB threshold at 4 bits (best simple grid g32:
+0.0895); per-row/tensor absmax is destroyed by outlier rows/matrices (row max/RMS up to
20-40x, matrix max/RMS up to 176x). Shadow VQ is worse. Do not compress shadows; ship
codes plus per-matrix scales.

## 4. Knee and verdict

- Lossless range on effective weights: zero-preserving symmetric grids with absmax scale
  at 4 bit, 2 bit (3-level {-s,0,+s}), 1.5 bit (Gaussian-optimal or absmax) all give
  |delta BPB| <= 0.002. So from the 2-bit packed policy one can go to 1.585 raw bits/w
  (base-3 packing) or entropy-code at zero BPB change.
- Entropy floor for ternary codes: 1.405-1.417 bits/w (marginal per-matrix 1.4174, 4x4
  joint global 1.4052, global marginal 1.5415). At ~1.41 bits/w lossless coding saves
  0.42-0.58 bits/w versus the 2-bit packed body, equivalent to ~0.38-0.53 bits/param on
  the full model (baseline 2.389 model bpp -> ~1.85-1.97).
- Fixed-codebook VQ knee: 1.5 bits/w (1x8 C=4096) gives +0.0125 BPB, still inside the
  delta <= 0.02 bar; 1.375 bits/w (C=2048) gives +0.0301, outside. Below that it
  degrades monotonically: 1.25 -> +0.049, 1.125 -> +0.085, 1.0 -> +0.182, 0.75 -> +0.579,
  0.5 -> +0.809, and <=0.5 on 4x4 -> +0.77 to +1.6 BPB; uniform binary 1 bit -> +0.72 to
  +44 depending on scale (ternary zeros cannot be represented by 1 bit).
  Collapse point (quality falls off sharply): below ~1.25 bits/w; hard collapse by 1.0.
- 0.1 bit verdict: yes trivially from the 2.0-bit packed baseline, by base-3 packing
  (1.585) or entropy coding (1.41-1.42), zero BPB loss, no codebook or architecture
  change needed. Below the ternary entropy floor (~1.4 bits/w) another 0.1 bit is not
  achieved by post-hoc fixed VQ: 1.5 b/w barely passes (+0.0125), 1.375 fails (+0.030).
  MoE cannot deliver it on this checkpoint: config has moe_experts=1, moe_shared=1,
  topk=1, so both shared and routed FFN run on every token (1.0x sparsity, 2 FFNs per
  block); stored bits/param are unchanged or higher with more experts, and changing the
  architecture requires retraining. Codebook buys at most the last 0.085 bits/w to 1.5
  at the 0.02 bar; entropy coding is the stronger zero-loss lever.

## 5. Risks and caveats

- All curves use the CPU emulation of the CUDA nvfp4 activation path (baseline 3.213188
  vs journal 3.210864, residual +0.0023 BPB). Dense CPU fallback baseline is 3.249236.
  Deltas near 0.002 should be read with that residual in mind; relative ordering is
  consistent across 16 batches.
- Eval is the first 16 heldout batches (32,768 of 230,195 tokens); no full-heldout pass
  was run. Points near the 0.02 bar (C=4096 +0.0125, C=2048 +0.0301) could move on other
  windows. Each eval is 16 batches, no subsets mixed.
- VQ codebooks trained on 60k-98k sampled tiles, 10 k-means iterations, global codebook
  with per-matrix maxabs normalization; not optimal. Higher-rate 4x4 tiles were not run.
- Shadow tests use naive absmax/absmean scales; MSE-clipped scales might improve shadow
  numbers somewhat, but the shadow is a training artifact and re-derivation of codes
  makes it the wrong compression target anyway.
- Single checkpoint (lr2e5, P1, seed 7, 32.8M tokens); conclusions are for this model.

Artifacts: `/home/sehaxe/dormouse2/wt-v3/research/EXP-RATE-DISTORTION-artifacts/`
(`results.jsonl`, `rdlib.py`, `run_rd.py`, `analyze_rd.py`, `rdexp.py`). No git commits.

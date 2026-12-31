# Binary / 1-bit training: can it break the 33k ceiling?

Read-only research. No GPU used, no code edited, no git. Target file only.
Tags: **MEASURED** = prompt/journal or local microbench; **ESTIMATE** = arithmetic from tagged inputs, not run; **PAPER** = external primary paper, ISA/vendor doc, or toolchain audit, not reproduced here; **DESIGN** = unrun proposal.
Uncertainties: POPC rate is from an RTX PRO 6000 (sm_120) audit, not this 5070 Ti; ParetoQ 1-bit numbers are plot-only; vendor tables list FP4 703 TF nominal vs 483 TF measured here.

## Verdict first

**LIKELY-DEAD as a speed lever. SPECULATIVE only as a memory/equal-file quality experiment.**
Binary weights cannot break the 33.15k tok/s bf16-backward ceiling or give a >10x inflection on this card.
No native 1-bit, 2-bit, or int4 tensor instruction exists on sm_120; PTX `b1`/`s4` MMA is emulated on the integer tensor path, and CUDA-core XNOR-popcount is popcount-bound near 176 TF-equivalent (ESTIMATE), below measured FP4 483 TF (MEASURED).
Weight precision does not change GEMM MAC count; backward stays 16-bit or FP4 regardless of weight format.
Quality evidence is negative: binary trails ternary, which itself trails FP16 below 1B.

## 1. Ceiling arithmetic with current measured dtypes

| Quantity | Value | Tag |
|---|---:|---|
| Step time, 8192 tok/step, 650M v3 | 0.895 s/step = 9,146 tok/s | MEASURED |
| Actual matmul work | 5.49 GFLOP/tok = 44.98 TFLOP/step (recompute x4) | MEASURED |
| bf16 backward work and floor | 22.36 TFLOP/step / 90.5 TF = 247 ms/step | MEASURED/ESTIMATE |
| Ceiling with current dtypes | 8192 / 0.247 s = 33.15k tok/s | ESTIMATE |
| Full FP4 backward floor | 132 ms/step = 62k tok/s theoretical; sober 25.6-35.6k | MEASURED ledger/ESTIMATE |
| 10x current tok/s | 91.5k tok/s, 89.6 ms/step, 502 TF average actual matmul (>483 TF peak), zero non-GEMM | ESTIMATE |
| 10x over 33k ceiling | 331.5k tok/s, 24.7 ms/step, 1.82 PF actual matmul (1.29 PF nominal 6N) | ESTIMATE |

- Even the theoretical FP4 dense peak 703 TF (PAPER) is below the 1.29-1.82 PF needed for 10x over 33k; measured 483 TF (MEASURED) is 2.7x short.
- Dropping recompute reduces actual matmul to 33.73 TFLOP/step (ESTIMATE), still requiring 376 TF average for 10x current, with zero non-GEMM; practical FP4 program is 25.6-35.6k tok/s (ESTIMATE).
- Binary weight storage changes only 0.25 B/param to 0.125 B/param (ESTIMATE): about 81 MB saved at 650M (ESTIMATE) = 0.8% of 10.07 GiB peak (MEASURED) and 0.11 ms/step at 729 GB/s (ESTIMATE). Shadow, grads, optimizer states and activations dominate.

## 2. 1-bit weights from scratch: quality, capacity, kernels

| Work (primary) | Setting | Result | Tag |
|---|---|---|---|
| BitNet, arXiv:2310.11453 | 1-bit weights (sign), 8-bit activations, from scratch, high-precision optimizer/gradients | 125M/10B loss gap about +0.09 nats (figure-read); scaling law parallel to FP16 | PAPER |
| BitNet b1.58, arXiv:2402.17764 | Ternary W1.58A8, 100B tokens, RedPajama | 700M 12.87 vs 12.33 PPL (+4.4%); 1.3B 11.29 vs 11.25 (+0.4%); 3B 9.91 vs 10.04 (-1.3%); 700M task avg 44.3 vs 45.5 | PAPER |
| BitNet b1.58 2B4T, arXiv:2504.12285 | 2.4B params, 4T tokens, W1.58A8 | Competitive with similar-size FP models; extremely token-hungry, no 650M/tens-M-token evidence | PAPER |
| Spectra, arXiv:2407.12327 | 99M-3.9B, 300B tokens, ternary and binary | Binary 99M 39.8 vs TriLM 43.5 vs Float 44.3; binary 1.1B 47.1 vs Float 54.9 (-7.8 pts, -14%); ternary 3.9B matches Float | PAPER |
| ParetoQ, arXiv:2502.02631 | Unified 1/1.58/2/3/4-bit QAT, 125M-3B | Learning transition 2-3 bits; ternary, 2-bit, 3-bit comparable; binary clearly worse; 90% FP + 10% QAT beats scratch at every width; QAT saturates about 30B tokens for <=2-bit vs 10B for 3/4-bit | PAPER |
| OneBit, arXiv:2402.11295 | 1-bit weight-only W1A16, pretrained/QAT+KD | At least 81% of non-quantized performance on LLaMA; not from scratch | PAPER |
| XNOR-Net, arXiv:1603.05279 | Binary weights + activations, ImageNet vision | Binary-weight AlexNet only 2.9% top-1 below FP; binary activations trade far more accuracy; no LLM evidence | PAPER |
| LittleBit, arXiv:2506.13771 | Binary low-rank factors, post-hoc QAT+KD | Llama2-7B 1.0 bpw 9.08 PPL vs FP16 5.47; no parity | PAPER |
| BitNet a4.8 / v2, arXiv:2411.04965, 2504.18415 | W1.58 with 4-bit activations, 95B A8 + 5B A4 | A4 vs A8 +0.41 PPL at 400M, +0.31 at 1.3B, +0.14 at 3B, +0.15 at 7B; A4 without Hadamard diverges at 1.3B/3B | PAPER |

- **Capacity**: ternary carries log2(3)=1.585 bits/param and a zero/abstain state; binary carries 1.0 bit/param with no zero. At equal file size, 1-bit packs 8 params/byte vs 4 trits/byte (6.34 bits), so 2.0 vs 1.585 bits per original slot, or 2x parameters at equal bytes (ESTIMATE). No primary tests from-scratch binary at equal file below 1B; equal-param evidence says binary loses 2-4 task points to ternary (PAPER).
- **Kernel support**: no native binary tensor op on sm_120. CPU bitnet.cpp uses LUT/I2_S at 2 bpw (PAPER); GPU W2A8 uses int8 `dp4a` (PAPER). Our forward already runs ternary weights through NVFP4 tensor cores at 483 TF measured (MEASURED), so weight encoding is not the bottleneck.
- **Recipe**: all positive low-bit results keep bf16/fp16 latent weights, full-precision gradients and optimizer states; none trains binary with binary latents or binary gradients.

## 3. Binary activations, 1-bit optimizer states, dynamics

- **Binary activations**: BitNet 2023 uses 8-bit activations; b1.58 uses 8-bit; a4.8/v2 only reach 4-bit activations after a hybrid/Hadamard recipe and 95B tokens at 8-bit (PAPER). XNOR-Net binary activations are vision-only with large accuracy loss (PAPER). No primary shows binary activations training an LLM at 650M; default reject. Our own nvfp4 activation path already needs bf16 exceptions on KDA stacks to avoid NaNs in one report (MEASURED local REPORT).
- **Optimizer states**: 1-bit Adam (arXiv:2102.02888) compresses communication up to 5x with warmup, frozen variance preconditioner and error feedback on up to 256 GPUs; it is not a single-GPU compute or memory win (PAPER). Lion (arXiv:2302.06675) uses sign updates but keeps momentum, halving Adam state rather than 1-bit storage; quality is Adam-like (PAPER). Block-wise 8-bit optimizers match 32-bit (arXiv:2110.02861, PAPER); our AdamW8Bit is already this regime.
- **Our gates**: int8 EMA PASS and int8 grad-EF PASS (MEASURED); fp8 EMA FAIL at +0.0600 BPB (MEASURED); int8 master FAIL at 86% and ternary master FAIL at 98.71% vs 99% agreement gate (MEASURED). Binary masters or moments are strictly more aggressive; do not reopen.
- **Dynamics**: STE with 1-bit weights loses the zero state and 0.585 bits/param vs ternary (ESTIMATE), adds sign-flip noise and needs full-precision shadow; ternary already fails the master-tracking gate at 650M (MEASURED). No primary binary from-scratch parity at 650M exists.
- **Optimizer wall ceiling**: AdamW8Bit + EMA traffic is about 6.5 + 25 = 31.5 GB/step (ESTIMATE); at 729 GB/s that is 43 ms/step (MEASURED bandwidth/ESTIMATE), 4.8% of 0.895 s; binary moments/EMA save at most about 20-35 ms (ESTIMATE) and cannot touch the 247 ms bf16 backward floor (MEASURED/ESTIMATE).

## 4. 5070 Ti hardware: what actually accelerates

| Item | Fact | Tag |
|---|---|---|
| GPU | 70 SMs, 8960 CUDA cores, 280 tensor cores, 2.30-2.45 GHz, 16 GB, 896 GB/s spec / 729 GB/s measured | PAPER/MEASURED |
| Native tensor formats | BF16/FP16, FP8, FP6, FP4 (block-scaled OMMA/QMMA), INT8 IMMA | PAPER |
| Measured peaks | BF16 dense 90.5 TF; FP4 GEMM 483 TF (703 TF vendor nominal); INT8 about 2x BF16 (~169-181 TF; local GEMM 168.9 TOPS) | MEASURED |
| 1-bit tensor | None on any Blackwell. PTX `mma.b1` assembles but ptxas lowers it to MOVM/LOP3/SHF unpack + IMMA.16832.U8.U8; Ada/Hopper had BMMA, sm_120 has zero BMMA SASS class | PAPER/ISA audit |
| 2-bit / int4 tensor | No native int4: PTX `s4/u4` MMA is sign-extended to INT8 and emulated as IMMA S8 on sm_90+; FP4 is a 4-bit float, not int4 | PAPER/ISA audit |
| POPC / logic rate on sm_120 | POPC about 16 lanes/SM-clock; LOP3/IADD3/SHF about 62-64 lanes/SM-clock (RTX PRO 6000 measurements) | PAPER |
| CUDA XNOR-popcount ceiling | 70 SM x 2.45 GHz x 16 = 2.74e12 popc/s; x32 bits = 87.8 T bit-MAC/s = 176 TF-equivalent (2 FLOP/MAC) | ESTIMATE |
| Naive 32-lane x int32 TOPS arithmetic | 70 SM x 2.45 GHz x 64 x 32 = 351 T bit-lanes/s = 702 TF-equivalent only if popcount were free; POPC is 1/4 the LOP3 rate, so real bound is 176 TF; even optimistic 32 POPC lanes/SM-clock = 351 TF, still below 483 TF | ESTIMATE |
| INT8 tensor throughput / end-to-end | GEMM 168.9 TOPS vs BF16 82.3 TF (2.05x), but end-to-end 0.72x slower on FFN shape due to quantize 46 us + GEMM 42.9 us + dequantize 48.9 us | MEASURED local |

- **XNOR-popcount is not a tensor core path.** It uses CUDA-core LOP3/POPC plus reduction; the W1A1 math is not representable by FP4/INT8 tensor objects without unpacking.
- **Native FP4 is the fastest unit on this card** (483 TF measured, 241.5 T MAC/s, MEASURED). INT8 is roughly half that (ESTIMATE/MEASURED ~169 TOPS). CUDA popcount is about 0.36x FP4 (ESTIMATE).
- **Emulated `mma.b1` is useless for speed**: unpack plus IMMA drives the int8 tensor unit (~169-181 TF) and adds overhead; it is slower than FP4 (483 TF) and no better than existing int8.

## 5. What would actually make binary >10x, and what is impossible

- **Impossible on this card**: >10x inflection or breaking 33k by weight binarization. GEMM FLOPs are unchanged, native tensor rates are unchanged, backward gradient math is unchanged, and popcount CUDA cores are slower than FP4. 10x current needs 502 TF average actual matmul with zero non-GEMM (ESTIMATE), above measured 483 TF peak (MEASURED).
- **Bit-packed batch / unpacked compute**: saving storage, then unpacking bits to FP4/INT8/BF16 for tensor GEMM, keeps MAC count identical and adds unpack kernels. It cannot raise tensor throughput; at best it cuts weight load bytes, which are already small (81 MB saved, MEASURED/ESTIMATE).
- **Binary accumulation**: popcount integer accumulation is exact for W1A1 forward, but (a) W1A1 forward is not usable for training quality and is slower than FP4 on this card, and (b) backward `dx = g W` and `dw = g^T x` have continuous grads and activations, so they cannot use XNOR-popcount or binary accumulation without quantizing grads/activations too. No evidence supports W1A1 training at 650M.
- **Ternary-native bit-packing**: 5 trits in 8 bits gives 1.6 bpw (PAPER) vs 2 bpw; saves 20% of weight bytes (about 32 MB at 650M, ESTIMATE), zero FLOP/wall change. Runtime must unpack anyway.
- **Memory-only wins**: binary body codes 80.7 MB vs 161.3 MB for 2-bit at 645M body params (ESTIMATE); peak 10.07 GiB (MEASURED) means about 0.8% VRAM saving. Equal-file capacity (2.0 vs 1.585 bits/slot, ESTIMATE) is the only real binary thesis, but no primary shows binary recovers its 10-15% quality deficit by doubling width (PAPER: ParetoQ/Spectra).

## 6. Cheap decisive tests (pre-registered; total <=4 GPU-h)

All test budgets and gate thresholds below are DESIGN pre-registrations; expected values are ESTIMATE unless marked.

**T1. Hardware microbench (first; <=0.25 GPU-h).** DESIGN, no repo edit now.
- Implement in a scratch harness: (a) NVFP4 `_scaled_mm` baseline, (b) INT8 `_int_mm` baseline, (c) uint32 bit-packed W1A1 XNOR+POPC CUDA kernel with inline popc, (d) 1-bit weights unpacked to int8/FP4 for W1A8. Shapes matching v3: M=8192, N=5120, K=1280 and M=8192, N=1280, K=5120; CUDA events; include packing and unpacking.
- Pre-registered gates: for >10x relevance, binary GEMM must reach >=1.0 PF-equivalent (>=2.07x measured FP4 483 TF) on both shapes and end-to-end including pack <=0.5x FP4 time; any forward format swap must beat ternary-packed FP4 by >=1.15x. Kill if <=483 TF-equivalent (cannot even match FP4) or if it cannot express backward dx/dw with continuous gradients.
- Expected with tagged arithmetic: POPC-bound ~176 TF-equivalent (ESTIMATE), 0.36x FP4, fails by about 5.7x. Cost at most 0.1-0.25 GPU-h. This alone decides the speed question.

**T2. 650M binary-weight (sign) A/B vs ternary (<=3.2 GPU-h).** DESIGN, requires a new sign code map in `train/src/dormouse_train/model/quant.py:203` and `lowbit_mm.py:711` (current `bits.py:37` supports only ternary_native=2 and int4_native=4).
- Arms: T = current ternary_native; B = sign binary weights (no zero), same block0 int4, NVFP4 activations, bf16 shadow, AdamW8Bit, LR, data order and scales. 2 seeds x 2 arms x 3000 steps at 0.895 s/step = 10,740 s = 2.98 GPU-h; with final eval about 3.2 GPU-h; 24.6M tokens (0.038 tok/param), a screen only.
- Pre-registered gates: pass only if 2-seed mean paired delta BPB(B-T) <= +0.02 and both seeds <= +0.05, no NaN/divergence, train-loss gap <= +0.02 nats. Kill if mean > +0.03 or any divergence; no promotion on inconclusive. Eval protocol: same manifest, eval_batches>=16, autocast off, paired windows.
- Expected: fail. Binary is 2-4 task points below ternary at 99M-1.1B with 300B tokens (PAPER: Spectra); our 24.6M-token budget is far shorter, so the gap should be larger. Even a surprise pass cannot give speed without T1; equal-file needs a separate 2x-width run (>4 GPU-h) and is not recommended.

**T3. Binary optimizer state / EMA (<=0.2 GPU-h, lowest priority).** DESIGN.
- Arms: 200 steps each at 650M, current int8 EMA/AdamW8Bit vs 1-bit sign EMA with error feedback (optionally 1-bit m/v); 2 runs x 200 x 0.895 s = 358 s = 0.10 GPU-h plus eval.
- Gates: wall gain >=5% (>=45 ms/step) AND delta BPB <= +0.02 with no divergence. Arithmetic: optimizer+EMA traffic 31.5 GB/step floors at 43 ms (4.8% of step); binary-state change alone saves <=20-35 ms (2-4%) (ESTIMATE), and EMA fusion can capture most of that without binary. Expected fail; skip unless EMA fusion is prioritized separately. Binary master weights are already closed by int8 master 86% and ternary master 98.71% (MEASURED).

## 7. Bottom line and what would change it

- Keep FP4 forward, FP4 backward (fix dx graph refusal), recompute/non-GEMM cuts, and optimizer/EMA fusion. That path is the only measured route toward 25-36k tok/s; binary adds nothing to its GEMM or backward floor.
- Do not spend GPU on binary weights for speed. If an equal-file/memory quality claim must be tested, run T1 (<0.25 GPU-h) first; T2 (3.2 GPU-h) only if T1 unexpectedly beats FP4 or the equal-file question is explicitly funded. Total suite <=3.65 GPU-h.
- Verdict would change only with (a) native binary/ternary tensor hardware above 1 PF with a backward path, or (b) a primary recipe showing binary weights within +0.02 BPB of ternary at 650M and continuous-gradient backward. Neither exists on RTX 5070 Ti or in the literature reviewed.
- Primary literature used: arXiv:2310.11453, 2402.17764, 2504.12285, 2411.04965, 2504.18415, 2402.11295, 1603.05279, 2407.12327, 2502.02631, 2506.13771, 2102.02888, 2302.06675, 2110.02861. Hardware: PTX ISA 9.4 `mma` section; Blackwell ISA probe (ptxas/ptx/sass); Crucible sm_120/ptxas notes; IACR ePrint 2026/2469 (RTX PRO 6000 pipe rates, search-snippet verification). Local anchors: `train/research/SPEED-FLOPS-LEDGER-2026-12-18.md`, `BINARY-VS-TERNARY.md`, `lowbit/REPORT.md`.

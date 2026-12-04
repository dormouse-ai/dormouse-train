# BitNet family: what is actually proven at 93.5M scale

2026-12-04. Sources cited inline; "vendor" means not independently replicated.

**Bottom line.** b1.58 is an inference-efficiency result, not a free quality win. Its claimed parity point is 3B parameters at 100B tokens; at 99M-700M every official or independent comparison puts ternary behind FP16. At 93.5M/2B tokens there is no parity evidence, and training memory is unchanged because QAT keeps FP16 master weights and Adam states. Ternary is a later experiment for CPU inference only; otherwise train FP16/BF16 first.

## Comparison

| method | year | weight bits | act bits | scale evidence | smallest model where it matched FP16 |
|---|---|---|---|---|---|
| BitNet b1.58, 2402.17764 | 2024 | 1.58 ternary | 8, per-token absmax | 100B tok, 700M-3.9B; 700M 12.87/12.33 PPL; 3B 9.91/10.04 | 3B (vendor; 3.9B confirms) |
| BitNet a4.8, 2411.04965 | 2024 | 1.58 | 4 + 8-bit TopK-50% | 100B (95B A8 + 5B A4), 700M-7B; 3B 9.97/9.97/9.61 | none; ties b1.58 at 7B |
| BitNet v2, 2504.18415 | 2025 | 1.58 | 4 + Hadamard, 8 base | 100B (95B A8 + 5B A4), 400M-7B; 7B A4 9.24 vs 9.09 b1.58 | 7B, PPL only |
| bitnet.cpp, 2502.11880 | 2025 | 2 bpw (I2_S); 1.67 (TL2) | 8 | 700M-100B; 4.08-6.25x x86, 2.15-4.91x ARM | n/a (inference) |
| BitNet-2B4T, 2504.12285 | 2025 | 1.58 | 8 | 2.4B, 4T tok; avg 54.19 vs Qwen2.5-1.5B 55.23 | 2.4B, vendor "on par", no same-arch control |
| Spectra TriLM, 2407.12327 | 2024 | 1.58 | 8 (assumed) | 300B tok, 99M-3.9B; 99M 43.5/44.3; 190M 42.4/46.7; 3.9B match | 3.9B |
| ParetoQ, 2502.02631 | 2025 | 1, 1.58, 2, 3, 4 | 16 (weight-only) | 100B, 125M-3B; 600M ternary > prior 3B ternary | none claimed |

## 1. BitNet b1.58

The recipe is a LLaMA-shaped Transformer (RMSNorm, SwiGLU, RoPE, no bias) with every linear layer replaced by `BitLinear`. Weights use per-tensor absmean: `gamma = mean(|W|)`, then round-clip `W/gamma` to {-1, 0, 1}. Activations use per-token absmax to INT8 in [-127, 127], with no zero point. Gradients use a straight-through estimator; a full-precision latent weight accumulates updates in mixed precision. The 100B-token RedPajama run uses a two-stage schedule. v2's 400M config is 24 layers, d=1024, 16 heads, 1M batch, 2k sequence, LR 1.8e-3 to 1.2e-3.

The 1.58 is `log2(3) = 1.58496`, the information content of three equiprobable symbols, not the file format. Production kernels store 2 bits per weight (I2_S, W2A8) or pack five trits at 1.625 bpw; the best irregular packing is 1.67 (TL2).

The "new scaling law" claim is qualitative: cost equivalence (13B ternary roughly 3B FP16) and quality parity "starting from a 3B size" at 100B tokens. No exponent is fitted; there is no 100M or 400M point.

At 100M-400M the paper has no measurement. The nearest official point, 700M, is behind by 0.54 PPL and 1.2 average accuracy points. The only official ~400M run is v2's 400M: W1.58A8 scores 13.50 PPL against b1.58's 13.37, with no FP16 baseline. Spectra's 390M run is 46.4 vs 48.5 average. The sub-700M region is unsupported; every point says the gap widens as the model shrinks. Even 3B is fuzzy: at 1.3B the PPL gap is 0.04 (11.29 vs 11.25), the average gap 0.8 points.

## 2. a4.8 and v2

**a4.8** keeps ternary weights and attacks activation outliers with a hybrid. Inputs to attention and FFN get INT4 absmean (`beta = mean(|X|)`, scale `beta/sqrt(7)`, clip [-8, 7]). Intermediate states (attention output, FFN down) keep INT8 but are top-K sparsified at 50%, with ReLU-squared GLU. It is continue-trained from b1.58: 95B tokens at A8, then 5B at A4, reusing optimizer state. The result is parity with b1.58, not FP16: at 3B, 9.97 PPL for both ternary variants vs 9.61 FP16; at 7B, 9.37 vs 9.24 vs 9.20. A 2B/2T run scores 60.05 vs 60.22. The 4-bit gain is inference cost, not quality.

**v2** keeps the same INT4 absmean but replaces sparsification with H-BitLinear: an online Hadamard transform before quantizing the inputs to `W_o` and `W_down`, making activations Gaussian-like. It trains from scratch at A8, then continues 95B A8 + 5B A4, reusing optimizer state. Removing the Hadamard makes A4 diverge at 1.3B and 3B, so the transform is load-bearing. A4 deltas versus b1.58 are +0.41 PPL at 400M, +0.31 at 1.3B, +0.14 at 3B, +0.15 at 7B (9.24 vs 9.09; the a4.8 FP16 control is 9.20). v2 A8 beats b1.58 by 0.16-0.61 average points at 1.3B-7B. v2 supersedes a4.8 for batched GPU serving; dense INT4 beats top-K sparsity on hardware.

## 3. bitnet.cpp and formats

The kernels are TL (element-wise LUT) and I2_S (MAD, element-wise int2 with scale). I2_S matches training exactly (ternary weights, per-tensor INT8 activations), so it is lossless; TL1_1 and TL2_1 are also lossless via int16 pack/unpack. Storage: TL1 2 bpw, TL2 1.67, I2_S 2; llama.cpp's TQ1_0 is 1.69 and TQ2_0 2.06. GPU kernel is W2A8 (2 bits/weight): 16 values per 32-bit word, then `dp4a`.

The paper reports up to 6.25x over FP16 on an i7-13700H at 7B, 2.32x over T-MAC and 1.33x over TQ1_0; on M2 Ultra, 4.91x over FP16 at 70B and 1.65x over TQ1_0. At 700M it shows 4.08x x86 and 2.15x ARM. The README quotes 1.37-5.07x ARM and 2.37-6.17x x86, not the paper's maxima. GPU W2A8 reports 1.27-3.63x per GEMV versus BF16 on A100, and 2.89-3.27x end-to-end versus Gemma-2-2B/vLLM, a different model and runtime.

No 0.5-1 bpw file is supported. The information floor for three equiprobable symbols is 1.585 bpw; formats land at 1.625-2.06. Sub-1.58 needs sparsity: Sherry (2601.07892) reports 1.25 bpw with 3:4 sparsity, BITCOS (2609.16338) 1.485 bpw via zero coding, with 1.18x CPU and 1.27x GPU decode. Neither is in bitnet.cpp. Binary 1-bit is 1 bpw but quality collapses: Spectra Binary 99M scores 39.8 vs 44.3 FP16 and 43.5 TriLM; at 560M, 44.5 vs 50.5. The paper focuses on decode; the 6.25x is a 7B CPU number. At 93.5M the gain will be well below 4x.

## 4. BitNet-2B4T and the crossover

2B4T is a 2.4B-parameter (repo; the paper says 2B), 4T-token, 128k-vocab, 4096-context W1.58A8 model with ReLU-squared, SubLN, no bias. It averages 54.19 across 16 benchmarks versus Qwen2.5-1.5B 55.23, SmolLM2-1.7B 48.70, LLaMA-3.2-1B 44.90, Gemma-3-1B 43.74, MiniCPM-2B 42.05. Competitive, not parity: 1.04 points behind a 1.5B model, 7.08 behind on MMLU (53.17 vs 60.25). It mixes token budgets (4T vs 18T/11T/9T/2T/1.1T) and training methods (pruning/distillation). With no same-architecture FP16 control, 2B4T cannot establish a crossover. Its 0.4GB non-embedding memory, 29ms CPU TPOT and 0.028J are vendor estimates on one i7-13800H.

Below 1B there is no clean evidence. 2B4T is 2.4B; the 1-bit table puts OLMo-Bitnet-1B at 32.22 average and Bonsai-0.5B at 41.06, both far below 2B4T's 60.68, but without FP16 controls. Spectra is the useful check: 99M, 190M, 390M and 560M TriLMs all trail same-parameter FP16 (99M 43.5 vs 44.3; 190M 42.4 vs 46.7; 390M 46.4 vs 48.5; 560M 48.4 vs 50.5), and it only claims a match at 3.9B. b1.58 says 3B. The crossover is around 2-3B, metric-dependent, not shown below 1B. 2B4T lists scaling laws as future work.

## 5. 2025-2026 work that changes the picture

**ParetoQ (Meta, NeurIPS 2025, 2502.02631)** is the most relevant. It unifies 1/1.58/2/3/4-bit QAT across 125M-3B and finds a sharp transition between 2 and 3 bits: below 3 bits the network reconstructs representations. Ternary, 2-bit and 3-bit are tied on the size-accuracy frontier and beat 4-bit at equal effective size; learnable scales (SEQ) beat absmean. A 600M ternary ParetoQ beats the previous 3B ternary SoTA, and a 1.58-bit LLaMA-3 8B closes 37.8% of the gap to FP16 with 30% of the tokens. The best budget is 90% FP pretraining plus 10% QAT; QAT saturates at about 30B tokens for 1.58-bit versus 10B for 3/4-bit. From-scratch ternary is worse than FP-then-QAT at equal tokens.

**BitDistill (Microsoft, 2510.13998)** converts Qwen3 0.6B/1.7B/4B into ternary with SubLN, continued pretraining, and logit plus multi-head attention distillation. It reports FP16 parity on GLUE and CNNDM, while plain 1.58-bit SFT loses 13.9-15.3 points and the gap grows with size. Task-specific and vendor-reported, but the best 0.6B evidence.

**Others.** Sparse-BitNet (2603.05168) adds N:M sparsity for up to 1.30x, an efficiency gain. pQuant (2602.22592), LC-QAT (2606.10531) and E8-QAT (2610.27699) push 2-bit QAT with a high-precision branch or vector codebooks; none reports ternary parity below 1B. No 2026 paper supersedes b1.58: v2 replaces a4.8 for 4-bit activations, ParetoQ replaces absmean for small models, BitDistill replaces from-scratch ternary when a teacher exists.

## What applies to a 93.5M model trained from scratch on 2B tokens

1. **b1.58: no, for quality.** At 99M-560M it is 0.8-4.3 average points behind FP16 and 2x LAMBADA perplexity at 99M, even with 300B tokens. No ternary run exists at 2B tokens. Training memory is not reduced: FP16 master weights, gradients and two Adam states remain. Not the default; an ablation only if CPU inference is the product.
2. **a4.8: no.** Needs a b1.58 checkpoint plus 100B tokens, and is behind b1.58 at 400M. Top-K sparsity fights dense GPU kernels.
3. **v2: no for training, maybe for serving.** Hadamard only pays off for 4-bit activations; at 93.5M batch-1 decode is memory-bound, so INT4 buys little.
4. **bitnet.cpp: inference only.** At 93.5M attention, embeddings and per-token overhead shrink the 4-6x headline. On CPU, I2_S at 2 bpw is lossless and about 2.4x over FP16 on non-embedding weights; TL2 saves another 16%, not 4x.
5. **2B4T: copy the architecture, not the weights.** SubLN, ReLU-squared, no bias and RoPE are free. The 2.4B/4T result does not transfer to 93.5M/2B.
6. **ParetoQ: the only ternary route worth trying.** FP16 pretrain, then QAT with learnable scales/SEQ. Saturation at 125M needs about 30B QAT tokens; 2B is 15x short, so expect a gap.
7. **BitDistill: later.** Needs an FP16 teacher and task data; a deployment step, not a pretraining recipe.
8. **Spectra: the base rate.** At 99M with 300B tokens ternary still lost; 2B tokens will not beat that.
9. **Sub-1.58 and 4-bit.** Sherry/BITCOS are unreplicated and not in bitnet.cpp. For bytes, 4-bit PTQ/QAT is better supported; at equal effective size ternary/2/3-bit are tied.

**Compression reality check.** With 32k vocab, d=512 and untied embeddings, embeddings plus LM head are 32.8M of the 93.5M parameters. Keep them at 16 bits, quantize the other 60.7M at 2 bpw: about 81MB vs 187MB FP16, 2.3x, not 4x. Tied embeddings give about 3.6x. 2B4T quotes non-embedding memory.

**Unproven or vendor-reported:** 3B parity is one lab, 100B tokens, unreplicated; the "scaling law" is not fitted; a4.8/v2 are one lab, one dataset; v2 has no FP16 column; bitnet.cpp numbers are two CPUs with a README/paper mismatch; the GPU 3x compares a different model and runtime; 2B4T is 1.04 points behind Qwen2.5-1.5B; BitDistill is task-specific; ParetoQ's 125M recipe is FP-then-QAT; Sherry/BITCOS are unreplicated. Nothing proves parity at 93.5M/2B tokens.

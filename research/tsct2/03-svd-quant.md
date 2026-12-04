# Low-rank + low-bit: what the literature proves for a 576/2304 FFN

Research note, 2026-12-04. PPL is WikiText-2; compression means parameter reduction.

**Bottom line.** Post-hoc SVD is not free: ASVD costs +7/+20/+56% PPL on LLaMA-7B at 10/15/20% compression; SVD-LLM reaches 9.27 at 40% and 15.00 at 60% (dense 5.68). Training factors from step 0 is the only route with evidence of matching dense at 1.7-4x compression (Spectron, LaX), but both need a stabilizer. Both-factor low-bit schemes (LittleBit binary, OneBit 1-bit) cost 60-80% PPL at 7-13B; no paper reports near-bf16 at 0.5-1.0 bits/parameter. For our 2304x576 FFN, rank 192-256 at 2-bit packed ternary is 0.83-1.11 bits per dense-equivalent parameter, the credible band. Whole-file 0.5-1.0 is not reachable at 93.5M: embeddings and attention set a ~1.2-1.6 bpp floor.

## 1. The accounting

For `W` in `R^{m x n}`, rank `r` stores `r(m+n)` values: `ratio = r(m+n)/(mn)`. With `m=2304`, `n=576`: `mn=1,327,104`, `r(m+n)=2880r`, `ratio=r/460.8`. "bpp" below is bits per dense-equivalent parameter.

| r | factor params | ratio | 2-bit | 4-bit | ternary 1.585 | 2-bit vs bf16 |
|---|---|---|---|---|---|---|
| 64 | 184,320 | 0.139 | 0.278 | 0.556 | 0.220 | 57.6x |
| 96 | 276,480 | 0.208 | 0.417 | 0.833 | 0.330 | 38.4x |
| 128 | 368,640 | 0.278 | 0.556 | 1.111 | 0.440 | 28.8x |
| 192 | 552,960 | 0.417 | 0.833 | 1.667 | 0.660 | 19.2x |
| 256 | 737,280 | 0.556 | 1.111 | 2.222 | 0.881 | 14.4x |

Scales and metadata add 3-6%. Attention 576x576 uses `1152r/331,776 = r/288`, twice the FFN ratio. `U` is `2304 x r` and holds 80% of factor values; `V` is `r x 576`. Cheap bits belong on `U`: at r=256, U 1-bit/V 4-bit is 0.889 bpp; U 2/V 4 is 1.333; at r=192, U 1/V 4 is 0.667 and U 2/V 4 is 1.000; at r=128, U 2/V 4 is 0.667.

## 2. What each method compresses, and what it costs

| method | factorized | quantized | reported quality | caveat |
|---|---|---|---|---|
| ASVD 2312.05821 | all linear weights, activation-scaled SVD, per-layer rank | none; INT8/4 compatible | LLaMA-7B 5.68 -> 6.09 / 6.80 / 8.89 at 10 / 15 / 20% | training-free; PPL accelerates past 15%; MLP sensitive |
| SVD-LLM 2403.07378 | all linear weights, whitening + sequential low-rank update | none; hybrid optional | LLaMA-7B 20 / 40 / 60%: 7.73 / 9.27 / 15.00; 20% Mistral 7.47, LLaMA2 7.73, OPT 14.47 | update is LoRA-like; far from dense at 40%+ |
| Basis Sharing 2410.03765 | Q,K,V,Up,Gate share a basis across adjacent layers; O, Down individual | none | LLaMA2-7B 20% 7.70 (their SVD-LLM 8.5); LLaMA-7B 50%, 2-layer groups 19.99 (1 layer 23.97) | same-shape only; 2-layer groups above 30%, 4-5 below |
| Palu 2407.21118 | K/V projection weights; low-rank latent cache | 4-bit KV cache | 50% KV cache, strong accuracy; 91.25% with quantization, 2.91x attention, PPL 1.19 below KVQuant | weights not stored compressed; model file unchanged |
| SVD-LLM V2 2503.12340 | all linear weights; per-matrix ratio from truncation loss | none; GPTQ optional | LLaMA-7B 20% 7.12 (7.94); LLaMA-3-8B 8.01 (11.82); layer-27 Q more sensitive than layer 1 | grouped by Q/K/G/U, not per head |
| D-Rank 2509.25622 | all linear weights; effective-rank + Lagrange allocation | none | LLaMA-3-8B 20%: >15 PPL lower on C4; LLaMA-7B 40%: +5% zero-shot | middle layers more rank; early/late redundant; preprint |
| ARA 2510.19389 | all linear weights; learned per-singular-value masks | optional GPTQ/LoRA | LLaMA2-7B 80% 6.42 (uniform 8.38); 60% 10.85 (16.14); +LoRA 60% 9.98 | 10 C4 epochs; Q/K compressed most; V/Gate/Down often dense |
| AIR 2606.19993 | all linear weights; influence-aware ALS ranks | optional LoRA | LLaMA-7B 80% param rate 7.51 (SVD-LLM(W) 7.87); 60% 11.27 (13.81) | uniform rate across layers; workshop paper |
| DBW 2610.06026 | SVD components; learned bit width including 0 (prune) | 0-5 bits per component | LLaMA2-7B 1.61 bpw 10.54 (6.22); 1.0 bpw 12.62 | ~47% pruned, rest ~3 bits; QAT |
| LittleBit 2506.13771 | W = UV^T; both factors binarized; row/col/latent scales | 1-bit factors + fp16 scales | Llama2-7B 1 BPW 9.08 (5.47); 13B 8.18 (4.88); 0.8 BPW 13B 8.52 | both binary; QAT+KD; 0.1 BPW 15.92 |
| OneBit 2402.11295 | not a factor pair; 1-bit sign + rank-1 fp16 vectors | ~1.0073 bits/param | LLaMA2-7B 9.73 Wiki / 11.11 PTB (5.47 / 6.97) | SVD is initialization only; 81-83% of FP16 |
| LQER 2402.02446 | low-rank correction of quantization error | W4A8 dense + high-precision correction | W4A8 near-lossless; W3A8 L2QER rank ~64 (LQER ~600); 1.36x fewer resources | correction stays high precision |

## 3. Rank allocation: measured recipes

- **ASVD:** MLP more sensitive than MHA; Q/K compress well, V less; first layer most compressible; per-layer rank 10-90%.
- **SVD-LLM V2:** ratio per matrix from truncation loss, grouped Q/K/Gate/Up; layer-27 Q more sensitive than layer 1, so layer 1 compresses more and late Q less; `r = |G| R L_min / sum(L_G)`.
- **ARA:** LLaMA2-7B keeps lower rank in the first three and last two layers; Q/K most compressed; V/Gate/Down often dense. Qwen3-8B differs: first layer more rank, K important. Fixed recipes do not transfer.
- **D-Rank:** middle layers more rank, early/late redundant; >15 PPL lower on C4 at 20%, +5% accuracy at 40%.
- **DBW:** attention lower SVD entropy, pruned more; MLP higher entropy, pruned less with higher bits.
- **Basis Sharing:** share Q/K/V/Up/Gate across adjacent layers, not O/Down; 2-layer groups above 30%, 4-5 below.

Q/K are safest; V/O and FFN Down riskiest; depth effects disagree. No LLaMA recipe transfers to our 18-layer KDA/GQA mix; measure per matrix.

## 4. Train-time factorization vs post-hoc SVD

Post-hoc SVD costs quality even at mild compression: ASVD 5.68 -> 6.80 at 15%, SVD-LLM 7.73 at 20% and 9.27 at 40%. Recovery narrows but does not close it: ARA+LoRA at 60% is 9.98 against 5.47 dense.

Native low-rank training has the opposite evidence. Spectron (2602.12429) trains a 454M fully factorized model matching 780M dense at equal compute on FineWeb, 42% fewer parameters; without spectral renormalization it spikes. LaX (2505.21732) shows plain low-rank loses 2.2-2.4 PPL at 60M-350M (60M 36.25 vs 34.06; 350M 21.18 vs 18.80), while latent crossing matches or beats dense at rank 128/256 versus 512/1024.

No paper ablates native vs post-hoc at the same rank and tokens. The evidence is one-sided: post-hoc needs recovery and stays behind; native can match dense at 1.7-4x with a stabilizer. Our rank-256 FFN is on the native side; rank and precision are the open questions.

## 5. Are both factors stored ternary or low-bit?

Yes, and the cost is large. LittleBit binarizes both `U` and `V`, adds row/column/latent scales, and uses QAT+KD: at 1 BPW Llama2-7B is 9.08 vs 5.47 and 13B is 8.18 vs 4.88; at 0.8 BPW 13B is 8.52; at 0.1 BPW 7B is 15.92. OneBit uses a 1-bit sign matrix plus rank-1 fp16 vectors at ~1.0073 bits/param and gets 9.73/11.11 on LLaMA2-7B versus 5.47/6.97. DBW's 1.61 bpw sweet spot is ~47% pruned components at ~3 bits, not 1 bit everywhere (10.54 vs 6.22).

The safer direction keeps the correction high precision. LQER and ZeroQuant-V2 (2303.08302) keep low-rank correction at 8 bits: ZeroQuant-V2 finds fp16 and INT8 identical, W4 nearly lossless, but W2 coarse 24.17 versus 11.90 even with rank-8 compensation; LQER gets near-lossless W4A8 with rank-64 correction at W3A8.

DELTA (EMNLP 2026, 2026.emnlp-main.2287) studies factor precision: under a fixed budget it jointly chooses rank, per-factor bit widths and quantization direction and beats symmetric SVD by up to 68.2% PPL on WikiText-2 and 53.2% on C4. Its storage model is `r(m+n)(b+alpha)`. Asymmetric factor precision is the right search space; symmetric 1-2 bits on both factors is the wrong end.

## 6. Verdict for TSCT2

The current arm reads both FFN factors as `scale * {-1,0,+1}`, so factor precision is already ternary. Packing those codes at 2 bits is lossless; `bits.py` defaults `factor_bits=4`, which is 2x the ternary alphabet. Set it to 2. The quality knob is rank and how much of the model stays ternary, not post-hoc 2/4-bit quantization of bf16 factors.

Per FFN matrix, the credible 0.5-1.0 band is:

- **r=192, both factors ternary, 2-bit packed: 0.833 bpp.** Cheapest point that keeps 42% of dense directions.
- **r=192, U ternary, V 4-bit: 1.000 bpp.** Spend the extra 0.167 on the smaller, more sensitive factor.
- **r=256, both factors ternary: 1.111 bpp.** Current geometry; most directions, above 1.0.
- **r=128 is 0.556 bpp**, but 3.6x compression is likely too lossy for Down.

The whole file is a different budget. `bits.py` reports 74.6M stored parameters: 15.8M ternary, 39.8M low-rank, 18.9M embedding. At 4/4-bit: 34.5 MB (3.59 bits/stored parameter); 2/4: 24.2 MB (2.52); 2/2: 19.4 MB (2.02), the two 2-bit-factor settings are 1.66-2.07 bpp against 93.5M. All-2-bit at rank 128 is ~1.17 bpp because embeddings and ternary attention remain. A 0.5-1.0 whole-file target needs 1-bit embeddings or a much smaller rank; the literature says both lose quality.

**Recommendation.** Keep native factorized training. Set `factor_bits=2`. Allocate rank per matrix: Down 256, Gate/Up 192, middle +25%, first/last -25% of 192. If ternary quality is short, upgrade only the small `V` factor to 4 bits (r=192, 1.000 bpp) before cutting rank. Do not ship 2-bit-everything without a same-token FP16 control; LittleBit and OneBit show 60-80% PPL loss at 7-13B.

**Gate.** One 3-arm ablation at 2B tokens: rank 128/192/256, 2-bit ternary, Down protected; keep only if heldout BPB is within noise of the rank-256 ternary baseline.

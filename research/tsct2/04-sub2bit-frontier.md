# The measured 1-2 bit frontier for 50M-500M models trained from scratch

## Bottom line

At 100M-400M, ternary (1.58-bit) costs roughly 2-6% relative on commonsense averages and 10-20% on
perplexity; 2-bit is slightly better; 1-bit binary costs 10-15%; 3-bit is nearly free. No paper
reports bf16 parity at 1-2 bits below 2B parameters, and none reports from-scratch 0.5 bpw. Parity
claims sit at 3B/100B tokens or 2B/4T. At 21, expect a real gap.

## Measured points

| bits | model | tokens | metric | gap vs FP |
|---|---|---|---|---|
| 1 | BitNet 125M | 10B | loss | +0.09 nats (Fig. 3) |
| 1 | Spectra Binary 99M | 300B | 6-task | 39.8 vs 44.3 (-4.5 pts, -10%) |
| 1 | Spectra Binary 1.1B | 300B | 6-task | 47.1 vs 54.9 (-7.8, -14%) |
| 1.01 | FBI-LLM 1.3B | n/r | 7-task | 87% of FP |
| 1.58 | BitNet b1.58 700M | 100B | PPL; 7-task | 12.87 vs 12.33; 44.3 vs 45.5 (-1.2) |
| 1.58 | Spectra TriLM 99M | 300B | 6-task | 43.5 vs 44.3 (-0.8) |
| 1.58 | Spectra TriLM 190M | 300B | 6-task | 42.4 vs 46.7 (-4.3) |
| 1.58 | Spectra TriLM 390M | 300B | 6-task | 46.4 vs 48.5 (-2.1) |
| 1.58 | Spectra TriLM 3.9B | 300B | 6-task | 60.7 vs 61.4 (-0.7) |
| 1.58 | MatMul-free 370M | 15B | 6-task | 40.3 vs 41.1 (-0.8) |
| 1.58 | ParetoQ 125M (QAT) | 30B | 8-task | 46.5 vs 48.5 (-2.0) |
| 2 | ParetoQ 125M (QAT) | 30B | 8-task | 47.1 vs 48.5 (-1.4) |
| 3 | ParetoQ 125M (QAT) | 10B | 8-task | 47.9 vs 48.5 (-0.6) |

## 1. ParetoQ (2502.02631)

Cleanest same-recipe sweep: MobileLLM 125M/350M/600M/1B/1.5B, QAT initialized from pre-trained FP
weights, five bit widths. **No per-size table of 1-bit numbers exists.** The size sweep is Figure 3,
a plot; numeric appendix tables cover ternary, 2, 3 and 4-bit. 1-bit appears only in Figures 12-14
and is called the worst setting.

Budget: 100B tokens split FP/QAT; 30B QAT tokens for 1/1.58/2-bit, 10B for 3/4-bit. The allocation
result is the important one: ~90% FP + ~10% QAT beats QAT from scratch at every width, and QAT
saturates at 30B tokens for <=2-bit versus 10B for 3/4-bit.

8-task average (FP first): 125M 48.5; ternary 46.5; 2-bit 47.1; 3-bit 47.9; 4-bit 48.7.
350M 54.8; ternary 51.4; 2-bit 52.8; 3-bit 54.7; 4-bit 55.0. 1.5B 62.7; ternary 60.5; 2-bit 61.8.
At 8B the 2-bit gap is 3.4 pts and the ternary gap 5.6 pts.

There is a learning transition at 2/3 bits: 3/4-bit QAT moves weights 10-20% (compensation inside
the grid), <=2-bit moves them ~40% (reconstruction). The paper also disputes the parity literature
outright: earlier claims "were based on lower FP16 baselines than current standards."

Floor for 93.5M, read off 125M: ~2 bits for <=5% relative damage; 3-bit nearly free, 4-bit no
better than 3-bit, 1-bit worst (plot only).

## 2. BitNet below 400M

BitNet b1.58 (2402.17764) measures 700M, 1.3B and 3B at 100B tokens, nothing below 400M. The 700M gap
is +0.54 PPL and -1.2 pts; 1.3B is +0.04 PPL; 3B is -0.13 PPL. That is the entire basis of the
"parity at 3B" claim. Original BitNet (2310.11453) reaches 125M/350M but binary, at 10B tokens,
loss only: 0.09 nats.

Crossover: 3B is where b1.58 first measures PPL parity, at 100B tokens. Spectra's fit says the gap
never closes; it asymptotes to +0.09 nats (coefficient 185 vs 159 at N^-0.26, offset 1.76 vs 1.67).
ParetoQ calls the 3B point an artifact of a weak FP baseline. The disagreement is about the baseline,
not the ternary model.

## 3. 2025-2026 results at or below 500M

Spectra (2407.12327) is the only controlled suite reaching below 400M: 99M to 3.9B, ternary plus
matching FP, 300B tokens. Ternary 99M scores 43.5 vs 44.3 (-1.8%), better than 190M (-9.2%) and
390M (-4.3%). That non-monotonicity exceeds the reported error bars, so it is a recipe artifact,
not a size trend.

Spectra 1.1 (2506.23025) fits L = E + A/N^0.32 + B/D^0.81 for ternary (A=4.73, B=5.18, E=2.19) and
L = E + 7.86/N^0.56 + 3.42/D^0.53 for FP. Ternary's flatter parameter exponent (0.32 vs 0.56) means
extra width helps it less; its steeper data exponent (0.81 vs 0.53) means extra tokens help it more.
The fit covers 99M-1.1B params and 20B-150B tokens, so it does not extrapolate to 2B.

MatMul-free LM (2406.02528) trains 370M ternary on 15B tokens: 40.3 vs 41.1 (-1.9%), projecting
crossover at 1e23 FLOPs, about 8B. TernaryLM (2602.07374, 2026) is 132M on TinyStories with 12.9M
tokens: PPL 58.42 vs 28.25, but the FP baseline overfits (train/val 3.51x vs 1.05x), so the gap is
mostly regularization. It does show boundary layers are the sensitive ones (middle layers 60-62%
sparse, boundaries 45-52%), the from-scratch case for mixed precision.

RoleQ (2610.21808, 2026) is post-training ternary at 0.6B-14B but has the sharpest scale result: at
14B, per-functional-unit scales lift MMLU from 25.4 (chance) to 38.5 at the same bit rate. At 8B,
1.59 bpw gives MMLU 47.6 against 77 for FP16. PPL looks fine; knowledge does not.

## 4. What recovers quality

1. **FP initialization plus short QAT.** The largest effect. ParetoQ: 90/10 beats from-scratch at
   every width. The 2026 re-examination at 60K-944K (2609.29397) confirms 90/10 beats all-ternary,
   but only with a stage-2 LR ~10x the peak; at a normal rate it loses by 15%.
2. **Scale placement.** Learnable scales beat statistics-based clipping at all widths; per-functional-
   unit placement is worth up to 2x ternary PPL and 13 MMLU points.
3. **Grid symmetry.** SEQ beats LSQ with a zero level at <=2 bits; LSQ wins at 3/4-bit. ~0.5-1 pt.
4. **Distillation.** FBI-LLM trains 130M/1.3B/7B binary from scratch and reaches 87% of FP at 1.3B;
   without it binary from scratch does not converge. BitDistill (2510.13998) reaches downstream
   parity at 0.6B-4B but needs SubLN, attention distillation and continued pre-training.
5. **Stochastic rounding.** DQT (2412.04787) updates ternary weights directly with SR; it converges,
   but its 8-bit variant trails FP32 at 1B (Wiki2 30.94 vs 27.03). SR saves optimizer memory, not
   quality.
6. **Hadamard.** BitNet v2 (2504.18415) applies it to *activations*, not weights. Weight-side
   Hadamard is a 7B+ PTQ trick with no from-scratch <=500M evidence.

## 5. Bit width x token budget

Low-bit training needs *more* tokens. Spectra 1.1's D exponent is 0.81 for ternary vs 0.53 for FP,
so at fixed N the penalty grows as D shrinks. Spectra trained 99M on 300B (3000 tokens/param);
b1.58 used 143 tokens/param. The only low-bit run near a small budget is original BitNet at 80
tokens/param, with a 0.09-nat gap on a loss near 5.

PTQ results point the other way and are often misread. Ouyang et al. (2411.17691) show PTQ damage
grows with tokens: 160M shows 2-bit damage far earlier than 12B. That is PTQ on a finished model.
Kumar et al. (2411.04330) give N_eff = N(1-e^(-P/gamma)), gamma_w = 2.67, fitted at 3-16 bits
(1-2 bit is extrapolation): 2-bit keeps 53% of effective parameters, 1.58-bit 45%, 1-bit 31%.
At 21 tokens/param you are far from PTQ collapse and too early to have rebuilt low-bit
representations. Nobody has measured the crossing at 100M.

## 6. Prediction for 93.5M at 2B tokens

Extrapolation: no paper trains at 21 tokens/param with low-bit weights; the closest are 80 and 3000.
Bands are priors, not measurements.

- **bf16 reference**: ~3.5-4.0 nats (~33-55 PPL) on web text, depending on tokenizer/data.
- **2-bit native**: 96-98% of bf16, -1 to -2.5 pts on a ~48-50 average, PPL +10-20%. Assumes SubLN,
  absmean/SEQ scales, LR tuned for the quantized model, embeddings at 8-16 bits.
- **1-bit binary**: 88-93% of bf16, -3.5 to -7 pts, PPL +25-45%, anchored on Spectra Binary 99M
  (-10%), 1.1B (-14%) and FBI-LLM's 87% at 1.3B.
- **Weight-only QAT of an FP model at 2-bit** is worse here; ParetoQ's smallest QAT run is 3B
  tokens, more than this entire budget.

## 7. What would have to be true for parity at 0.5-1 bpw

1. **The bpw accounting must include embeddings.** At 93.5M with, e.g. a 32k vocab and d=512,
   untied embedding and head are 33.6M params, 36% of the model. At 16 bits those alone are 5.75
   bpw whole-model; at 4-bit embeddings the floor is 1.44 bpw. Whole-model 0.5-1 bpw is impossible
   unless embeddings are tied, the vocab is ~8k, or embeddings go to ~1-2 bits.
2. **Width over-allocation.** At gamma_w = 2.67, 1-bit keeps 31% of effective parameters: matching
   93.5M bf16 needs ~300M at 1-bit, ~180M at 2-bit.
3. **10-50x more tokens.** The only small-model ternary suite used 3000 tokens/param; BitNet's 3B
   parity used 33 at 32x the parameters. 2B at 93.5M is 21.
4. **A teacher.** FBI-LLM, the only working from-scratch binary recipe, is 87% of FP with
   distillation.
5. **Knowledge metrics.** RoleQ's 13-point MMLU swing shows PPL parity can hide knowledge loss.

## 8. Where the evidence is thin

- No native low-bit run at 20-30 tokens/param at any size; the main gap for tsct2.
- Spectra's 99M gap (-0.8) is inside ~2 sigma and the size trend is non-monotonic; do not fit a
  curve.
- No from-scratch <=500M measurement of weight-side Hadamard, stochastic rounding, or per-layer bit
  allocation; those are borrowed from 7B+ PTQ.
- No from-scratch result at 0.5-1.0 bpw below 1B; FBI-LLM (1.01 bpw) is distillation-dependent, and
  native sub-1-bit needs codebooks or weight sharing; none is reported from scratch.
- Absolute PPL is not comparable across papers.

Sources: 2502.02631, 2402.17764, 2310.11453, 2407.12327, 2506.23025, 2406.02528, 2407.07093,
2412.04787, 2411.04330, 2411.17691, 2504.12285, 2504.18415, 2510.13998, 2602.07374, 2603.05168,
2609.29397, 2610.21808.

# TSCT-M: mechanisms that return quality

**Decision:** TSCT-M ships as ternary weights (2-bit), 4-bit low-rank FFN factors, 4-bit
factorized embeddings, BitNet v2 activation path, trained from scratch. The literature
says this lands 1-2 points below FP16 at 100M; the mechanisms below exist to close that
gap, each with a gate. None of them is allowed to be called "free": every one is measured
against the same 200-step held-out BPB.

Evidence base: `01-bitnet-family.md`, `02-littlebit.md`, `03-svd-quant.md`,
`04-sub2bit-frontier.md`, `05-rotations.md`.

## Ranked by expected gain per unit of work

| # | mechanism | what it fixes | evidence | cost | gate |
|---|---|---|---|---|---|
| 1 | **Logit distillation from the live ternary run** (same tokenizer, same vocab) | the 1-2 point ternary gap, and any extra loss from 4-bit factors | our teacher exists at 56k steps; same-vocab KD is the standard recovery for low-bit students (ParetoQ uses a teacher for its 125M recovery) | one forward of a frozen 74.6M teacher per step (+40% step time) | dBPB < 0 vs no-KD arm at equal steps |
| 2 | **Feature distillation** on hidden states (same width in both models) | the representation drift that logits alone do not correct | LLM-JEPA / feature-KD results on paired data; identical shapes make it free of projection layers | one extra MSE per chunk | dBPB <= 0 and probe accuracy up |
| 3 | **Per-group learnable scales** (group 32 for ternary, group 16 for INT4 factors) | the step size error that per-row scales cannot express | BitNet uses per-tensor, ParetoQ finds learned granularity matters at 2-bit | +3-6% file size | dBPB <= 0 |
| 4 | **Quantization-aware init from the teacher by SVD** | the damage of starting the factors from random | SVD-LLM / ASVD show SVD init is near-lossless at 4-bit on a trained matrix | one SVD per layer at init | dBPB <= 0 over 200 steps |
| 5 | **Per-layer bit allocation**: first and last two blocks at 4-bit weights, middle ternary | the layers whose quantisation error propagates furthest | standard practice in mixed-precision PTQ; no from-scratch ablation at 100M | +4-6% file size | dBPB <= 0 |
| 6 | **Stochastic rounding** of the INT4 factor codes | bias of deterministic round | used in QAT literature; no from-scratch <=500M measurement | none at inference | dBPB <= 0 |
| 7 | **A8 for 95% of tokens, A4 for the last 5%** | the larger A4 penalty at small scale (0.41 PPL at 400M vs 0.15 at 7B) | BitNet v2 recipe | none | dBPB <= 0 vs all-A8, and the file must still count as A4 |
| 8 | **EMA teacher of the student** (self-distillation) | instability of low-bit training late in the run | cheap and standard | one extra copy of weights in RAM, not in VRAM | dBPB <= 0 |

## Explicitly rejected

- **Weight rotation before ternarization** (Hadamard on W): BitNet v2's ablation shows no
  final gain, and no from-scratch <=500M measurement exists. Faster convergence is not a
  quality mechanism.
- **Learned rotations (SpinQuant/Cayley)**: PTQ-only, needs calibration data and a Stiefel
  optimizer, and still leaves a 12-point W4A4 gap at 1B.
- **Post-hoc quantisation of the trained checkpoint**: measured on our own model, INT4 on
  activations gave 0.45-0.65 relative error and the rotation did not help, because a model
  trained at bf16 has no outlier channels to spread.
- **Binary weights for the product**: -3.5 to -7 points per the ParetoQ/Spectra
  extrapolation, for 9 MB instead of 19. Keep as a research arm only.

## Order of work

1. TSCT-M implementation (4-bit factors, factorized embedding) - in flight.
2. 200-step A/B on three flags: factor bits 2 vs 4, embedding dense vs factorized, hbit
   off vs on. Gate dBPB <= 0.02.
3. Distillation scaffold (mechanisms 1 and 2), 200-step A/B against the winner of step 2.
4. Mechanisms 3, 5, 6, 7 as separate flags on the winning recipe.
5. Full run at the winning configuration; the file size is checked by
   `python -m dormouse_train.model.bits` before the first step.

## Honest ceiling

The literature does not contain a 100M-class run at 21-30 tokens/parameter in any low-bit
format. The prediction from Spectra's fit is 96-98% of FP16 at 2 bits and 88-93% at 1 bit
on this token budget. Distillation from our own teacher is the only mechanism here that
adds information rather than rearranging it, so it carries the largest expected gain and
the largest uncertainty.

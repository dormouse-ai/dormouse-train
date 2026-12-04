# Rotations, orthogonalization and incoherence for quantization

Scope: what rotations do, when they are learned vs fixed, and what survives when the model is
trained from step 0 with ternary weights and INT4 activations. Numbers are WikiText-2 perplexity
unless marked otherwise. All sources read from the arXiv PDFs.

## 1. The four reference methods

**QuaRot (2404.00456, NeurIPS 2024).** Rotates the residual stream with a fixed randomized
Hadamard `Q`, folded into the embedding and into every weight that reads or writes the residual.
On top of that it inserts online Hadamards before `W_down`, inside the attention value path
(per-head), and on Q/K after RoPE for the KV cache. So: weights and activations, both. The
folded part is exact and free; the online part costs 1.5 Hadamards per layer. W4A4KV4 with GPTQ:
LLaMA-2 7B 5.47 → 6.10 (+0.63), 13B 4.88 → 5.40 (+0.52), 70B 3.32 → 3.79 (+0.47). RTN is much
worse at 7B (8.37) and converges to GPTQ as size grows.

**SpinQuant (2405.16406, ICLR 2025).** Same rotation slots as QuaRot, but `R1` (residual) and
`R2` (per-head V/O) are learned with Cayley SGD on the Stiefel manifold, initialized from random
Hadamards. `R3`/`R4` are online Hadamards for the `W_down` input and the KV cache. Mergeable
rotations are 0.26% of model weights; full-precision output is unchanged. W4A4KV4: 7B 66.9 → 64.0
zero-shot average (2.9 point gap), 13B 68.3 → 66.9, 70B 72.9 → 71.2. At 1B: 56.9 → 53.5; at 3B:
63.9 → 61.0. The learned rotation matters: replacing it with a random Hadamard costs 2-3 points
at 1B/3B and 15.7-16.2 points on Mistral-7B (their Table 2). Random rotations themselves vary by
up to 13 points at 7B W4A4 (6 points even for Hadamard).

**QuIP# (2402.04396, ICML 2024).** Weight-only. Applies a randomized Hadamard transform (RHT) to
both sides of every weight matrix, and to the proxy Hessian, then rounds with BlockLDLQ into an
E8 lattice codebook. At 4 bits, 2-7B: FP16 5.12 → 5.19, 2-70B 3.12 → 3.18. The RHT alone (no
fine-tune, no E8) is 5.22; E8 buys 0.03. Its real win is 2-bit: 2-7B 6.19 vs QuIP 13.5 (13B).
RHT vs RFFT at 2-bit: 8.22 vs 8.30, so the specific orthogonal basis is nearly irrelevant once
the range is compressed.

**BitNet v2 (2504.18415).** The only one trained from scratch. `H-BitLinear` applies one online
Hadamard to the intermediate activation before `W_o` and before `W_down`, then INT4-quantizes it;
the inverse is folded into those weights *before* ternarization. No residual rotation, no KV
rotation. Train from scratch at 8-bit activations (100B tokens), then continue 5B tokens at 4-bit.
Result vs BitNet b1.58 (W1.58A8): 400M 13.37 → 13.78 PPL, 1.3B 11.02 → 11.33, 3B 9.71 → 9.85,
7B 9.09 → 9.24. Zero-shot average actually improves at 3B/7B. Without any rotation, W1.58A4
diverges at both 1.3B and 3B (their Table 5).

## Table

| method | what rotates | training or PTQ | measured gain | cost |
|---|---|---|---|---|
| QuaRot 2404.00456 | residual (folded); `W_down` input, V/O per head, Q/K (online H) | PTQ, W4A4KV4 | 7B 5.47→6.10; 70B 3.32→3.79 | 1.5 H/layer online; 5 min to rewrite 70B |
| SpinQuant 2405.16406 | residual `R1`, V/O `R2` (learned, folded); `R3`/`R4` online | PTQ, W4A4KV4 | 7B 66.9→64.0 avg; 1B 56.9→53.5 | folded part free; online H +8% latency; 25-30 min Cayley at 7B |
| QuIP# 2402.04396 | weights only, both sides RHT + Hessian | PTQ, W4A16 | 4-bit 2-7B 5.12→5.19; 2-bit 2-7B 6.19 | 2 H per linear at decode, O(n log n); sign vectors <0.01 bpw |
| BitNet v2 2504.18415 | activation before `W_o`/`W_down`, H folded into those weights | from scratch, W1.58A4 | 1.3B 11.02→11.33; 3B 9.71→9.85; 7B 9.09→9.24; no-H diverges | 2 H/layer O(n log n); no latency reported; >10^4 GPU-h (TWLA cites) |
| TWLA 2606.13054 | weights, learned Kronecker orthogonal (KOTMS), shared with acts | PTQ, W1.58A4 | 7B FP16 5.47→8.31; KOTMS alone 13B 6000→57.98 C4 | ~1 bit, reducible to <0.01 bit |
| RoleQ 2610.21808 | data-free learned rotation before ternary GPTQ | PTQ, W1.58 | Qwen3-8B 6.99→11.33 at 1.59 bpw | a few GPU-hours |
| 2611.00593 | weight rows, Stiefel/block | from scratch, 360M-3.1B | no gain beyond sphere optimization | n/a |

## 2. Rotating weights before ternarization

This is the thinnest evidence base, and it points both ways.

*From scratch (BitNet v2, Table 5).* Adding weight rotation on top of the activation rotation:
1.3B W1.58A8, 51.16 → 50.47 avg (worse); W1.58A4, 50.41 → 50.09 (worse). 3B W1.58A4, 55.43 →
54.98 (worse). The paper's own conclusion: weight+activation rotation converges faster, but
"achieves similar performance to applying it only to the activations as training progresses." So
at convergence, rotating the weights buys nothing once the model is trained with the quantizer in
the loop. The weights adapt to the ternary grid; the rotation is redundant.

*Post hoc (TWLA, RoleQ).* Here weight rotation does help. TWLA's KOTMS learns a Kronecker
orthogonal transform so the weight histogram becomes tri-modal, matching the `{-1,0,+1}` codebook.
On LLaMA-2 13B at A16, no modules gives C4 6000, KOTMS alone 57.98, E2M-ATQ alone 18.32, both
8.64. KOTMS is the weaker of the two components but far from zero. The full W1.58A4 pipeline
reaches 7B 8.31, 13B 6.68, 70B 4.77 PPL, versus PT2-LLM at 341/2000/1000. RoleQ uses a data-free
learned rotation before ternary GPTQ and reports Qwen3-8B-Base at 1.59 bpw: 6.99 → 11.33 PPL,
70.4 → 60.3 zero-shot, 76.8 → 47.6 MMLU. Both are conversion pipelines for an FP checkpoint. The
rotation compensates for a distribution the FP model never had to fit; a model trained ternary
from scratch never has that mismatch.

*4-bit weight-only, for contrast.* QuaRot's A16W4 ablation: 13B RTN 6.32 → 5.48, GPTQ 5.65 →
5.00; 70B RTN 4.45 → 3.66, GPTQ 3.87 → 3.41. At 3 bits everything is still Inf. So weight
rotation has measurable headroom at 4 bits and none at 3. Ternary sits below that cliff.

*Orthogonal weights as a training constraint.* 2611.00593 trains 360M-3.1B models for ~200B
tokens with 14 orthogonality variants. No block size above 1 reliably beats plain sphere
optimization, and the one placement that helps (SPD factors on Q/K) fades with scale. This is
evidence against learned or constrained orthogonal weight parameterizations as a quality lever,
independent of quantization.

## 3. Rotating the residual stream

QuaRot's residual rotation is the mechanism that removes the big activation outliers: after `XQ`,
the FFN input histogram in their Figure 1 has no outliers, and W4A4 becomes possible without
keeping channels in high precision. It is exact (RMSNorm commutes with orthogonal transforms once
its scale is absorbed) and costs nothing at inference.

Small-model evidence is indirect. SpinQuant's mergeable-only variant (`R1`+`R2`, no online H) at
W4A8 is close to FP16 even at 1B (55.7 vs 56.9), so residual+value rotation is sufficient when
activations are 8-bit. At W4A4 it collapses at 1B (44.8 vs 56.9) and only the online Hadamards
recover it (53.5). No paper I found isolates `R1` alone at 1B/3B, so the residual rotation's
individual contribution at small scale is unmeasured.

Reasoning, not measurement: if the model is trained from scratch with `Q` fixed and folded into
all residual readers/writers, and weights are initialized from a rotation-invariant distribution,
the rotated parameterization is distributionally identical to the unrotated one. It cannot improve
model quality; it can only make the residual easier to quantize. That is worth having only if the
residual itself is quantized. With per-token absmax after RMSNorm, measure before building it.

## 4. From scratch vs post hoc

The cleanest separation is BitNet v2's two tables.

In the loop: no rotation at W1.58A4 diverges at 1.3B and 3B. Activation rotation gives 11.33 and
9.85 PPL, within 0.31 and 0.14 of the 8-bit model. This is not a small effect.

Post hoc: applying QuaRot or SpinQuant to the already-ternary 1.3B checkpoint gives 13.52 PPL /
46.6 avg, versus 11.33 / 50.4 for BitNet v2 a4. With the rotation folded into the latent weights
before ternarization (the efficient path), QuaRot degrades to 20.83 / 42.5 and SpinQuant to
19.80 / 43.3. The authors' explanation is the important one: "ternary models are more sensitive to
the fusion of rotary matrix and latent weights." A rotation learned against an FP weight matrix
does not survive having that matrix projected onto `{-1,0,+1}`. This is the strongest argument that
PTQ rotation gains do not transfer to a ternary-trained model.

There is no published ablation that applies the *same* rotation set both in-loop and post hoc on
the same ternary checkpoint. BitNet v2 comes closest, and it favors in-loop by 2.2 PPL.

## 5. Cost and folding

- QuaRot: 1.5 Hadamards per layer, O(d log d). FP16 online Hadamard costs <0.1 PPL vs FP32.
  Residual and weight-side rotations are folded; only the `W_down`, V/O and Q/K transforms remain
  online. 70B rewrite takes 5 minutes.
- SpinQuant: `R1`/`R2` are absorbed into weights, zero forward-pass change. `R3`/`R4` add ~8%
  latency. Cayley: 100 iterations on 800 WikiText-2 samples, 25-30 min for 7B/13B, 3.5 h for 70B.
- QuIP#: two online Hadamards per linear layer at decode (input and output side). No FP multiplies
  inside the transform, O(n log n), sign vectors under 0.01 bit/weight. Reported at >50% of peak
  memory bandwidth, so the transform is not the bottleneck.
- BitNet v2: one Hadamard per `H-BitLinear`, two per layer, O(n log n). No latency number in the
  paper. Training cost is the real cost: TWLA cites >10^4 GPU-hours.
- TWLA KOTMS: Kronecker factor overhead can go from ~1 bit to <0.01 bit by balancing the two
  factors, with <2% average accuracy loss.

Folding rule: a rotation can be absorbed only if no non-linearity or quantization sits between the
rotation and the weight. For the residual and for V/O that holds. For the `W_down`/`W_o` input it
does not: the Hadamard must run on the FP activation *before* INT4 quantization, so it stays
online. QuIP#'s two-sided RHT cannot be folded at all because it is weight-only PTQ.

## Verdict for 93.5M, ternary weights, INT4 activations, one GPU

**Implement (in this order).**

1. `H-BitLinear` on the two intermediate activations, before `W_o` and `W_down`, with the inverse
   folded into those weights before ternarization. This is the only rotation with from-scratch
   evidence at 400M-7B, and it is what keeps W1.58A4 from diverging. At 93.5M the A4 penalty will
   be worse than the 1.3B result (+0.31 PPL), so if A4 from step 0 is unstable, train 8-bit for
   most of the run and continue at 4-bit for the last ~5% of tokens, as BitNet v2 does. Cost at
   this size is noise: two O(d log d) transforms per layer.
2. Residual rotation folded into the embedding and every residual reader/writer. Zero inference
   cost, ~30 lines, and it is a prerequisite for quantizing the residual stream itself. Skip the
   rest of QuaRot (per-head V/O, Q/K, KV cache) unless the KV cache is actually a bottleneck,
   which at 93.5M it is not.

**Skip.**

- Learned rotations (`R1`/`R2` with Cayley). PTQ-only, needs calibration data and a Stiefel
  optimizer, and at 1B the mergeable-only variant still leaves a 12-point W4A4 gap. For a model
  trained ternary from step 0 there is nothing to learn against.
- QuIP# RHT plus E8 lattice. Weight-only, 7B+, and the codebook targets 2-4 bit weights, not
  ternary. Its 4-bit gain is 0.07 PPL at 7B.
- Weight rotation as a quality lever before ternarization. BitNet v2 shows no final gain. TWLA and
  RoleQ gains are conversion artifacts. The one honest reason to try it is faster convergence,
  which BitNet v2 reports but does not quantify.
- Post-hoc QuaRot/SpinQuant on the ternary checkpoint. BitNet v2 measures 13.52 vs 11.33 PPL, and
  folding the rotation before ternarization makes it worse (20.83).

**Claims that only hold at 7B+.**

- All QuaRot PPL numbers are 7B-70B. Its random-orthogonal-vs-Hadamard gap shrinks from 1.35 PPL
  at 7B to 0.28 at 70B, so the Hadamard-specific advantage at 93.5M is unmeasured and probably
  different.
- SpinQuant's 13-point random-rotation variance is a 7B W4A4 result. At 1B/3B the learned-vs-
  random-Hadamard gap is 2-3 points.
- QuIP#'s "3-bit scales better than 4-bit" is a 7B-70B weight-only phenomenon.
- The claim that 4-bit activations are nearly free (0.15 PPL at 7B) fails at 400M (0.41 PPL).
  Expect the 93.5M penalty to be larger than any published point.

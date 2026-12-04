# Rotations, orthogonalization and incoherence for quantization

Scope: what rotates, when it is learned, and what survives training from step 0 with ternary
weights and INT4 activations. Perplexity is WikiText-2 unless marked.

## 1. The four reference methods

**QuaRot (2404.00456).** A fixed Hadamard `Q` rotates the residual stream, folded into
the embedding and every residual reader/writer. Online Hadamards go before
`W_down`, per-head V/O, and on Q/K after RoPE for the KV cache. W4A4KV4 with GPTQ:
7B 5.47 → 6.10, 13B 4.88 → 5.40, 70B 3.32 → 3.79. RTN at 7B is 8.37.

**SpinQuant (2405.16406).** Same slots. `R1` (residual) and `R2` (per-head V/O) are learned with
Cayley SGD on the Stiefel manifold from Hadamard init; `R3`/`R4` stay online. Mergeable rotations
are 0.26% of the weights. W4A4KV4: 7B 66.9 → 64.0 zero-shot average, 13B 68.3 → 66.9, 70B 72.9 → 71.2; 1B 56.9 → 53.5, 3B 63.9 → 61.0. Learned beats random
Hadamard by 2-3 points at 1B/3B and 15.7-16.2 on Mistral-7B.

**QuIP# (2402.04396).** Weight-only. Randomized Hadamard transform on both sides of each weight
and the Hessian, BlockLDLQ into an E8 lattice codebook. 4-bit (ctx 4096): 2-7B 5.12 → 5.19, 2-70B 3.12 →
3.18. No-FT with E8 is 5.22, no E8 is 5.29: E8 buys 0.07, fine-tuning 0.03. At 2-bit 6.19
vs QuIP 13.5 (13B). RHT vs RFFT is 8.22 vs 8.30, so the basis barely matters once the range is
compressed.

**BitNet v2 (2504.18415).** The only from-scratch method. One online Hadamard before `W_o` and
before `W_down`, with the inverse folded into those weights before ternarization. No residual or
KV rotation. Train 95B tokens at A8, continue 5B at A4. Versus BitNet b1.58 (A8): 400M 13.37 →
13.78, 1.3B 11.02 → 11.33, 3B 9.71 → 9.85, 7B 9.09 → 9.24. With no rotation, A4 diverges at 1.3B
and 3B.

## Table

| method | what rotates | training or PTQ | measured gain | cost |
|---|---|---|---|---|
| QuaRot 2404.00456 | residual (folded); `W_down` input, V/O, Q/K (online) | PTQ, W4A4KV4 | 7B 5.47→6.10; 70B 3.32→3.79 | 1.5 H/layer; 5 min to rewrite 70B |
| SpinQuant 2405.16406 | residual, V/O (learned, folded); `W_down`, KV (online) | PTQ, W4A4KV4 | 7B 66.9→64.0 avg; 1B 56.9→53.5 | folded free; online +8% latency; 25-30 min at 7B |
| QuIP# 2402.04396 | weights only, RHT both sides + Hessian | PTQ, W4A16 | 4-bit 2-7B 5.12→5.19; 2-bit 6.19 | 2 H/linear at decode, O(n log n); <0.01 bpw |
| BitNet v2 2504.18415 | activation before `W_o`/`W_down`, H folded into weights | from scratch, W1.58A4 | 1.3B 11.02→11.33; 7B 9.09→9.24; no-H diverges | 2 H/layer; >10^4 GPU-h training |
| TWLA 2606.13054 | weights, learned Kronecker orthogonal (KOTMS) | PTQ, W1.58A4 | 7B 5.47→8.31; KOTMS alone 13B 6000→57.98 C4 | ~1 bit, reducible to <0.01 bit |
| RoleQ 2610.21808 | data-free learned rotation before ternary GPTQ | PTQ, W1.58 | Qwen3-8B 6.99→11.33 at 1.59 bpw | a few GPU-hours |
| 2611.00593 | weight rows, Stiefel/block | from scratch, 360M-3.1B | no gain beyond sphere optimization | n/a |

## 2. Rotating weights before ternarization

From scratch, the effect is nil. BitNet v2 Table 5 adds weight rotation on top of activation
rotation: 1.3B A8 51.16 → 50.47 avg, A4 50.41 → 50.09; 3B A4 55.43 → 54.98. The paper's words:
weight+activation rotation converges faster but reaches "similar performance ... as training
progresses." The weights adapt to the ternary grid, so the transform is redundant at convergence.

Post hoc, it helps. TWLA's KOTMS learns a Kronecker orthogonal transform that makes the weight
histogram tri-modal, matching `{-1,0,+1}`. On LLaMA-2 13B at A16, C4 is 6000 (diverged) with no modules,
57.98 with KOTMS alone, 18.32 with E2M-ATQ alone, 8.64 with both. Full W1.58A4 reaches 7B 8.31,
13B 6.68, 70B 4.77, versus PT2-LLM at 341/2000/1000. RoleQ uses a data-free learned rotation before
ternary GPTQ: Qwen3-8B-Base 6.99 → 11.33 PPL, 70.4 → 60.3 zero-shot, 76.8 → 47.6 MMLU at 1.59
bpw. Both convert an FP checkpoint; the rotation papers over a distribution the FP model never had
to fit.

At 4-bit weight-only there is headroom, at 3 bits none: QuaRot A16W4 gives 13B RTN 6.32 → 5.48
and 70B 4.45 → 3.66, while 3-bit stays Inf. Ternary sits below that cliff.

Orthogonal weights as a training constraint: 2611.00593 trains 360M-3.1B for ~200B tokens with 14
variants. No block size above 1 reliably beats sphere optimization.

## 3. Rotating the residual stream

QuaRot's residual rotation is what removes the large activation outliers; after `XQ` the FFN input
has none. It is exact and free at inference.

Small-model evidence is indirect. SpinQuant's mergeable-only variant (`R1`+`R2`) at W4A8 is near
FP16 at 1B (55.7 vs 56.9), so residual+value rotation suffices at 8-bit activations. At W4A4 it
collapses (44.8 vs 56.9); only the online Hadamards recover it (53.5). No paper isolates `R1`
alone at 1B/3B, so its individual small-scale contribution is unmeasured.

Reasoning, not measurement: a fixed `Q` folded into all residual readers and a rotation-invariant
weight init make the rotated model distributionally identical to the unrotated one. It cannot
improve quality, only quantizability. Worth building only if the residual itself is quantized.

## 4. From scratch versus post hoc

In the loop: without rotation, W1.58A4 diverges at 1.3B and 3B. With activation rotation, 11.33
and 9.85 PPL, within 0.31 and 0.14 of the 8-bit model.

Post hoc: QuaRot or SpinQuant on the ternary 1.3B checkpoint gives 13.52 PPL and 46.6 average,
versus 11.33 and 50.4 for BitNet v2 a4. Folding the rotation into latent weights before
ternarization degrades them to 20.83/42.5 and 19.80/43.3. BitNet v2's key result: "ternary models are more sensitive to the fusion of rotary matrix and latent weights." A rotation fitted to an FP matrix does not survive projecting that matrix onto
`{-1,0,+1}`. No published ablation applies the same rotations in-loop and post hoc to the same
ternary checkpoint; BitNet v2 is closest and favors in-loop by 2.2 PPL.

## 5. Cost and folding

- QuaRot: 1.5 Hadamards per layer, O(d log d). FP16 online Hadamard costs <0.1 PPL. Residual and
  weight-side transforms are folded; the 70B rewrite takes 5 minutes.
- SpinQuant: `R1`/`R2` absorbed into weights, zero forward change. `R3`/`R4` add ~8% latency.
  Cayley: 100 iterations on 800 WikiText-2 samples, 25-30 min for 7B/13B, 3.5 h for 70B.
- QuIP#: two online Hadamards per linear at decode. No FP multiplies, O(n log n), sign vectors
  under 0.01 bit/weight, >50% of peak memory bandwidth.
- BitNet v2: two Hadamards per layer, O(n log n), no latency reported. Training is the cost,
  >10^4 GPU-hours.
- TWLA: Kronecker overhead falls from ~1 bit to <0.01 bit with balanced factors, <2% accuracy loss.

Folding rule: a rotation is absorbable only if no non-linearity or quantizer sits between it and
the weight. Residual and V/O qualify. The `W_down`/`W_o` input does not: the Hadamard must run on
the FP activation before INT4 quantization, so it stays online. QuIP#'s two-sided RHT cannot be
folded at all because it is weight-only.

## Verdict for 93.5M, ternary weights, INT4 activations, one GPU

**Implement.**

1. `H-BitLinear` before `W_o` and `W_down`, inverse folded into those weights before ternarization.
   It is the only rotation with from-scratch evidence from 400M to 7B, and it is what stops A4 from
   diverging. Expect a larger penalty at 93.5M than the +0.31 PPL at 1.3B. If A4 from step 0 is
   unstable, train 8-bit for most of the run and continue at 4-bit for the last ~5% of tokens, as
   BitNet v2 does. Two O(d log d) transforms per layer are noise at this size.
2. Residual rotation folded into the embedding and every residual reader/writer. Zero inference
   cost, roughly 30 lines, and a prerequisite for quantizing the residual itself. Skip the rest of
   QuaRot (V/O, Q/K, KV cache) unless the KV cache is a bottleneck, which at 93.5M it is not.

**Skip.**

- Learned rotations (Cayley `R1`/`R2`). PTQ-only, needs calibration and a Stiefel optimizer, and at
  1B the mergeable-only variant still leaves a 12-point W4A4 gap.
- QuIP# RHT plus E8. Weight-only, 7B+, codebook for 2-4 bit weights, not ternary. Its 4-bit gain
  is 0.07 PPL at 7B.
- Weight rotation as a quality lever before ternarization. BitNet v2 shows no final gain; TWLA and
  RoleQ gains are conversion artifacts. Faster convergence is the only reason to try it,
  and BitNet v2 does not quantify it.
- Post-hoc QuaRot or SpinQuant on the ternary checkpoint: 13.52 vs 11.33 PPL, and 20.83 when
  folded before ternarization.

**Claims that only hold at 7B+.**

- Every QuaRot number is 7B-70B. Its random-orthogonal-vs-Hadamard gap shrinks from 1.35 PPL at 7B
  to 0.28 at 70B, so the Hadamard-specific advantage at 93.5M is unmeasured.
- SpinQuant's 13-point rotation variance is 7B W4A4. At 1B/3B the learned-vs-random-Hadamard gap
  is 2-3 points.
- QuIP#'s "3-bit scales better than 4-bit" is a 7B-70B weight-only result.
- 4-bit activations cost 0.15 PPL at 7B but 0.41 at 400M. Expect the 93.5M penalty to be larger
  than any published point.

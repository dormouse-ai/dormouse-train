# OWN-bitplane-latent: Progressive Bit-Plane Latent Accumulation

Read-only desk study, 2026-12-18. No GPU, no code edit, no git, no run executed.
Setting: 1x RTX 5070 Ti 16 GB (fp4 483 TF, bf16 90.5 TF, 729 GB/s), 48-thread EPYC, 125 GiB RAM;
650M v3 (15L d1280, KDA:GQA 2:1, ternary_native weights + block0 int4 + nvfp4 read) [MEASURED brief/local].
Tags: **MEASURED** = local journal/doc number, **ESTIMATE** = derived arithmetic, **PAPER** = external primary claim (abstract/metadata read unless noted), **DESIGN** = untested proposal.

## 1. Thesis

**Claim to test:** each loop iteration should add one quantized ternary-level delta to a persistent latent accumulator, so pass count P is a precision dial (coarse pass first, correction planes next). Two questions: (a) does this give a useful compute-precision tradeoff and length generalization, and (b) does ternary increment beat dense bf16 deltas at equal FLOPs?

**Honest prior:** weak. Local loops P2/P3 already lost at iso layer-applications, and the arithmetic below says a full 8-layer core pass buys about 1 bit/slot of accumulator resolution, against a dense 16-bit activation produced by one pass. The cheap experiment is worth running because it tests a distinct update rule, not another retune of the closed loop.

## 2. Difference from closed lines and closest literature

Local anchors [MEASURED `PHASE0-VERDICT.md`, `FUND-looped-adaptive-compute.md`]: plain P1 3.8689 BPB, P1+AttnRes 3.4683 BPB (both 4000 steps, 32.77M tokens, 491.52M layer-apps), P2+AttnRes 3.7286 @2307 steps, P3+AttnRes 3.9937 @1621 steps (iso layer-apps). Closed: loops P2/P3, DEQ, CODI latent, exit@1 collapse, ternary-master 98.71% (<99 gate), LSA/attention bit-plane/index line (mass 0.838; selectors 0/4; oracle fails 3/4). Accepted quant evidence: int8 grad error-feedback OK, int8 EMA OK, fp4/nvfp4 activations OK. Controlled scaling law: uniform recurrence worth phi=0.46 of a unique block [PAPER arXiv:2604.21106 via local survey].

| Nearest line | What it is | Why BPLA is different here | Tag |
|---|---|---|---|
| Uniform loops / AttnRes loop (closed / adopted P1) | Same core overwritten or gated back: `h <- h + beta(W(h)-h)`; saturates at 2 passes | BPLA carries a finite sum of ternary corrections with geometric scales; P=1 path is AttnRes P1, P>=2 must prove utility | MEASURED + DESIGN |
| DEQ / CODI latent (closed) | DEQ solves a fixed point with implicit gradients; CODI trains continuous latent thoughts from CoT/KD | No fixed-point solver, no CoT/KD data; explicit finite P-step accumulator trained by final next-token CE | MEASURED local |
| Ternary master / int8 EMA / LSA attention | Quantizes weights or optimizer state; LSA alters attention selection | Quantizes only the per-pass latent delta; weights stay ternary_native, attention index and optimizer unchanged | MEASURED local |
| BitNet b1.58 [PAPER arXiv:2402.17764] | Ternary `{-1,0,1}` weights with full-precision training | We ternarize an iterative activation delta, not weights; weights already ternary in v3 | PAPER |
| BPDQ [PAPER arXiv:2602.04163] | Bit-plane decomposition post-training quantization with variable grid, 2-3 bit | PTQ of static weights/grid; no loop, no latent accumulator, no compute dial | PAPER (abstract/metadata) |
| Lossless INR bit-plane [PAPER arXiv:2502.21001] | Predicts bit-planes for implicit neural representations | Per-bit output representation for signals; not a shared-core sequence model | PAPER (abstract) |
| Learnable Burst Quantization [PAPER arXiv:2604.25688] | Decomposes burst levels into binary planes, accumulates nonzero planes (SNNs) | SNN synaptic accumulation; not ternary latent-state correction across transformer passes | PAPER (abstract) |
| Any-Precision DNNs [PAPER arXiv:1911.07346] | Runtime bit-width truncation gives one model several precisions | Varies static weight precision; BPLA varies accumulated latent precision by pass count | PAPER (abstract) |
| Progressive quantization training [PAPER arXiv:1908.04680] | Training schedule from high to low bitwidth | Trains weights; BPLA keeps fixed weights and accumulates quantized deltas at inference/training | PAPER (abstract) |
| DDPM [PAPER arXiv:2006.11239] | Iterative stochastic denoising coarse to fine | Deterministic trit accumulation with final CE; no noise schedule or score model | PAPER (abstract) |
| Deep Equilibrium Models [PAPER arXiv:1909.01377] | Fixed point via root finding, implicit backward | Finite P-step accumulator, explicit backward; local DEQ is closed anyway | PAPER (abstract) |
| Deeply-Supervised Nets [PAPER arXiv:1409.5185] | Companion losses on hidden layers | BPLA main arm uses final CE only; per-pass loss is an ablation, not the mechanism | PAPER (abstract) |

Uncertainty: external papers above were checked by title/abstract/metadata only; none replicated locally. The 2026 papers are treated as related work, not as evidence for our scale.

## 3. Arithmetic: bits per slot per iteration, FLOPs, where it could win

Geometry anchors [MEASURED `SPEED-FLOPS-LEDGER-2026-12-18.md`]: forward matmul 1.37266 GFLOP/token at P1; 15 layers; actual training matmul 5.49032 GFLOP/token, 44.9767 TFLOP/step at 8192 tokens; 0.895 s/step late (0.7946 pre-EMA); peak 10.07 GiB.

| Quantity | Value | Tag |
|---|---:|---|
| One extra shared-core pass (8 of 15 layers), coda once | 0.732 GFLOP/token forward; +24.0 TFLOP/step training (~+53% layer-apps) | ESTIMATE from ledger |
| Layer applications/token | P1=15, P2=23 (+53%), P3=31 (+107%) | MEASURED/ESTIMATE |
| Accumulator memory | d=1280 bf16 = 2.56 KB/token, 21 MB per 8192-token batch | ESTIMATE |
| Label information per plane | at most log2(3)=1.585 bits/slot; less if zero-heavy | ESTIMATE |
| Geometric ternary planes `s_p=s_1 2^{-(p-1)}` | `2^{P+1}-1` representable levels, step `s_1/2^{P-1}`, residual error <= `s_1/2^P` for in-range targets | DESIGN/ESTIMATE |
| Effective resolution | about +1 bit/slot per plane (not 1.585): P2 7 levels, P3 15, P~15 to reach 16-bit level count | ESTIMATE |
| Info/FLOP contrast | extra pass adds ~1,280 bits of accumulator resolution; same pass produces 20,480 bits of bf16 hidden (16 bits/slot) | ESTIMATE |

**Quality vs bits:** there is no measured BPB-vs-latent-bit-depth curve locally. fp4/nvfp4 activations, int8 EMA and int8 grad error-feedback already pass local gates, so 1-2 extra latent bits are unlikely to move average text BPB by 0.02 [ESTIMATE]. Best case is precision-sensitive exact-carry work: arithmetic, parity, copy, multi-step retrieval with lengths beyond training, where coarse pass gets sign/structure and correction planes fix exact discrete values [DESIGN]. It is not a plausible win for average web BPB, and ternary deltas do not reduce core FLOPs at equal FLOPs: the 8-layer core dominates, so any ternary gain must come from regularization or error-feedback, not cheaper arithmetic.

## 4. New mechanism: BPLA-delta, formal invariants, external verifier

**Design [DESIGN].** Keep AttnRes P1 backbone and depth readers; partition 4 prelude layers once, 8 shared core layers P times, 3 coda layers once. Layer applications are exactly `15+8(P-1)`. KDA state resets each pass (`scan_carry=0`). Main arm loss is final next-token CE only.

**Update rule.** Per token, accumulator `z_0=0`, residual `e_0=0`. Pass p runs the shared core to produce a raw proposal `r_p`; apply error feedback `r_p <- r_p + e_{p-1}`; set `s_p = s_1 2^{-(p-1)}` with per-token `s_1 = RMS(r_1)+1e-6` (no learned scale parameter, avoiding step-1 dead gradients); quantize `q_p = clip(round(r_p/s_p), -1, 1) in {-1,0,1}`; accumulate `z_p = z_{p-1} + s_p q_p`; keep residual `e_p = r_p - s_p q_p` only for the next pass. Prelude anchor and `z_P` feed the coda through the existing AttnRes depth mix, gated by `gamma = tanh(G[...])` with `G=0` at init. At init the accumulator path is blocked, pass 2 repeats pass 1, and the model equals AttnRes P1; `G` receives nonzero gradient through nonzero `z` on step 1, and the trit path receives gradient once `G` opens.

**Formal invariants (must all hold or the run is void).**
- **I1 init identity.** P=1 executes the AttnRes P1 code path bitwise; P>1 with `G=0` matches P1 logits on a fixed batch within 1e-5; step-1 gradient to `G` nonzero; step-2 trit-path gradient nonzero; no dead gate.
- **I2 bit-plane algebra.** Independent numpy quantizer for P=1..6: `q_p in {-1,0,1}`, exact scale ratio 1/2, level count `2^{P+1}-1`, greedy residual error `<= s_1/2^P` for in-range targets; no clipping in algebra tests; wrong scale order, sign shuffle, frozen trits must fail the checker.
- **I3 pass utility precondition.** On sealed eval, `CE(P=2) <= CE(P=1) - 0.02` BPB; if P=3 is run, `CE(P=3) <= CE(P=2) - 0.005` BPB. Flat or worse pass curve voids any claim.
- **I4 budget and counters.** Layer applications equal `15+8(P-1)` exactly; `loop_fwd=(P-1)*steps`; `bpla_trits` equals `P*tokens*d` (track nonzero density, require nonzero and not all-zero); `bpla_scale` and `bpla_clip_frac` logged per plane; replay does not double-count; `scan_carry=0`.
- **I5 numeric health.** Per-plane `clip_frac < 1%`, no NaN/Inf, finite gradients to core and gate, CPU/GPU quantizer parity within one scale step; replay reconstructs identical trit trace on fixed seed.
- **I6 external metric.** Eval BPB recomputed from saved per-document NLL and target ids agrees with reported BPB within 1e-4; eval tokens match manifest and heldout split is disjoint.

**External verifier [DESIGN].** `verify/bpla_check.py`, pure CPU numpy/torch, independent of engine loss/scoring code: (a) exhaustive small-P quantizer reference and algebra bound; (b) tiny 2-layer CPU reference model for I1 gradient/identity checks; (c) reads exported per-token trits, scales, per-pass NLL, and target ids, recomputes accumulator and BPB, checks I2-I6 and exact counts; (d) negative-control selftest corrupts scale order, trit signs, zero gate, and missing counter, and must exit nonzero. Exit 0 pass, 1 invariant fail, 2 missing/incomplete data. A missing counter or missing trace row is failure, not silence.

## 5. Decisive cheap experiment

**Stage 0, CPU-only now (0 GPU-h).** Build the numpy verifier and a tiny 2-layer d=64 loop on copy/parity/arithmetic lengths 8/16/32/64. Compare P=1,2,3 with ternary error-feedback vs dense bf16 delta at equal layer applications. Pass requires I1/I2 clean, accuracy improving P1->P2 (and P3>P2 if run), and length accuracy not collapsing. Kill if P3 is flat/worse or ternary loses to dense on the toy; do not spend GPU time.

**Stage 1, 650M screen after GPU0 frees (<=4 GPU-h).** Seed 7, v3 650M, 8192 tok/step, thread protocol as Phase 0. Coda-once partition; isoFLOP budget = 491.52M layer-applications, exactly the budget of the existing 4000-step plain and AttnRes P1 runs.

| Screen arm | Geometry | Budget | Est. wall |
|---|---|---:|---:|
| BPLA-P2 | P=2, ternary geometric+EF, AttnRes readers | 2609 steps = 21.37M tokens, 23 apps/token | 1.47-1.6 GPU-h [ESTIMATE] |
| DENSE-P2 | Same, bf16 dense delta instead of ternary | 2609 steps = 21.37M tokens | 1.47-1.6 GPU-h [ESTIMATE] |
| Baselines | Existing seed-7 plain P1 3.8689 and AttnRes P1 3.4683 at 4000 steps | 491.52M layer-apps | 0 (archived) [MEASURED] |

Eval: current 64-window contract is only 131,072 scored tokens (SE 0.036 BPB) [MEASURED `EVAL-CONTRACT-2026-12-18.md`]; use paired baseline evaluation on the same windows if archived checkpoints exist, and extend with the archive-slice supply to >=1.62M scored tokens (~792 paired windows) so a 0.02 BPB difference has power at rho=0.5 [ESTIMATE]. If only 16/64 windows or no paired baseline are available, the screen is exploratory and cannot certify the gate.

**Pre-registered screen gate.** BPLA-P2 must satisfy all: (G1) BPB <= 3.4483 (at least 0.02 better than AttnRes P1 3.4683 at equal FLOPs); (G2) BPB <= 3.8489 (at least 0.02 better than plain P1 3.8689 at equal FLOPs); (G3) same checkpoint evaluated with P=1 vs P=2 shows `CE(P2) <= CE(P1)-0.02` BPB; (G4) verifier and all counters clean with paired bootstrap 95% lower bound >0 for the difference; (G5) ternary claim requires BPLA-P2 <= DENSE-P2-0.02 BPB. Total training 3.2 GPU-h + eval <=0.3 GPU-h = <=3.5 GPU-h.

**Kill criterion.** Stop and close the BPLA line immediately if BPLA-P2 fails G1, G3, G4, or I1-I6. If G1 passes but G5 fails, close only the "ternary increment beats dense" claim (dense-delta accumulation would need a new pre-registration, not a retune). If BPLA-P2 fails early, do not run DENSE-P2 or P3; a failed screen costs about 1.6 GPU-h. No claim is made from a fixed-baseline point estimate without the paired eval.

**Full stage only after screen passes (<=15 GPU-h).** Seed-8 pairs for plain P1, AttnRes P1, BPLA-P2, DENSE-P2 (about 6 GPU-h), BPLA-P3 at isoFLOP for seeds 7 and 8 (about 3 GPU-h), plus ablations below (about 4 GPU-h) and extended eval (about 1 GPU-h). Full gate: 2-seed mean BPLA-P2 <= AttnRes P1 mean -0.02 BPB with same sign in both seeds; 2-seed ternary <= dense -0.02 BPB; I1-I6 clean. This stays within 15 GPU-h.

## 6. Publishable claim and ablations

**Claim only if gates pass:** "At 650M on one 16 GB consumer GPU, progressive ternary latent accumulation with geometric bit-planes gives a compute-precision knob at iso-FLOP: P=2 beats AttnRes P1 by >=0.02 BPB and dense-delta accumulation by >=0.02 BPB, with an externally verified per-plane error bound and no length-probe regression." A stronger length-generalization claim requires the synthetic length probe plus heldout BPB; if only toy length improves, publish a narrow negative/narrow-synthetic result, not an LLM claim.

**Ablations (same seed/budget unless noted):** dense bf16 delta at equal FLOPs (G5); no error feedback; fixed geometric scale vs learned per-pass scale; ternary `{-1,0,1}` vs binary sign vs 4-level delta; final CE only vs per-pass deep-supervision CE; zero-init gate vs open-init/carry; P=1,2,3,4 pass curve and iso-FLOP vs iso-token comparison; full hidden accumulator vs low-rank 64/128 latent slot; KDA reset vs carry; parameter/FLOP-matched plain and AttnRes P1 twins. Report trit sparsity, clip fraction, per-plane gradient norms, and per-document NLL for every arm.

## 7. Honest verdict

Expected outcome: **kill at screen, with probability high enough that a 15 GPU-h run is not justified upfront** [ESTIMATE]. Reasons: local P2/P3 already failed at iso layer-apps; the controlled scaling law says uniform recurrence returns phi=0.46; the 0.02 gate against AttnRes P1 3.4683 is already hard at 21.4M tokens; and the bit-plane story is numerically expensive: 0.732 GFLOP/token forward buys ~1 bit/slot, while one pass already emits 16 bits/slot, and v3 already tolerates ternary weights plus nvfp4 activations. Ternary deltas also cannot beat dense deltas at equal FLOPs unless discretization regularizes or error-feedback helps; that is the one non-obvious hypothesis worth the cheap test.

Keep the line open only for the CPU-only toy/verifier now, and the <=4 GPU-h screen when the card frees. If the toy or screen fails, close BPLA and do not resurrect loops, bit-plane attention, or latent-reasoning variants without a new mechanism and an external verifier.

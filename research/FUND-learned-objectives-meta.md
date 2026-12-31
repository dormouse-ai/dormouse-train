# FUND-learned-objectives-meta: learned optimizers, objectives, and data-order meta-control

Date: 2026-12-18. Researcher F06 (read-only; no code edits, no GPU, no git). Tags: **MEASURED** = local file/journal/prompt fact; **PAPER** = primary literature, not replicated here; **ESTIMATE** = arithmetic from stated inputs; **DESIGN** = proposal, not run.

## 1. Thesis
**Learning-efficiency via meta-learned update rules, better objectives, or curriculum/data-order
meta-control is not a 10x-10^4x lever on published evidence; the only scale-verified lever is
Muon-style orthogonalized momentum at ~2x compute versus AdamW, and the best 2026 learned
optimizers are only credible at "competitive with tuned AdamW/Muon" after 4.5-7 GPU-h of
meta-training, not 10x.** Scaling-law arithmetic makes this structural: with loss exponent
beta~0.28, saving 10x tokens-to-loss requires cutting reducible loss by ~48% (about -1.5 BPB at
our measured 3.869 BPB), and 10^4x requires cutting it by ~92% (about -2.9 BPB). Measured
optimizer/objective effects are ~0.01-0.6 BPB or 1.1-2.6x, i.e. 4-18% reducible-loss savings at
best. MTP, flip, GaLore, and classical curriculum/data-order lines are already locally negative
or weak; data supply (0.32B unique tokens) binds as hard as optimizer quality. The one NEW
mechanism worth a <=50 GPU-h test on this card is **CAMO**: an identity-anchored, muP-checked,
per-group meta-learned residual over fused AdamW8Bit, fitted on CPU tiny proxies with (tiny)
hypergradient search and certified by an external verifier. Its realistic ceiling is 1.05-1.3x
tokens-to-loss, not 10x; the experiment is pre-registered to kill it on a small delta.

## 2. Arithmetic: multipliers, measurements, scaling laws
**Current point (MEASURED, prompt + local ledger).** 649.6M params, 15L d1280, KDA:GQA 2:1,
ternary+nvfp4, AdamW8Bit fused, EMA on after step 1999. 4000 steps x 8192 = 32.77M tokens;
0.895 s/step median (0.8938 with EMA; pre-EMA 0.7946) = 9146 tok/s; held-out BPB 3.869
(3.8689@3999); nominal 3.9 GFLOP/token (6N=3.898; actual matmul 5.490 incl. checkpoint
recompute; ledger §1). One 4000-step run = 3580 s = **0.994 GPU-h**. 50 GPU-h = **1.646B
tokens = 200,961 steps** at current throughput = 6.42 EFLOP nominal / 9.04 EFLOP actual.
Chinchilla 20 tok/param at 650M = 13.0B tokens (ONE-CARD-LAB-PLAN §1.3), so today is
0.05 tok/param, 396x below Chinchilla; 50 GPU-h reaches 0.13 tok/param, still 8x below.
Local corpus is 319.8M tokens = 0.49 tok/param (ONE-CARD-LAB-PLAN §2.1); heldout.bin is 0
bytes there. Current 5e-6 LR is a smoke fit-probe value, not tuned (CHEAPEST-FLOPS §1.2).

**Scaling-law conversion (ESTIMATE from PAPER Chinchilla/Kaplan form).** Assume
`L(D) = E + B D^-beta`, beta=0.28 (Hoffmann et al. 2022). If a method cuts reducible loss
`L-E` at fixed D by fraction r, its tokens-to-loss multiplier is `m = (1-r)^(-1/beta)`;
equivalently `r = 1 - m^(-beta)`. At L=3.869, take E~0.7 BPB only as a placeholder anchored to
local SmolLM2-135M 0.678 probe (not same eval); show E=0 as upper bound too.

| token/step multiplier m | reducible-loss cut r | delta BPB needed (E=0.7) | delta BPB needed (E=0) |
|---:|---:|---:|---:|
| 1.2x | 5.0% | -0.16 | -0.19 |
| 1.5x | 10.7% | -0.34 | -0.41 |
| 2x | 17.6% | -0.56 | -0.68 |
| 4x | 32.2% | -1.02 | -1.25 |
| 10x | 47.5% | -1.51 | -1.84 |
| 100x | 72.5% | -2.30 | -2.81 |
| 10^4x | 92.4% | -2.93 | -3.57 |

Even if the local early exponent is twice Chinchilla (beta=0.5), 10x still needs a 68% reducible-loss cut; only beta<~0.15 makes 10x cost <~25%. Fit the local baseline BPB-vs-token slope before interpreting any delta. **What is cheap to measure:** tiny models cannot resolve quality mechanisms (MTP-DEAD: at 17.8M/10-12M tokens no quality mechanism moved BPB; "too small to see 4% depth or 1.7x MTP"); 191M is 0.36 GPU-h per 32.8M-token run (25,340 tok/s) for coarse smoke only; the 650M 4000-step paired run is 1.0 GPU-h, the smallest credible screening unit here. CPU tiny proxies are for meta-fit and invariant checks, not for proving 650M quality.

**Claimed/plausible multipliers (PAPER unless noted).** Muon ~2x compute efficiency vs AdamW
in compute-optimal scaling-law fits, ~52% FLOPs to match loss (Moonlight 3B/16B MoE, 5.7T
tokens; not validated on ternary+KDA, and local Muon is code-present/non-production, per-param
loop not graph-capturable, equal-LR comparison 5x off in step RMS, LR-MUON §30-61). VeLO claimed
4x on 50% of tasks and 16x on 14% (VeLOdrome), but independent MLCommons evaluation found a
critical problem-specific hyperparameter, no reliable quality win, and no faster loss reduction
(Rezk et al. 2024). Celo2/ELO-Celo2 2026: tiny meta-training (4.5 / <7 GPU-h), competitive
with tuned AdamW/Muon at 30M-1.3B, no 10x claim. MTP: 13B model +12% HumanEval / +17% MBPP,
up to 3x faster code inference via self-speculative decoding; local test: shared-head +0.40 to
+0.62 BPB worse, separate-head -0.0064 BPB neutral but +137% step time, speculative
acceptance 10.8% vs 40% gate (MTP-DEAD §7-25). DoReMi: 2.6x fewer steps to match baseline
downstream few-shot accuracy on The Pile by domain-mixture reweighting (not BPB). EBT 2025:
up to 35% higher scaling rate claim (1.35x, not 10x), unreplicated, iterative energy
minimization adds inference/training cost. Data pruning: better-than-power-law on vision
ResNets (Sorscher 2022); LLM pretraining at scale unproven, and local data wall limits
reweighting leverage.

## 3. Primary literature (real; uncertainty marked)
| Area | Primary source (verified via arXiv/web) | Claim relevant here | Uncertainty / scale gap |
|---|---|---|---|
| Learned loops origin | Andrychowicz et al. 2016, arXiv:1606.04474 | LSTM update rules meta-learned by gradient descent; small tasks only | Not LLM scale; coordinatewise LSTM overfit risk |
| Learned optimizers at scale | Metz et al. 2022, arXiv:2211.09760 (VeLO) | Meta-trained 4000 TPU-months; claimed 4x on 50% tasks, 16x on 14% | Indirect evaluation contradicts; not LLM-pretraining evidence |
| Independent VeLO audit | Rezk et al. 2023/2024, arXiv:2310.18191 | VeLO needs problem-specific critical HP; no consistent quality/loss-speed win on MLCommons | Strong negative evidence for black-box LO transfer |
| Compute-diet LO | Moudgil et al. 2025, arXiv:2501.12670 (Celo) | Architectural/recipe changes improve meta-generalization and cut meta-cost vs VeLO | Celo2 intro says Celo still degraded vs VeLO; not a 10x task-speed claim |
| muP for LOs | Thérien et al. 2024/2026, arXiv:2406.00153 (muLO) | Derives muP for LOs; improves width/deep/25x-horizon transfer in abstract | Earlier-version summaries claim 103 GPU-h matched/exceeded VeLO; v5 abstract does not state the number — unverified |
| Tiny-cost LO | Moudgil et al. 2026, arXiv:2602.19142 (Celo2, ICLR 2026) | 4.5 GPU-h meta-train on 8x8 image tasks; scales to GPT-3 XL 1.3B; competitive with tuned AdamW/VeLO/Muon | Preprint, not replicated here; exact GPT-3 deltas figure-only/unverified; "competitive", not 10x |
| Long-horizon meta-train | Huang et al. 2026, arXiv:2607.06772v5 (ELO-Celo2) | <7 H100 GPU-h; abstract: beats tuned AdamW and Muon on GPT-2 30M/124M | Abstract/introduction wording differs (intro says competitive with Muon on LM); figure-only at larger scale; unreplicated |
| muP transfer | Yang & Hu 2021, arXiv:2011.14522 (TP IV); Yang et al. 2021/2022, arXiv:2203.03466 (TP V) | muTransfer tunes on 40M and transfers to 6.7B with 7% of pretraining tuning cost | Verified on standard Transformer/ResNet; our ternary+KDA stack lacks fitted width rules (STABLE-SCALE §71, §95-108; 4-6 GPU-h sweep designed, not run) |
| Muon at scale | Liu et al. 2025, arXiv:2502.16982 (Moonlight) | Weight decay + update-scale fixes; ~52% FLOPs vs AdamW in compute-optimal fits; 3B/16B MoE 5.7T tokens | Strongest scale win found (~2x); no 10x; not ternary/KDA; local implementation not production |
| Multi-token prediction | Gloeckle et al. 2024, arXiv:2404.19737 | 13B: +12% HumanEval/+17% MBPP; 4-head code inference up to 3x | Extra heads/compute; downstream accuracy not pretraining BPB; local 17.8M test dead (MTP-DEAD) |
| Compression/MDL | Delétang et al. 2024, arXiv:2309.10668 | Predictive LM probabilities = lossless code length (arithmetic coding); prediction-compression equivalence | Causal CE is already expected prequential code length; no 10x pretraining evidence from renaming/denoising objective; local bytes lost 1.885 vs 3.050 BPB and 7.7x slower (MTP-LOOPS-BYTES) |
| Energy-based objective | Gladstone et al. 2025, arXiv:2507.02092 (EBT) | Claims up to 35% higher scaling rate vs Transformer++ over params/data/FLOPs/batch | Unreplicated preprint; costs iterative energy minimization; not a free 10x; unclear at 650M/16GB |
| Denoising objectives | T5/UL2/ELECTRA line (e.g., Raffel et al. 2020; Clark et al. 2020) | Masked/span denoising and replaced-token detection are sample-efficient in their setups | No primary evidence of >2x causal-LM pretraining tokens-to-loss at 650M+; extra encoder/decoder or discriminator compute; uncertain |
| Data-mixture meta-control | Xie et al. 2023, arXiv:2305.10429 (DoReMi) | 280M proxy group-DRO reweights domains; 8B baseline reached in 2.6x fewer steps on Pile, +6.5% few-shot | Domain mixture, not within-corpus order; downstream accuracy, not BPB; needs heterogeneous mix |
| Data pruning | Sorscher et al. 2022, arXiv:2206.14486 | Theory + ResNet evidence for better-than-power-law scaling with good pruning metric | Vision; metrics scale poorly to ImageNet; LLM evidence weak; pruning reduces unique data further at our 0.32B wall |
| Curriculum/order | Bengio et al. 2009 (origin); local RESEARCH50-curriculum synthesis of P1-P8 | Local synthesis: gains small/early/warmup-only, sign flips by corpus (P7), vanish under LR decay (P3), null with true difficulty (P5) | Not independently re-checked here; local pre-registered 600M order test pending; corpus/order effects are noise-to-small, not 10x |

Local negative anchors: flip optimizer +2 BPB worse and 3x slower to 4.5 BPB (FLIP-OPTIMIZER §15-26); GaLore +0.237 BPB and ternary-master 98.71% vs 99% gate closed (prior program); MTP neutral shared-head worse/separate-head slower (MTP-DEAD); bytes path loses 7.7x (MTP-LOOPS-BYTES §40-46). Do not reopen these without a mechanism that changes the arithmetic.

## 4. NEW mechanism: CAMO (Certified Anchored Meta-Optimizer)
**Mechanism (DESIGN).** A tiny low-dimensional learned residual on incumbent fused AdamW8Bit, learned on CPU tiny architecture-matched proxies (not a per-parameter MLP):
- Partition params into ~15-30 named groups g (KDA q/kv/a/gate/proj, GQA q/o, shared/routed FFN up/gate/down, tied embed/head, norms/scales/biases). Keep incumbent state (m, v, int8 AdamW8Bit); output bounded scalars per group/step: log step-size `s_g in [-ln4,+ln4]` (0.25-4x), blend `a_g in [0,1]` between AdamW direction `u_A` and RMS-normalized momentum `u_M = m_hat/rms(m_hat)` (elementwise, no NS launches), decay multiplier `d_g in [0.5,2]`. Update `u_g = exp(s_g)[(1-a_g)u_A + a_g u_M]`, decay scaled by d_g. An optional shared context net (<=1-2k params; inputs per-group grad RMS, momentum/grad ratio, step fraction, group-type embedding) modulates scalars once per group per step, not per parameter. A Newton-Schulz basis is allowed only if fused/graph-capturable at <=5% wall cost.
- **Identity start:** s_g=0, a_g=0, d_g=1 => update equals incumbent bitwise (<=1 LSB int8 parity); learned change is a bounded residual.
- **Meta-training (CPU-only, <=2-6 CPU-h ESTIMATE on 48 EPYC threads):** minimize mean held-out BPB at horizon T_h over tiny proxies (L=2-4, d=256/512, KDA:GQA 2:1, ternary STE + same factored embed, local token slice + fixed held-out slice, 2 widths x 2 seeds) with L2 identity anchor and trust-region penalty; truncated hypergradients (unroll last 4-8 steps) or evolution strategy over ~50-100 gate scalars if second-order unstable. No access to 650M eval. Ternary code/scale dynamics are included so the controller sees discrete STE flips, unlike Celo2/muLO.
- **Why it could work / ceiling:** untuned single LR and mixed ternary/KDA/FFN geometry may reward per-group step/blend calibration plus modest Muon-like direction gains at near-zero wall/state cost. If it works, expect 1.05-1.3x tokens-to-loss, not 10x; a real 17.6% reducible-loss cut with no wall cost is already the top of published optimizer range.

**Formal invariants (all machine-checkable):**
| ID | Invariant | External check |
|---|---|---|
| I1 | Identity: at meta-init gates, candidate update = incumbent AdamW8Bit bitwise (<=1 LSB int8 tolerance) on fixed synthetic parity tensors and 10 steps | Independent parity script replays same tensors/grads and diffs state/update |
| I2 | Boundedness/fallback: s_g, a_g, d_g within declared intervals; finite updates; any out-of-bound/NaN falls back to u_A and increments a journaled `fallback_count`; on deterministic convex quadratics candidate does not converge slower than incumbent (within tolerance) | Adversarial gradient/state fuzz suite + quadratic solver in separate process; assert fallback counters and convergence ratios |
| I3 | Scale equivariance/muP: per-group step RMS transforms as prescribed under width scaling; optimal-LR slope across widths must match muP prediction within tolerance before any zero-shot transfer claim | Width sweep 256/512/768 (tiny proxy CPU/GPU) fits log(opt_lr) vs log(width); slope ~0/non-muP = no transfer claim, kill meta-fit route |
| I4 | Causality/no leak: inputs only current/past (theta, grad, moments, group id, step index, scalar train loss); never eval/target/future data; no dataset-specific state | Replay with perturbed eval stream must produce identical optimizer trajectory; audit features/state keys and journal |
| I5 | State/compute budget: optimizer state <= incumbent + O(#groups) scalars (<1% bytes); extra FLOPs <0.1%/step; measured 650M s/step <=1.05x incumbent (<=0.94 s vs 0.895), EMA cost reported separately | In-situ timing A/B at 650M + static state-size test; verifier rejects >1.05x |
| I6 | Determinism/accounting: fixed-seed replay and checkpoint resume reproduce updates; journal records gates, fallbacks, tokens seen, eval batch ids and manifest bytes/token denominator; evaluator uses >=16 fixed eval batches | Independent auditor recomputes BPB from journal/eval batches and diffs replay; refuses mismatch/denominator guess |

**External verifier:** a read-only script owned by a different agent/process, written before
any 650M run, checking I1-I6 plus synthetic ill-conditioned quadratic convergence and equality
of tokens/compute/eval batches between arms. It also recomputes the local scaling slope and the
implied token multiplier from logged BPB checkpoints. For any future objective change, the
verifier must add an independent arithmetic coder (prequential bits on held-out bytes) so BPB
gains cannot be double-counted; for CAMO no objective change is involved.

## 5. Decisive cheap experiment on our card (<=50 GPU-h), gates, kill criteria
**Pre-conditions / E0 (CPU-only, 0 GPU-h, <=6 CPU-h ESTIMATE).** Implement controller +
meta-fit on tiny proxies + independent verifier. Advance to GPU only if all of I1-I6 pass on
CPU, identity parity is exact, meta-fit held-out proxy BPB improves (sanity, not adoption), and
the verifier signs the report. Fail => kill CAMO, spend 0 GPU-h.

**E1 screen at 650M (<=8 GPU-h, DESIGN).** All runs: 4000 steps / 32.77M tokens, seq 8192,
same data stream order/seed, fixed eval >=16 batches, same manifest denominator. Arms:
(a) scalar-LR baseline grid {0.5x, 1x, 2x} x 5e-6 (3 runs; 1x is incumbent) to find tuned
AdamW8Bit baseline; (b) extra seed of best scalar-LR baseline (+1 run); (c) CAMO 2 seeds
(+2 runs). 6 runs x ~1.0 GPU-h = **~6 GPU-h** (eval/checkpoint overhead included in budget
<=8). **Pre-registered gate to E2:** all invariants clean on real journal, measured s/step
<=1.05x incumbent, and CAMO mean held-out BPB <= best scalar-LR baseline - 0.02 BPB at
32.77M tokens (both seeds negative, paired seeds; local adoption threshold -0.02, CHEAPEST-
FLOPS §1.2). Any arm with delta > -0.005 BPB or wall >1.05x or invariant failure is killed.

**E2 confirmation at 650M (<=20 GPU-h, DESIGN).** Best baseline vs CAMO, 2 seeds each, 16,000
steps = 131.1M tokens (3.98 GPU-h/run at 0.895 s => 4 runs = 15.9 GPU-h; eval included <=20).
Log BPB at 32.8M/65.5M/131.1M to fit local slope beta_hat and estimate token multiplier
`m_hat = (1 - delta/(L-E))^(-1/beta_hat)`. **Pre-registered adoption gate:** mean delta BPB
<= -0.02 at 131.1M tokens, paired seeds both negative / 95% CI excludes 0, wall <=1.05x,
0 invariant failures, and `m_hat >= 1.2x`. **Kill:** if delta shrinks to > -0.005 BPB at 4x
tokens (transient only), or gate missed, close CAMO and record negative result. Total GPU
budget ~6-8 + 16-20 = **22-28 GPU-h** (<=50 with contingency; E0 CPU 6 h). If GPU is busy
with Phase 0, E0 alone is the only CPU-only step and cannot establish 650M quality.

**Kill/stop criteria (binding).** No seed/LR cherry-picking; no adoption from a single seed;
no 10x claim from this design because the required ~-1.5 BPB at 3.87 is 75x the -0.02 gate.
If the pre-registered gate is missed, stop the line rather than adding meta-fit capacity
(overfitting risk already documented by Rezk et al. and local 17.8M null).

## 6. Falsification
- **Arithmetic falsifier:** if the measured local baseline BPB-vs-token slope on this corpus is
  beta_hat < 0.15 (i.e., loss falls much faster than Chinchilla beta~0.28), recompute table §2;
  otherwise claims of 10x tokens-to-loss from a <20% reducible-loss change are arithmetically
  impossible. Measure baseline at >=3 checkpoints before any 10x claim.
- **CAMO falsifiers:** any I1-I6 failure (uncertifiable, kill); E1/E2 gate miss or wall >1.05x
  (mechanism falsified at our scale); gain vanishes at 4x tokens (transient only); muP width
  slope fails (proxy-transfer route falsified; only direct 650M tuning remains); non-determinism
  or eval-denominator mismatch (invalid result, discard).
- **Evidence-verdict falsifiers:** a reproducible, independently audited run at >=600M showing
  a learned optimizer (e.g. Celo2/ELO-Celo2 family) beating tuned AdamW/Muon by >2x
  tokens-to-loss on held-out BPB at equal FLOPs and wall; or an objective change verified by an
  independent arithmetic coder on held-out bytes with the same compute and >2x tokens-to-loss.
- **Scale transfer falsifier:** muP width-sweep slope ~0 (no LR transfer) would also weaken all
  small-proxy plans, including CAMO; then only direct 650M measurements count.

## 7. Honest verdict
**The 10x-10^4x thesis is not supported for any of the three families on this card.** Best
verified evidence is Muon ~2x compute efficiency vs AdamW (scale fits, dense/MoE, not
ternary+KDA; local implementation not production and LR uncalibrated); learned optimizers
have credible 2026 evidence at 4.5-7 GPU-h meta-cost reaching competitive-with-AdamW/Muon at
GPT-2/3 scale (preprints, unreplicated, not 2x-10x demonstrated); MTP/denoising/compression/
energy objectives have 1.0-1.35x claims or downstream-only gains, and local MTP/bytes tests
are negative; curriculum/data-order effects are small/corpus-fragile and our 0.32B corpus data
wall binds. **CAMO is the only new mechanism with a defensible cheap path on our card:** zero
risk at init, CPU meta-fit, certified invariants, ~22-28 GPU-h test, pre-registered modest gate
(-0.02 BPB, m_hat >= 1.2x) and an explicit kill. Expected honest outcome: either a 1.05-1.3x
lean (still ~100x short of closing the frontier compute gap) or a clean negative within 50
GPU-h. Do not re-label either outcome as a 10x learning-efficiency breakthrough.

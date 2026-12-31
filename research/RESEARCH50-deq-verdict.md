# RESEARCH50: DEQ revival or kill

Question: does any post-2023 evidence justify reviving true DEQ (solve
`z* = f_theta(z*, x)` to tolerance, train by implicit differentiation or a
cheap approximation to it) against our LOOP-DEQ result? Origins:
`train/research/LOOP-DEQ.md`, `train/research/LOOPS-LITERATURE.md`.

## Verdict

**Kill DEQ-as-implicit. Do not spend LM-scale compute on it.**

There is post-2023 LM evidence, and it is real, but every positive result
decomposes into something that is not DEQ-as-implicit:

1. Equal-params / equal-tokens wins bought with 2-4x more training compute,
   never tested iso-FLOP (Schone et al. 2025).
2. Wins from abandoning implicit differentiation for unrolled backprop
   (TorchDEQ "Final", RevDEQ). Those are looped transformers with exact or
   truncated BPTT, a different and already-tested hypothesis here.
3. The classical implicit arm (IFT) is marginal where it is reported
   (TorchDEQ IFT 23.8 vs original DEQ 24.0 on WikiText-103).

No post-2023 paper shows a solve-to-convergence DEQ trained by IFT, JFB, or
phantom gradients beating an explicit transformer at equal FLOPs on held-out
LM loss, at any scale. The kill experiment in section 5 is the only test
that closes this permanently, and its Tier A precondition already failed
once in LOOP-DEQ under a training regime strictly stronger (full unrolled
BPTT) than JFB or phantom gradients.

## 1. Our result, restated without its confounds overstated

LOOP-DEQ D1 (damped Picard, per-token sigmoid gate, spectral cap sigma<=1,
train P log-uniform 1..16, per-pass CE, full BPTT through all passes,
4000 steps, seed 0 only):

- Accuracy at chance (1/64 = 0.0156) at every P on depths 3/6/8
  (d3: .032-.040 for P=1..128), near chance on seen depth 2 (.032-.060).
- Stability passes outright: state RMS ratio 1.12 over P=8 to 128, tail
  decay rho=0.983/pass, input-dependent fixed point (relative two-input
  distance .806 at P=128 vs 8e-8 for the pure-form collapse).
- Cap ablation (D2): cap is the active ingredient for stability, not
  accuracy. Without it sigma_max reaches 23.5, RMS 18.9, gate collapses
  to beta=0 (freezing masquerading as convergence). Accuracy stays at
  chance either way.
- Equal-params opponent DEEPWIDE (327,960 params): d2 .806 / d3 .482 vs
  D1 adaptive .055 / .043. Test-time extrapolation P16 to P64 buys -0.6pt.

Two facts matter for revival claims. First, D1 was trained with full
unrolled BPTT, so its failure cannot be blamed on inexact IFT/JFB/phantom
gradients: those are strictly weaker approximations of the same gradient.
Second, three confounds were named and not isolated: median train P=4 with
beta-weighted updates (effective compute per step is small), per-pass CE
(forbids the DEEP pattern of early layers carrying no answer), and a branch
RMSNorm on (h+x) present in D1/D2 and absent in B-none/DEEP. The kill
experiment fixes all three. If DEQ still fails there, the remaining
revival arguments (Anderson, JFB, phantom) are solver and backward-pass
variants, and section 2 shows neither can change a task-empty fixed point.

Seed caveat: LOOP-DEQ is n=1 complete seed (seed 1 killed at step ~3000).
Effect sizes are 40-77 points, so the direction is not seed noise, but the
kill experiment requires 3 seeds at Tier A.

## 2. The three proposed rescues, from primaries

### Anderson acceleration (forward solver only)

Anderson (1965); Walker and Ni, SIAM J. Numer. Anal. 2011. Gilton et al.,
IEEE Trans. Comput. Imaging 2021, Table 2: on 4x MRI reconstruction,
Anderson reaches convergence in less net time than Picard despite higher
per-iteration cost, PSNR 33.66 vs Broyden 33.61 vs Picard 31.86. HyperDEQ
(2022) generalizes Anderson with a learned solver and reports WikiText-103
inference-efficiency Pareto curves only, same fixed f_theta. TorchDEQ
(Geng and Kolter 2023) implements Anderson (m=6 default) alongside Broyden.

Anderson, Broyden, and Picard solve for the same fixed point. Anderson
changes evals-to-tolerance, not the fixed point, its input dependence, or
what computation it carries. On D1, median convergence is 54 passes; an
Anderson solver plausibly cuts that, and lands on the same chance-level
point faster. Solver acceleration cannot rescue a model-class failure.
It belongs in the kill experiment as a cost measurement, not a hope.

### Jacobian-free backprop (backward approximation only)

Fung et al., AAAI 2022 (arXiv:2103.12803). JFB drops the `(I - J)^{-1}`
term from the IFT gradient and backprops through one application of f at
the fixed point. Theorem 3.1: the result is a descent direction under a
contraction assumption (gamma<1) plus a conditioning assumption
(kappa <= 1/gamma, Assumption 3.3) that is stated, not verified, at scale.
Experiments: fixed-point networks on MNIST/SVHN/CIFAR-10. CIFAR-10 FPN
92.1% JFB vs 90.5% with Jacobian CG, roughly 2-3x faster per epoch. No LM
experiment. Nguyen and Mauch 2023 (arXiv:2304.11663, GDEQ variant reusing
Broyden's inverse-Jacobian approximation): CIFAR-10 MDEQ only, 2.16x
speedup, authors list "extends to other domains" as future work.

JFB is the k=1, lambda=1 special case of the phantom gradient. It is a
cheaper descent direction toward the same fixed-point loss. D1 already
used the exact unrolled gradient and reached chance; a preconditioned
partial gradient cannot manufacture the missing computation.

### Phantom gradients (backward approximation only)

Geng et al., NeurIPS 2021, "On Training Implicit Models" (arXiv:2111.05177).
Truncate the Neumann series (NPG) or damped unrolling (UPG) at k steps from
the equilibrium, lambda in (0,1]. Results: MDEQ ImageNet 75.7% (UPG k=5)
vs 75.3% implicit, 1.7x backward speedup. On WikiText-103, the only LM
table in the primary: PostLN DEQ implicit 24.0 vs UPG 25.7 (worse);
PreLN + Jacobian regularization implicit 24.5 vs UPG 24.4 (parity, and
24.0 only after adding extra forward steps). The phantom-gradient LM
evidence in its own primary paper is negative to parity. Its vision gain
does not transfer by assertion.

Summary of section 2: all three tricks are about reaching or
differentiating the same fixed point more cheaply. None changes the model
class. LOOP-DEQ's fixed point is input-dependent, stable, and carries no
task computation (relative two-input distance .806, accuracy at chance at
P=1). Cheaper access to that point is worthless.

## 3. Post-2023 LM evidence, decomposed

| Paper | Scale / data | Claim | Training object | Comparison basis | Verdict for DEQ |
|---|---|---|---|---|---|
| TorchDEQ, Geng and Kolter 2023 (arXiv:2310.18605) | 98M, WikiText-103 | DEQ Transformer "Final" PPL 22.4 vs TxL 24.0-24.1 | Winning arm differentiates through fixed-point iteration (unrolled BPTT), 3-block f_theta, normalization redesign. IFT arm: 23.8. IFT+JR: 23.7 | Equal params-ish, fewer iters (150k vs 200k); seq 150 vs 480 for explicit; no FLOP accounting | Not DEQ-as-implicit. The 22.4 requires abandoning IFT. IFT itself is +0.2 over the 2019 original |
| RevDEQ, McCallum et al. 2025 (arXiv:2509.12917) | 94M reported, WikiText-103, d=1024, seq 512, max 40 epochs | PPL 23.2 at 12 function evals vs TxL (18 layers) 24.1, DEQ 24.0 at 30 evals | Reversible solver: "exact gradient" means exact gradient of the finite N-step unrolled graph, reconstructed in reverse (beta=0.5; each step = 2 f evals, so 12 evals = 6 coupled steps). PPL plateaus by ~12 evals | Params only. Authors concede runtime "can still be greater than comparable explicit models". 2019 TxL baseline, one dataset, no seeds reported for LM table | A memory-efficient unrolled loop. Evidence for looping with exact BPTT, not for implicit differentiation. No iso-FLOP test |
| Implicit LM are RNNs, Schone et al. ICML 2025 (arXiv:2502.07827) | 125M-1.3B, 207B tokens D-Pile, Llama and Mamba2 backbones | Consistent PPL wins at equal params and tokens: 1.3B Llama 7.99 to 7.24, Mamba2 8.28 to 7.70; also state-tracking wins | Whole-backbone self-iteration: (s+k) notation, s no-grad forward iterations + k phantom-gradient steps at the end; curriculum (4+1) then (32+4)/(24+4). Approximate convergence only | Equal params and tokens, explicitly not FLOPs: relative wall-clock 1.9-3.9x vs explicit at same size (1.3B Llama (32+4): 3.91x, (4+1): 1.96x). At 130M, implicit Mamba2 is worse (13.76 vs 13.05) | The one genuine scaling study. It is phantom-gradient unrolled looping of a full backbone, spending 2-4x compute. Iso-FLOP explicit (more tokens or depth) is never run |

Negative iso-FLOP evidence for the whole loop family (LOOPS-LITERATURE.md
has the full table): Schwethelm et al. 2026, iso-depth scaling law over
116 runs, recurrence-equivalence phi=0.46 [0.41, 0.53]; truncated BPTT
lowers phi to 0.38. That directly prices the phantom/TBPTT training object
used by Schone et al.: each recurrence returns about half a unique block
of capacity per unit FLOP. MoR (Bae et al. 2025) is the one equal-FLOP LM
loss win for a recursive model, and its own ablations show fixed
recursion baselines lose (2.8079-2.8781 vs vanilla 2.7824); the win comes
from per-token routing and recursion-wise attention sparsity, not uniform
iteration.

Also excluded after checking: DeltaDEQ (NeurIPS 2024, inference-cost
trick, no LM win), DEQNAR (ACL 2023 Findings, non-autoregressive MT,
small), "Closed-Loop Transformers"/EqT (2025, energy-descent refinement
module, no verified DEQ scaling table). None changes the verdict.

Answer to the funding question: yes, post-2023 LM scaling evidence exists
(Schone et al. to 1.3B/207B tokens). No, none of it is evidence that
DEQ-as-implicit works, because the winning arms are unrolled or
phantom-trained loops compared at equal params/tokens, not equal FLOPs.
Citing Schone, TorchDEQ-Final, or RevDEQ as DEQ evidence without that
decomposition is a category error.

## 4. Adoption criteria (revival requires all of these)

1. Held-out LM loss (BPB) at least 0.01 nats/token better than the best
   explicit iso-FLOP baseline, at two compute budgets at least 10x apart,
   with seed intervals excluding zero. Equal-params or equal-tokens wins
   do not count.
2. The winning arm trains by implicit differentiation (IFT) or a named
   approximation to it (JFB, phantom, GDEQ) with the forward pass solved
   to tolerance. If only the unrolled control wins, the result supports
   looped transformers, which is a separate, already-open question, and
   DEQ stays killed.
3. Inference cost at tolerance (mean function evals x cost per eval,
   including solver overhead) no worse than the explicit model's forward
   FLOPs/token, at matched BPB. Censored (non-converged) fraction < 1%.
   Constant memory alone is not adoption grounds: gradient checkpointing
   already gives O(sqrt(L)) memory for explicit models.
4. Replication: 2 seeds per budget minimum, same data order discipline
   across arms, solver evals counted in training FLOPs for IFT/JFB arms.

## 5. The kill experiment (permanent close condition)

### Tier A: harness precondition (must pass before any LM spend)

Fixes LOOP-DEQ's three named confounds. Same Z_64 chained-arithmetic
harness, d=160 block, seeds 0,1,2, 4000 steps, eval n>=2000 per depth
(SE < 1pt), depths 2/3/6.

Arms (all train the identical f_theta; only solver/backward/loss differ):

- A0 DEEPWIDE equal-params control, final CE only (expected d2 ~.81).
- A1 DEQ-true: input injection every iteration (h+x or concat adapter),
  no branch RMSNorm, final-pass CE only (no per-pass loss), forward
  solved to mean|dh| < 1e-3 (Anderson m=6, tau=1; report Picard and
  Broyden evals-to-tolerance on the same checkpoints).
- A1 crossed with backward: IFT (adjoint solved by Broyden/GMRES),
  JFB (last-step), phantom UPG k=4 lambda in {0.5, 0.8}, and full-unroll
  control (honest label: looped, not DEQ).
- A2 = A1 with branch RMSNorm restored, IFT only (isolates the confound).

Tier A pass gates (best implicit arm, all seeds): solved accuracy
d2 >= A0 - 5pts AND d3 >= A0 - 10pts AND solved acc >= P2 acc + 15pts on
d3 (the original LOOP-DEQ gate) AND median evals-to-tol <= 32 AND
converged fraction >= 0.99. Any backward method failing while the
unrolled control passes is recorded as "looping yes, DEQ no."

Fail Tier A: DEQ is closed at toy scale with its best shot taken (exact
solver, three backward methods, confounds removed, 3 seeds). No LM run.

### Tier B: LM iso-FLOP (only if Tier A passes; failure here closes it forever)

- Data: fixed web-text corpus (FineWeb sample), one tokenizer, seq 512,
  held-out val split reported as BPB.
- Budgets: C = 1e18 and 1e19 FLOPs (two seeds at 1e18, one seed plus
  checkpoint curve at 1e19, minimum).
- Arms per budget, FLOPs counted identically including every f eval,
  adjoint matvec, and phantom step: (1) explicit iso-FLOP optimum
  (Chinchilla width/depth, grad checkpointing allowed); (2) DEQ-true
  Anderson + IFT; (3) DEQ-true Anderson + JFB; (4) DEQ-true Anderson +
  phantom k=4; (5) unrolled looped control at matched FLOPs (labelled
  looped, not DEQ).
- Inference: report BPB at eval budgets {8,16,32,64,128}, at tolerance
  1e-3, and the Picard/Broyden/Anderson evals-to-tol Pareto. Primary
  metric BPB; downstream average secondary.

### Kill criteria (any one closes DEQ-as-implicit permanently)

1. Tier A gates fail for every implicit backward arm.
2. Tier B: best implicit arm is not at least 0.005 BPB better than the
   explicit iso-FLOP arm at either budget, or its seed interval includes
   the explicit arm.
3. Any win appears only at equal params/tokens and inverts iso-FLOP.
4. Only the unrolled control (arm 5) wins. That revives looping research,
   not DEQ, and must be logged as such.

After a kill, reopening requires external primary evidence meeting
section 4 (peer-reviewed iso-FLOP LM scaling, implicit training object,
two budgets). Solver, backward-approximation, and stability variants
(Anderson tuning, JFB, phantom lambda/k, spectral caps, monotone
operators) do not reopen it, because section 2 proves they act on the
path to the fixed point, not on the fixed point's computation.

## 6. What would change this verdict

A single paper (or our Tier B) showing IFT/JFB/phantom-trained DEQ beating
explicit iso-FLOP at two budgets. Schone et al. is the closest existing
work and it fails criteria 1 and 2 by construction (2-4x wall-clock at
equal tokens, phantom-trained). Until such evidence exists, DEQ is a
solved-to-tolerance way to reach a fixed point that, in our harness and
in every published decomposition, carries no advantage over depth bought
directly. Stable, and useless, is the correct epitaph unless Tier A says
otherwise.

## Sources (primaries checked directly)

- Bai, Kolter, Koltun 2019, Deep Equilibrium Models (arXiv:1909.01377).
- Geng et al. 2021, On Training Implicit Models, NeurIPS (arXiv:2111.05177): phantom gradients, WT103 table.
- Fung et al. 2022, JFB, AAAI (arXiv:2103.12803).
- Gilton et al. 2021, Deep Equilibrium Architectures for Inverse Problems, Table 2 (Anderson).
- Walker and Ni 2011, Anderson acceleration, SIAM J. Numer. Anal.
- Geng and Kolter 2023, TorchDEQ (arXiv:2310.18605): IFT 23.8, Final (unrolled) 22.4.
- Nguyen and Mauch 2023, Efficient Training of DEQs (arXiv:2304.11663): CIFAR-10 only.
- Schone et al. 2025, Implicit Language Models are RNNs, ICML (arXiv:2502.07827): 1.3B, 207B tokens, rel. WCT to 3.91x.
- McCallum et al. 2025, Reversible DEQs (arXiv:2509.12917): WT103 23.2, finite-unroll exact gradient.
- Schwethelm et al. 2026, iso-depth scaling law (arXiv:2604.21106): phi=0.46 [0.41,0.53], TBPTT phi=0.38.
- Local: train/research/LOOP-DEQ.md (D1 chance at P64, cap ablation, confounds), LOOP-CLOSED.md, LOOPS-LITERATURE.md.

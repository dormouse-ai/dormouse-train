# LOOP-DEQ: damped fixed-point loops to 128 passes (DEQ-style)

Prototype: `tools/loop_deq_proto.py` (CPU only, threads=4, no production code touched, no commit).
Harness reused from `tools/loop_inject_proto.py` / `tools/step_jepa_proto.py`: chained
arithmetic in Z_64 (add/sub by 1..15, multiply by 2..5), train chain depths 1..3,
test exact final-value accuracy at depths 2/3/6/8 (eval sets Random(777000+depth),
n=500; identical across arms/seeds). Same block, same data stream as the proto.

## Measured failures this design must fix (do not repeat)

- Pure normed iteration saturates at P=2 exactly (input-independent point,
  two-input distance 8e-8 on the real pure checkpoint; LOOP-PASS64).
- Residual+injection no-norm (B-none, iter3 seen-depth d2 .773) state norm
  explodes by pass 8 (pooled scale ~66); unbounded iteration degrades
  (real SFT loop checkpoint: state RMS 548k@2 to 816k@32, accuracy degrades
  monotonically to P=64).
- Scalar gate-blend beta: harmful on B in iter3 (d2 .285 vs .773 no-gate).
  Per-token gates were named but untested on the residual form in iter3
  (iter4 ptgate is pure-form with a clamp gate that has zero gradient at
  init). This proto implements a per-token sigmoid gate with live gradient.
  (Sprint note: LOOP-INJECT.md latest at run start was iter3; no per-token
  residual-gate report existed to build on, so the gate is implemented here.)

## Form (exact)

x = token embedding [B,S,d], d=160, h_t = carried state, P = pass count.

```
h_0     = x
u_t     = RMSNorm_branch(h_t + x)        per token, learned weight, eps 1e-5
Phi_t   = Block(u_t)
beta_t  = sigmoid(W_g h_t + b_g)         ONE shared Linear(d,1) for all passes,
                                         per token [B,S,1]; W_g zero-init,
                                         b_g init logit(0.3) = -0.847 so
                                         beta = 0.3 at init
h_{t+1} = (1 - beta_t) * h_t + beta_t * Phi_t
```

No post-LN on the carried state. The only normalization inside Phi is (i) the
branch-input RMSNorm on (h_t + x) and (ii) the block-internal pre-norms.
Block = residual pre-norm causal transformer with ALiBi, copied verbatim from
the harness `LoopBlock` (pure=False): `x + proj(attn(ln1(x)))`, then
`+ mlp(ln2(.))`, mlp = Linear(160,640)-GELU-Linear(640,160), 4 heads.
The gate is shared across passes (not a per-pass table), so it is defined at
pass 128 by construction; per-pass tables (omega, ptgate rows) are exactly the
objects that extrapolated badly in iter3/iter4.

## Stability constraints (the invention's core; all three)

1. Damping: beta_t per token in the open interval (0,1) by sigmoid. Update is
   a per-token convex blend of h_t and Phi_t; beta cannot clamp dead the way
   the proto clamp(.,0.05,1) gate does at zero init.
2. Spectral cap: sigma_max of EVERY block linear weight (qkv, proj, mlp0,
   mlp2) capped at <= 1.0. Power-iteration renormalization (20 iterations,
   warm-started persistent vectors, fixed-seed init) every 10 optimizer
   steps during training; exact sigma_max (2-norm) printed at step 0, every
   500 steps, and at end. Gate/head/embedding excluded (stated, not hidden).
   Honest scope: sigma_max <= 1 per matrix does NOT prove the block Jacobian
   is <= 1 (residual adds, LN gains, attention softmax, GELU' up to ~1.1
   compose above it). The claim is contractive-by-construction pressure plus
   the measured tail decay below, not a proof.
3. Convergence stop at inference: iterate until per-row mean|dh| over real
   tokens and dims < 1e-3, or P=128. Passes-to-converge distribution,
   adaptive accuracy, and censoring fraction are reported.

## Training protocol (exact)

Per step: P sampled log-uniform {1..16} for the whole batch,
P = clamp(round(exp(U*ln16)), 1, 16), U from Random(seed*999983+step);
data from Random(seed*1000003+step) (proto stream, identical across arms).
Loss = mean per-pass CE (ANS head) over all P passes. 4000 steps, batch 64,
AdamW lr 3e-3 cosine to 0.1x, wd=0, grad clip 1.0 (proto settings).
Intended seeds 0,1 (cut from 3 under load). Machine load during the run was
~25-35 on 20 cores from sibling protos. Completed: seed 0 for D1, D2,
DEEPWIDE, DEEP8, DEEP16. Seed 1 D1 was killed mid-training (step ~3000) at
the wall cap and is excluded; all numbers below are seed 0 only (n=1 seed),
labeled as such. D0 (same-regime B-none rerun) and D3 were not run: D0 is
the explicitly optional rerun (iter3 fixed-6 B-none cited below; wall), D3
is conditional on D1 passing gates (it does not, below).

## Arms

| arm | form | cap | train P | params | wall (train+eval) |
|---|---|---|---|---|---|
| D0 | B-none reference: h0=0, h <- Block(h+x), no gate/norm/cap | none | log-uniform 1..16 | 332,544 class | NOT RUN (wall; iter3 cited) |
| D1 | DEQ damped (above) | <=1.0 all block linears, every 10 steps | log-uniform 1..16 | 332,865 | 973.5s |
| D2 | D1 minus spectral cap | none | log-uniform 1..16 | 332,865 | 1029.5s |
| D3 | D1, train P sampled to 32 (only if D1 passes gates) | <=1.0 | log-uniform 1..32 | 332,865 | NOT RUN (gate failed) |
| DEEP8 | 8 distinct residual blocks d=160, h=x, final CE only | none | 8 layers fixed | 2,493,024 | 509.2s |
| DEEP16 | 16 distinct residual blocks d=160, final CE only | none | 16 layers fixed | 4,962,144 | 1649.7s |
| DEEPWIDE | 8 distinct blocks, d=56, heads=4, d_ff=240 (searched in code) | none | 8 layers fixed | 327,960 (-1.5% vs D1) | 163.7s |

DEEP loss asymmetry, stated once: loop arms receive per-pass CE exits by
design (spec); DEEP arms train final-layer CE only (standard stack,
loops_eq convention). Own DEEP run (not cited): research/LOOPS-EQ-DEPTH.md
did not exist at run start; the sibling loops_eq proto (1200 steps, seed 0)
is a different protocol and is not used as a substitute.

Smoke verification (30 steps, before main): cap took sigma_max qkv 1.556 /
mlp0 1.728 at step 0 to <=1.0000005 exact; untrained D1 state RMS flat
0.99 across 128 passes; DEEPWIDE params -1.5% confirmed at runtime.

## Eval (exact)

One 128-pass trajectory per depth; accuracy at P in {1,2,4,8,16,32,64,128}
(n=500). Convergence probe n=256 at depths 3 and 6 (Random(888000+depth)):
per-row passes-to-converge under mean|dh| < 1e-3 (censored = >128), adaptive
accuracy (head at each row's convergence pass; censored rows use pass 128).
Norm probe (depth 3, n=256): per-element state RMS and pooled norm by pass,
mean|dh| by pass, geometric tail rate rho = exp(slope of log mean|dh|)
fitted over passes 33..128 (all points > 1e-9; window printed), two-input
pooled distance at P=32/128 (Random(424242+3) vs Random(515151+3), harness
convention, plus relative distance). DEEP arms: per-layer accuracy curve.

## Results (seed 0 only, n=1 seed; chance = 1/64 = 0.0156)

### P-curve accuracy (loop arms, n=500/depth)

| arm | depth | P1 | P2 | P4 | P8 | P16 | P32 | P64 | P128 |
|---|---|---|---|---|---|---|---|---|---|
| D1 | 2 | .032 | .040 | .044 | .048 | .060 | .056 | .054 | .048 |
| D1 | 3 | .034 | .038 | .032 | .034 | .036 | .040 | .036 | .040 |
| D1 | 6 | .024 | .026 | .026 | .026 | .032 | .028 | .026 | .024 |
| D1 | 8 | .022 | .020 | .022 | .026 | .028 | .028 | .024 | .024 |
| D2 | 2 | .036 | .038 | .040 | .038 | .034 | .038 | .044 | .044 |
| D2 | 3 | .032 | .018 | .016 | .016 | .022 | .026 | .026 | .026 |
| D2 | 6 | .024 | .018 | .016 | .010 | .010 | .008 | .008 | .010 |
| D2 | 8 | .032 | .012 | .016 | .016 | .016 | .016 | .014 | .020 |

Reference, different regime (iter3, fixed-6 training, full steps):
B-fixed6-none d2 .773 / d3 .377 / d6 .047 / d8 .033 (3-seed means).
Not same-regime comparable; cited only to show the harness can learn
seen depths when iterations are full-size and fixed-count.

### Convergence, norms, distances, tail decay

| arm | median passes d3 (p25/p75/p90) | median d6 | frac conv. by128 | adaptive acc d3 / d6 | mean passes d3 / d6 |
|---|---|---|---|---|---|
| D1 | 54 (44/63/72) | 56 | 1.000 | .055 / .043 | 54.0 / 56.6 |
| D2 | 36 (18/56/86) | 35 | 0.977 | .023 / .031 | 42.0 / 40.8 |

State RMS by pass (depth 3): D1 P1 .716, P8 .838, P32 .889, P128 .939
(128/8 ratio 1.12; pooled norm 4.32 -> 5.11, ratio 1.18).
D2: P1 18.21, P8 18.89, P128 18.86 (pooled 148 -> 151): scale set at
pass 1 by exploded weights, then flat because the gate freezes the state.
Mean|dh|: D1 .438@1 -> .0103@8 -> 8.5e-4@64 -> 3.6e-4@128, tail
rho = 0.983/pass (fit passes 33..128). D2: 10.6@1 -> .0045@32 ->
3.4e-4@128, rho = 0.976 (fit 33..128; tail driven by beta->0, see below).
Two-input pooled distance: D1 3.93@32 (rel .829), 4.12@128 (rel .806);
D2 79.0@32 (rel .526), 78.9@128 (rel .524). The D1 fixed point is
input-dependent at P=128 by this measure (no pure-form collapse).

Gate behavior (mean beta by pass, depth 3): D1 .708@1, .382@2, .298@4,
.258@8, .229@128 (gate opens wide on pass 1, then settles ~0.23).
D2 .357@1, .042@2, .048@8, .006@32, .000@128: without the cap the gate
collapses to zero and "convergence" at median 36 is state freezing,
not a fixed point of Phi. D1 convergence is genuine in the dh sense
(beta stays live at .23 while dh decays geometrically).

Spectral values: D1 step 0 max 1.728 (mlp0) -> pinned at 1.000 at every
500-step print (all four matrices; 1,579 touches over 400 applications,
i.e. the cap binds at essentially every opportunity through step 4000).
D2 final exact sigma_max: qkv 13.68, proj 7.28, mlp0 23.52, mlp2 15.42.

### DEEP curves (final-layer accuracy; n=500/depth)

| arm | params | d2 | d3 | d6 | d8 |
|---|---|---|---|---|---|
| DEEPWIDE (8x d56) | 327,960 | .806 | .482 | .076 | .036 |
| DEEP8 (8x d160) | 2,493,024 | .816 | .430 | .056 | .030 |
| DEEP16 (16x d160) | 4,962,144 | .208 | .108 | .030 | .032 |

Per-layer curves are near chance until the last 1-2 layers for every DEEP
arm (e.g. DEEP8 d2: L7 .214 -> L8 .816), consistent with final-CE-only
training. DEEP16 is undertrained at 4000 steps (loss 2.89 at step 3000,
still falling); its numbers are a lower bound on DEEP-16.

## Gates for "infinite loops work" (D1, seed 0)

- Accuracy at P=64 >= accuracy at P=8 - 2pts: d3 .036 vs .034-... PASS
  trivially (flat at chance). AND >= P1 + 15pts on depth 3: .036 vs
  .034 + .15 = .184. FAIL. Gate overall: FAIL.
- State norm at P=128 < 2x norm at P=8: RMS ratio 1.12 (pooled 1.18). PASS.
- Converged passes median <= 64: 54 (d3), 56 (d6), frac converged 1.000. PASS.

Verdict: stable but useless (the pre-registered branch, with one nuance).
Stability metrics pass outright: bounded state (RMS ratio 1.12 over 120 extra
passes), geometric dh decay rho=0.983/pass, input-dependent fixed point
(rel. two-input distance .806 at P=128, versus 8e-8 for the pure-form
collapse this design had to fix). Accuracy fails outright: chance at
every P on depths 3/6/8 (d3 range .032-.040 across P=1..128) and near
chance on seen depth 2 (.032->.060 max). Unlike the pure-form saturate-
at-P2 failure, there is no early gain to plateau from; the fixed point
is input-dependent yet carries no task computation. The nuance versus
the branch text: saturation is at chance from P=1, not at a P=2 level.

Cap ablation verdict: the cap is the active ingredient for stability and
scale, not for accuracy. Removing it (D2) explodes sigma_max to 23.5,
state RMS to 18.9 (pooled ~150), and collapses the gate to beta=0
(state freezing masquerading as convergence). Accuracy does not grow
without the cap either (D2 d3 <= .032 at all P, d6 degrades .024 -> .008);
training loss trajectories are similar (per-pass CE at step 3000: D1 3.54,
D2 3.75), so the cap neither causes nor cures the accuracy failure.

Why the DEQ arms underfit (evidence-bound, confounds named): (i) effective
compute per training step is small: P is log-uniform with median 4, updates
are beta-weighted (learned beta ~.23 after pass 1 in D1, ~.05 in D2), and
per-pass CE supervises every early pass where the state is still mostly
h0=x; B-none fixed-6 (iter3) applies the block at full size 6 times/step.
(ii) DEEP final-CE arms learn the same task to d2 .81 in the same steps,
and their layer curves show early layers carry no answer pressure, which
per-pass CE forbids. (iii) CONFOUND, not isolated: the branch RMSNorm on
(h+x) is present in both D1/D2 and absent in B-none/DEEP; no arm removes
it under this regime (D0 deferred). Attribution between (i)/(ii) and the
branch norm needs the named next ablation (D1 minus branch norm, and/or
final-pass-only loss), not run here (wall). The cap is cleared as the
cause by the D1/D2 loss comparison above.

## DEPTH-COMPARISON (loops vs real depth at equal compute, seed 0)

Equal applications (DEQ fixed P vs DEEP final layer at same application count):

| comparison | d2 | d3 | d6 | d8 |
|---|---|---|---|---|
| D1 P=8 vs DEEP8 (L8) | .048 vs .816 (-76.8pt) | .034 vs .430 (-39.6pt) | .026 vs .056 (-3.0pt) | .026 vs .030 (-0.4pt) |
| D1 P=16 vs DEEP16 (L16) | .060 vs .208 (-14.8pt) | .036 vs .108 (-7.2pt) | .032 vs .030 (+0.2pt) | .028 vs .032 (-0.4pt) |

PASS-depth-eq (loops >= depth within 5pts at depth 6/8): PASS by the
letter of the rule at both 8 and 16 applications, and vacuous: every arm
is at/near chance at depths 6/8, while at seen depths DEEP wins by
7 to 77 points. Plain statement per the amendment: DEEP wins every
informative comparison; the d6/d8 margins are near-chance ties
(DEEP16 additionally undertrained). Loops = depth claim FAILS in
substance on this harness with the DEQ form.

Equal params (DEQ converged vs DEEPWIDE, 327,960 vs 332,865 params):
DEEPWIDE d2 .806 / d3 .482 / d6 .076 / d8 .036 vs D1 adaptive
(d3 .055, d6 .043; probe n=256) or D1 fixed-P128 (.040 / .024).
PASS-depth-params: FAIL by ~43 points at d3 and ~3-5 points at d6.
DEEPWIDE also matches DEEP8 on seen depths (.806/.482 vs .816/.430)
with 7.6x fewer params, so the equal-params opponent is not weak.

Test-time extrapolation (DEQ axis DEEP cannot have; asymmetry stated:
DEEP layer count is fixed at build, its "curve" above is layers, not a
test-time axis): D1 trained sampled-to-16, depth 6 accuracy P16 .032 ->
P32 .028 -> P64 .026 -> P128 .024. Gain P16->P64 = -0.6pt.
Loops-beat-depth-by-extrapolation (>= +5pt on depth 6): FAIL.
The axis exists and is stable (no degradation beyond noise); it buys
nothing because the fixed point carries no computation (above).

Adaptive compute (loops-only lever): passes-to-converge barely moves
with task depth (mean 54.0 passes at depth 3 vs 56.6 at depth 6;
medians 54 vs 56). Adaptive accuracy vs fixed-16 at probe n=256:
d3 .055 vs .059 (adaptive worse), d6 .043 vs .035 (+0.8pt, within
noise at n=256, and at 3.4x the applications of fixed-16). No adaptive
win demonstrated; remaining lever does not rescue the claim here.

## Limitations

- 1 complete seed (seed 0) for all arms; seed 1 D1 killed at step ~3000
  by the wall cap (01:01) and excluded. Effect sizes are large, but
  seed variance is unmeasured in this run.
- D0 same-regime rerun not run (wall); regime attribution for the
  underfit therefore rests on the beta/effective-application arithmetic,
  the D1/D2 cap contrast, and the iter3/DEEP contrasts, with the branch
  RMSNorm as a named unisolated confound.
- D3 not run (conditional on D1 passing gates; it fails accuracy).
- DEEP arms train final CE only vs loop per-pass CE (stated asymmetry,
  loops_eq convention); DEEP16 undertrained at 4000 steps.
- Cap is per-matrix sigma_max <= 1.0 on block linears only (gate/head/
  embedding excluded); not a Jacobian contraction proof. Measured tail
  rho (D1 .983, D2 .976) is the empirical stability evidence.
- Convergence/adaptive probes use n=256 (SE ~1-3pts); pass curves n=500.
- Single-block harness: no middle-half subset exists to ablate; chain
  task in Z_64 only. Depth generalization (d6/d8) fails for every arm
  including DEEP, consistent with all prior harness results.

## Reproduction

```
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/loop_deq_proto.py \
  --steps 4000 --seeds 0,1 --arms D1,D2,DEEPWIDE,DEEP8,DEEP16 \
  --eval-n 500 --probe-n 256 --threads 4 --cap-every 10 \
  --out /tmp/opencode/deq/results.json
```

Wall: smoke 42s (30 steps x 3 arms incl. 128-pass evals). Main run
23:24 -> killed 01:01 (97 min) under load ~25-35/20 cores; completed
seed-0 arms sum 4,326s (D1 973.5 + D2 1029.5 + DEEPWIDE 163.7 +
DEEP8 509.2 + DEEP16 1649.7, train+eval each, threads=4, CPU only).
Budget was 90 min + 30 min amendment = 120 min from task start;
seed-1 arms beyond D1 partial are the truncated remainder, labeled
above rather than silently dropped. Raw JSON: /tmp/opencode/deq/results.json
(per-arm flush; contains exactly the seed-0 rows reported here).
Log: /tmp/opencode/deq/run.log (sigma_max prints every 500 steps in-log).

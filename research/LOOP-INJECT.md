# LOOP-INJECT: does input injection (and the pure-form ladder) stop loop contraction?

Prototype: `tools/loop_inject_proto.py` (CPU only, no production code touched).
Harness reused from `tools/step_jepa_proto.py`: chained arithmetic in Z_64
(add/sub by 1..15, multiply by 2..5), train chain depths 1..3, test exact
final-value accuracy at depths 2/3/6/8. Same block (pre-norm causal transformer,
ALiBi, d=160, 332,864 params for A/B/A-arms; C 335,424 with pass embeddings),
same data stream, steps/batch/lr as the proto token arm (4000 steps, batch 64,
lr 3e-3 cosine to 0.1x), eval n=500 per depth on the proto eval sets
(Random(777000+depth)).

## Arms (exact forms; x = token embedding, P = passes)

| arm | form | cap |
|---|---|---|
| A0 | pure block, h0=0, h <- LN(BlockPure(h)) | 0.9 |
| A1 | pure block, h0=x, h <- LN(BlockPure(h)) | 0.9 |
| A2 | pure block, h0=0, h <- LN(BlockPure(h+x)) | 0.9 |
| A3 | pure block, h0=0, h <- LN(BlockPure(h+x)) | none |
| A | residual block, h0=x, h <- LN(Block(h)) | none |
| B | residual block, h0=0, h <- LN(Block(h+x)) | none |
| C | B + learned zero-init pass embedding e_p added each pass | none |

BlockPure has no residual adds: mlp(norm2(attn(norm1(x)))), mirroring production
Block.run_pure. Post-norm is LayerNorm in every arm. B/C inject x by direct
addition at every pass start (Huginn-style, no W_in projection; parameter-matched
to A). No read/write gates in any arm. Per-pass CE at the ANS head in all arms.

Spectral cap (A0/A1/A2 only) mirrors production `train/spectral.py`
SpectrumBound: after every optimizer step, FFN matrices only (attention qkv/proj
excluded, as in production) are rescaled so sigma_max <= 0.95*0.9 = 0.855
(20 power iterations). A3 is the identical pure+injection arm with cap None.

Suspect ladder: A0->A1 isolates h0 init (suspect 4); A1->A2 isolates input
injection (suspect 3); A2->A3 isolates the spectral cap (suspect 1). B vs A is
the original injection question on the residual block. B vs A2 isolates the
skip-free cost under injection.

## Training / test pass protocol (exact)

Per training step, P ~ Uniform{1..6} for the whole batch from
Random(seed*999983+step); data from Random(seed*1000003+step) as in the proto, so
all arms see identical data and pass sequences per seed. Loss = mean per-pass CE
over the P passes. Test always uses P=8 passes (one more than any training step).
Chain depth 6/8 and pass count 8 are both extrapolation axes.

## Metrics

- Accuracy at depths 2/3/6/8, passes=8, eval n=500 (proto eval sets).
- Contraction (diff-inputs): two independent depth-3 batches (n=256), row-paired;
  mean-pooled (over real tokens) state distance per pass. dist_init is the pooled
  h0 distance (0 by construction for h0=0 arms; compare from pass 1).
- Contraction (same-input): same batch/x, second strand from a random latent at
  embedding scale; isolates the iteration map.
- Grad probe: fixed depth-3 batch (n=64), loss = CE at pass 8 only;
  ||d loss / d h_p||_F for p=1..7, headline grad_norm_h1.
- Pass curve at depth 6: accuracy after each pass count 1..8.

Proto token-arm reference (gate-blended residual loop, fixed 6 passes, 3 seeds):
d2 0.381, d3 0.146, d6 0.033, d8 0.027.

## Results

3 seeds (0/1/2), 4000 steps, passes=8 at test. Chance = 1/64 = 0.0156.

Mean accuracy over seeds (eval n=500/seed/depth):

| arm | d2 | d3 | d6 | d8 |
|---|---|---|---|---|
| A0 pure, h0=0, cap | 0.019 | 0.023 | 0.030 | 0.027 |
| A1 pure, h0=x, cap | 0.023 | 0.023 | 0.021 | 0.023 |
| A2 pure+inj, cap | 0.025 | 0.025 | 0.021 | 0.023 |
| A3 pure+inj, no cap | 0.037 | 0.019 | 0.021 | 0.022 |
| A residual, no inj | 0.032 | 0.023 | 0.023 | 0.025 |
| B residual+inj | 0.109 | 0.044 | 0.026 | 0.023 |
| C residual+inj+passemb | 0.082 | 0.035 | 0.026 | 0.021 |
| proto token (ref, fixed-6 gate-blended) | 0.381 | 0.146 | 0.033 | 0.027 |

Every arm is at chance at depths 6/8. Seen depths are also weak except B/C at
d2: B beats A at d2 by +7.7 pts mean (0.109 vs 0.032; per seed B: 0.148/0.068/
0.112, A: 0.050/0.026/0.020). Absolute levels are far below the proto token arm:
the sampled-pass training regime (1..6 passes, per-pass CE forcing pass-1
answers) plus gates removed and post-LN added is a different, harder training
regime. Do not read these absolutes as comparable to the proto row; read the
within-run arm differences.

Contraction after 8 passes (mean over seeds; diff = two different inputs,
same = same input / different random latent start; grad = median ||dCE8/dh1||):

| arm | diff-input dist | same-input dist | grad_h1 (median) |
|---|---|---|---|
| A0 | 0.0 (0/0/0) | ~2e-7 | 1.7e-11 |
| A1 | 0.56 | 0.90 | 1.0e-6 |
| A2 | 0.99 | 0.025 | 3.4e-4 |
| A3 | 1.74 | 0.21 | 1.1e-3 |
| A | 2.12 | 3.54 | 0.17 |
| B | 3.58 | 0.13 | 1.6e-2 |
| C | 3.68 | 0.11 | 6.9e-3 |

Pure-arm ladder ordering 0 < A1 < A2 < A3 holds in every seed for diff-input
distance. A0 diff distance is exactly 0.0 in all seeds/passes (its output is
input-independent by construction: h0=0 through a skip-free block). Spectral
cap was active, not inert: 2,423-7,229 FFN rescalings per capped run.
Pass curves at d6 are flat at chance for every arm (no pass buys accuracy).

## Per-suspect evidence

| suspect | ablation | diff-dist change (mean) | accuracy change | finding |
|---|---|---|---|---|
| (4) h0 init | A0 -> A1 | 0.0 -> 0.56 | none (chance both) | h0=0 in a skip-free block erases the input exactly; h0=x restores input-dependence. Necessary, not sufficient. (At init A1 decayed 4.76 -> 1e-6 by pass 8 in smoke; training reshaped the map to retain 0.38-0.66.) |
| (3) injection, pure | A1 -> A2 | 0.56 -> 0.99; same-input 0.90 -> 0.025 | none (chance both) | Injection makes the fixed point input-determined: same-input strands now converge (init forgotten) while different inputs stay apart. Mechanistically clean, no accuracy effect in pure form. |
| (3) injection, residual | A -> B | 2.12 -> 3.58; same-input 3.54 -> 0.13 | d2 +7.7 pts; d6/d8 none | Same fixed-point signature on the residual block, plus a real seen-depth learning gain. Depth 6/8 still chance. |
| (1) spectral cap | A2 -> A3 | 0.99 -> 1.74 (x1.75); same-input 0.025 -> 0.21 | none (chance both) | Cap actively suppresses retained distance in pure+injection. Removing it helps distance, not accuracy. Grad-to-h1 differences are seed-noisy in both capped and uncapped pure arms (usually <=1e-3 capped; isolated seeds higher). |
| (2) middle-half | not ablated | - | - | Single-block harness; deferred to real-model test (see Limitations). |
| (5) norm type | not ablated | - | - | All arms LayerNorm post-norm. No claim. |
| (6) omega | not ablated | - | - | Retest with injection is follow-up. No claim. |

Also measured: trained residual A without injection does NOT contract to an
input-independent point in this harness (diff-dist mean 2.12; at init it decayed
4.78 -> 0.054 in smoke). Contraction-to-zero here is a pure-form phenomenon
(A0 exactly, A1 at init), worst with h0=0 and the cap. That matches the
production report (pure whole-stack map, cap 0.9) qualitatively; it does not
prove the production mechanism.

## Verdict

Skip-free loops are NOT fixed at proto level. Plainly:

- Owner gate (A2/A3: distance > 1e-3 AND d6/d8 >= baseline+10pts): distance
  passes easily (A2 mean 0.99, A3 mean 1.74), accuracy fails completely
  (A2/A3 d6 0.021, d8 0.022-0.023 vs A0 baseline 0.030/0.027; vs A 0.023/0.025).
  Both halves are required; the accuracy half fails, so no fix claim.
- Original gate (B or C beat A at d6/d8 by >=10 pts): fails. B d6 0.026 vs A
  0.023, d8 0.023 vs 0.025. C identical story.
- What injection does fix here: the contraction signature. A2/A3 and B/C keep
  diff-input distance O(1) after 8 passes and converge under same-input
  perturbation (input-determined fixed point). A0 stays at exactly 0.
- What nothing fixes here: depth generalization. Every arm is at chance at
  d6/d8 and near chance at d3; B's seen-depth gain (d2 0.109) does not transfer.
  Underfit caveat: this sampled-pass regime trains much weaker than the proto
  token arm even on seen depths, so "injection does not fix accuracy" is proven
  only inside this regime. The fixed-6-passes injection arm is the obvious
  next control before any production conclusion.

Per-suspect bottom line: (4) h0=0 is fatal in skip-free form and must never be
used; (3) injection fixes the fixed point's input-dependence in both block
forms; (1) the FFN spectral cap measurably deepens contraction (x1.75 distance
when removed) but removing it buys no accuracy; (2), (5), (6) untested here.

## Limitations / not ablated

- Suspect 2 (whole-stack vs middle-half looping): deferred. This harness has one
  block; there is no layer subset. Needs a real-model test.
- Suspect 5 (post-norm type RMSNorm vs none/LayerNorm): not ablated here; every
  arm uses LayerNorm post-norm. No claim made.
- Suspect 6 (learned over-relaxation omega): not ablated here. Retest of omega
  WITH injection is the named follow-up; no claim made.
- Cap applies to FFN matrices only (production-mirrored), so whole-map Lipschitz
  is not literally <= 0.9; stated rather than hidden.
- W_in-projection injection variant not run; direct addition chosen
  (parameter-matched).

## Reproduction

```
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/loop_inject_proto.py \
  --steps 4000 --seeds 0,1,2 --arms A0,A1,A2,A3,A,B,C --eval-n 500 --threads 4
```

## Iteration 2: fixed-6 regime controls (2026-12-11)

Question: iteration 1 trained with sampled passes P~Uniform{1..6} and learned far
less than the proto token arm (fixed 6 passes, d2 0.381). Was the sampled-pass
regime the underfit cause? Arms: A0-fixed6 (pure, h0=0, cap 0.9), A3-fixed6
(pure+injection, no cap), B-fixed6 (residual+injection); train P=6 every step,
test P=8; otherwise identical settings (4000 steps, batch 64, lr 3e-3 cosine,
eval n=500/depth, 3 seeds, threads=4). Command:

```
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/loop_inject_proto.py \
  --steps 4000 --seeds 0,1,2 --arms A0-fixed6,A3-fixed6,B-fixed6 --eval-n 500 --threads 4
```

Regime comparison (mean accuracy sampled -> fixed6; diff-dist = mean pass-8
two-input distance):

| arm | d2 | d3 | d6 | d8 | diff-dist |
|---|---|---|---|---|---|
| A0 | .019 -> .017 | .023 -> .025 | .030 -> .031 | .027 -> .029 | 0.0 -> 0.0 |
| A3 | .037 -> .029 | .019 -> .023 | .021 -> .026 | .022 -> .020 | 1.74 -> 2.10 |
| B | .109 -> .115 | .044 -> .040 | .026 -> .029 | .023 -> .023 | 3.58 -> 3.89 |

Fixed-6 reproduces sampled-pass within noise on every arm. The sampled-pass
regime was NOT the underfit cause. A0-fixed6 diff-distance is still exactly 0 in
all seeds (h0=0 skip-free erasure is regime-independent, by construction).

Fixed-6 arms (3-seed means; same = same-input distance; grad = median
||dCE8/dh1||_F, loss at pass 8):

| arm | d2 | d3 | d6 | d8 | diff-dist | same-dist | grad_h1 |
|---|---|---|---|---|---|---|---|
| A0-fixed6 | .017 | .025 | .031 | .029 | 0.0 | 0.0003 | 1.5e-6 |
| A3-fixed6 | .029 | .023 | .026 | .020 | 2.10 | 0.27 | 1.3e-3 |
| B-fixed6 | .115 | .040 | .029 | .023 | 3.89 | 0.12 | 1.6e-2 |

Conditional arms (4 norm variants, 5 omega) SKIPPED per the owner gate: no
fixed-6 arm reaches d2 >= 0.30 (best B-fixed6 mean 0.115, best seed 0.158).
Suspects (5) post-norm type and (6) omega therefore remain untested; see
remaining suspects below.

Gradient evidence (per-pass norms from final-pass loss, passes=8): pure arms
attenuate backward roughly 1.5-2x per pass (A3-fixed6 seed0 grad by pass
1..7: .0013/.0020/.0032/.0053/.0092/.0156/.0268; A0-fixed6: 1e-6..1.7e-3) and
fixed-6 does not change this vs sampled (A3 grad_h1 median 1.3e-3 fixed vs
1.1e-3 sampled; B 1.6e-2 vs 1.6e-2). Residual B gradient flow is 10-100x the
pure arms' early-pass gradient. Vanishing early-pass gradient in skip-free
pure form is regime-independent in this harness.

Iteration-2 verdict: gate unchanged and failed (d6/d8 vs best baseline
A0-fixed6 .031/.029: B-fixed6 .029/.023, A3-fixed6 .026/.020; no +10pts).
B-fixed6 does not generalize either, so the conditional "residual+injection is
the working form" verdict does not trigger on depth generalization. Narrower
true statement: residual+injection is the only form that learns seen depths at
all here (d2 0.115, d3 0.040, both regimes); skip-free pure remains unfixed.

Remaining named suspects for the seen-depth gap vs proto token (0.381), in
order: (a) gate-blended damped updates absent here (proto token: h += beta*
(block(h)-h), beta init 0.5) vs full-step replacement every pass; (b) post-LN
every pass including before the head (proto token reads raw h; no-norm variant
was gated out this iteration by the >=0.30 rule, still untested); (c) omega
untested. The regime suspect (sampled passes) is cleared by the table above.

## Iteration 3: gate-blend (a) and no-post-LN (b) isolation (2026-12-11)

Fixed-6 training, 4000 steps, 3 seeds, eval P=8, threads=4. Commands:

```
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/loop_inject_proto.py \
  --steps 4000 --seeds 0,1,2 --arms B-fixed6-none,A3g-fixed6,A3-fixed6-none --eval-n 500 --threads 4
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/loop_inject_proto.py \
  --steps 4000 --seeds 0,1,2 --arms Bg-fixed6,B-fixed6-none-omega --eval-n 500 --threads 4
```

Gate blend here is ONE learned scalar beta (init 0.5), h <- (1-beta)h +
beta*Block(h+x) on the raw block output. This is not the proto token arm's
per-token sigmoid gates; that difference remains a named suspect below.

| arm | form | d2 | d3 | d6 | d8 | diff-dist8 | same-dist8 | grad_h1 med |
|---|---|---|---|---|---|---|---|---|
| B-fixed6-none | resid+inj, no LN | .773 | .377 | .047 | .033 | 57.1 | 14.2 | .24 |
| Bg-fixed6 | resid+inj, gate, no LN | .285 | .111 | .029 | .025 | 33.9 | 20.8 | .35 |
| B-fixed6-none-omega | B-none + omega_p | .432 | .159 | .031 | .024 | 104 | 57 | 3.7 |
| A3g-fixed6 | pure+inj, gate, h0=x, no LN | .043 | .037 | .023 | .017 | 6.8* | 3.3* | .018 |
| A3-fixed6-none | pure+inj, no LN | .038 | .027 | .023 | .027 | 2.1 | 0.64 | .18 |
| B-fixed6 (iter2 ref) | resid+inj, LN | .115 | .040 | .029 | .023 | 3.89 | 0.12 | .016 |
| A3-fixed6 (iter2 ref) | pure+inj, LN | .029 | .023 | .026 | .020 | 2.10 | 0.27 | .0013 |

*means over seeds with high variance (A3g diff8 per seed 9.77/9.50/1.02).
No-norm arms grow state norm every pass (B-none pooled norm ~66 by pass 8), so
absolute distances are scale-inflated; relative diff-dist stays ~0.8 for B-none.

Beta finals: A3g-fixed6 = 0.68/0.19/0.76 (inconsistent across seeds);
Bg-fixed6 = 0.16/0.13/0.10 (consistently learned strong damping).
Omega finals (B-fixed6-none-omega, passes 0..5; 6+ untrained = 1.0):
s0 [.47,.46,.18,.04,.01,.002], s1 [.54,.47,.14,.02,.005,.002],
s2 [.49,.45,.28,.10,.03,.007]. Omega decays geometrically: the model learns to
freeze updates after pass ~3, then untrained omega=1.0 at test passes 7-8
re-applies full updates and the state blows up (diff-dist jumps 29.5 -> 93.6
between passes 6 and 8, seed0). Omega hurts: d2 .432 vs .773 without.

Verdict per suspect:

- (b) post-LN (suspect 5 from iteration 1): THE dominant factor on the working
  form. B-fixed6 (LN) d2 .115 -> B-fixed6-none d2 .773 (+66 pts, exceeds proto
  token .381 at d2 and .377 vs .146 at d3). On pure form, no-LN does nothing
  (A3 .029 -> A3-none .038, both chance). Interaction (b)xresidual, not (b) alone.
- (a) gate-blend: cleared as a cause, negative on both forms. A3g (gate, pure,
  no LN) d2 .043 vs A3-none .038: no rescue. Bg (gate, residual, no LN) d2 .285
  vs B-none .773: gating with learned beta~0.13 makes seen-depth learning
  substantially WORSE. Scalar-beta damping is not why proto token works.
- (6) omega: tested on the winning arm (d2>=0.30 trigger fired). Hurts
  (.773 -> .432) and creates a test-pass extrapolation hazard (untrained
  omega rows 6/7 = 1.0). Omega is not a fix on this form.
- Depth generalization gate (d6/d8 >= A0-fixed6 baseline .031/.029 + 10 pts):
  FAILS for every arm. Best is B-fixed6-none d6 .047/d8 .033. No form is FIXED
  at proto level. Seen-depth learning and depth generalization dissociate
  completely here: B-none doubles proto token at d2/d3 yet is near chance at
  d6/d8 like every token-loop arm measured (proto token itself: d6 .033).

Skip-free status: pure+injection remains unfixed in every combination tried
(LN, no-LN, scalar gate-blend, cap/no-cap, h0=x/0). Remaining named suspects
for pure form, in order: (i) per-token gates (proto form) vs our scalar beta;
(ii) omega on pure form (A3-fixed6-none-omega defined, not run: the >=0.30
trigger fired on B-none, not on any pure arm); (iii) W_in-projection injection
variant; (iv) middle-half looping (real-model test, still deferred).

Working form statement: residual block + input injection + NO post-LN, fixed-6
training, is implement-ready for seen-depth learning (d2 .773/d3 .377, vs proto
token .381/.146 under the same harness family). It does not solve depth
generalization; do not claim the loop problem fixed from seen depths alone.

## Iteration 4: pure-form suspects (ptgate / omega / W_in), seeds 0-1 salvaged

Base: skip-free pure, h0=x, h <- BlockPure(h+inj), no cap, NO post-LN, fixed-6
train, test P=8. Two full runs were killed by the 120-min background timeout
during seed 2 (contention: 435-2048s/run); both attempts produced identical
seeds 0/1 numbers (deterministic, threads=4). Seed 2 and the RESULT_JSON-only
fields (gate_mean_by_pass, pass_omega finals) were lost twice and are reported
as missing below, not reconstructed. Accuracy/contraction/grad values are from
the per-run log prints (`/tmp/opencode/loop-inject-iter4.log`, iter4b identical).

Proto gate form copied exactly (tools/step_jepa_proto.py:126-129,163-166):
per-pass Linear(d,1) zero-init, g = clamp(W_p h + b_p, 0.05, 1.0) per token
[B,S,1] -- the proto code has NO sigmoid (despite its docstring), so g=0.05 at
init and the clamp's zero gradient below 0.05 freezes gates near init unless
training pushes raw outputs above the floor. Deviation: proto pass 1 is
ungated; here every pass is gated (arm spec). Gate table 16: untrained test
gates (p=6,7) stay at g=0.05.

| arm | d2 | d3 | d6 | d8 | diff-dist8 | same-dist8 | grad_h1 |
|---|---|---|---|---|---|---|---|
| A3-ptgate | .043 | .034 | .022 | .021 | 13.6 | 10.9 | .10 |
| A3-omega (clamp) | .040 | .028 | .023 | .017 | 6.4 | 1.1 | .032 |
| A3-win | .032 | .041 | .026 | .024 | 3.9 (osc.) | 0.38 | 4e-5 |
| A3-fixed6-none (ref) | .038 | .027 | .023 | .027 | 2.1 | 0.64 | .18 |
| B-fixed6-none (ref) | .773 | .377 | .047 | .033 | 57.1 | 14.2 | .24 |

2-seed means. No pure arm reaches d2 >= 0.30 (best single seed 0.052): combo
arm 4 not triggered. Per-token proto gates do not rescue skip-free pure either
(ptgate .043 vs scalar-gate A3g .043 vs ungated A3-none .038: all chance).
Omega-with-clamp: no rescue (.040), clamp removes the iter3 blow-up hazard by
construction but cannot fix learning. W_in (identity-init): no rescue (.032);
diff-dist oscillates period-2 by pass parity (odd ~87-125, even ~3.6-4.2),
a limit-cycle signature of the pure map with learned projection. Grad_h1 is
healthy for ptgate (.10) yet accuracy is chance: gradient flow is not the
pure form's binding constraint; the skip-free block itself fails to learn the
task in this harness in every variant tried (LN, no-LN, scalar/per-token
gates, omega, W_in, cap/no-cap, h0=x/0, injection on/off). Middle-half
looping remains deferred: single-block harness cannot express a layer subset;
needs a real-model test.

Depth gate: fails (best pure d6 .026 vs needed >= .131). Skip-free pure is
unfixed; the d2>=0.30 seen-depth trigger for the sampled-to-8 follow-up on
pure arms never fired because no pure arm learned seen depths at all.

## Iteration 5 (MAX): pass-scaling objective

MAX-A3g SKIPPED: iter4 arm1 (per-token gate pure) failed seen-depth (d2 .043),
per the reframe's condition. MAX-B follows below (appended after its run).

MAX-B (residual+injection+no post-LN, train P~Uniform{1..32} per step, per-pass
CE mean over sampled passes; uniform chosen so every pass count 1..32 gets equal
training steps and equal early-pass gradient share): FAILS outright, seed0 only
(seed1 killed after step ~0 under contention; labelled 1 seed). Accuracy at
test P=8: d2 .026 d3 .028 d6 .018 d8 .012 (chance) vs B-fixed6-none .773/.377.
Training loss stuck at 4.15-4.85 (fixed-6 B-none reaches ~1.0-1.8). Pass curve
(task depth 2): P1 .038, P2 .026, P8 .026, P32 .028, P48 .010, P64 .012.
State norm (pooled): 118 @P1 -> 160 @P8 -> 297 @P32 -> 448 @P64 (grows ~linearly,
never saturates). Contr32: diff 110.0, same 37.2.

Stability iteration (the one allowed): B-max32-rmsinj (RMSNorm on injected x
only, state still unnormalized), seed0: also chance (d2 .020 @P8; curve d2
P1 .032 P8 .020 P32 .020 P64 .028) and norm still explodes (63 @P1 -> 310 @P64,
contr32 diff 123.9). RMS-on-injection barely helps because embeddings are
already ~unit RMS; accumulation comes from the residual adds themselves,
h <- h + BlockOut(h+x) summed over up to 32 sampled passes during training.

MAX verdict vs gates: "looping scales" NOT claimed. P32-P1 = -1.0/-1.2 pts
(need +20), P64-P32 = -1.6 pts (plain) at chance level throughout: the curve is
flat because nothing was learned, not because it saturates at a good fixed
point. Mechanism named: sampled-to-32 training with unnormalized residual
accumulation -> state-norm explosion -> saturated useless gradients; the
fixed-6 regime avoided the explosion by capping accumulation at 6 passes
(norm ~66 by P8 there, still growing but trainable). Remaining suspects for
pass-scaling (not run; one stability iteration budget used): log-uniform pass
sampling capped near 6-8 (Huginn-style r distribution), TBPTT detach before the
last k passes, fixed small damping beta=0.05 (proto-gate effective value), and
post-LN (known stability at the cost of the iter3 seen-depth collapse:
B-fixed6 with LN d2 .115 vs .773 without). The tradeoff is now explicit:
post-LN stabilizes passes but destroys seen-depth learning; no-LN learns at
fixed-6 but explodes under sampled-to-32.

## Iteration 5b: CAP8 suspects (log-uniform cap / TBPTT / fixed damping)

Base form for all three arms = B-none (residual block + injection, h0=0, no
post-LN, no spectral cap), 4000 steps, batch 64, lr 3e-3 cosine, per-pass CE
(mean over sampled passes at every pass), seeds 0,1, threads=4, CPU only.
Command (wall 1064 s total for 6 runs incl. extended evals):

```
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/loop_inject_proto.py \
  --steps 4000 --seeds 0,1 --arms CAP8,CAP8-TBPTT,CAP8-DAMP \
  --eval-n 500 --threads 4 --out /tmp/opencode/cap8-iter5.json
```

Exact forms:

- **CAP8**: per step P sampled whole-batch from Random(seed*999983+step),
  discrete log-uniform on {1..8}: P(P=k) proportional to 1/k, normalized by
  H8 = 761/280 = 2.717857 (probs 1:.3679 2:.1840 3:.1226 4:.0920 5:.0736
  6:.0613 7:.0526 8:.0459; mean 2.945). No detach, no damping. Empirical
  seed0 counts/4000 steps: 1508/759/507/357/280/209/219/161 (mean 2.862);
  seed1: 1465/751/482/361/274/262/196/209 (mean 2.961). 55% of steps run
  P<=2; only 4.6% run P=8.
- **CAP8-TBPTT**: CAP8 + h = h.detach() before passes 5,9,... (every 4) in the
  forward. Forward numerics unchanged (detach only cuts the graph); gradient
  flows within chunks of <=4 passes, per-pass CE exits at every pass. Smoke
  check: final-pass-loss grad is exactly zero at states 1-4, nonzero at 5-7.
- **CAP8-DAMP**: CAP8 + fixed beta=0.05 at every pass:
  h <- h + 0.05*(Block(h+x) - h). Block is the residual block, so the
  increment equals 0.05*(x + attn/mlp increments of Block(h+x)): injection
  and residual accumulation are both scaled by 0.05 per pass. Why 0.05: it
  is the proto per-token gate floor (iter4); the learned scalar beta on Bg
  converged to 0.10-0.16 (iter3), so 0.05 is a fixed value below the learned
  range; the per-pass Jacobian is ~0.95I + 0.05*J_block, retaining an
  identity path of 0.95^8 = 0.66 over 8 passes even if J_block vanishes.
  Smoke check: h1 for CAP8-DAMP equals 0.05*Block(x) exactly (h0=0).

Eval: accuracy by depth (2/3/6/8) at P=8/16/32 from per-depth pass curves to
32 (P8 column identical to the standard P=8 eval), pooled state norm by pass
to 32 on depth-3 batches, two-input (diff) and same-input contraction
distances at P32. Chance = 1/64 = 0.0156.

| arm | P | d2 | d3 | d6 | d8 |
|---|---|---|---|---|---|
| CAP8 | 8 | .336 | .112 | .038 | .024 |
| CAP8 | 16 | .262 | .100 | .036 | .033 |
| CAP8 | 32 | .158 | .066 | .026 | .026 |
| CAP8-TBPTT | 8 | .327 | .121 | .028 | .029 |
| CAP8-TBPTT | 16 | .255 | .086 | .033 | .027 |
| CAP8-TBPTT | 32 | .172 | .059 | .027 | .020 |
| CAP8-DAMP | 8 | .052 | .027 | .020 | .020 |
| CAP8-DAMP | 16 | .057 | .034 | .022 | .022 |
| CAP8-DAMP | 32 | .052 | .029 | .026 | .027 |
| B-fixed6-none (ref, iter3, P=8) | 8 | .773 | .377 | .047 | .033 |
| B-max32 Uniform (ref, MAX, P=8, seed0) | 8 | .026 | .028 | .018 | .012 |

2-seed means. Per-seed P8 d2: CAP8 .368/.304, TBPTT .288/.366, DAMP .064/.040.

| arm | norm P1 | P4 | P8 | P16 | P32 | P32/P8 per seed | diff-dist P32 | same-dist P32 |
|---|---|---|---|---|---|---|---|---|
| CAP8 | 56.8 | 70.2 | 100.6 | 179.5 | 351.6 | 3.77 / 3.24 | 214.0 / 222.9 | 41.4 / 28.4 |
| CAP8-TBPTT | 68.9 | 90.3 | 140.9 | 263.1 | 532.1 | 3.05 / 4.52 | 233.6 / 336.5 | 76.2 / 66.9 |
| CAP8-DAMP | 26.2 | 60.3 | 96.2 | 161.8 | 288.7 | 3.01 / 3.00 | 36.7 / 32.2 | 29.6 / 13.7 |

Norms are 2-seed means, distances per seed. CAP8/TBPTT relative two-input
distance at P32 stays 0.53-0.66 (input-dependent), but absolute norms grow
roughly linearly in passes beyond the training cap (~10 norm-units/pass for
CAP8 between P8 and P32). Training loss: CAP8/TBPTT fall to ~1.6-1.8 by step
3999 (MAX Uniform{1..32} was stuck at 4.15-4.85); CAP8-DAMP stays at
3.15-3.24. Note TBPTT grad_h1 = 0.0 in both seeds is definitional (the
probe's forward also detaches), not evidence about vanishing gradients.

Verdict vs gate (any arm: d6 >= .047+.10 = .147 at P=8 AND P32 norm < 3x P8
norm): **all three arms fail on both halves** (best d6 .038; best norm ratio
3.00-3.77, and CAP8-DAMP's ~3.0 is at chance accuracy). Per suspect:

- **Sampling cap (CAP8 alone): partial rescue, not the fix.** Capping at 8
  with a log-uniform (mean 2.9 passes) distribution removes the MAX total
  destruction (d2 .026 -> .336, loss 4.4 -> ~1.7): the training-time norm
  explosion to 32 passes was a real cause of the Uniform{1..32} collapse.
  But CAP8 alone does not fix pass scaling: seen-depth accuracy is less
  than half of fixed-6 (.336/.112 vs .773/.377) despite being flat across
  P=1..8 (d2 already plateaus at P2), d6 fails, accuracy at d2 halves by
  P32 (.336 -> .158), and norm ratio is 3.5x. Interpretation: sampled-pass
  training with mean ~3 mostly trains a shallow pass-1/2 solution; it is
  the sampling (vs fixed-6 every step), not only the cap at 32, that costs
  the fixed-6 computation. The cap explains the destruction; it does not
  explain pass-scaling failure, which persists at cap 8.
- **TBPTT (CAP8-TBPTT): neutral, cleared as a carrier.** Seed effects cancel
  (d2 seed0 .368->.288, seed1 .304->.366; means .336 vs .327), d6 is lower
  (.028 vs .038), norm ratio is worse (3.79 vs 3.50 mean, P32 norm 532 vs
  352). Detach cannot change the forward accumulation, and empirically the
  chunks still learn the same exploding map. Truncation is not what Huginn
  needs fixed here.
- **Fixed damping beta=0.05 (CAP8-DAMP): harmful.** Seen depths collapse to
  near chance (d2 .052, d3 .027), loss stuck ~3.2 like MAX, and the P8->P32
  curve is flat only because nothing was learned. The model compensates
  the 0.05 scale within the <=8 training passes (trained P8 norm 96 ~= CAP8
  101, vs 20x smaller at init), so damping is negated by learning and the
  norm still grows ~linearly past P8 (289 @P32). A fixed small beta is not
  a stability mechanism on this form; cf. iter3 learned-beta Bg (.285) also
  well below B-none (.773).

Final-form statement (per the all-fail branch): training-depth sampling is
itself harmful beyond the fixed regime (sampled CAP8 << fixed-6 at seen
depths; sampled-to-32 destroys learning entirely), none of the three named
suspects carries pass scaling, and the production form remains **fixed-6
B-none** (residual + injection + no post-LN, train P=6 fixed, use at a fixed
pass count). No pass-extrapolation claim is made for fixed-6 either: its P8
norm is already ~66 (iter3) and growing, so passes beyond the trained count
remain unproven. "Looping scales" is NOT fixed at proto level by log-uniform
capping, TBPTT detach, or fixed 0.05 damping.

## Iteration 6: scale test, LONG 20000 and PREINIT (2026-12-12)

Question: literature loops work at pretrain scale; ours were tested from
scratch at 4000 steps and fail depth generalization (best d6 .047, all
forms, iter3). Does B-none (residual+injection, h0=0, no post-LN, fixed-6
train, per-pass CE) depth-generalization EMERGE with 5x training (LONG) or
with pretrained initialization (PREINIT)?

Harness extension (this iteration only): `--eval-every N` records d2/d3/d6/d8
at P=8 plus the d6 pass curve P1..8 every N steps inside one run (cosine
schedule over the full `--steps`); `--wall-cap-min M` stops only at a
checkpoint at step>=8000; `--pretrain-steps K` first trains the same arm as a
plain LM with forced passes=1 (single-pass CE) for K steps, evaluates it at
P=1/P=8, then loads all weights into a fresh loop-arm model (fresh
optimizer/schedule) for the loop phase. If the final checkpoint has
d6>=0.20, pass curves to P=16 are also recorded (arm 3 below; not triggered).

### LONG: B-fixed6-none, 20000 steps, seed 0, CPU threads=4

Eval n=500/depth at P=8 (proto eval sets), lr 3e-3 cosine over 20000 steps.
Reached 20000 (partial=false; the 90-min wall cap was not hit). Process wall
1040 s; checkpoint walls are cumulative seconds from loop-phase start.

| step | d2 | d3 | d6 | d8 | wall s | d6 pass curve P1/P4/P8 |
|---|---|---|---|---|---|---|
| 2000 | .198 | .092 | .036 | .024 | 100.9 | .026/.040/.036 |
| 4000 | .566 | .220 | .042 | .042 | 202.9 | .018/.034/.042 |
| 6000 | .740 | .358 | .080 | .036 | 303.3 | .036/.074/.080 |
| 8000 | .862 | .502 | .072 | .036 | 409.9 | .034/.052/.072 |
| 10000 | .898 | .594 | .058 | .026 | 510.9 | .020/.046/.058 |
| 12000 | .930 | .704 | .060 | .032 | 613.0 | .022/.058/.060 |
| 14000 | .986 | .806 | .084 | .032 | 718.9 | .032/.048/.084 |
| 16000 | .988 | .854 | .080 | .048 | 825.4 | .044/.056/.080 |
| 18000 | .990 | .890 | .072 | .042 | 930.6 | .038/.056/.072 |
| 20000 | .998 | .916 | .060 | .026 | 1035.7 | .042/.054/.060 |

Final d6 pass curve P1..8: .042/.026/.030/.054/.058/.056/.060/.060.
Seen depths saturate (d2 .998, d3 .916 at 20000), so the d6 failure is not
underfit. d6 never crosses .09 at any checkpoint (max .084 at 14000); the
6000-20000 band .058-.084 is flat within eval noise (n=500, SE ~.011).
Checkpoint@4000 reads d2 .566 vs the annealed-4000 iter3 mean .773 because
the LONG cosine is stretched over 20000 steps (LR still high at 4000); d6
.042 matches the old <=.05 baseline. Seeds: seed 0 only (wall budget); the
gate gap (.20 vs observed max .084) is ~10 SE, and the litmatch 12000-step
2-seed control below corroborates the curve independently.

Corroboration already on record (LITMATCH.md, GPU, cosine T=12000 annealed):
B-fixed6-none @12000, 2-seed mean .985/.709/.053/.034 vs LONG@12000 (seed0,
mid-cosine) .930/.704/.060/.032. d3/d6/d8 agree within ~.01.

### PREINIT: plain-LM pretrain 4000 (forced P=1) + B-none loop 4000, seed 0

Total steps 8000 (reported as such everywhere below). Pretrain eval:
acc@P1 d2 .236 d3 .082 d6 .042 d8 .026; acc@P8 .032/.016/.018/.006. A
1-pass-trained block is iteration-hostile: iterating it to P=8 collapses
d2 .236 -> .032 before any loop training. Loop phase from that init
(checkpoints at loop steps 2000/4000; wall measured inside loop phase):

| loop step (total) | d2 | d3 | d6 | d8 |
|---|---|---|---|---|
| 2000 (6000) | .218 | .086 | .030 | .022 |
| 4000 (8000, final) | .346 | .130 | .044 | .020 |

Row wall 269.1 s including pretrain and final probes.

### Equal-total-steps comparison (8000 steps)

| run | d2 | d3 | d6 | d8 | note |
|---|---|---|---|---|---|
| scratch B-none @4000 (iter3, 3-seed mean) | .773 | .377 | .047 | .033 | annealed T=4000 |
| LONG @8000 (seed0) | .862 | .502 | .072 | .036 | mid-cosine T=20000 |
| PREINIT total 8000 (seed0) | .346 | .130 | .044 | .020 | pretrain 4000 P=1 + loop 4000 |
| LONG @20000 final (seed0) | .998 | .916 | .060 | .026 | annealed endpoint |

Steps are equal at 8000 for LONG@8000 vs PREINIT; block-eval FLOPs favour
LONG (8000x6=48k pass-steps per batch slot vs pretrain 4000x1 + loop
4000x6=28k). PREINIT loses on seen depths by a wide margin and does not
beat scratch on d6 (.044 vs .047 mean, noise). Arm 3 (passes 1..16 at final
ckpt if emergence): NOT triggered in either arm (final d6 .060/.044 < .20),
so no P16 curves were run.

### Scale-ratio table (literature loop successes vs ours)

Ours (this harness): 332,544 params; 4000-step baseline = 256k chains seen
(~1.79M tokens at avg len 7); LONG 20000 = 1.28M chains (~8.96M tokens).
Huginn/Ouro token counts from FRONTIER-IDEAS.md S1 and LITMATCH.md mismatch
table (Huginn SS4.1). StepJEPA counts fetched this session from
arXiv:2611.40377v3 SS B/E, Tables 16-17 (the paper states no token totals;
token estimates below are examples x epochs x step-canvas L_s, labelled est).

| system | params | training amount | ratio vs LONG tokens (8.96M) | ratio vs 4000 baseline tokens (1.79M) |
|---|---|---|---|---|
| Huginn recurrent-depth (arXiv:2502.05171) | 3.5B | 795B tokens, from scratch | 8.9e4 (10^4.95) | 4.4e5 (10^5.65) |
| Ouro / LoopLM (arXiv:2510.25741) | 1.4B/2.6B, 4 loops | 7.7T tokens | 8.6e5 (10^5.93) | 4.3e6 (10^6.63) |
| StepJEPA iGSM-Small 124M row (arXiv:2611.40377) | 124M GPT-2 pretrained, LoRA; draft passes M=2 | 100k train x 10 ep = 1.0M examples seen; ~28M tokens est (L_s=28); 8.07 h on 1xH200 | ~3.1x tokens, 0.78x chains | ~16x tokens est |
| StepJEPA ProntoQA scratch row | 19M from scratch | 9k train x 60 ep = 540k examples seen; ~17M tokens est (L_s=32) | ~1.9x tokens est, 0.42x chains | ~10x tokens est |
| StepJEPA GSM8k-Aug 124M row | 124M GPT-2 pretrained, LoRA | 385,620 train x 40 ep = 15.4M examples seen; 65.1 h on 4xA100 | 12x chains | 60x chains |

Headline: Huginn train tokens / ours (LONG) = ~10^5x; Ouro = ~10^6x. But
StepJEPA's synthetic depth-extrapolation rows run at ~1-3x our LONG token
count and <=1x our chain count, so raw scale does not explain the
StepJEPA-vs-ours gap. What differs there: (a) the strong rows (124M GPT-2,
1B Llama-3.2) are pretrained-init LoRA; the 19M from-scratch iGSM 8-step
row reaches only 24.4% (Table 1) vs 59.6%/80.5% pretrained; (b) train-depth
coverage 3-6 -> test 8-10 (extrapolation ratio 1.3-1.7x) vs ours 1-3 -> 6/8
(2-2.7x); (c) epochs over a fixed set (10-60) vs our fresh-chain stream.

### Verdict

- Emergence gate (d6 >= 0.20 at some checkpoint <=20000 after <=.05 at
  4000): FAILS for LONG. Max checkpoint d6 .084, final .060 (<=.10 gate
  for "no emergence"). PREINIT at equal total steps (8000): d6 .044, no
  emergence, seen depths far below scratch. The pretrain-init arm as
  constructible in this harness (same-task forced-P1 pretrain; the harness
  has no external pretrained checkpoint) is harmful, not neutral: the
  1-pass weights are destroyed by iteration (P8 collapse above) and loop
  training pays to unlearn them.
- Scale hypothesis weakened at this task size: 5x steps saturate seen
  depths (.998/.916) without moving OOD depth (.060). A grokking-like late
  jump is absent across 10 checkpoints, and the 3x point (12000) is
  corroborated by the independent litmatch run. Do not budget a longer
  synthetic-chain loop run expecting emergence.
- Remaining named difference: task axis. Huginn/Ouro train real next-token
  prediction at pretrain scale and their gains are pass-axis (test-time
  recurrence on reasoning benchmarks; Huginn trains r~log-normal mean 33)
  plus per-loop heads/exits (Ouro), not OOD chain-length extrapolation.
  Our own litmatch B-lit run already showed the pass axis moving at d6
  (monotone P1->P8) while chain depth stayed closed. The arbiter is a
  real-text B-none A/B (residual+injection, no post-LN) at >=12000 steps,
  isoFLOP vs a deeper non-looped twin, pass curve to P=32. Existing
  real-text evidence is proto-scale and other forms: passsup p1 (3L/768
  pure, step 3000) BPB flat from P2 identical to P64 (LOOP-PASS64.md), and
  SFT-r2 degrades from P1. The B-none residual form on real text is the
  missing cell; until it runs, no loop-in-next-model claim rests on
  chain-depth generalization.
- Caveats: single seed for LONG/PREINIT (see above); LONG intermediate
  checkpoints are mid-cosine (endpoint annealed); PREINIT pretrain is
  same-task P=1, not literature external pretraining, and step-equal but
  FLOP-cheaper than LONG@8000.

### Commands / wall / device

GPU at launch: RTX 5070 Ti 8082/16303 MiB used, 100% util (night trainings),
so CPU was used with no queue wait, per instructions. Smoke first: LONG-mini
(400 steps, eval-every 200) and PREINIT-mini (100+200) both passed.

```
cd /home/sehaxe/dormouse2/train
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/loop_inject_proto.py \
  --steps 20000 --seeds 0 --arms B-fixed6-none --eval-n 500 --threads 4 \
  --eval-every 2000 --wall-cap-min 90 \
  --out /tmp/opencode/long-scale-results.json
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/loop_inject_proto.py \
  --steps 4000 --seeds 0 --arms B-fixed6-none --eval-n 500 --threads 4 \
  --pretrain-steps 4000 --eval-every 2000 \
  --out /tmp/opencode/preinit-results.json
```

Wall: LONG process 1040 s (row seconds 1038.2 incl. final probes; reached
20000, partial=false, cap not hit). PREINIT row seconds 269.1 total
(pretrain + loop 4000 + final probes). Device: cpu, threads=4 both runs.
Logs: `/tmp/opencode/long-scale.log`, `/tmp/opencode/preinit.log`.
Files changed: `tools/loop_inject_proto.py` (checkpoint/pretrain flags),
`research/LOOP-INJECT.md` (this section). No production src edits, no commit.

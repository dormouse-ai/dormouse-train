# LOOPS-BEAT-DEPTH: can pass adapters or a tape beat distinct depth?

Prototype: `tools/loops_beat_depth_proto.py` (CPU only, threads=4, no
production code touched, no commit). Harness reused from
`tools/step_jepa_proto.py` and `tools/loop_inject_proto.py`: chained
arithmetic in Z_64 (add/sub by 1..15, multiply by 2..5, mod 64), train chain
depths 1..3, test exact final-value accuracy at depths 2/3/6/8, n=500/depth
on `Random(777000+depth)`, data stream `Random(seed*1000003+step)` identical
across arms, block d=160 pre-norm causal transformer with ALiBi.

Prior reference: B-none (residual + input injection + no post-LN, per-pass
CE, loop_inject iter3, fixed-6 train / pass-8 test, 4000 steps, 3 seeds):
d2 .773 / d3 .377 / d6 .047 / d8 .033. This run trains loops at fixed 8
passes, so B0 here is a rerun under the new regime, not the iter3 row.

Deviation from the prescribed protocol, stated up front: 1500 steps and
2 seeds instead of 4000 steps and 3 seeds. Reason: measured contention.
Uncontended benchmark was ~0.19 s/step; during the run the machine had load
26 to 38 on 20 cores (multiple sibling agents at threads=4 plus parent
jobs), step time rose to ~0.4 to 0.6 s, and 4000 x 5 arms x 2 seeds
extrapolated past 3 hours wall. A first 4000-step attempt was killed at
step ~1000 of arm 1. All arms in the completed run share identical steps,
batch, lr and data, so within-run comparisons are clean; absolute levels
are undertrained relative to iter3 (B0 d2 .343 here vs .773 at 4000 steps,
fixed-6). The sibling loops-eq-depth agent hit the same wall and likewise
cut to 1200 steps, seed 0 (research/LOOPS-EQ-DEPTH.md).

## Arms (exact forms)

x = token embedding of the whole sequence. Block = residual pre-norm block
from loop_inject. h_p = state after pass p.

- B0 (B-none reference): h_0 = 0; h_p = Block(h_{p-1} + x). No post-LN.
  Fixed P=8 train and test.
- DEEP8 (distinct-depth reference, own harness): h_0 = 0;
  h_l = Block_l(h_{l-1} + x), l = 1..8, eight distinct blocks, per-layer CE.
  Same shell as B0, so B0 vs DEEP8 isolates weight sharing alone. Other
  than CE placement this differs from the eq-depth sibling's DEEP (final
  exit only, no injection); their seed-0 1200-step DEEP-8 row
  (d2 .228 d3 .084 d6 .030 d8 .038) is a cross-check only, not pooled.
- L1 (pass-specialized adapters): B0 plus, per pass p, a rank-8 adapter on
  both FFN linears and a pass embedding:
  inp_p = h_{p-1} + x + e_p (e zero-init, table = 8 trained passes);
  FFN: u = GELU(W1 z + B1p A1p z); y = W2 u + B2p A2p u, A1p: d->8,
  B1p: 8->d_ff, A2p: d_ff->8, B2p: 8->d, both B zero-init so pass 1 starts
  exactly at the shared block. Pass index clamped to 7 for passes 9..16.
- L2 (tape-coupled passes): B0 shared block. After pass p (0-indexed) the
  block output is masked-mean pooled over real tokens and written to tape
  cell p: c_p = W_w pool_p (d->64). Before the next pass, pass p reads all
  strictly previous cells c_0..c_{p-1} by cosine content attention with
  fixed temperature tau = 0.1: q_p = W_q pool_p;
  alpha_j = softmax_j(cos(q_p, c_j) / tau); r_p = sum_j alpha_j c_j;
  h_p = block_out_p + W_o r_p (broadcast over tokens), W_o: 64->d
  zero-init so start equals B0 exactly. Pass 0 has no read.
- L3: L1 + L2 combined.

Init equivalence verified in code (`selfcheck`): at seed 0 init,
max |logit difference vs B0| = 0.0 for L1, L2 and L3.

Training: fixed 8 passes (loops) or 8 layers (DEEP8) every step, per-pass
CE averaged over all 8, 1500 steps, batch 64, AdamW lr 3e-3 wd 0, cosine
to 0.1x, grad clip 1.0. Eval: accuracy at pass/layer 8 by depth; P=16
extrapolation (loop arms) and pass curves 1..8,16 at depth 6 (and 8) from
one 16-pass forward.

## Params, applications, FLOPs proxy

FLOPs proxy per example at depth 6 (seq len 15), P=8:
2 * seq * passes * (block matmul weights 307,200, plus adapter matmuls
12,800/pass-token for L1/L3, plus tape projections ~30,720 MACs/pass-example
for L2/L3). Attention scores excluded, stated.

| arm | params | added vs B0 | applications @P8 | FLOPs proxy/example |
|---|---|---|---|---|
| B0 | 332,544 | 0 | 8 | 73,728,000 |
| L1 | 436,224 | +103,680 (8 passes x 12,800 adapters + 1,280 pass emb) | 8 | 76,800,000 |
| L2 | 363,552 | +31,008 (write 10,304 + query 10,304 + out 10,400) | 8 | 74,219,520 |
| L3 | 467,232 | +134,688 | 8 | 77,291,520 |
| DEEP8 | 2,493,024 | +2,160,480 (7 extra blocks) | 8 | 73,728,000 |

## Results: accuracy at pass/layer 8 (n=500/depth, chance .0156)

Per-seed rows; mean over seeds 0,1.

| arm | d2 s0/s1/mean | d3 s0/s1/mean | d6 s0/s1/mean | d8 s0/s1/mean |
|---|---|---|---|---|
| B0 | .328/.358/.343 | .138/.136/.137 | .050/.032/.041 | .038/.030/.034 |
| L1 | .352/.378/.365 | .140/.180/.160 | .030/.032/.031 | .022/.030/.026 |
| L2 | .420/.410/.415 | .150/.164/.157 | .040/.048/.044 | .032/.034/.033 |
| L3 | .406/.402/.404 | .152/.168/.160 | .038/.050/.044 | .024/.024/.024 |
| DEEP8 | .300/.328/.314 | .130/.152/.141 | .042/.032/.037 | .024/.026/.025 |

P=16 extrapolation (loop arms, mean over seeds): accuracy by depth
d2/d3/d6/d8: B0 .274/.130/.031/.032; L1 .300/.146/.032/.030;
L2 .319/.128/.048/.019; L3 .309/.120/.029/.029. No collapse at P=16, no
gain either; everything unseen stays near chance.

Pass curves at depth 6, mean over seeds, passes 1..8 then 16
(DEEP8: layers 1..8):

| arm | p1 | p2 | p3 | p4 | p5 | p6 | p7 | p8 | p16 |
|---|---|---|---|---|---|---|---|---|---|
| B0 | .032 | .031 | .038 | .029 | .035 | .046 | .046 | .041 | .031 |
| L1 | .034 | .032 | .042 | .032 | .037 | .039 | .037 | .031 | .032 |
| L2 | .025 | .029 | .042 | .042 | .047 | .049 | .046 | .044 | .048 |
| L3 | .034 | .029 | .040 | .039 | .045 | .045 | .051 | .044 | .029 |
| DEEP8 | .026 | .021 | .030 | .025 | .040 | .045 | .040 | .037 | n/a |

Depth-8 curves (mean over seeds) are likewise flat in .015 to .042 for
every arm and pass. No pass buys accuracy on unseen chains in any arm;
the loops-as-algorithm curve is flat at chance for depths 6 and 8.
Per-seed curves are in the results JSON (moved to
/tmp/opencode/loops-beat-depth-results.json) and the run log.

Noise scale: at n=500, SE is ~0.9 pts near p=.04 and ~2.2 pts near p=.4.
Differences under ~2 pts at d6/d8 are inside eval noise for a single
seed; the 2-seed means halve that roughly.

## Verdict per gate

Beats-depth gate (L2 or L3 > DEEP8 at depth 6 AND 8 by >= 3 pts, seeds
consistent): FAIL.

- L2 vs DEEP8: d6 mean +.7 pts (per seed -.2, +1.6: sign flips), d8 mean
  +.8 pts (+.8, +.8). Both far under 3 pts and d6 is not seed-consistent.
- L3 vs DEEP8: d6 mean +.7 pts (per seed -.4, +1.8: sign flips), d8 mean
  -.1 pts (0.0, -.2). Fail on both halves.
- For scale, B0 itself edges DEEP8 on unseen depths (d6 +.4 pts mean,
  d8 +.9 pts mean, both inside noise): weight sharing is not the binding
  constraint on depth 6/8 here. DEEP8 also fails to generalize
  (d6 .037, d8 .025 vs chance .0156), so the gate was measuring a shared
  generalization failure, exactly as the eq-depth sibling found.

Seen-depth learning gate (what the additions actually fix): PASS for tape.
- L2 vs B0 at d2: +9.2 pts seed 0, +5.2 pts seed 1 (mean .415 vs .343).
  At d3: .157 vs .137 (+2.0 pts mean). Tape is the addition that carries
  seen-depth learning.
- L1 vs B0 at d2: +2.4/+2.0 pts (mean .365 vs .343); at d3 .160 vs .137.
  Adapters give a small, seed-consistent seen-depth gain.
- L3 vs L2: no additivity (.404 vs .415 at d2; .160 vs .157 at d3;
  d6 tied .044/.044, d8 .024 vs .033 worse). The combination does not
  stack; tape dominates and adapters add nothing on top of it.
- DEEP8 is the weakest arm at d2 (.314) despite 7.5x the params of B0.

Plain statement: both additions fix learning on seen depths (tape
strongly, adapters weakly) and neither fixes generalization to depths
6/8. Loops do not beat distinct depth in this run; they tie it at near
chance on unseen depths while beating it on seen depths via the tape.

Conditional follow-up (training-depth curriculum, train <=6 test 8):
NOT RUN, per the charge condition. No arm beat DEEP8 at depth 6 by
>= 3 pts (L2/L3 mean +.7 pts with a negative seed-0 sign), so the trigger
did not fire. It remains the named next suspect: every arm including
DEEP8 is at chance on unseen chain lengths, which points at the training
depth distribution (1..3) rather than at parameter sharing, adapters, or
memory bandwidth.

## Limitations

- 1500 steps, 2 seeds (see deviation note). Absolute seen-depth levels
  are undertrained vs the 4000-step iter3 B-none row; only within-run
  arm differences are used for verdicts.
- Tape reads strictly previous cells only (the just-written cell is
  excluded), tau = 0.1 fixed, pooling is masked mean over real tokens,
  read vector broadcast to all token positions. Other tape variants
  (include-self read, ANS-token write, learned tau) are untested.
- Adapters cover FFN up/down only, rank 8, with pass index clamped to
  the last trained pass beyond P=8. Attention adapters untested.
- DEEP8 here uses per-layer CE + input injection (isolates sharing);
  the eq-depth sibling's DEEP (final-exit CE only) differs. Their
  seed-0 result (.228/.084/.030/.038 at 1200 steps) agrees qualitatively:
  DEEP also near chance at d6/d8.
- Eval noise: d6/d8 margins under ~2 pts per seed are noise; the gate
  needed >= 3 pts and no arm came close, so this limitation does not
  rescue any arm.

## Reproduction

Completed run (1500 steps, seeds 0,1; wall 3594 s for the 10 trainings
including evals, per-arm seconds B0 622/258, DEEP8 450/308, L2 346/165,
L3 737/176, L1 361/165; machine load 26 to 38 during the run):

```
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/loops_beat_depth_proto.py \
  --steps 1500 --seeds 0,1 --batch 64 --lr 3e-3 --eval-n 500 \
  --arms B0,DEEP8,L2,L3,L1 --threads 4 \
  --out research/loops-beat-depth-results.json
```

Prescribed full protocol, to run when the machine is free:

```
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/loops_beat_depth_proto.py \
  --steps 4000 --seeds 0,1,2 --batch 64 --lr 3e-3 --eval-n 500 \
  --arms B0,DEEP8,L2,L3,L1 --threads 4 \
  --out research/loops-beat-depth-results.json
```

Smoke/tests run before the main run: 5-step all-arms smoke (shapes,
eval paths, param counts) and a 150-step timing benchmark; init
equivalence self-check printed 0.0 max logit difference for L1/L2/L3
vs B0. A killed first attempt at 4000 steps (B0 seed 0, stopped near
step 1000) produced no results and is not used anywhere above. Total
task wall including smokes and the killed attempt: ~110 min under load
26 to 38; the completed 10-training run itself is 3594 s wall.

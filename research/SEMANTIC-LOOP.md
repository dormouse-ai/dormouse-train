# SEMANTIC-LOOP: does per-pass partial supervision make passes mean steps?

Prototype: `tools/semantic_loop_proto.py` (CPU only, threads=4, no production
code touched, no commit). Harness reused from `tools/step_jepa_proto.py`,
`tools/loop_inject_proto.py` and `tools/loops_beat_depth_proto.py`: chained
arithmetic in Z_64 (add/sub by 1..15, multiply by 2..5, mod 64), train chain
depths 1..3, test exact-value accuracy at depths 2/3/6/8, n=500/depth on
`Random(777000+depth)`, data stream `Random(seed*1000003+step)` identical
across arms, block d=160 pre-norm causal transformer with ALiBi. Base form =
B-none (loop_inject iter3 winner d2 .773/d3 .377/d6 .047/d8 .033 at 4000 steps
fixed-6): residual block + input injection + no post-LN, `h0=0; h_p = Block(h_{p-1}+x)`.

Hypothesis under test: per-pass CE on the SAME final answer makes the optimal
strategy "converge by pass 2 and stay" (measured flat-from-pass-2 curves and
fixed points in every prior loop study). Semantic supervision changes the
objective — pass k predicts the intermediate value after k operations — so
passes become sequential computation steps by construction.

## Deviations from the prescribed protocol (stated up front)

Prescribed: 4000 steps, batch 64, seeds 0,1, arms S0-S3, wall ≤75 min.
Machine load was 19 to 49 on 20 cores during this run (about 8 sibling
training jobs); measured step time varied 0.13 s to 2 s. Completed:

- S0 and S1 at the prescribed 4000 steps, seed 0 only (seed 1 not run).
- S2 and S3 at 1000 steps, seed 0 only (undertrained; labelled everywhere).
- A first attempt at 400 steps x 4 arms x 2 seeds was killed after S1 seed 0
  (chance-level; numbers in the run log, not used for verdicts).

Within-run comparisons at equal steps are clean; cross-step comparisons are
labelled. S3 is adapters-only (no pass embedding), per the literal spec;
S2 is the exact loops_beat_depth L2 tape form. Results JSONs live in
`/tmp/opencode/` (the spec names only the two new files here).

Partial-target generation: `gen_batch` already returns every running value;
`values[:, k]` is the partial after k ops. Pass k (1-indexed) target is
`values[:, min(k, depth)]`. Printed examples:

```
example1 depth6 chain: v0=34 *4 -> 8 +15 -> 23 +12 -> 35 -8 -> 27 -9 -> 18 -11 -> 7
example1 per-pass semantic targets p1..p8: [8, 23, 35, 27, 18, 7, 7, 7]
example2 depth6 chain: v0=1 +3 -> 4 *5 -> 20 +12 -> 32 *5 -> 32 *2 -> 0 -7 -> 57
example2 per-pass semantic targets p1..p8: [4, 20, 32, 32, 0, 57, 57, 57]
example3 depth3 chain: v0=29 *5 -> 17 *4 -> 4 *2 -> 8
example3 per-pass semantic targets p1..p8: [17, 4, 8, 8, 8, 8, 8, 8]  (k>depth clamped to final)
```

## Arms (exact forms)

x = token embedding. h_p = state after pass p. Fixed P=8 train/test.

- S0 (control): B-none; loss = mean over passes of CE(head_p, final). Rerun
  in-run at 4000 steps seed 0 for same-seed comparability (spec: rerun if
  cheap; it was, after load dropped).
- S1 (SEM): B-none; loss = mean over passes of CE(head_p, partial_{min(p,depth)}).
- S2 (SEM+tape): S1 + L2 tape. After pass p (0-indexed) block output is
  masked-mean pooled and written `c_p = W_w pool_p` (d->64); pass p reads
  strictly previous cells by cosine attention, tau=0.1:
  `q = W_q pool_p; alpha_j = softmax_j(cos(q, c_j)/tau); r = sum_j alpha_j c_j;
  h_p = block_out_p + W_o r`, W_o zero-init (start equals S1 exactly).
- S3 (SEM+adapters): S1 + per-pass rank-8 LoRA on both FFN linears
  (delta = B_p A_p z, B zero-init; pass index clamped to 7 beyond P=8).

Init equivalence verified in code (`selfcheck`): max |logit diff vs S1| = 0.0
for S2 and S3 at seed 0 init. Params: S0/S1 332,544; S2 363,552 (+31,008 tape);
S3 434,944 (+102,400 adapters).

Semantics of the reads: semantic read at depth K = head at pass K (its target
is partial_K = final answer); fixed read = head at pass 8. Chance = 1/64 =
.0156. At n=500, SE is ~0.9 pts near p=.04 and ~2.2 pts near p=.4.

## Results at 4000 steps, seed 0 (S0, S1)

Accuracy by depth, semantic read (pass=depth) / pass-8 read:

| arm | d2 sem / p8 | d3 sem / p8 | d6 sem / p8 | d8 sem / p8 |
|---|---|---|---|---|
| S1 SEM | .424 / .862 | .300 / .482 | .028 / .052 | .028 / .028 |
| S0 B-none | .534 / .784 | .290 / .428 | .060 / .072 | .036 / .036 |
| B-none iter3 (cited, fixed-6, 3 seeds) | — / .773 | — / .377 | — / .047 | — / .033 |

Pass-alignment curve at depth 6 (pass-k head vs k-th partial, k=1..8):

| arm | p1 | p2 | p3 | p4 | p5 | p6 | p7 | p8 |
|---|---|---|---|---|---|---|---|---|
| S1 | .044 | .050 | .048 | .020 | .030 | .028 | .042 | .052 |
| S0 | .016 | .014 | .010 | .024 | .018 | .060 | .072 | .072 |

First-wrong-partial distribution at depth 6 (fraction of examples whose first
wrong pass-k prediction is at k; "none" = all partials 1..6 correct):

| arm | k=1 | k=2 | k=3 | k=4 | k=5 | k=6 | none |
|---|---|---|---|---|---|---|---|
| S1 | .956 | .042 | .002 | 0 | 0 | 0 | 0 |
| S0 | .984 | .016 | 0 | 0 | 0 | 0 | 0 |

S0 linear probe (frozen ANS states, depth-6 chains, n=1000 split half/half;
per pass, accuracy vs partial_k; majority-class baseline on test split):

| pass | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| probe acc | .012 | .032 | .032 | .022 | .028 | .038 | .048 | .046 |
| majority | .046 | .034 | .038 | .036 | .040 | .028 | .028 | .028 |

Per-pass train CE (last 100 steps, depths 1..3; target = partial for S1,
final for S0):

| arm | p1 | p2 | p3 | p4 | p5 | p6 | p7 | p8 |
|---|---|---|---|---|---|---|---|---|
| S1 | 2.19 | 1.58 | 1.03 | .75 | .65 | .62 | .62 | .62 |
| S0 | 2.23 | 1.40 | .97 | .79 | .71 | .69 | .68 | .69 |

Contraction (two independent depth-3 batches, pooled-state L2 distance;
state norm by pass, strand 1): both arms stay input-dependent at every pass —
distance grows with pass alongside the norm (ratio dist/norm ≈ 0.9 at passes
8 and 32), i.e. no contraction to an input-independent fixed point in the
B-none residual form. State norm grows roughly linearly with pass (no
post-LN): S1 norm8 66.0, norm32 252.7, dist8 54.8, dist32 205.2; S0 norm8
60.3, norm32 228.9, dist8 55.5, dist32 207.7.

## Results at 1000 steps, seed 0 (S2, S3; undertrained, labelled)

| arm | d2 sem / p8 | d3 sem / p8 | d6 sem / p8 | d8 sem / p8 | align d6 max (p1..p8) |
|---|---|---|---|---|---|
| S2 SEM+tape | .120 / .226 | .048 / .082 | .032 / .032 | .024 / .024 | .046 (p1) |
| S3 SEM+adapters | .144 / .204 | .070 / .096 | .030 / .022 | .034 / .034 | .046 (p1), .042 (p5) |

First-wrong at k=1: S2 .954, S3 .954. Contraction: dist32/norm32 ≈ 1.06 (S2),
1.04 (S3); input-dependent throughout. For scale, S0/S1 at the same 1000 steps
(seed 0, same run series): d2 p8 .194/.212, d6 sem .034/.046 — all four arms
are statistically indistinguishable at 1000 steps; nothing has learned the
partials yet at this scale.

## Verdict per gate

Gate 1 — semantic claim (S1 or S2/S3 depth-6 semantic-read ≥ 0.50 vs B-none
d6 .047): FAIL, by a wide margin. Best depth-6 semantic read is S0 itself
(.060 at 4000 steps); S1 .028, S2 .032 (@1000), S3 .030 (@1000). Semantic
supervision does not produce depth-6 generalization.

Gate 2 — partials learned ≥80% but depth-6 final fails (composition binding):
NOT TRIGGERED. Partials are not learned anywhere: depth-6 alignment ≤ .052
at every pass for every arm (chance .0156, majority baselines .028–.046);
the chain does not break mid-way, it never starts — first wrong partial is
k=1 in 95–98% of depth-6 examples. Even on seen depths the pass-aligned read
is weak: S1 semantic read d2 .424 / d3 .300, both BELOW its own pass-8 read
(.862/.482) and below S0's semantic read at d2 (.534). Train pass-1 CE is
stuck at 2.19 (vs 0.62 at passes 5–8, where the target is the final answer):
one block application does not learn to read partial_1 at the ANS position,
in either arm. The linear probe confirms partials are not linearly present
in S0's states on depth-6 chains at any pass (≤ .048 vs majority .028–.046).

Gate 3 — partials not learned (report per-pass loss curves): TRIGGERED; see
the per-pass CE table above. Both arms' CE falls mostly across passes (pass 1
hardest), and S1's curve is nearly identical in shape to S0's despite
different targets: the shared block treats every pass as "head toward the
answer", and passes 4–8 (target = final on all training rows, depth ≤3)
dominate the gradient. The pass-aligned minority gradient (passes 1–3 on
depth ≤3 chains) does not install an increment operation.

Depth-generalization sub-question (passes 4–6 continue the algorithm on
depth-6 tasks): NO. Alignment at passes 4–6 is .020/.030/.028 (S1) — chance.
Nothing learned "apply the next op"; there is no per-pass increment to
continue. The stopping-rule conflict (passes >depth must stay at final on
training rows) is therefore moot at this scale: the model never acquired the
increment half of the rule.

One positive signal, stated narrowly: at 4000 steps seed 0, S1 beats S0 on
seen-depth pass-8 reads (d2 .862 vs .784, d3 .482 vs .428) while losing on
d2 semantic read (.424 vs .534). Single seed, ~3 SE on the d2 pass-8 gap,
and the mechanism cannot be pass alignment (which is absent) — if real, SEM
acts as a mild auxiliary-task regularizer for final-answer learning, not as
sequential computation. Needs seed 1 before any claim.

Plain statement: per-pass partial targets, as operationalized here (shared
B-none block, no pass index signal in S1, passes 4–8 clamped to final on
training data), do not turn passes into computation steps. The block still
learns one convergent read of the whole chain; supervision shape alone does
not ground the intermediate states. The binding constraints visible in the
loss curves are (a) pass-1 readability of partial_1 through one shared block
application, and (b) target conflict across passes for the same shared block
with no stage signal. S3's per-pass adapters were meant to relieve (b) but
ran only at 1000 steps, where nothing is learned yet; whether adapters at
4000 steps install alignment is untested by this run.

## Limitations

- Seed 0 only at every step level (prescribed seeds 0,1). All 4000-step
  comparisons are single-seed; gaps under ~4 pts at d2/d3 are within ~2 SE.
- S2/S3 ran at 1000 steps only (wall/load; see deviations). Their gate-1
  numbers are lower bounds on undertraining, not tests of the tape/adapter
  forms at scale.
- A killed 400-step attempt (S1 seed 0: d2 sem .054, alignment ≤ .034) is
  consistent with the 1000-step rows and is not used for verdicts.
- S1 has no pass-index signal (no pass embedding, no per-pass parameters):
  stage must be inferred from state. That is the spec's S1; a pass-indexed
  SEM variant is a different arm.
- Training depths 1..3 only (harness): passes 4–8 targets are final on every
  training row, so "increment" is only ever supervised at passes 1–3.
- Probe is linear on ANS-position states only, depth-6 chains, one seed.

## Reproduction

Completed runs (all arms share batch 64, lr 3e-3 cosine to 0.1x, threads 4,
eval n=500; JSONs in /tmp/opencode/):

```
# core comparison, prescribed steps, seed 0 (397 s and 322 s incl. evals)
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/semantic_loop_proto.py \
  --steps 4000 --seeds 0 --arms S1 --batch 64 --lr 3e-3 --eval-n 500 \
  --threads 4 --out /tmp/opencode/semantic-loop-s1-4000.json
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/semantic_loop_proto.py \
  --steps 4000 --seeds 0 --arms S0 --batch 64 --lr 3e-3 --eval-n 500 \
  --threads 4 --out /tmp/opencode/semantic-loop-s0-4000.json

# tape / adapters at 1000 steps, seed 0 (142 s and 127 s incl. evals)
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/semantic_loop_proto.py \
  --steps 1000 --seeds 0 --arms S2,S3 --batch 64 --lr 3e-3 --eval-n 500 \
  --threads 4 --out /tmp/opencode/semantic-loop-s23.json

# same-steps context rows at 1000 steps, seed 0 (578 s and 194 s incl. evals)
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/semantic_loop_proto.py \
  --steps 1000 --seeds 0 --arms S1,S0 --batch 64 --lr 3e-3 --eval-n 500 \
  --threads 4 --out /tmp/opencode/semantic-loop-results.json
```

Prescribed full protocol, to run when the machine is free (all arms, both
seeds; this also tests S2/S3 at scale and the seed-1 replication of the
S1-vs-S0 seen-depth gap):

```
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/semantic_loop_proto.py \
  --steps 4000 --seeds 0,1 --arms S1,S0,S2,S3 --batch 64 --lr 3e-3 \
  --eval-n 500 --threads 4 --out /tmp/opencode/semantic-loop-results.json
```

Wall accounting: machine load 19–49 on 20 cores throughout. Sum of completed
training+evals: S1@4000 397 s, S0@4000 322 s, S2@1000 142 s, S3@1000 127 s,
S1@1000 578 s, S0@1000 194 s (= 1760 s ≈ 29 min), plus a killed 400-step
attempt (~16 min wall, S1 seed 0 only) and smokes/benchmarks (~10 min).
Total task wall ~69 min from first command to this report.

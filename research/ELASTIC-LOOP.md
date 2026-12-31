# Elastic looped interpreter: does tape-on-loop beat loop alone and depth?

Prototype: `tools/elastic_loop_proto.py` (CPU only, no src edits, no commit).
Harness reused from `tools/step_jepa_proto.py` + `tools/loop_inject_proto.py`
(chained arithmetic in Z_64, train depths 1-3, test 2/3/6/8, pre-norm ALiBi
block d=160, data stream `Random(seed*1000003+step)`, batch 64, lr 3e-3 cosine
to 0.1x, eval n=500 on `Random(777000+depth)`). Tape form from
`tools/loops_beat_depth_proto.py` L2; content-tape masking idea from
`tools/tape_reverse_proto.py`.

## Arms (x = token embedding, P = passes)

- **E0** loop-only DEQ-ish, shared block, no post-LN, input injection,
  per-token sigmoid damping gate:
  `h_0=0; raw_p=Block(h_{p-1}+x); g_p=clamp(sigmoid(W_p h_{p-1}+b_p),0.05,1)`
  (per token `[B,S,1]`, zero-init so g=0.5 at init), `h_p=h_{p-1}+g_p*(raw_p-h_{p-1})`.
  Gate table 16, index clamped to 15 for p>=16 so test passes 17-32 reuse the
  last trained gate. Note: `step_jepa_proto` docstring specifies this sigmoid
  form; its code (`tools/step_jepa_proto.py:164`) clamps the raw linear
  (zero-init => 0.05, zero clamp gradient). This proto uses the sigmoid form.
- **E1** E0 + tape-coupled passes (shared content tape, cell = pass):
  after damping, `c_p = W_w pool(h_p)` (d->64, masked mean over real tokens)
  is written to cell p. At pass p>=1 the candidate `raw_p` first reads all
  strictly previous cells by cosine content attention (tau=0.1, as L2):
  `q=W_q pool(raw_p); alpha=softmax(cos(q,c_j)/tau); r=sum alpha_j c_j;
  target_p = raw_p + W_o r` with `W_o` 64->d zero-init (broadcast over
  tokens); then the same damping gate applies. Pass 0: no read. Tape has no
  per-cell parameters, so cells 16-31 at test (P=32) are the same shared
  projections extrapolating. At init E1 == E0 exactly (verified: max logit
  diff 0.0 at seed 0 init).
- **DEEP8** reference: 8 distinct blocks, same shell minus gate/tape:
  `h_l=Block_l(h_{l-1}+x)`, no post-LN, per-layer CE, fixed 8 applications.
  Equal applications to E* at P=8; cannot do more passes at test.

Training (elastic arms): P sampled per step, whole-batch locked, log-uniform
`P=clamp(round(exp(U(0,ln16))),1,16)` from `Random(seed*999983+step)`
(mean 5.2, median 4 over 2000 draws), identical sequence for E0/E1 per seed.
Loss = mean CE over passes 1..P (anytime supervision). DEEP8 fixed P=8.

Eval: accuracy depths {2,3,6,8} x passes {8,16,32} in one 32-pass forward
(DEEP8: P=8 only); state norm by pass (pooled masked-mean norm, depth 3);
two-input distance at P=32 (two independent depth-3 batches, row-paired
pooled final states); passes-to-converge per task depth (first p with
mean-over-real-tokens `||h_p-h_{p-1}||_2 < 1e-3`, censored at Pmax+1).

## Gates (depth 6)

1. E1 > E0 by >=10pts at P=16 AND E1(P16) >= DEEP8(P8) -> tape adds beyond loop.
2. E1 acc(P32) > acc(P8) by >=5pts -> elastic test-time scaling (depth cannot).

## Results (seed 0 only, 500 steps, eval n=250, probes n=128)

Deviations from plan, all forced by box contention (load average ~50 on
20 cores from other sessions; background slots full): planned 4000 steps x
seeds 0,1. A 4000-step run was killed after E0 passed step 1000 with no
step-2000 print after 21 min; a 2000-step run was killed at E0 step ~500
(~1.8 s/step observed vs 0.18 s/step uncontended in a 200-step timing).
The completed run is therefore seed 0, 500 steps, eval-n 250, valid as a
regime probe only: final losses E0 3.67 / E1 3.59 / DEEP8 2.92 (init 4.71)
show all arms far undertrained, and depth-2 accuracy is near chance
(proto token arm at 4000 steps fixed-6: d2 0.381). Accuracy SE at n=250
is ~1-3 pts, so sub-3pt differences below are noise-level.

Params: E0 335,120; E1 366,128 (+31,008 tape); DEEP8 2,493,024.

Accuracy by depth x passes (seed 0):

| arm | d2 P8 | d2 P16 | d2 P32 | d3 P8 | d3 P16 | d3 P32 | d6 P8 | d6 P16 | d6 P32 | d8 P8 | d8 P16 | d8 P32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E0 | .048 | .048 | .060 | .020 | .020 | .020 | .024 | .028 | .028 | .028 | .040 | .040 |
| E1 | .064 | .036 | .028 | .032 | .020 | .020 | .032 | .016 | .000 | .016 | .012 | .036 |
| DEEP8 | .108 | - | - | .064 | - | - | .036 | - | - | .028 | - | - |

Chance is 1/64 = .016. Every depth-6 cell is at chance.

Probes (seed 0):
- State norm by pass (pooled, depth 3): E0 6.1 @1 -> 35.6 @8 -> 55.8 @16 ->
  123.5 @32; E1 7.0 -> 17.7 -> 35.1 -> 107.3; DEEP8 8.2 @1 -> 35.0 @8.
  Both elastic arms grow roughly linearly in passes (residual accumulation,
  no post-LN): no contraction either way.
- Two-input distance at P=32 (depth 3, pooled): E0 124.2, E1 104.8
  (DEEP8 at 8 layers: 36.7). Distance is at the state-norm scale, i.e.
  inputs stay fully distinguishable; the failure mode here is growth,
  not the input-independent fixed point.
- Passes-to-converge (first p with mean-token ||dh||_2 < 1e-3): median
  censored at 33 for E0 and E1 at every task depth, fraction converged
  0.0; DEEP8 censored at 9, fraction 0.0. Nothing converges by the
  DEQ criterion in any arm at this step count.

## Verdict per gate (seed 0, 500 steps, eval n=250)

- Gate 1 (tape adds beyond loop + beats depth at depth 6): FAIL.
  E1 - E0 at d6 P16 = .016 - .028 = -1.2 pts (bar: +10). E1(P16) .016 vs
  DEEP8 .036 (bar: >=). Tape coupling adds nothing measurable beyond the
  loop at this regime; if anything E1 decays with passes at d2/d6 while
  E0 is flat.
- Gate 2 (elastic test-time scaling, d6 P32 > P8 by >=5pts): FAIL.
  E1: .000 - .032 = -3.2 pts. E0 (for reference): +.4 pts. No test-time
  scaling demonstrated.
- Both arms fail depth 6 (chance), so per instructions: stop here.
  Caveat: this is an undertrained-regime verdict (500 steps, sampled-pass
  anytime loss dilutes per-pass supervision; DEEP8 got fixed-8 supervision
  every step and still only reached d6 .036 / loss 2.92). It does not kill
  the combo; it shows the combo does not emerge early and the no-post-LN
  residual loop grows instead of contracting. A serious rerun needs the
  full 4000 steps on an uncontended box (uncontended timing measured:
  ~10-17 min/arm-seed) and, per loop_inject iteration-2 lesson, a
  fixed-pass warmup or higher sampled-pass floor if anytime loss starves
  late passes.

## Commands / wall

Completed run (22 min wall under contention; per-arm JSON seconds
E0 733s / E1 334s / DEEP8 250s include eval+probes):

  CUDA_VISIBLE_DEVICES= .venv/bin/python tools/elastic_loop_proto.py \
    --steps 500 --seeds 0 --arms E0,E1,DEEP8 --batch 64 --eval-n 250 \
    --threads 4 --out research/elastic-loop-results-seed0.json

Planned full run (not completed): same command with --steps 4000
--seeds 0,1 --eval-n 500. Raw JSON: research/elastic-loop-results-seed0.json;
log: research/elastic-loop-seed0.log. No commit, no src edits (new files:
tools/elastic_loop_proto.py, this report, the two research artifacts).

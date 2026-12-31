# Adaptive loops prototype: model-decided per-token passes

Status: completed salvage run (300 steps, seed 0) under heavy machine
contention; see "Protocol deviations" for why this is not the full
4000-step x 2-seed protocol. Results JSON: `/tmp/opencode/adaptive_loop.json`
(run-local), log `/tmp/opencode/adaptive_loop.log`.

## Question

Loops spend the same passes on every example. Does a loop that allocates
passes per example (router reads the hidden state and decides when to stop)
beat the fixed-pass frontier at matched mean passes, and does its spend grow
with task difficulty? MoR (Mixture-of-Recursions) is the one equal-FLOP loss
win in the loop literature survey; this tests the allocation idea on the
synthetic chained-arithmetic harness where difficulty (chain depth) is known.

Past failures this design avoids (measured in this project):

- Learned self-hyperparameters collapsed their freedom to the floor (the model
  turned off its own auxiliary loss). Here the compute price lambda is a FIXED
  external constant in the loss, never a parameter; the router is trained
  against it but cannot zero it out.
- Learned over-relaxation omega strengthened the invariant mode, no gain.
  This prototype has no omega.

## Base form and harness

Reused from `tools/loop_inject_proto.py` and `tools/loops_eq_depth_proto.py`
(`train/tools/` in this worktree): the B-none base form = residual block +
input injection + no post-LN, `h0=0; h <- Block(h+x)`, pre-norm causal block
with ALiBi, d=160, heads=4. Values in Z_64; chains of add/sub (1..15) and mul
(2..5) mod 64; exact final-value accuracy.

Training depths 1..3 mixed per row (depth-1 easy examples included so there is
something to allocate), test depths 2/3/6/8, n=500/depth, eval sets
Random(777000+depth) as in the protos. Identical data stream
Random(seed*1000003+step) across arms; backbone init identical per seed across
arms (router created last, zero-init). Batch 64, lr 3e-3 AdamW wd=0 clip 1.0,
cosine to 0.1x. MAX_PASSES=8.

## Router form (exact)

Hazard/ACT halting, read at the ANS token (the sole supervised decision token;
chain depth is a per-example property, and ANS is last so its exit cannot
change any other token's state, which makes eval exits exact):

- `p_t = sigmoid(router(h_t[ANS]))`, router = Linear(d,1) on the hidden state,
  zero-init (p_t=0.5 at init), t=1..8.
- `alive_1 = 1`, `alive_t = prod_{s<t}(1-p_s)`.
- Exit weights `w_t = alive_t * p_t` for t<8, `w_8 = alive_8`; sum w = 1.
- Training loss per example: `L = sum_t w_t * CE_t + lambda * E_passes`,
  `E_passes = sum_t alive_t` (= sum_t t*w_t). lambda FIXED external.
  Scale: CE starts at ln64 = 4.16; one extra pass is priced at lambda=0.02
  nats, below early per-pass CE gaps and above the late gaps on solved
  depth<=3 chains, so the router continues only while a pass still buys CE.
- Eval: exit at the first t with `p_t >= threshold` (primary 0.5), else 8.
  Thresholds {0.3,0.5,0.7,0.9,0.99} give extra frontier points from one model.
- Training computes all 8 passes (the weighted loss is the differentiable
  surrogate); FLOPs proxy = mean passes * params, not wall time.

## Arms

1. FIXED-8: B-none, train fixed 8 passes, per-pass CE; eval at pass 8 and the
   full pass curve 1..8 (the fixed frontier).
2. ADAPT: same backbone + router above, lambda=0.02 primary.
3. ORACLE: FIXED-8 model evaluated with exit at pass = true chain depth
   (min(depth,8); test depths <=8 so a cap of 16 never binds). No extra
   training; bounds allocation headroom.

## Gates (pre-registered)

- ADAPT frontier dominates FIXED at matched mean passes on depth 6 by >=5 pts
  => adaptive allocation is real.
- ADAPT mean passes flat vs task depth (Pearson r ~ 0) => router learned
  nothing; verdict negative with that number.
- Collapse checks: fraction exiting at pass 1 (fail if >90% without accuracy
  holding); exit-vs-oracle exact-match rate and MAE.

## Protocol deviations (honest log)

- Machine load was ~33-53 on 20 cores for the whole session (many sibling
  proto jobs). Attempt log: (1) full protocol 4000 steps x seeds 0,1 x
  {FIXED + lambda=0.02}, threads=4: <1000 steps in 16 min at load ~50, killed;
  (2) 2000 steps x seeds 0,1, threads=4: <1000 steps in 10 min, killed;
  (3) 1200 steps seed 0, threads=4: 250 steps in 10 min (~2.4 s/step), killed;
  (4) final salvaged run below: 300 steps, seed 0, threads=2, complete cosine
  schedule at that horizon (same for both arms). The lambda sweep
  {0.01,0.03} was dropped in favour of the primary lambda=0.02 plus the
  eval-threshold frontier. Results below are therefore single-seed and
  short-horizon; accuracies are not comparable to 4000-step proto numbers,
  only within this run, and depth-6 accuracy is expected near the floor
  (proto reference: 0.033 at 4000 steps for the older token arm).

## Results

Exact command (completed run):

```
cd train && CUDA_VISIBLE_DEVICES= .venv/bin/python tools/adaptive_loop_proto.py \
  --steps 300 --seeds 0 --batch 64 --lams 0.02 --eval-n 500 --threads 2 \
  --out /tmp/opencode/adaptive_loop.json
```

Completed-run wall 518.4 s (FIXED-8 283.2 s, ADAPT 235.2 s, incl. evals);
including killed attempts and timing probes, total session wall ~51 min.
Params: FIXED 332,544; ADAPT 332,705 (router +161). Chance accuracy = 1/64 =
0.016. This short horizon is near the floor (proto token arm reaches d6=0.033;
that was its 4000-step number), so treat deltas <~2 pts as noise (SE at
acc~0.03, n=500 is ~0.8 pt per arm).

Frontier (seed 0; FLOPs proxy = mean passes x params):

| arm | operating point | mean passes (overall / @depth6) | acc@2 | acc@3 | acc@6 | acc@8 | FLOPs proxy |
|---|---|---|---|---|---|---|---|
| FIXED-8 | pass 1 | 1.0 / 1.0 | .028 | .026 | .026 | .028 | 0.33M |
| FIXED-8 | pass 2 | 2.0 / 2.0 | .038 | .012 | .020 | .020 | 0.67M |
| FIXED-8 | pass 3 | 3.0 / 3.0 | .050 | .022 | .030 | .028 | 1.00M |
| FIXED-8 | pass 4 | 4.0 / 4.0 | .044 | .024 | .024 | .016 | 1.33M |
| FIXED-8 | pass 6 | 6.0 / 6.0 | .048 | .024 | .024 | .020 | 2.00M |
| FIXED-8 | pass 8 | 8.0 / 8.0 | .048 | .038 | .030 | .024 | 2.66M |
| ADAPT lam=.02 | thr 0.5 (primary) | 1.0 / 1.0 | .030 | .012 | .034 | .034 | 0.33M |
| ADAPT lam=.02 | thr 0.99 | 1.89 / 1.97 | .036 | .024 | .024 | .016 | 0.63M |
| ORACLE (FIXED-8 model) | exit at pass=depth | 4.75 / 6.0 | .038 | .036 | .024 | .024 | 1.58M |

FIXED full curve @depth6 (passes 1..8): .026 .020 .030 .024 .026 .024 .030 .030
— flat within noise at this horizon. ORACLE does not beat pass 8 anywhere
(.038/.036/.024/.024 vs .048/.038/.030/.024): at 300 steps there is no
allocation headroom to capture because later passes have learned almost
nothing yet.

ADAPT router behaviour (primary threshold 0.5):

- Exit histogram overall (n=2000): [2000, 0, 0, 0, 0, 0, 0, 0] — 100% exit at
  pass 1. Training E_passes (last 100 steps) = 1.02: the router saturated
  p_1 ~ 1 during training.
- Mean passes per test depth: 1.0 / 1.0 / 1.0 / 1.0 (depths 2/3/6/8) — flat.
- Passes-vs-depth Pearson r = 0.0 (zero variance at thr 0.5; thr 0.9 r=-0.016).
  At the forced thr 0.99, mean passes are 1.77/1.84/1.97/1.99 (r=0.27), but
  that is a threshold artifact on near-saturated p~0.98-0.99 and accuracy
  drops (@6 .024, @8 .016).
- Exit vs oracle depth: exact-match 0.0%, MAE 3.75 passes.
- Mechanism: at this horizon per-pass CE gaps on a barely-trained backbone
  are smaller than lambda=0.02 nats/pass, so exiting at pass 1 is loss-optimal
  and the weighted CE then trains ADAPT effectively as a 1-pass model
  (alive_2 ~ 0 kills CE weight for passes 2..8) — its accuracies match
  FIXED pass-1, as expected. The lambda scale argument assumed trained
  per-pass CE gaps (4000-step regime); it does not hold at 300 steps.

## Verdict per gate

1. Frontier dominance (>=5 pts @depth6 at matched mean passes): NOT SHOWN.
   ADAPT thr0.5 @depth6 = .034 at mean passes 1.0 vs FIXED@1 = .026: +0.8 pt,
   within noise and far under the 5-pt gate. At thr0.99 (mean passes @6 ~2):
   .024 vs FIXED@2 .020: +0.4 pt. ORACLE also shows no headroom at this
   horizon, so the gate is inconclusive for the full 4000-step regime rather
   than a clean refutation of adaptivity.
2. Flat passes vs depth: TRIGGERED at this horizon. r = 0.0, mean passes
   1.0 at every depth at the primary threshold — the router learned no
   allocation (it learned to stop immediately).
3. Collapse checks: FAILED. Fraction exit@1 = 100% (>90%) without accuracy
   holding (@2 .030 vs FIXED-8 .048; @3 .012 vs .038); exit=oracle 0%,
   MAE 3.75.

Next step when the machine is free: rerun the script as-is at --steps 4000
--seeds 0,1 --lams 0.01,0.02,0.03 (the CLI already supports it; threads=2 was
faster than 4 under load). If collapse persists at full horizon, the fix to
test is decoupling: uniform per-pass CE for the backbone (as FIXED) with the
router trained only by the ponder term + exited-pass CE, or lambda=0.005.

# LOOPS-EQ-DEPTH: can a weight-tied looped block match distinct layers at equal block applications?

Prototype: `tools/loops_eq_depth_proto.py` (new; CPU only, threads=4, no
production code touched, no commit). Task harness copied from
`tools/step_jepa_proto.py`: chained arithmetic in Z_64 (add/sub by 1..15,
multiply by 2..5 mod 64), exact final-value accuracy, chance = 1/64 = 0.0156.

## Why this run exists (flaws fixed vs old comparisons)

- Old "real depth beats virtual by 0.096 BPB" was invalid: the virtual arm had
  `loop_loss_weight=0`, so only the final pass trained. Here every LOOP arm is
  trained with per-pass CE at every exit (mean over passes, as in
  `step_jepa_proto.py:252`).
- Old proto token arm (shared block x6, d2 .381) had no injection/no-norm
  ablation. Here LOOP-B is the iter3 winner form and LOOP-PURE(-GATE) isolate
  the skip-free form, against DEEP and a matched-params DEEP-WIDE.

## Arms (exact forms; x = token embedding, B = block applications)

Applications are FIXED per budget in training (no randomized pass depth; that
is the parallel depth-sampling agent's job). Test uses the same B.

| arm | form |
|---|---|
| DEEP | B distinct residual blocks, standard pre-LN residual stack, CE final exit only |
| DEEP-WIDE | matched-params DEEP: B distinct blocks at shrunk width (B=8: d=56, heads 4, d_ff=4d) so total params ~ LOOP arms |
| LOOP-B | 1 shared residual block xB; h0=0; h <- Block(h + x + e_p), e_p zero-init pass embedding; NO post-LN; per-pass CE |
| LOOP-PURE | 1 shared skip-free block xB (no residual adds inside); h0=x; h <- BlockPure(h + x); NO post-LN; per-pass CE |
| LOOP-PURE-GATE | LOOP-PURE + proto per-token gate blend: first pass ungated, then g = clamp(W_p h + b_p, 0.05, 1.0) per token [B,S,1], zero-init, h = h + g*(inner - h), inner = BlockPure(h+x); per-pass CE |

Copied forms (origins):

- `gen_batch`/`apply_op`: `tools/step_jepa_proto.py:48-83` (train-depth upper
  bound parameterised; proto hardcodes 1..3).
- `encode_tokens`: `tools/step_jepa_proto.py:132-154`.
- `LoopBlock`: `tools/loop_inject_proto.py:215-251` (itself from
  `step_jepa_proto.py:90-118`); pure branch at `:248-249`.
- LOOP-B iteration: `tools/loop_inject_proto.py:281-283,539-570`
  (`pure=False, h0=0, inject, postnorm="none"`), plus pass embedding from
  `:504-508` (zero-init table; here size = budget, all rows trained).
- LOOP-PURE: `pure, h0=x, inject, postnorm none` config shape
  (`loop_inject_proto.py:349-358`).
- Proto gates: `tools/step_jepa_proto.py:126-129,163-166`, copied exactly.
  NOTE: the proto docstring says "sigmoid" (`:9`) but the code has no sigmoid
  (`:164` is a plain clamp); code was copied, not the docstring. The task
  brief said "sigmoid gate blend (proto form, copy exactly)"; where those two
  conflict, the code wins and the conflict is recorded here.

DEEP has no pass curve (single exit); final accuracy only. LOOP pass curves
are accuracy by pass 1..B on depth-6 tasks. Contraction: two-input distance
at the final pass (two independent depth-6 batches, n=256, row-paired,
mean-pooled over real tokens; `Random(424242+6)` vs `Random(515151+6)`).

## Protocol as run (exact) and deviations

Prescribed design: budgets 8 and 16; train depths 1..3 and regime 1..6;
3 seeds; 4000 steps; batch 64; test depths 2/3/6/8 at n=500.

What actually ran, and why less:

- Machine load was 23-35 on 20 cores during the session (other agents'
  `loop_inject_proto`, `pass_curve`, `infctx_proto`, `loops_beat_depth_proto`
  jobs). Measured pace for DEEP-8 was ~1000 steps in ~9-10 min at peak load;
  a 4000-step x 5-arm x 3-seed x 2-budget x 2-regime matrix does not fit the
  75-minute budget. The first full-protocol chain was killed after DEEP-8
  seed 0 passed step 1000 (loss 4.28 -> 3.11, no JSON written).
- Completed run: budget 8 only, train depths 1..3 only, seed 0 only,
  **1200 steps** (not 4000), batch 64, lr 3e-3 AdamW wd 0 cosine to 0.1x,
  grad clip 1.0, eval n=500/depth on proto eval sets
  (`Random(777000+depth)`), threads=4, data stream
  `Random(seed*1000003+step)` identical across arms. Arm order within the
  seed: deep, loopb, deepwide, looppure, looppuregate (headline pair first).
- Budget 16, train-max-6 regime, and seeds 1-2 did not run. The script takes
  `--budgets/--train-max/--seeds/--steps` flags; rerun commands below fill
  the rest once the machine is free.
- Single-seed noise: at n=500, SE is ~0.8-2.2 pts depending on accuracy, so
  margins under ~2 pts are not decisive.

## Results (budget 8, train depths 1..3, seed 0, 1200 steps, eval n=500)

Params / applications / FLOPs-proxy (proxy = applications x per-block params,
the dominant per-token term):

| arm | params | apps | proxy | d |
|---|---|---|---|---|
| DEEP-8 | 2,493,024 | 8 | 2,469,120 | 160 |
| LOOP-B | 333,824 | 8 | 2,469,120 | 160 |
| LOOP-PURE | 332,544 | 8 | 2,469,120 | 160 |
| LOOP-PURE-GATE | 333,671 | 8 | 2,469,120 | 160 |
| DEEP-WIDE-8 | 313,496 | 8 | 305,088 | 56 |

DEEP-WIDE total params are 6% below LOOP-B (matched approximately, as
designed). Equal applications = equal FLOPs-proxy for DEEP vs LOOP arms.

Exact accuracy by test depth (chance 0.0156):

| arm | d2 | d3 | d6 (unseen) | d8 (unseen) |
|---|---|---|---|---|
| DEEP-8 | .228 | .084 | .030 | .038 |
| LOOP-B | .234 | .094 | .044 | .032 |
| DEEP-WIDE-8 | .334 | .122 | .054 | .032 |
| LOOP-PURE | .040 | .020 | .028 | .018 |
| LOOP-PURE-GATE | .038 | .024 | .034 | .018 |

Train loss at step 1199: DEEP 2.13, LOOP-B 2.08, DEEP-WIDE 1.79,
LOOP-PURE 3.94, LOOP-PURE-GATE 3.79 (PURE arms barely moved from ~4.16 init).

Pass curves on depth-6 tasks (accuracy after pass 1..8; LOOP arms only):

| arm | p1 | p2 | p3 | p4 | p5 | p6 | p7 | p8 |
|---|---|---|---|---|---|---|---|---|
| LOOP-B | .032 | .048 | .034 | .040 | .046 | .042 | .046 | .044 |
| LOOP-PURE | .024 | .030 | .024 | .028 | .028 | .028 | .028 | .028 |
| LOOP-PURE-GATE | .022 | .032 | .030 | .030 | .030 | .032 | .034 | .034 |

No curve climbs toward the task depth and plateaus. LOOP-B is flat within
noise from pass 1 (all values ~2-3x chance); PURE/GATE are flat at chance.
Passes do not behave like layers on these extrapolation tasks. DEEP has no
curve (single exit, final only above).

Two-input contraction distance at final pass, depth 6 (n=256):

| arm | dist_final | state_norm_final | rel_dist_final |
|---|---|---|---|
| LOOP-B | 34.63 | 39.33 | 0.880 |
| LOOP-PURE | 4.88 | 3.32 | 1.471 |
| LOOP-PURE-GATE | 25.55 | 60.61 | 0.422 |

LOOP-B distance grows every pass (8.4 -> 34.6) with growing state norm (no
post-LN; same signature as iter3). LOOP-PURE distance oscillates by pass
(57.5, 3.3, 56.5, 6.7, 56.3, 4.9, 55.4, 4.9): the two pooled trajectories
swing apart/together by pass parity, so the final-pass value depends on
where the oscillation is cut. LOOP-PURE-GATE decays slowly (29.1 -> 25.6)
at large norm. None of the loop arms contracts to an input-independent
point; distance is not the pure arms' problem here (accuracy is).

## Verdict per gate

- **loops=depth (equal applications):** best LOOP arm is LOOP-B. At test
  depth 6: .044 vs DEEP .030 (+1.4 pts for LOOP). At depth 8: .032 vs .038
  (-0.6 pts). Both within 5 pts, so the numeric gate passes. Substance:
  both arms are at/near chance on unseen depths (train 1..3, test 6/8), so
  this is a vacuous pass at d6/d8, not evidence that loops=depth generalizes.
  On seen depths the tie is real: LOOP-B matches DEEP-8 at d2 (+0.6 pt) and
  d3 (+1.0 pt) with 7.5x fewer params. The old "real depth beats virtual by
  9.6 pts" margin does not survive correct per-pass training on this task at
  budget 8; the margin is ~0, in either direction, within single-seed noise.
  Claim status: **eligible only in the narrow seen-depth sense; not
  established for depth generalization.**
- **loops=depth (equal params):** LOOP >= DEEP-WIDE fails. LOOP-B vs
  DEEP-WIDE: d2 .234 vs .334 (-10.0 pts), d3 .094 vs .122 (-2.8), d6 .044 vs
  .054 (-1.0), d8 .032 vs .032 (tie). DEEP-WIDE also uses ~8x less
  FLOPs-proxy. **Stronger claim not eligible.** At matched params, distinct
  narrow layers beat the looped wide block in this run.
- **DEEP wins both by >10 pts?** No. At d6/d8 all margins are within 1.4 pts.
  The only >10 pt margin is DEEP-WIDE over LOOP-B at seen depth d2.

Arm-level findings independent of the gates:

- LOOP-B (residual + injection + no post-LN + pass embedding + per-pass CE)
  is the only loop form that learns. With the per-pass CE fix it ties DEEP-8
  at equal applications on seen depths. This confirms the iter3 winner form
  and removes the old invalid-comparison artifact.
- LOOP-PURE and LOOP-PURE-GATE are at chance on every depth, seen and unseen,
  despite per-pass CE, injection, no post-LN, and the exact proto gates.
  Skip-free looping remains unfixed; the proto gate blend does not rescue
  the pure form (gate vs no-gate: d2 .038 vs .040). This matches iter3/iter4
  conclusions in `LOOP-INJECT.md` and is now confirmed at budget 8 with
  per-pass supervision on all exits.
- Depth generalization (train 1..3 -> test 6/8) fails for every arm,
  including DEEP. Nothing in this run speaks to the train 1..6 regime or to
  budget 16; the loops=depth question at operating depth is still open.

## Exact commands and wall

Smoke (30 steps, budget 16, train-max 6, all arms; verified forms/timing):
`CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 timeout 600 .venv/bin/python tools/loops_eq_depth_proto.py --steps 30 --seeds 0 --batch 64 --budgets 16 --train-max 6 --arms deep,deepwide,loopb,looppure,looppuregate --threads 4 --out /tmp/opencode/loops_eq/smoke.json` (88 s).

Completed run (this report):
`CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python tools/loops_eq_depth_proto.py --steps 1200 --seeds 0 --batch 64 --lr 3e-3 --eval-n 500 --budgets 8 --train-max 3 --arms deep,loopb,deepwide,looppure,looppuregate --threads 4 --out /tmp/opencode/loops_eq/r3_b8_s0_1200.json`
Wall 2471 s for the run (per-arm: deep 686.6 s, loopb 292.9 s, deepwide
163.6 s, looppure 459.7 s, looppuregate 864.0 s; times include eval).
Session total including smoke test and the killed 4000-step first attempt:
~55 min, within the 75-minute budget. Results JSON:
`/tmp/opencode/loops_eq/r3_b8_s0_1200.json` (outside the repo by design).

To complete the prescribed design when the machine is free (4000 steps,
seeds 0,1,2, budgets 8/16, both regimes):

```
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/loops_eq_depth_proto.py --steps 4000 --seeds 0,1,2 --batch 64 --lr 3e-3 --eval-n 500 --budgets 8 --train-max 3 --threads 4 --out /tmp/opencode/loops_eq/r3_b8.json
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/loops_eq_depth_proto.py --steps 4000 --seeds 0,1,2 --batch 64 --lr 3e-3 --eval-n 500 --budgets 16 --train-max 3 --threads 4 --out /tmp/opencode/loops_eq/r3_b16.json
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/loops_eq_depth_proto.py --steps 4000 --seeds 0,1,2 --batch 64 --lr 3e-3 --eval-n 500 --budgets 8 --train-max 6 --threads 4 --out /tmp/opencode/loops_eq/r6_b8.json
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/loops_eq_depth_proto.py --steps 4000 --seeds 0,1,2 --batch 64 --lr 3e-3 --eval-n 500 --budgets 16 --train-max 6 --threads 4 --out /tmp/opencode/loops_eq/r6_b16.json
```

## Limitations

- One seed, 1200 steps, budget 8, train depths 1..3 only. Margins under
  ~2 pts are within single-seed/eval noise; the headline tie (LOOP-B vs
  DEEP-8) and the d6/d8 near-chance levels need the 4000-step, 3-seed rerun
  before any claim ships.
- Test depths 6/8 are extrapolation in this regime for every arm, so the
  verdict gates at d6/d8 measure generalization failure shared by DEEP and
  LOOP, not loop-vs-deep capacity. The train-max-6 regime is the cleaner
  d6 test and did not run.
- DEEP-WIDE width (d=56 at B=8) was chosen by hand to land within 6% of
  LOOP-B params; exact params are in the table above.
- LOOP-PURE contraction final value is phase-sensitive (oscillation by
  pass); do not quote 4.88 without the by-pass series in the JSON.

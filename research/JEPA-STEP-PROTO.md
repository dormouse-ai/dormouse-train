# StepJEPA vs token-loop: depth generalisation synthetic (CPU prototype)

Verdict: **positive on this synthetic, with two confounds named below.** Step-JEPA
rolls a learned one-step transition to unseen depths (train depth ≤3, test depth 6/8:
0.852 / 0.667 exact) while the token-loop arm reaches 0.033 / 0.027. That clears the
≥10-point bar by a wide margin. But the token arm also underfits the seen depths, and
the JEPA arm receives per-step value labels the token arm does not, so this proves the
StepJEPA-as-specified recipe on this task, not latents-vs-tokens in isolation.

No production code changed. No GPU used (`CUDA_VISIBLE_DEVICES=` on every run).
Nothing committed. The continuation run under `runs/` was not touched.

## 1. Found-code inventory (Step 1)

Searched `app/` branches + worktrees, `train/` branches, worktrees, and code at
`/home/sehaxe/dormouse2/{app,core,train}`.

| Location | What it is | Complete? | StepJEPA-usable? |
|---|---|---|---|
| `app` branch `aux/jepa` @ `1c58e6d` (no worktree checked out) | ER-JEPA: paired-view alignment + episodic replay memory, `src/dormouse/train/jepa.py` (590 lines) + `tests/test_jepa.py` (564 lines) | Yes for its own design: pair reader, reservoir store, cosine/L2 loss with stop-gradient target, loss dropout, `JepaAux`/`JepaConfig` wiring | **No.** It aligns two views of one text window. No step encoder, no K-slot latents, no next-step predictor rollout, no halting. Its predictor is one linear map on a pooled embedding. Block-causal mask explicitly not implemented (commit body). |
| `app` branch `iq/iq-jepa` @ `1e0a87d` | Name only. `git diff origin/master...iq/iq-jepa` = custom-ops commits (`5aa9912`, `1e0a87d`), zero JEPA files | N/A | No |
| `train/research/jepa/REPORT.md` | Research survey, verdict "defer" for JEPA in the 2B-token text run; notes StepJEPA is latent reasoning, not pretraining | N/A (report) | No code |
| `train/src/dormouse_train/model/loops.py`, `passes.py` | The production token loop: middle window repeated, per-token write gates `h = h + beta·(window(h) − h)`, per-pass loss options, halt head trained on per-pass loss saved | Yes (production) | This is arm A's template, not JEPA |
| `train/tools/depth_reason.py` | Depth/length-generalisation probes on copy/reverse/add/sort/brackets/palindrome with `DormouseModel` | Yes | Length gen, not chained-step composition; not reused |

Last test evidence for `aux/jepa` is in its commit body only (not re-run here):
"300 CPU steps, 16 slots: pairs the stream stopped showing decode at 0.375 without
replay and 0.641 with it", plus two defects found and pinned as tests (stop-gradient
through a slice readout; NaN from mean-pool cancellation).

Because the only real JEPA implementation is a different mechanism (paired-view
alignment) and the charge said to work in `train/`, I did not check out or modify
`aux/jepa`. Per the fallback rule in the charge, the prototype below is a new
standalone tool file reusing the two ideas that do transfer: stop-gradient targets
(`aux/jepa` `jepa_loss`) and the gate-blended residual loop form (`loops.py:7-8`).

## 2. Method implemented

File: `tools/step_jepa_proto.py` (standalone, torch + stdlib only, CPU-hardcoded).

Task: chained arithmetic in Z_64. Start value `v0`, then `v ← v+arg`, `v×arg`
(arg 2..5), or `v−arg` (mod 64), arg 1..15. Train depths 1..3, test depths 2, 3
(seen) and 6, 8 (unseen). Metric: exact final value. Chance = 1/64 ≈ 0.016.
One-step transition table is finite (64 values × 34 op/arg combos), so reuse of a
memorised one-step function is exactly what depth generalisation means here.

Arm A, token-loop (333,349 params): `[BOS, v0, op, arg, …, ANS]`, one shared
causal block (ALiBi bias, no learned absolute positions) run 6 passes (1 plain +
5 gate-blended, `clamp(sigmoid(W_p h), 0.05, 1)`), per-pass CE on the final value
at ANS, fixed passes at train and test.

Arm B, step-JEPA (301,473 params): step encoder `v_t → K=2 slots × 64-dim`;
predictor conditioned on `(op, arg)` with M=2 shared draft-block passes and a
residual-delta output; losses = slot-wise MSE to stop-gradient targets
(teacher-forced one-step + free rollout) + **VICReg** variance/covariance
anti-collapse on predicted latents + decoder CE grounding on encoder latents and
on rolled-out latents (every intermediate `v_t` labelled) + halt probe.
Inference rolls the predictor for as many steps as the op list has (supervised
step count). The halt probe failed (see §4).

Identical protocol both arms: 4000 AdamW steps (lr 3e-3, cosine to 10%),
batch 64, same data stream per seed/step (`Random(seed·1_000_003 + step)`, so both
arms see the same chains in the same order), 3 model seeds, n=500 fixed eval sets
per depth (same sets for every arm/seed).

## 3. Commands

```
cd /home/sehaxe/dormouse2/train
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/step_jepa_proto.py --steps 300 --seeds 0   # pilot (crashed on 2 bugs, fixed)
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/step_jepa_proto.py --steps 1500 --seeds 0 --eval-n 200  # pilot
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/step_jepa_proto.py --steps 4000 --seeds 0,1,2 --eval-n 500 --out research/jepa-step-results.json  # decisive run
```

Decisive run wall time: token ≈191 s/seed, JEPA ≈87 s/seed, ≈14 min total on CPU
(10 threads). Raw results: `research/jepa-step-results.json`.

## 4. Results (4000 steps, 3 seeds, n=500/depth)

| Arm | depth 2 | depth 3 (seen) | depth 6 | depth 8 |
|---|---|---|---|---|
| Token-loop | 0.381 (0.304–0.464) | 0.146 (0.128–0.170) | 0.033 (0.018–0.048) | 0.027 (0.020–0.030) |
| Step-JEPA | 1.000 | 1.000 | 0.852 (0.838–0.870) | 0.667 (0.622–0.700) |

Means over 3 seeds; ranges in parentheses. Chance 0.016.

Latent / causality checks (JEPA arm):

- Latent std across batch: encoder ≈0.20 at every depth; rollout 0.36 (d2) →
  0.44 (d3) → 0.55 (d6) → 0.60 (d8). Not collapsed (≈0 would fail), but the
  VICReg variance hinge sat at ≈0.62 (std < 1 target never met), so the decoder
  grounding, not VICReg hitting its target, is the plausible anti-collapse force.
  No ablation separating the two was run.
- Shuffle test: permuting the initial latent across examples before rollout drops
  accuracy to 0.028 at depth 3 and ≈0.10 at depth 8 (all seeds). Latents are
  causal, not decorative. Depth-8 residual is collisions: multiply-by-even steps
  are many-to-one mod 64, so different starts often converge to the same final.
- Halt probe: **failed**. Accuracy 0.750 at depth 3 and 0.889 at depth 8 for every
  seed, which is exactly the always-negative majority rate. Cause is structural:
  `is_last` is not a function of `v_t` alone (termination is the op list ending,
  exogenous to the step latent). Rollout therefore used the supervised step count,
  as specified; learned halting from the latent alone is untested by this design
  and would need a state carrying progress/remaining budget.

Pilot note (not the decisive protocol): at 1500 steps, JEPA seed 0 reached 0.94 at
depth 8; at 4000 steps the same seed is 0.68 (encoder latent std 0.36 → 0.20,
rollout MSE plateau ≈0.05, train decode CE → 0). Longer training sharpened codes
and made rollout errors costlier. One fix iteration was allowed; this is not a bug
with a known fix, so it is reported, not tuned away.

## 5. Confounds (why this is "positive here", not a mechanism proof)

1. Supervision asymmetry, by design of the two recipes: JEPA gets every
   intermediate `v_t` as a decoder label; the token arm gets only the final value
   (per pass). Part of the gap may be intermediates, not latents.
2. The token arm underfits seen depths at the identical step budget (0.38/0.15),
   so the >10-point deeper-depth gap is not isolated from baseline fitting. The
   cleaner evidence is within-arm: JEPA trained only to depth 3 keeps 0.85/0.67
   at depths 6/8 (error compounding with rollout length, as expected).
3. Mod-64 one-step transitions are a finite memorisable table; open-ended
   arithmetic (carries, unseen operands) may not transfer the same way.

## 6. What production integration would require

- A definition of "step" for real streams (SFT turn? reasoning span? tool call?)
  and step segmentation in the data pipeline; JEPA-on-text has no natural steps.
- Step encoder over step text (the `aux/jepa` last-position readout is the
  reusable piece), K-slot latent head, predictor with teacher-forced + free-rollout
  training and drift control (the depth-8 decay above is the thing to beat).
- Decoder grounding head plus collapse monitors as gates: latent batch std,
  shuffle-causality test, seen-vs-unseen depth exact-match, VICReg/SIGReg weight
  ablation (missing here).
- A halting/progress state (step counter + remaining budget); a latent-only probe
  cannot represent exogenous termination, as shown above.
- Cost accounting: predictor draft passes × rollout length per example, on top of
  the token forward; and a decision on where rollout replaces the fixed-point loop
  (reasoning spans only, most likely) rather than replacing pretraining loss.

Files: `tools/step_jepa_proto.py`, this report, `research/jepa-step-results.json`.

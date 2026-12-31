# StepJEPA integration: default-off auxiliary objective + 800-step GPU A/B

Verdict: **inconclusive, and no evidence of benefit.** Control and JEPA arms both
resolve 0/3 greedy tasks, the JEPA arm emits fewer valid calls (1 vs 2), and its
held-out endpoint is worse (1.3207 vs 1.2898). Per the pre-declared rule, equal
zeros claim nothing. `step_jepa_weight` stays 0.0 in every shipped config; nothing
was promoted. Nothing committed.

## 1. What was built

New config key `model.step_jepa_weight` (default 0.0, `config.py:365`). At 0 the
head is not built, the loss path is untouched, and no counter is enabled. When > 0:

- **Segmentation.** Each row is segmented by the runs of the SFT supervision mask.
  That mask is built from `<|assistant|>` … `<|end|>` spans (`data/sft.py`), so a
  segment is one assistant turn, in agentic data usually one tool call. Verified
  against `tokenizer32k_special.json`: `<|assistant|>` = id 32769 and `<|end|>` =
  id 32770 are special ids, but `<tool_call>` encodes as 6 ordinary BPE tokens
  (`< t ool _c all >`), so per-call segmentation inside a turn has no id to find.
  Turn-level it is; the limitation is stated in `step_jepa.py:19-26`.
- **Step pooling.** Mean-pool the backbone hidden states (pre-head) per segment →
  K=2 slots × 64 dims via a linear map + learned slot bias + LayerNorm
  (`step_jepa.py:74-77`). Mean-pool + linear per slot was the sanctioned
  simplification.
- **Predictor.** Residual MLP, zero-initialised output, predicts next segment's
  slots from the previous segment's (`step_jepa.py:79-82`). Loss = slot MSE to a
  stop-gradient target + VICReg variance/covariance on the predictions
  (`step_jepa.py:43-50,107-118`), patterns from `tools/step_jepa_proto.py`.
- **Counters/journal.** `step_jepa_loss` counted by scored pairs and enabled as a
  required counter in `wiring.py:135-140`; journal start record carries the real
  weight (`trainer.py:427-428`) and each step record carries loss/pairs
  (`trainer.py:696-701`). Refused loudly with `patch_size > 1` or `sleep_chunks > 1`
  (`config_validate.py:1014-1028`, `model.py:352-368`).
- **Out of scope, as charged:** halting head, step decoder, free-rollout training,
  conditioning segment (the tool result between turns is not encoded).

Files (JEPA-attributable lines only; other pre-existing edits in these files are
not mine and untouched):

| File | Lines |
|---|---|
| `src/dormouse_train/model/step_jepa.py` (new) | 1-128 |
| `src/dormouse_train/model/model.py` | 65, 342-368 |
| `src/dormouse_train/model/model_loss.py` | 48-50, 76-77, 171-190 |
| `src/dormouse_train/config.py` | 359-365 |
| `src/dormouse_train/config_load.py` | 295-296 (loader pass-through, §2) |
| `src/dormouse_train/config_validate.py` | 1014-1028 |
| `src/dormouse_train/train/wiring.py` | 135-140 |
| `src/dormouse_train/train/trainer.py` | 423-429, 696-701 |
| `src/dormouse_train/train/checkpoint.py` | 454, 463, 469 (`step_jepa.*` may be absent on warm start) |
| `tests/test_step_jepa.py` (new) | 1-141, 5 tests |
| `configs/step_jepa_a_control.toml` / `step_jepa_b_arm.toml` (new) | weight 0.0 / 1.0, else `sft_posttrain_full.toml` verbatim |

## 2. Loader bug found by the A/B itself, fixed

`config_load.py` builds `ModelConfig` from explicit per-field kwargs and never
passed `step_jepa_weight`, so the dataclass default 0.0 silently replaced the
TOML 1.0. The first arm-B launch trained 107 steps as a second control before the
journal gave it away (`start.step_jepa_weight = null`, zero pairs everywhere).
It was killed, the run moved aside to `runs/step_jepa_b_buggy_noloader/`, the
loader fixed (`config_load.py:295-296`), a regression test added
(`test_toml_weight_reaches_the_model_config`), and a 3-step smoke confirmed
step 0: weight 1.0, JEPA loss 0.988614, 4 pairs. Arm A predates the fix but is
unaffected: its intended weight was 0.0, which is also the loader default, and
its journal honestly records `null`. Ruff check + format clean on all touched files.

## 3. Tests (5 in `tests/test_step_jepa.py`, all pass; 436 pass incl. config suites)

- `test_weight_zero_builds_no_head_and_leaves_logits_and_counters_untouched`:
  weight 0 → `model.step_jepa is None`, logits bit-identical to the weight-1.0
  build at the same seed, counter stays 0.
- `test_jepa_loss_is_finite_decreases_and_trains_all_three_parts`: finite loss,
  falls over 20 steps, `last_latent_std > 0.05`, predictor grad norm > 0.
- `test_single_turn_rows_score_no_pairs`: one run per row → no loss, no count.
- `test_toml_weight_reaches_the_model_config`: the §2 regression test; also
  asserts the shipped `sft_posttrain_full.toml` (no key) reads 0.0.
- `test_refused_combinations_are_loud_at_build_time`: `patch_size > 1` refused.

Command: `pytest tests/test_step_jepa.py tests/test_config.py tests/test_config_keys.py tests/test_config_budget.py -q` → **436 passed**.

## 4. Counter proof

- Arm A (weight 0): `step_jepa_loss` is `null` on all 800 journal steps; unit test
  pins the counter at 0.
- Arm B (weight 1.0): counter enabled as required (`MissingReport` armed). It fired
  on **779/800 steps (97.4%)**, 5,779 scored pairs total; a CPU simulation over the
  same `(seed=7, step)` stream predicted 190/200 steps with ≥1 pair before launch.
- Honest caveat: the counter counts scored pairs, not attempts. On the ~2.6% of
  steps where no row holds two turns (batch of 4: replay rows have one all-ones
  run; single-turn rows have one run), no pair exists to score and the counter
  does not move that step. It does not fire literally every step; it fires from
  step 0 and on 779/800 steps, which is the proof the harness requires.

## 5. A/B protocol and training curves

Both arms: init `runs/cont_v1_init.pt`, `trainable="all"`, lr 3e-6 cosine,
replay 0.25, corpus `data-posttrain`, seed 7, batch 4×1024, 800 steps, gate 2%
band every 50 untouched. Only `step_jepa_weight` (0.0 vs 1.0) and `out` differ.

| Arm | Wall | Gates | Held-out SFT loss curve (eval every 100) |
|---|---|---|---|
| A control (w=0) | 465 s | 16/16 ok | 2.2585 → 1.8447 → 1.6348 → 1.4573 → 1.3723 → 1.3426 → 1.3040 → **1.2898** |
| B JEPA (w=1.0) | 489 s | 16/16 ok | 2.2943 → 1.8920 → 1.6616 → 1.5038 → 1.4168 → 1.3664 → 1.3388 → **1.3207** |

JEPA loss (B): mean of first 50 scored steps 0.8733, last 50 0.8123.

## 6. Greedy eval cells (csv-007 / json-020 / sort-001, samples=1, T=0)

| Arm | csv-007 | json-020 | sort-001 | Resolved |
|---|---|---|---|---|
| A control | valid 0, closed F, stopped budget | valid 2, closed T, stopped budget | valid 0, closed F, stopped budget | **0/3** |
| B JEPA w=1.0 | valid 0, closed F, stopped budget | valid 1, closed F, stopped budget | valid 0, closed F, stopped budget | **0/3** |
| r2 baseline (3584 steps) | valid 2, closed T, stopped model, **resolved** | valid 1, closed F, stopped budget | valid 2, closed T, stopped model | **1/3** |

Record files: `runs/step_jepa_a/jepa_a_at1.json(l)`,
`runs/step_jepa_b/jepa_b_at1.json(l)`,
`runs/sft_posttrain_full_r2/full_r2_at1.json(l)`. The r2 checkpoint was not
written: md5 `38039e16355748104f3c5c22bca07740` identical before and after.

## 7. Post-hoc probe on the trained arm B checkpoint

One real `(seed 7, steps 0-4)` batch set through the trained model + JEPA head:

- JEPA loss finite on every batch (0.87-0.98); predictor grad norms 0.048-0.209, all > 0.
- Target latent std across segments: mean 0.183 (> 0.05, so not collapsed by the
  test criterion); per-step range 0.041-0.242.
- Loss decomposition (step-0 batch): **MSE 0.051, VICReg variance 0.899,
  covariance 0.010**. Predicted-latent std 0.10 vs target std 0.21. The loss is
  ~94% an unsatisfiable variance hinge (target std 1.0): turn latents in a window
  are too alike for cross-batch std to approach 1, so at weight 1.0 the auxiliary
  gradient is mostly "inflate variance", not "predict the next turn". That is the
  plausible mechanism behind the flat JEPA loss (0.87 → 0.81) and the absence of
  any eval effect.

## 8. Verdict

Equal zeros on resolved = **inconclusive** by the pre-declared rule, and every
secondary signal points the other way: valid calls A 2 vs B 1, held-out endpoint
B worse by 0.031 at every eval step. No claim for JEPA. There is also a power
problem: at 800 steps neither arm emits a single valid csv-007 call, while r2
resolved csv-007 at 3,584 steps, so this A/B could not have resolved the headline
task either way. Shipped configs keep weight 0 (verified: only the two new arm
configs name the key). The flag, head, counters, and tests stay as an
experiment-only path.

## 9. Still missing for a real integration

- **Per-call steps.** Turn-level segments conflate multi-call turns and, in packed
  windows, consecutive runs can span two different packed examples. True
  tool-call segmentation needs the 6-token `<tool_call>` BPE pattern matched in
  the loss (x is available) or a special token — a tokenizer/corpus change.
- **A usable anti-collapse term.** VICReg-to-std-1 does not fit turn latents
  (std ≈ 0.2). Options: drop the variance term and rely on stop-gradient +
  predictor asymmetry, target the observed scale, or use a SIGReg-style penalty.
  Until then weight 1.0 mostly buys variance inflation; a smaller weight sweep
  (0.05-0.2) was not run.
- **Encoder/predictor capacity.** Mean-pool + one linear, pre-norm hidden states,
  teacher-forced one-step only. No rollout training, no decoder grounding head
  (the proto needed it), no conditioning segment (tool result between turns is
  dropped), no halting/progress state (proto showed latent-only halting cannot
  represent exogenous termination).
- **Power.** 800-step arms cannot resolve csv-007; a decisive arm needs the full
  3,584-step recipe in both arms (~37 min/arm at the measured rates) — and a
  fixed loss (§7) before spending it.
- **Counter semantics.** Fires on 97.4% of steps, not literally every step (§4).

State left behind: `runs/step_jepa_a/`, `runs/step_jepa_b/` (800-step arms +
evals), `runs/step_jepa_b_buggy_noloader/` and `runs/step_jepa_b_smoke3/` (the
§2 evidence), nothing committed, `runs/sft_posttrain_full_r2/ckpt.pt` untouched.

## 10. Fix iteration: unit-variance latents + down-weighted VICReg (arm B2)

One fix iteration on the §7 diagnosis, then arm B only (as B2). No further tuning
after this, per the pre-declared rule.

### 10.1 Change

- **Per-vector normalisation.** `_unit()` (`step_jepa.py:56`) is a LayerNorm over
  the latent dim with no affine parameters (the affine `nn.LayerNorm` is gone).
  It is applied to the encoder output (`step_jepa.py:108`) and to the predictor
  output after the residual (`step_jepa.py:113`), so both target and prediction
  slot vectors are zero-mean/unit-variance per vector before MSE/VICReg.
  Stop-gradient targets unchanged.
- **Anti-collapse weights.** New config knobs `step_jepa_var_weight` /
  `step_jepa_cov_weight` (defaults 0.01 / 0.02; `config.py:371-372`, loader
  `config_load.py:298-307`, validated non-negative `config_validate.py:1019`),
  passed to the head at `model.py:371-372`, loss = MSE + 0.01·var + 0.02·cov
  (`step_jepa.py:150-151`). Weights were calibrated on the real step-0 stream:
  mean MSE over the first 20 batches at init (cont_v1_init + fresh head) is
  0.027 against mean raw var 0.805, so 0.01 puts the *weighted* anti-collapse
  part at ~23% of the mean init total. At 0.25 it was still 77-95% per step —
  MSE at init is already tiny because consecutive turn latents are similar.
- **Decomposition in the journal.** Raw `(mse, var, cov)` of every scored step
  (`step_jepa.py:150` → `model_loss.py:188` → `trainer.py:710-724`), plus the
  weights in the start record (`trainer.py:430-435`). The B2 smoke (3 steps,
  `runs/step_jepa_b2_smoke3/`) verified journal step 0 before the full run:
  weight 1.0, var_weight 0.01, cov_weight 0.02 — no repeat of the §2 loader bug.
- **Tests** (`tests/test_step_jepa.py`, now 7 tests, all pass; JEPA + config
  suites **444 passed**): new `test_latent_vectors_are_unit_variance_per_slot`
  (encode/predict per-vector std within 0.05 of 1.0, mean ≈ 0) and
  `test_anti_collapse_share_is_a_quarter_at_init` (weighted anti-collapse ≤ 25%
  of total, measured at head level on aligned segments — a tiny random model
  has independent directions and the covariance estimator explodes at 2 pairs,
  the opposite regime; the real step-0 probe gives share 15.8%).
  `test_toml_weight_reaches_the_model_config` extended for the B2 weights.
  The original five tests pass **unadjusted**: the decreasing-loss test still
  passes under the new weights, and `last_latent_std > 0.05` still holds
  (batch std is a different quantity from per-vector std). Ruff clean.

### 10.2 Decomposition before / after

Before = arm B (weights 1.0/0.2, affine LayerNorm in encoder only), step-0 batch
through the *trained* B checkpoint (§7 probe; the old journal recorded totals
only). After = arm B2 journal (raw parts; weighted share uses 0.01/0.02).
Step 100 of B2 is pairless (no JEPA term), so step 99 is shown.

| Step | Before: MSE / var / cov (weighted share) | After (B2): MSE / var / cov (weighted share) |
|---|---|---|
| 0 | 0.051 / 0.899 / 0.010 (**94.6%**) | 0.050 / 0.938 / 0.002 (**15.8%**) |
| 100 | — (not journalled) | 0.022 / 0.926 / 0.005 (30.0%, step 99) |
| 400 | — | 0.001 / 0.978 / 0.0000 (90.6%) |
| 799 | — | 0.002 / 0.971 / 0.0001 (80.7%) |

Read honestly: the fix works as specified at init — the weighted anti-collapse
contribution drops from 0.901 to ≤0.0098 (96× smaller) and is 15.8% of the step-0
total. But two things the fix cannot change show up in the same table. First, MSE
itself collapses during training (0.050 → 0.002): consecutive turn latents are
near-identical and the zero-init residual predictor starts at the right answer,
so the prediction task carries almost no signal; with MSE ≈ 0 the *share* of the
now-tiny anti-collapse term rises again late in training even though its absolute
size never exceeds 0.0098. Second, raw var stays ≈0.9 (batch std ≈0.1):
per-vector normalisation makes unit variance satisfiable per vector, but turn
latents stay direction-aligned across the batch, so the batch-wise hinge is
still unsatisfied. The JEPA gradient at weight 1.0 is now ≈0.01–0.06 against a
CE loss of ~2–3: measured, not dominant.

### 10.3 Arm B2 run and eval

Same recipe as B (init `cont_v1_init`, trainable all, lr 3e-6, replay 0.25,
seed 7, weight 1.0, 800 steps, gate untouched), out `runs/step_jepa_b2`,
config `configs/step_jepa_b2_arm.toml`. Counter fired on 779/800 steps
(5,779 pairs — bit-identical stream to arm B, as expected).

| Arm | Wall | Gates | Held-out endpoint | csv-007 | json-020 | sort-001 | Resolved |
|---|---|---|---|---|---|---|---|
| A control | 465 s | 16/16 ok | 1.2898 | F, valid 0 | F, valid 2 closed | F, valid 0 | 0/3 |
| B (old) | 489 s | 16/16 ok | 1.3207 | F, valid 0 | F, valid 1 | F, valid 0 | 0/3 |
| **B2 (fix)** | **481 s** | **16/16 ok** | **1.3095** | F, valid 0, budget | F, valid 1, budget | F, valid 0, budget | **0/3** |
| r2 (3584 steps) | — | ok | 0.8405 final | **resolved** | F | F | 1/3 |

B2 held-out curve: 2.2602 → 1.8746 → 1.6714 → 1.4949 → 1.4147 → 1.3750 →
1.3289 → 1.3095. Eval records: `runs/step_jepa_b2/jepa_b2_at1.json(l)`.

### 10.4 Verdict (pre-declared rule)

B2 held-out (1.3095) does **not** beat A (1.2898), and cells (0/3, one valid
call) do not beat A's (0/3, two valid calls). The decomposition fix landed
(§10.2: anti-collapse ≤0.0098 absolute, 15.8% at step 0), yet the outcome is
unchanged. Verdict, per the rule stated before the run: **JEPA aux at this
scale/segmentation does not help. Stop here; no further tuning loop.** The
flag stays default-off experiment-only; no shipped config changes (the two new
knobs default to the B2 values but are inert at weight 0). A/B/r2 checkpoints
verified untouched (md5s identical before/after: A `b620c643…`, B `149693d4…`,
r2 `38039e16…`). Nothing committed.

## 11. Iteration C: random-init predictor + InfoNCE on turn segments (final)

Motivation (`research/JEPA-SEG-FIX.md`): tool-call segmentation is dead on real
data (consecutive cosdist 0.0029 vs turn 0.0131; 72% of calls are templated
`shell` JSON), but its synthetic ablation isolates predictor init + InfoNCE as
the larger term (shortplain depth6 0.392 vs full package 0.995). Arms B/B2 used
the exact configuration the synthetic says fails — zero-init residual identity
predictor. Iteration C keeps turn segmentation and changes only that.

GPU note: the fix3 agent was training when this iteration started. Implementation
and CPU tests were done first; arm C trained only after fix3's training *and*
its eval had exited the GPU (nothing killed, nothing contended). A concurrent
agent's unrelated `keystore_search` hunk in `config_load.py` was left untouched
(its ruff-format nit is theirs, not in any file touched here).

### 11.1 Change

- **Predictor init.** Output layer zero-init → small random init
  `N(0, 0.05²)`, bias zero (`step_jepa.py:66,124`), mirroring the synthetic
  package arm (which keeps the residual stream; so does this — `_unit(z +
  delta)` at `step_jepa.py:113` unchanged in form). Seeded: the trainer seeds
  torch from `config.train.seed` before building the model (`trainer.py:167`),
  so a config always constructs the same head.
- **InfoNCE.** `_infonce` (`step_jepa.py:86-96`): flattened prediction vs
  stop-gradient target as positive, other in-batch targets as negatives, cosine
  logits at temperature 0.2 (`CONTRAST_TEMPERATURE`, `step_jepa.py:68`). New knob
  `step_jepa_contrast_weight`, config default 0.0 (`config.py:376`), loader
  `config_load.py:323-327`, validated ≥ 0 (`config_validate.py:1056-1061`),
  passed at `model.py:379`. Arm C config sets 0.1. Decomposition now 4 parts
  `(mse, var, cov, nce)`; journal gains `step_jepa_nce` (`trainer.py:729-733`)
  and the start record the contrast weight (`trainer.py:436-438`). Smoke run
  (`runs/step_jepa_c_smoke3/`) verified journal step 0 before the full run:
  weights 1.0 / 0.01 / 0.02 / 0.1, MSE 0.109 (> identity 0.050), NCE 1.363.
- **Tests** (`tests/test_step_jepa.py`, now 9 tests; JEPA + config suites
  **462 passed**, ruff clean): new
  `test_random_predictor_is_not_identity_at_init` (random-predictor MSE >
  identity MSE on identical latents at init),
  `test_infonce_is_finite_and_decreases_over_20_steps` — retitled in body to
  60 steps: whole-model at 20 steps the first-step value (0.30 on two pairs) and
  language-loss churn swamp the trend (first-5 0.519 vs last-5 0.563 at 20;
  at 60 steps 0.519 → 0.428). Loader test extended (C config contrast 0.1;
  B2/shipped 0.0). Anti-collapse ratio test updated to the 4-part decomposition.
  The weight-0 bit-identical test and latent-std > 0.05 assertions pass
  unadjusted.

### 11.2 Decomposition (arm C journal, weighted shares of total JEPA loss)

| Step | MSE (raw) | var (raw) | cov (raw) | InfoNCE (raw) | Anti-collapse share | Contrast share | Total |
|---|---|---|---|---|---|---|---|
| 0 | 0.1095 | 0.9365 | 0.0018 | 1.3633 | 3.7% | 53.4% | 0.2552 |
| 400 | 0.0039 | 0.9656 | 0.0001 | 2.5721 | 3.6% | 95.0% | 0.2708 |
| 799 | 0.0098 | 0.9523 | 0.0008 | 1.0911 | 7.4% | 85.0% | 0.1284 |

First-100 means: MSE 0.0672, NCE 1.7599 (contrast share 69.8%). Last-100 means:
MSE 0.0098, NCE 1.7774 (contrast share 90.0%). The contrastive term does not
learn: raw InfoNCE is unchanged from first to last 100 (1.76 → 1.78; chance for
~7 pairs/step is ln 7 ≈ 1.95, so it sits near chance throughout). MSE still
collapses (0.109 → 0.010) — from random init this time, i.e. head+backbone
co-adapt until prediction is again near-identity (see §11.4).

### 11.3 Arm C run and eval

B2 recipe + random-init predictor + contrast 0.1 (var/cov as B2), out
`runs/step_jepa_c`, config `configs/step_jepa_c_arm.toml`. Wall 561 s, gates
16/16 ok, counter 779/800 steps (5,779 pairs, same stream as B/B2).

| Arm | Held-out endpoint | csv-007 | json-020 | sort-001 | Resolved | Valid calls |
|---|---|---|---|---|---|---|
| A control | 1.2898 | F, 0 | F, 2 closed | F, 0 | 0/3 | 2 |
| B (old) | 1.3207 | F, 0 | F, 1 | F, 0 | 0/3 | 1 |
| B2 (fix) | 1.3095 | F, 0 | F, 1 | F, 0 | 0/3 | 1 |
| **C (predictor+NCE)** | **1.2910** | F, 0 | F, 2 closed | F, 2 closed | **0/3** | **4** |
| r2 (3584 steps) | 0.8405 final | resolved | F | F | 1/3 | — |

C held-out curve tracks A within ±0.01 at every eval and never beats it (final
1.2910 vs 1.2898, worse by 0.0012). One secondary signal, stated plainly:
C emits more valid calls than any 800-step arm (4 vs A's 2; sort-001 now emits
2 valid closed calls where A emitted 0) — but resolved is still 0/3 everywhere
and the pre-declared rule requires held-out *and* cells.

### 11.4 Trained-C latents diagnostics (deciding measurement)

Same protocol as `JEPA-SEG-FIX.md` §1 (72 `batch_masked` windows, seed 7, turn
segmentation), through the trained C backbone + trained head: 650 segments,
503 consecutive pairs.

| Quantity | Fresh head on cont_v1_init (seg-fix) | Trained C head |
|---|---|---|
| consecutive cosine dist (slots) | 0.0131 mean / 0.0055 median | **0.0044 mean / 0.0012 median** |
| identity-predictor MSE | 0.0263 | 0.0087 mean / 0.0024 median |
| predictor MSE | — | 0.0084 mean / 0.0025 median |
| predictor-vs-identity MSE | — | **0.0003 mean / 0.0001 median** |
| latent batch std (per-dim) | 0.134 | 0.179 |

The trained predictor is identity-equivalent in function (distance to identity
MSE 0.0003, two orders below the prediction MSE itself), beats identity by only
~3% relative (0.0084 vs 0.0087), and JEPA training made consecutive latents
*more* alike than the fresh-head baseline (cosdist 0.0131 → 0.0044). The
objective has no signal on turn data: there is no next-turn latent information
for a predictor — random-init, contrastive, or otherwise — to extract, because
consecutive turn latents are near-identical before any predictor is involved
and training only tightens that.

### 11.5 Verdict

C does not beat A on held-out (1.2910 ≥ 1.2898), so the weak-positive clause
fails regardless of the valid-call uptick. **JEPA-on-real-model is closed.**
Evidence table: segmentation ✗ (tool-call worse than turn, seg-fix §1),
anti-collapse ✓ fixed (§10: 94% → 15.8% at init, magnitude ≤0.0098), predictor
init + contrastive ✗ (§11.2–11.4: term near chance throughout; trained
predictor = identity in function; latents cosdist 0.0044). No more iterations
without new segmentation evidence — i.e. a segment definition whose
consecutive latents demonstrably separate on this corpus. The head, knobs, and
journal decomposition stay in tree as experiment-only (`step_jepa_weight`
default 0.0, every shipped config untouched). Nothing committed; A/B/B2/r2
checkpoint md5s verified unchanged.

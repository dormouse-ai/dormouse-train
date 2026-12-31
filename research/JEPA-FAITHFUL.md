# StepJEPA faithful implementation + synthetic action-chain test

Faithful StepJEPA (arXiv:2611.40377v3 §2, Figure 3, Appendix A) on the real
DormouseModel backbone, tested against a plain-LM arm on synthetic
agent-like action chains. Previous bolt-on pooling head
(`src/dormouse_train/model/step_jepa.py`, research/JEPA-*.md) is not reused:
it pooled turn means outside any role structure, had no step decoder
grounding in the head, no self-rollout, no role separation, and VICReg
instead of SIGReg.

New files only (no production config/code touched, no commit):

- `src/dormouse_train/model/step_jepa2.py` — `FaithfulStepJEPA`
- `tools/step_jepa2_action_test.py` — data + matched A/B experiment
- `tests/test_step_jepa2.py` — 8 unit tests
- `research/step_jepa2_results.json`, `research/step_jepa2_run.log` — raw run

## Backbone choice (justification)

Real backbone, not a standalone proto: `DormouseModel` with a tiny config
(3 layers, d=384, 6 heads / 2 KV, head_dim 64, d_ffn 1024, vocab 42,
seq_len 96, all-GQA, loop_passes=1, weight_qat="off"). Role integration
proved feasible without touching production code because `_hidden` runs
plain blocks over embedded vectors (`model.py:575`, `embedded=True` path).
The one thing the production stack does not expose is attention masks /
RoPE positions (`GQA` is `is_causal=True` with implicit arange positions,
`gqa.py:155-162`), so `backbone_pass` in the new module runs the same plain
blocks directly with an explicit `positions` tensor and the final norm.
A unit test pins exact parity with `_hidden(embedded=True)` at arange
positions. Configs that need loops/merges/KDA/stores are refused loudly,
since the direct block run would change the function there.

## Implementation map vs paper (§2.1–2.3, Fig. 3/6, App. A)

| Component | Status | Where / deviation |
|---|---|---|
| One shared backbone `f_theta`, roles E/P/D/R as separate batched passes | done | `step_jepa2.py` `backbone_pass`, `encode_steps`, `predict_step`, `decode_steps`, `readout_logits` |
| Role embeddings `e_prob, e_step, e_lat, e_draft, e_canv, e_ans` added at input layer (§2.1 lists all six; the charge listed five) | done | `roles` parameter (6 x d) |
| Structured causal masks (Fig. 6) | simplified | No mask tensor exists to thread (production GQA is causal-only). Each pass is *ordered* so plain causality realizes the mask: encoder passes are per-step batches (block-diagonal), predictor draft slots sit last (read prompt + priors + current action + earlier drafts), decoder canvas reads latents + shifted tokens, readout answer token reads prompt + latent chain. Future steps are never in the pass. |
| Encoder E: K=2 learned attention-pooling queries, `LN(W_out pooled)` (§2.1, App. A eq. 3) | done, one simplification | Pooling is over the step's own tokens only (paper Fig. 6a encodes each step in a full-context pass). Scalar `sqrt(d)` temperature as in App. A. |
| Predictor P: `W_in z + e_lat` priors appended after prompt, block-causal; K draft slots; M=2 inner passes re-embedding candidate as `W_in zhat + e_draft`; candidate `LN(W_out h)` | done | Current step's action-spec tokens (`[CALL, op, arg]`, `e_prob`) are appended before the draft slots — design decision: in an agent chain the tool call is issued before its result is predicted. Paper tasks instead select the step from the prompt. |
| Halting head `p_done` from mean-pooled final draft hidden | done (trained), diagnostic at eval | Eval rollout length = number of supplied action specs (the plan length). Termination is exogenous to the latent state in this data (see halt results); head accuracy is reported, adaptive stopping is not used for the answer metric. |
| Decoder D: prepend `W_in z + e_lat` to shifted step tokens (`e_canv`), same backbone, tied head | done | This is a backing pass, not a side MLP. Gold `L_rec` and predicted `L_pdec` both trained, `w_dec=1`. |
| Readout R: `[x; W_in zhat_1:T + e_lat]` at input layer + `e_ans` canvas | done, one strengthening | Readout prompt is the initial-state prompt only; action specs are excluded by construction (paper keeps full prompt and optionally masks it with `p_drop`). No prompt shortcut into the answer is possible here beyond the initial state. `alpha_g = 0` (predicted chains only). |
| Loss eq. 1: `lambda_J L_JEPA` slot MSE vs `sg(z_t)` | done | On the final rollout pass; the teacher-forced pass feeds it (gradients flow). `lambda_J` ramped over the first 50% of steps (paper: first 3000 steps; proportional here) — see failure note below. |
| SIGReg on gold + predicted latents, Epps–Pulley quadrature, 17-pt grid on [-4,4] (App. A) | done | `D_u=128` fixed sketch directions (paper 256). |
| `L_done` BCE, `L_ans` CE | done | |
| `w_cot L_cot` explicit-trace CE (eq. 1 term iii) | present, `w_cot=1` | Step tokens only (paper trace also carries the answer; readout loss covers it). The charge's loss list omits `L_cot`; it is in paper eq. 1 and is the default on the from-scratch iGSM setting (App. A.1). Pilot evidence below shows why it is load-bearing here. |
| Self-rollout: `S_ro=2` differentiable passes feeding predictions back before readout (§2.2 iii, Fig. 7) | done | Pass 1 teacher-forced (gold priors), pass 2 feeds pass-1 predictions back Jacobi-style and carries all final-rollout losses. Eval inference is sequential closed-loop (§2.3). |
| Shared latent RoPE base `\|x\|+delta` + slot offsets, jitter `delta~U{0..16}` train / 0 eval; no step-index embeddings (§2.3, A.1) | done | Via explicit positions per pass; all latent blocks in a pass share the base, causal order carries step order. |
| Latent width | simplified | Paper `z in R^{K x d}` with `W_in, W_out in R^{d x d}` (`2d^2`). At 3 layers that is ~6% overhead. Here slot width `d_z=64`, slot-wise `W_in: 64->384`, `W_out: 384->64`. Roles/passes/losses unchanged. |
| KV-cached adaptive inference (§2.3) | missing | Eval recomputes full passes per step (no latent KV cache API is used). Accuracy numbers are unaffected; latency claims are not made. |

Parameter overhead: Arm A (plain backbone) 4,737,408 params; Arm B adds
53,377 (roles, pooling queries, draft vectors, `W_in`, `W_out`, halting
head) = **1.13%** (next build's exact counts in `step_jepa2_results.json`).

## Synthetic action-chain protocol (decisive, matched)

Data (`tools/step_jepa2_action_test.py`): register machine in Z_32.
Initial step `[INIT, v0, v0, v0, v0, EOS]`, prompt `[BOS, INIT, v0]`.
Each action step `[CALL, op, arg, result, aux, EOS]`, `aux=(result+arg)%32`,
ops ADD/SUB arg 1..7, MUL arg {3,5}, XOR arg 1..31 (all bijective mod 32,
so the latent must carry the exact register; arguments vary per step and
determine the next state). Answer = final register value (one token).
Train depth 1..3 uniform; test depths 2/3/6/8 on fixed eval sets
(`Random(777000+depth)`), n=1000/depth/seed.

- Arm A: same backbone, plain causal LM, token CE on the full explicit
  chain. Eval feeds each action spec and greedily generates
  result/aux/EOS tokens, then the answer after an ANS token.
- Arm B: faithful StepJEPA above; eval encodes `z_0`, rolls the predictor
  sequentially with M=2 draft refinement per step, readout emits the answer.
- Matched: 2000 steps, batch 64, AdamW lr 1e-3 cosine (to 10%), seeds 0,1,
  identical data stream per seed/step across arms. Params within 1.2%.

## Pilot failure that shaped the run (diagnostics, 400 steps)

First pilot (no `L_cot`, `lambda_J` ramp over 20% of steps): JEPA MSE fell
to ~0.01 by step 30 while decoder result-token accuracy stayed at chance
(0.01) and answer loss sat at ln(32). Probe: latents encoded `(op, arg)` —
which the predictor is *given* — and dropped the result value. That code is
trivially predictable one step ahead, so JEPA + decoder reached a shortcut
optimum (predicted latents need not carry the register at all). Adding
`L_cot` alone (ramp still 20%) did not fix it. A slow ramp (lambda_J at
most 0.5 over the whole 400-step pilot, i.e. long encoder/decoder warmup
per App. A.2) moved gold-latent result-token decode accuracy 0.02 -> 0.40
and kept JEPA MSE at 0.24 (no shortcut). The decisive run therefore uses
`w_cot=1`, `lambda_J` ramp over 50% of steps, and JEPA on the final
rollout pass only (paper App. A.1), not summed over both passes.

## Results (decisive run)

Exact-match answer accuracy, n=1000/depth/seed. Arm A params 4,737,408;
Arm B 4,790,785 total (extra 53,377 = 1.13%).

| Arm | seed | depth 2 | depth 3 | depth 6 | depth 8 |
|---|---|---|---|---|---|
| A plain LM | 0 | 1.000 | 1.000 | 0.050 | 0.025 |
| A plain LM | 1 | 1.000 | 1.000 | 0.288 | 0.017 |
| A mean | | 1.000 | 1.000 | 0.169 | 0.021 |
| B StepJEPA | 0 | 0.158 | 0.096 | 0.062 | 0.036 |
| B StepJEPA | 1 | 0.612 | 0.500 | 0.051 | 0.036 |
| B mean | | 0.385 | 0.298 | 0.057 | 0.036 |

Chance = 1/32 = 0.031. Gate was B depth6 >= 0.70 AND >= A + 20pts:
**fail** (0.057 vs 0.70; 11pts *below* A mean at depth 6).

Per-component final-50-step training losses (means):

| Component | B seed0 | B seed1 |
|---|---|---|
| JEPA TF / final MSE | 0.262 / 0.264 | 0.151 / 0.113 |
| SIGReg gold / pred | 0.016 / 0.079 | 0.015 / 0.055 |
| L_rec (gold decode CE) | 0.001 | 0.001 |
| L_pdec (pred decode CE) | 0.235 | 0.088 |
| L_done | 0.557 | 0.551 |
| L_ans | 1.626 | 0.367 |
| L_cot | 0.573 | 0.586 |

Gold-chain readout accuracy (diagnostic ceiling, R fed gold latents):
seed0: d2 0.091, d3 0.074, d6 0.042, d8 0.026; seed1: d2 0.384, d3 0.224,
d6 0.127, d8 0.112. The readout is worse on gold chains than on the
model's own predicted chains at seen depths (seed1 d3: 0.224 gold vs 0.500
predicted) and near chance at depth 6 on gold chains for both seeds.

## Collapse / causality checks

No collapse: latent per-dim batch std gold 0.93-0.97, predicted 0.87-0.90
(both seeds/depths; LN sphere vectors). Consecutive-step movement
(flattened shifted-chain cosine distance as coded in `eval_b`): gold
0.52-0.79, predicted 0.32-0.48 — latents move every step, they do not sit
still. SIGReg gold ~0.015, pred 0.055-0.079 (near the Gaussian-projection
floor for this sketch size; the collapsed-constant control in the unit
test scores >0.05 above a true Gaussian sample).

Causality (shuffle ablations, n=250): rolling the predicted latent chain
across the batch before readout drops accuracy to 0.028-0.040 at depths
3/6 (both seeds), and shuffling `z_0` drops it to 0.040-0.064 — chance
(0.031) in all cases. Latents are load-bearing, not decorative.

Halting: accuracy vs always-negative majority baseline (d2 0.50, d3 0.667,
d6 0.833, d8 0.875): seen depths beat majority (0.72-0.85), unseen depths
are far below it (d6 0.40-0.42, d8 0.30-0.32). The halting head does not
depth-generalize; termination is also exogenous here (plan length), the
same structural limit the earlier arithmetic proto hit.

## Verdict

**Gate fails. Do not proceed to SFT integration on this evidence.** The
faithful mechanism was exercised end-to-end (roles, decoder grounding and
SIGReg clearly work: `L_rec -> 0.001`, latents non-collapsed and causal
under shuffle), but two components fail in sequence:

1. **Predictor precision.** JEPA MSE plateaus at 0.11-0.26 per dim —
   predicted latents are far from gold in Euclidean terms (per-slot
   distance ~2.6-4.1 against a norm-8 vector), so sequential rollout error
   compounds and depth-6 accuracy is chance-level on both seeds despite
   `L_pdec` being low on *training* depths. Seed variance is large
   (depth3 0.096 vs 0.500; `L_ans` stuck at ~1.6-2.0 on seed0, ->0.37 on
   seed1): optimization of the shared-backbone JEPA objective is unstable
   across seeds at this scale/budget.
2. **Readout depth generalization + gold/pred mismatch.** Even with gold
   latents, readout depth-6 accuracy is 0.042/0.127. Readout was trained
   only on predicted chains (`alpha_g=0`); gold latents live on a slightly
   different manifold than predictions (see gold-vs-predicted readout gap
   above), and chain lengths beyond 3 latent blocks are OOD for R despite
   the shared RoPE base.

Arm A is itself weak at depth 6/8 (0.169/0.021 mean; seed0 0.05 vs seed1
0.288 at depth6), so the task is genuinely hard for explicit tokens too —
but B does not beat it. What would have to change first, in order:
(a) predictor precision (JEPA MSE an order lower; likely needs more steps /
better warmup schedule / `alpha_g>0` gold-mixing while the predictor
converges, each a separate ablation — none was run to exhaustion inside
the timebox); (b) readout trained/mixed on gold chains and evaluated for
block-count generalization independent of rollout drift; (c) halting
state that carries remaining-plan information. The pilot shortcut
(op/arg-only latents, JEPA MSE ->0.01 with result-token decode at chance)
also remains a live failure mode that the 50% lambda_J ramp + `L_cot`
suppressed here but did not remove by construction.

## Commands, wall, device

```
cd /home/sehaxe/dormouse2/train
nvidia-smi   # RTX 5070 Ti; shared with another agent's python (~4.8 GiB, 5% util) at launch; no kill/wait needed, 10 GiB free
.venv/bin/python -m pytest tests/test_step_jepa2.py -q     # 8 passed (also ruff check + format --check clean)
.venv/bin/python tools/step_jepa2_action_test.py --steps 2000 --seeds 0,1 --batch 64 --lr 1e-3 --eval-n 1000 --log-every 250 --out research/step_jepa2_results.json
```

Wall: decisive run 2210s total on cuda (Arm A 113.5s/106.8s per seed;
Arm B 985.3s/1000.0s per seed, incl. eval). Device: `cuda` (RTX 5070 Ti).
Key code lines: `step_jepa2.py:82` SIGReg, `:107` FaithfulStepJEPA,
`:195` backbone_pass (parity-tested), `:222` encoder, `:252` predictor,
`:312` Jacobi pass, `:336` sequential rollout, `:358` decoder, `:386`
`L_cot` trace CE, `:416` readout.

## Integration debt (before any SFT use)

1. Mask/positions plumbing: production `_hidden`/GQA should accept an
   explicit `attn_mask` + RoPE `positions` so role passes stop bypassing
   `_hidden`; KDA blocks need an equivalent (currently refused).
2. Step segmentation for real SFT streams (turn vs tool-call block) in the
   data pipeline; this experiment's steps are synthetic and fixed-length.
3. Config/checkpoint wiring (`step_jepa2_*` keys) and freeze-pattern
   entries, following the existing `step_jepa` bolt-on's wiring but for the
   role-pass model; trainer must run E/P/D/R passes, not one window loss.
4. Latent KV-cached sequential inference in the serving/eval path, and a
   stopping policy that uses `p_done` (here termination is exogenous;
   production steps need a state-carrying halt signal).
5. Readout prompt policy: full prompt + `p_drop` masking (needs real masks)
   vs this experiment's init-only prompt.
6. `w_cot` trace construction from SFT targets; decide per-corpus (paper
   varies it 0/1 by task).
7. `d_z` vs paper `d` slot width at production scale: at 12L/d768 the full
   `2d^2` overhead is ~1.5%, so production need not compress the slot width.

## V2 iteration: chunked readout + predictor precision (2026-12-12)

Charge: fix the two named causes from the run above. (1) Predictor precision:
draft refinement M=2->4 AND rollout curriculum S_ro=2->3 passes (1
teacher-forced + 2 feedback) with scheduled sampling: feedback priors are
predicted with probability p_t rising 0->1 linearly over the first 50% of
steps, gold otherwise (`tools/step_jepa2_action_test.py:467-469` constants,
`:477` `train_b2_step`, feedback loop `:500`). Exactly those two predictor
changes. (2) Markov/chunked readout (`step_jepa2.py:455` `_chunked_pass`,
`:494` `readout_chunked_logits`, `:533` `readout_chunked_generate`): answer
emitted as the register-value sequence v_1..v_T in chunks of <=4 tokens; each
chunk is a fresh pass over problem + latent blocks + last 2 emitted chunks,
with window-local RoPE positions restarting per pass. Two block scopes:
`full_chain=True` (whole chain every pass, as charged) and `False` (only the
chunk's <=4 blocks, strictly Markov). No faithful checkpoint exists on disk
(checked; `step_jepa2_results.json` holds metrics only), so B2 trains jointly
fresh, 2000 steps / batch 64 / lr 1e-3 / seeds 0,1, eval n=1000. R-old and
both chunked variants train jointly on the same predictor (within-model
comparison); chunked variants train on gold + predicted chains (like
`L_rec`/`L_pdec`), R-old on predicted only (faithful recipe). Chunked readout
adds zero parameters (reuses roles/W_in/head); overhead stays 1.13%.
Arm A numbers below are the faithful run's, cited labelled, not rerun.

### MSE trajectory: fix (1) went backwards

Final-50-step JEPA MSE (tf / final): B2 seed0 0.625 / 0.686, seed1 0.848 /
0.834, vs faithful B seed0 0.262 / 0.264, seed1 0.151 / 0.113. Logged points
(step 250/500/1000/1500/1999, final pass): B2 seed0 1.13/0.78/0.93/0.78/0.72,
seed1 0.33/2.73/0.45/0.83/0.78; faithful seed0 0.37/0.35/0.26/0.25/0.27,
seed1 0.65/0.45/0.31/0.17/0.12. Teacher-forced MSE also worsened, so this is
not rollout compounding: the TF predictor itself fit worse under M=4 +
scheduled feedback + five readout CEs sharing one backbone (total loss
10.2/15.5 vs faithful 3.3/1.7; `L_rec` 0.26/0.47 vs 0.001/0.001; predicted
latent std 0.55-0.62 vs 0.87-0.90). Whether M=4/scheduled-rollout or readout
interference dominates is not separated by this run (named next lever below).

### Readout accuracy by depth (n=1000, exact final token)

| Arm/readout (B2 joints) | seed | d2 | d3 | d6 | d8 |
|---|---|---|---|---|---|
| R-old pred | 0 / 1 | .046/.038 | .029/.033 | .030/.030 | .033/.033 |
| R-old gold | 0 / 1 | .023/.064 | .051/.065 | .030/.034 | .036/.050 |
| Chunk-full pred | 0 / 1 | .189/.063 | .093/.043 | .030/.029 | .042/.036 |
| Chunk-full gold | 0 / 1 | .999/.518 | .997/.274 | .058/.050 | .038/.045 |
| Chunk-local pred | 0 / 1 | .189/.063 | .093/.043 | .030/.038 | .028/.032 |
| Chunk-local gold | 0 / 1 | .999/.518 | .997/.274 | .079/.109 | .048/.073 |
| A plain LM (faithful, cited) mean | | 1.000 | 1.000 | 0.169 | 0.021 |
| B faithful pred (R-old) mean | | 0.385 | 0.298 | 0.057 | 0.036 |

Chunked readout on gold chains is near-perfect at trained depths on seed0
(d2/d3 0.999/0.997, `ans_*_gold` CE 0.012) — the mechanism can represent the
function — but collapses at depth 6 (full 0.058, local 0.079; per-token
emission accuracy only 0.40/0.45). Seed1 never converged even on gold
(d2 0.518). Within B2, chunked-local gold beats R-old gold at d6 by +5/+8pts;
both are far from the gate. Predicted-chain d6 is chance (0.03) for every
readout. Shuffle ablation: rolling the predicted chain collapses all
readouts to 0.016-0.052 at d3/d6 (latents still load-bearing). Halt acc d6
0.37 both seeds, still far below the 0.833 majority baseline. Gold latent
std 0.87-0.89 (no collapse); decoder grounding degraded vs faithful (above).

### Gates / verdict

- Gold readout depth6 >= 0.70: **fail** (best 0.109 vs 0.70; faithful 0.127).
- B2 predicted depth6 >= A+20pts (0.369) and >= 0.50: **fail** (0.030-0.042
  vs 0.369/0.50; A cited from faithful run).

Both fail -> **JEPA closed at faithful level too.** The chunked design as
implemented (full-chain and Markov-local scopes, gold+pred training) does
not fix depth generalization, and M=4 + scheduled rollout did not improve
predictor MSE. Confound stated plainly: joint training of three readouts on
one backbone degraded every shared component vs faithful B, so this run
does not cleanly isolate chunked-readout-only or predictor-fix-only effects.
Named next levers (not run): (a) predictor fix alone on the faithful
single-readout recipe; (b) chunked readout retrained on frozen faithful
latents (separate readout params, or backbone passes over cached chains);
(c) predictor capacity / training length. None is authorised by this result.

Commands (device cuda, RTX 5070 Ti, GPU free at launch, no kill/wait):
`.venv/bin/python -m pytest tests/test_step_jepa2.py -q` (10 passed; new
chunked tests `tests/test_step_jepa2.py:111,129`), ruff clean. Decisive:
two concurrent processes, `--arms b2 --steps 2000 --batch 64 --lr 1e-3
--eval-n 1000 --log-every 250`, seeds 0/1 separately -> `research/
step_jepa2_b2_seed{0,1}.json` (merged: `research/step_jepa2_b2_results.json`),
3077s/3087s per seed wall incl. eval. Files changed: `step_jepa2.py`
(chunked readout, old paths untouched), `tools/step_jepa2_action_test.py`
(arm b2), `tests/test_step_jepa2.py` (+2 tests). No commit, no production
config/code touched.

## V3 iteration: predictor-only isolation (2026-12-12)

Charge: v2 named readout interference as the un-isolated confound. Test it by
training the predictor with no readout losses at all, then training the readout
afterwards on frozen latents. Implemented in `tools/step_jepa2_action_test.py`
only (faithful module `step_jepa2.py` untouched; ruff check clean on the file,
one pre-existing format hunk in the B2 section left alone; `tests/test_step_jepa2.py`
10 passed). No commit, no production code/config touched.

### Training form (exact)

Phase 1 (`train_piso_step`, `:776`; `run_arm_piso`, `:1058`): backbone +
encoder + predictor + decoder, 2000 steps, batch 64, AdamW lr 1e-3 cosine to
10%, seeds 0/1 run sequentially solo on cuda, data stream `batch_rng(seed, step)`
identical to faithful/B2. Losses ON: `lambda_J`·JEPA-MSE (final rollout pass,
ramp over first 50% as faithful), SIGReg, `L_rec`, `L_pdec`, `L_done`, `L_cot`
(w=1). Losses OFF: every readout loss (`L_ans` computed for diagnostics only,
weight 0; no chunked readout terms). Predictor package as charged: M=4 draft
passes (B2's predictor fix) and output projection `w_out` re-initialised
`N(0, 0.05²)` (the production arm-C fix scale; faithful/B2 used default init).
Rollout structure kept faithful (S_ro=2: 1 teacher-forced + 1 Jacobi feedback
pass, no scheduled sampling) — B2's S_ro=3+scheduled-sampling is *not* carried
over, so vs faithful B the only changes are {M=4, w_out init scale, readout
losses removed}; vs B2 additionally {S_ro/scheduled removed, chunked readouts
removed}. `L_cot` is kept deliberately: it is a step-token trace loss, not a
readout loss, and the faithful pilot showed dropping it re-opens the op/arg
shortcut (JEPA MSE →0.01 with decode at chance) — keeping it keeps the faithful
comparison single-variable. Shortcut check on this run: `L_rec` final-50
0.0018/0.0010 (seed0/1) — decoder grounding intact, no shortcut.

Phase 2, readout-after (`ReadoutAfter`, `:851`; `train_readout_after`, `:956`;
`eval_readout_after`, `:1023`): the whole JEPA model is frozen
(`requires_grad_(False)`, eval mode). A v2-form chunked readout (local/Markov
scope: ≤4-token chunks, last-2-chunk window, window-local RoPE restart) is
trained with its OWN parameters — cloned roles, cloned `W_in`, deepcopy of the
backbone head (the v2 report's lever (b): the v2 readout's zero dedicated
parameters are exactly why it could not be frozen-trained). Frozen predictor
rollout chains (sequential, depths ≤3 train stream, seed-offset batches) and
gold encoder chains are generated per step under `no_grad`; loss = mean of
gold-chain and predicted-chain emitted-token CE, 1000 steps, batch 64,
lr 1e-3 cosine. Eval: greedy chunked generate on gold and predicted chains at
depths 2/3/6/8, n=1000/depth/seed, same eval sets (`Random(777000+d)`).
`P-JOINT-AUDIT` (readout CE at 0.1 weight) was **not run**: by decision time
GPU free memory had fallen to 7.9 GiB, below the ≥8 GiB supervisor gate for
GPU use, and the two charged arms had consumed the timebox. Stated, not assumed.

### MSE trajectories vs faithful / v2 (final-50 means unless noted)

| Arm | seed | JEPA TF | JEPA final | SIGReg | L_rec | L_pdec | Total (logged) |
|---|---|---|---|---|---|---|---|
| Faithful B (cited) | 0 | 0.262 | 0.264 | 0.048* | 0.001 | 0.235 | 3.3 |
| Faithful B (cited) | 1 | 0.151 | 0.113 | 0.035* | 0.001 | 0.088 | 1.7 |
| V2 B2 (cited) | 0 | 0.625 | 0.686 | — | 0.26 | — | 10.2 |
| V2 B2 (cited) | 1 | 0.848 | 0.834 | — | 0.47 | — | 15.5 |
| **P-ISO** | **0** | **0.108** | **0.088** | 0.035 | 0.0018 | 0.140 | 1.46 |
| **P-ISO** | **1** | **0.154** | **0.093** | 0.023 | 0.0010 | 0.062 | 1.30 |

*faithful SIGReg shown as mean of gold/pred components from the v1 table.
Logged JEPA-final points (step 0/250/500/1000/1500/1999): P-ISO seed0
1.85/0.22/0.32/0.24/0.13/0.09; seed1 1.49/0.47/0.33/0.25/0.18/0.07 — monotone
after warmup, no B2-style mid-training blowups (B2 seed1 hit 2.73 at step 500).
Latent std at readout-after eval: gold 0.89–0.95, predicted 0.82–0.83 (no
collapse, comparable to faithful).

### Readout-after accuracy by depth (n=1000, exact final token)

| Chains | seed | d2 | d3 | d6 | d8 |
|---|---|---|---|---|---|
| Gold | 0 | 0.601 | 0.187 | 0.124 | 0.043 |
| Gold | 1 | 0.394 | 0.199 | 0.358 | 0.149 |
| Predicted | 0 | 0.330 | 0.124 | **0.037** | 0.030 |
| Predicted | 1 | 0.548 | 0.172 | **0.048** | 0.039 |

References: faithful gold d6 0.042/0.127, faithful pred d6 0.062/0.051; v2
chunked-local gold d6 0.079/0.109, pred d6 0.030/0.038. Per-token emission
accuracy (depth 6): gold 0.244/0.242, predicted 0.177/0.216 — predicted-chain
tokens are nearly as accurate per token as gold, yet exact-final accuracy
collapses (0.037/0.048 vs gold 0.124/0.358): the last-token error induced by
rollout drift, not token emission per se, is what fails. Readout-after
training losses (final 50): gold CE 1.06/1.57, pred CE 1.68/1.35.

### Gates / verdict

- **Predictor isolation works if P-ISO JEPA MSE ≤ faithful 0.113 (seed-matched).**
  On the headline final-pass MSE: **pass both seeds** (seed0 0.088 ≤ 0.264 and
  ≤ 0.113; seed1 0.093 ≤ 0.113). On teacher-forced MSE: seed0 pass (0.108 ≤
  0.262), seed1 marginal miss (0.154 vs faithful 0.151, +0.003). Against v2 B2
  (0.686/0.834 final) isolation improves MSE 7–9×. **Interference confirmed as
  a cause of the v2 predictor degradation**, with the stated co-variables
  (M=4 + w_out init are part of the predictor package being isolated; the
  comparison cannot attribute the gain between "readouts removed" and those
  two changes — but B2 had M=4 too and still sat at 0.69–0.83, so readout
  removal is the dominant term by elimination).
- **Predicted depth6 ≥ 0.30 → two-stage revival path exists: fail**
  (0.037/0.048). ≥0.50 strong gate: fail by a wider margin.
- **If MSE still ≥0.5 under isolation, predictor capacity/objective is
  binding: not triggered** (0.088/0.093). The binding constraint has moved,
  precisely: readout depth-generalization on gold chains (d6 gold
  0.124/0.358, huge seed variance, still ≪0.70) plus rollout drift on the
  final token (predicted d6 ≈ chance despite per-token accuracy near gold).

**Verdict: isolation hypothesis confirmed; revival path not opened.** The
predictor was indeed being degraded by joint readout training, and a clean
two-stage split recovers faithful-level predictor MSE (better, on seed0).
But predicted depth-6 accuracy remains at chance (0.037/0.048 vs chance
0.031) because the readout-after stage cannot generalize its final-token
emission to depth 6 on drifted chains. JEPA remains closed for the synthetic
decisive metric; the named next lever is now readout-side only (depth-6
final-token generalization under chain drift — e.g. readout training with
depth curriculum on frozen chains, or gold/pred mixing ratios), which is a
new charge, not a continuation of this one. P-JOINT-AUDIT dose-response point
(not run, §above) remains the cheapest way to price readout interference
quantitatively if ever revisited.

Commands (device cuda, RTX 5070 Ti; GPU shared with night-supervisor
trainings ≥8 GiB free at each launch, nothing killed; runs sequential solo):
`.venv/bin/python -m pytest tests/test_step_jepa2.py -q` (10 passed), ruff
check clean on the touched file (one pre-existing format hunk in the B2
section left as-is). Decisive:
`tools/step_jepa2_action_test.py --arms piso --steps 2000
--readout-after-steps 1000 --seeds {0,1} --batch 64 --lr 1e-3 --eval-n 1000
--log-every 250` → `research/step_jepa2_piso_seed{0,1}.json` (+`.log`), merged
`research/step_jepa2_piso_results.json`. Wall: seed0 1252s total (phase1
1091.8s + readout-after 159.2s incl. eval), seed1 1102s (959.0s + 141.1s);
shell walls 20m55s/18m24s under contention (99% util mid-run). Files changed:
`tools/step_jepa2_action_test.py` (PISO section `:776` onward, main dispatch),
this report, results JSONs. `step_jepa2.py` untouched. No commit.

## V4 iteration: rollout-depth curriculum + readout-after on predicted chains (2026-12-12)

Charge: apply the named next lever to v3's two remaining failures. (1)
Predictor training unrolled as scheduled-sampling self-rollout to depth 6:
new `FaithfulStepJEPA.rollout_scheduled` (`src/dormouse_train/model/step_jepa2.py:362`)
feeds each step's own predicted priors with per-row probability `self_prob`
(gold otherwise; p=0 reproduces teacher forcing and p=1 closed-loop rollout
exactly — pinned by unit tests). `train_v4_step`
(`tools/step_jepa2_action_test.py:1174`) / `run_arm_v4` (`:1275`) train depths
1..6 (`gen_batch` gained `depth_min/depth_max`, default unchanged 1..3),
`sched_p` ramped 0->1 over the first 50% of 2000 steps, JEPA loss on the
sequential scheduled predictions (per-position pos1..pos6 logged). Predictor
package otherwise as P-ISO: M=4, `w_out` init std 0.05, lambda_J ramp 50%,
SIGReg + L_rec + L_pdec + L_done + L_cot; **no readout loss in phase 1**
(isolation preserved). (2) Phase 2 (`train_readout_after`, `:961`, now with
`depth_max`/`gold_weight` parameters): frozen predictor, chunked local
readout-after trained on FROZEN **predicted** chains at depths 1..6 only
(`gold_weight=0.0`, 1000 steps; gold-chain CE below is diagnostic only).
Eval adds per-position MSE (`eval_mse_by_position`, `:1242`: sequential vs
teacher-forced at d6/d8, n=1000) and halt/shuffle in `eval_readout_after`
(`:1035`). Same protocol/steps as v3 otherwise (batch 64, lr 1e-3, seeds 0/1).

### JEPA MSE by rollout position, depth-6 eval (n=1000)

| seed | chain | pos1 | pos2 | pos3 | pos4 | pos5 | pos6 |
|---|---|---|---|---|---|---|---|
| 0 | sequential | .083 | .139 | .235 | .350 | .502 | .681 |
| 0 | teacher-forced | .083 | .139 | .268 | .328 | .405 | .510 |
| 1 | sequential | .113 | .166 | .231 | .297 | .360 | .418 |
| 1 | teacher-forced | .113 | .180 | .402 | .458 | .486 | .529 |

Depth-8 sequential continues up: seed0 pos7/8 .850/1.102, seed1 .467/.519.
Final-50 training `jepa_pos1..6`: seed0 .086/.134/.232/.360/.498/.646,
seed1 .108/.160/.222/.303/.375/.413 (`jepa_seq` mean .229/.210 over
depths 1..6 vs v3 final-pass .088/.093 over depths <=3 Jacobi — not directly
comparable). Grounding intact (`L_rec` .0010/.0005, `L_cot` .569/.566, no
op/arg shortcut); latent std at d6 gold .956/.976, pred .932/.960 (no
collapse). Seed1's sequential MSE sits *below* its TF MSE at pos3-6: the
curriculum did adapt the predictor to its own priors (gold priors became the
OOD case), but absolute positional error still grows 4-8x from pos1 to pos6
on both seeds, TF included.

### Readout accuracy by depth (n=1000, exact final token)

| Chains | seed | d2 | d3 | d6 | d8 |
|---|---|---|---|---|---|
| Gold (OOD diagnostic, see below) | 0 | .166 | .171 | .115 | .075 |
| Gold | 1 | .189 | .161 | .151 | .069 |
| Predicted | 0 | .124 | .151 | **.083** | .030 |
| Predicted | 1 | .240 | .210 | **.068** | .037 |

Per-token emission at d6: gold .165/.183, predicted .202/.260 (v3:
gold .244/.242, pred .177/.216). References (v3): pred d6 .037/.048
(mean .043), gold d6 .124/.358. Caveat, stated plainly: in v4 the readout
never trains on gold chains (`ra_gold` diagnostic CE 4.52/4.79, vs v3's
trained 1.06/1.57), so v4 gold numbers are out-of-distribution for the
readout and the gold>=0.70 gate branch is not cleanly testable this run; the
predicted-chain gate needs no such caveat — those chains are exactly what
phase 2 trained on, and pred d6 is still .083/.068. Halt acc
(d2/d3/d6/d8): seed0 .500/.667/.900/.677, seed1 .500/.667/.874/.660 vs
majority .500/.667/.833/.875 — depth 6 (now in-distribution) beats majority,
d8 extrapolation does not. Shuffle ablation (rolled pred chain, n=250):
d3 .036/.028, d6 .044/.012 — chance; latents remain load-bearing.

### Gates / verdict

- **Pred d6 >= 0.30 -> revival path real: fail** (.083/.068, mean .076 vs
  v3 mean .043; +3pts for the full curriculum + pred-chain readout).
- **Gold d6 >= 0.70 but pred < 0.30 -> drift binding, stop: not triggered**
  (gold .115/.151, with the OOD caveat above; the pred<0.30 half holds by a
  wide margin on in-distribution chains).
- **MSE exploding after step 3 despite curriculum -> predictor
  capacity/objective binding: triggered.** Sequential MSE rises monotonically
  pos3->pos6 (.235->.681 seed0, .231->.418 seed1) and teacher-forced MSE
  rises too (.268->.510, .402->.529), i.e. later positions fit worse even
  with gold priors, despite training at depths 1..6 with own-prior feedback.

**Verdict: stop the JEPA line.** The named lever was applied at the full v3
protocol (2000 phase-1 + 1000 phase-2 steps, both seeds) and neither named
failure moved to gate range: rollout drift still compounds per position, and
the readout trained on frozen predicted chains to depth 6 still emits the
final token at .068-.083. Predictor objective/capacity at these depths is the
binding constraint on this evidence; no further JEPA iteration is authorised
by this result.

Commands (device cuda, RTX 5070 Ti, 15.4 GiB free at launch, seeds concurrent,
nothing killed/waited): `.venv/bin/python -m pytest tests/test_step_jepa2.py -q`
(13 passed: 10 existing + 3 new — scheduled-endpoint parity, grad through own
priors, gen_batch depth range 1..6; `tests/test_step_jepa2.py`), ruff check +
format clean on all touched files (one pre-existing format hunk in the piso
section joined in passing). Decisive:
`tools/step_jepa2_action_test.py --arms v4 --steps 2000 --readout-after-steps 1000 --seeds {0,1} --batch 64 --lr 1e-3 --eval-n 1000 --log-every 250`
-> `research/step_jepa2_v4_seed{0,1}.json` (+`.log`), merged
`research/step_jepa2_v4_results.json`. Wall 1374s/1376s per seed incl. eval
(phase1 1096s/1095s; readout-after + eval 271s/274s). Files changed:
`step_jepa2.py` (`rollout_scheduled`), `tools/step_jepa2_action_test.py`
(`gen_batch` depth range, `train_v4_step`/`run_arm_v4`/`eval_mse_by_position`,
readout-after params + halt/shuffle eval), `tests/test_step_jepa2.py` (+3),
this report, results JSONs/logs. No commit, no production code/config touched.

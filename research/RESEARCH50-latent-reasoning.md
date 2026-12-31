# RESEARCH50: latent reasoning and depth generalization (R07)

Date: 2026-12-13. Role: researcher R07, latent reasoning/planning.
Question: do continuous thought tokens beat explicit CoT on **depth
generalization** (train short chains, test longer chains), as opposed to
efficiency or in-distribution accuracy?

## Bold thesis

**Depth generalization is a supervision-geometry problem, not a
latent-vs-token problem.** Explicit CoT supervises every intermediate
state, so each trained step is anchored. Unsupervised continuous
thoughts drift: the predictor fits trained positions and compounds
error past them. The one training objective in the primaries that
anchors the full latent trajectory in a single stage is CODI
self-distillation: align the student's hidden state at the answer
position to the teacher's (explicit-CoT) hidden state, jointly trained.
Prediction, stated so it can fail:

> A CODI-trained latent arm, trained on chains of depth 1..3 only,
> extrapolates to depth 6 at or above the explicit-CoT arm plus 10
> points, seed-consistent. A Coconut-curriculum arm and a plain
> Huginn-style loop arm on the identical harness do not. If CODI does
> not clear that bar, the latent line closes: no further latent
> iteration is authorised by this result.

Corollary from Huginn: latent recurrence generalizes on the **pass
axis** (more iterations at test time), not on the chain-length axis.
Our own loop runs already show the pass axis moving while chain depth
stays closed. Anyone claiming depth generalization from Huginn alone
is measuring the wrong axis.

## Primaries cited

| Work | ID | Mechanism | What it actually shows |
|---|---|---|---|
| Coconut, Hao et al. 2024, COLM 2025 | arXiv:2412.06769 | Last hidden state fed back as next input embedding between `<bot>`/`<eot>`; multi-stage curriculum replaces one language step per stage with `c` continuous thoughts, optimizer reset per stage | GPT-2: ProsQA 97.0% vs CoT 77.5% (14.2 vs 49.4 tokens), ProntoQA 99.8% vs 98.8%, GSM8k 34.1% vs 42.9% (8.2 vs 25.0 tokens). Beats CoT only where planning/search dominates; still loses on GSM8k. Without curriculum it collapses to No-CoT level (14.4% GSM8k) |
| CODI, Shen et al. 2025, EMNLP 2025 | arXiv:2502.21074 | Single-stage joint training: teacher task explicit CoT (CE), student task latent thoughts from a learnable `<bot>`; L1 distillation loss aligns student/teacher hidden activations across all layers at the answer token; L = alpha*L_student + beta*L_KD + gamma*L_teacher | First implicit method to match explicit CoT-SFT on GSM8k at GPT-2 scale; 3.1x compression; +28.2% over prior SOTA (Coconut). Authors attribute the Coconut gap to curriculum forgetting across stages |
| Huginn, Geiping et al. 2025 | arXiv:2502.05171 | Pretrain-scale recurrent depth: prelude/core/coda, core adapter concatenates state + prelude embedding, RMSNorm rescaling, iteration count `r` sampled log-normal Poisson (mean 33, sigma 0.5), truncated backprop through last k=8 iterations | 3.5B params, 800B tokens. Accuracy rises with test-time recurrence (ARC, GSM8K-CoT, OpenBookQA curves to r=64), up to compute equivalent of a 50B model. This is pass-axis scaling on standard pretraining data, not chain-length extrapolation on trained reasoning chains |
| iCoT, Deng et al. 2024 (precursor, via Coconut) | arXiv:2405.14838 | Gradually internalize CoT by removing tokens from the front of the chain | Coconut's curriculum source; CODI's forgetting hypothesis targets this family |

What none of the primaries show: extrapolation from trained chain
depths 1..3 to unseen depths 6/8. Coconut trains stages covering all
6 ProsQA steps. CODI evaluates in-distribution GSM8k. Huginn varies
compute passes, not problem depth. The experiment below is therefore
stricter than every primary cited.

## Local baselines (why the bar is set here)

All numbers from `train/research/`, same harness family the decisive
experiment reuses (Z_64 chained arithmetic, train depths 1..3, test
2/3/6/8, n=500/depth, chance 0.0156, d=160 block):

- **Best local loop (B-none, residual + injection, no post-LN,
  fixed-6, per-pass CE): d2 .773 / d3 .377 / d6 .047 / d8 .033**
  (`LOOP-INJECT.md:250`). Seen depths nearly saturate; unseen depths
  are at chance. Injecting input fixes contraction signature, not
  depth generalization.
- **Scale does not rescue it.** LONG 20,000 steps: d6 max .084 across
  10 checkpoints, final .060 at d2 .998 / d3 .916 (`LOOP-INJECT.md:529`).
  PREINIT (same-task P=1 pretrain, then loop): d6 .044 at equal total
  steps. Do not budget a longer run expecting emergence.
- **Adapters and tape do not rescue it.** LOOPS-BEAT-DEPTH gate
  (beat DEEP8 at d6 and d8 by 3+ points, seed-consistent): FAIL.
  L2 tape d6 mean +0.7 pts with a negative seed-0 sign (`LOOPS-BEAT-DEPTH.md:121-127`).
  Tape fixes seen-depth learning (+9.2 pts at d2), nothing fixes
  unseen depths. DEEP8 itself is at chance on d6/d8, so the failure
  is the training-depth distribution, shared by every arm.
- **Faithful StepJEPA does not rescue it.** Gate (d6 at least 0.70 and
  at least A + 20 pts): FAIL, 0.057 vs 0.169 for plain LM
  (`JEPA-FAITHFUL.md:106-107`). Two named causes: predictor precision
  (JEPA MSE plateaus 0.11-0.26/dim, rollout compounds) and readout
  depth generalization (0.042/0.127 on gold chains at d6). V3
  isolation recovered predictor MSE (0.088/0.093) but predicted d6
  stayed at chance (0.037/0.048). V4 curriculum to depth 6 still
  failed (pred d6 .083/.068); verdict: stop the JEPA line as
  implemented there (`JEPA-FAITHFUL.md:512`). Any latent revival must
  beat this record, not rename it.
- **Latent compression carries ranking signal, loses identity.**
  LATENT-COMPRESS: next-paragraph macro AUC 0.688 (latent) vs 0.606
  (256-token hidden context), gate pass; position-conditioned token
  reconstruction 10.6% top-1 vs 30% gate, FAIL (`LATENT-COMPRESS.md:111-112`).
  Mean-pooling is the bottleneck, not the projection. Latent as
  auxiliary predictive signal survives; latent as token replacement
  for verbatim reconstruction does not.
- **Collapse signatures are measured, not hypothetical.** Skip-free
  pure loops with h0=0 give diff-input distance exactly 0.0 (input
  erased by construction). Spectral cap deepens contraction (x1.75
  distance when removed) without buying accuracy. Sampled-pass
  training to 32 destroys learning (norm explosion, loss stuck
  4.15-4.85); log-uniform cap at 8 partially rescues seen depths
  (d2 .336) but still fails d6 and pass scaling. Post-LN stabilizes
  passes and destroys seen-depth learning (.115 vs .773). The spec
  sheet below encodes each of these as a checkable invariant.

## Decisive experiment spec

One harness, one primary metric, pre-registered gates. Reuse
`tools/loop_inject_proto.py` data/protocol (Z_64 chained arithmetic,
add/sub 1..15, multiply 2..5, mod 64) and `tools/step_jepa2_action_test.py`
shuffle/probe patterns. No production code touched.

### Arms (iso-parameter within 2%, identical steps/batch/lr/data stream)

Block: d=160 pre-norm causal transformer, ALiBi, 332,544 params base.
Training: 4000 steps, batch 64, AdamW lr 3e-3 cosine to 0.1x,
train chain depths uniform 1..3, eval n=500/depth on fixed sets
`Random(777000+depth)`, seeds 0,1,2. Latent arms use `c=2` continuous
thoughts per replaced step (Coconut GSM8k setting) unless stated.

| Arm | Form | Role |
|---|---|---|
| A CoT | Plain LM, token CE on full explicit chain, greedy decode of intermediate values then answer | The bar. Thesis requires beating this |
| B Coconut | Multi-stage curriculum: stage k replaces first k language steps with k*c thoughts, `<bot>`/`<eot>`, optimizer reset per stage, loss on remaining tokens only | Primary 1 reproduction; predicted to fail depth gate (forgetting + drift) |
| C CODI | Joint single stage: teacher explicit CoT CE + student latent thoughts from learnable `<bot>`; L1 KD aligns all-layer hidden states at answer token; default weights alpha=gamma=1, beta=1 (ablate beta in {0.5, 2}) | Thesis arm; predicted to pass |
| D Loop | B-none champion: residual + input injection, no post-LN, fixed-6 train, per-pass CE, test P=8 | Local best; control for architecture-only latent iteration |
| E Pause | Discrete `<pause>` tokens, count matched to latent count, same curriculum as B | Isolates continuity from extra compute. If E matches C, continuity is irrelevant and the thesis dies even if C passes |

Cross-check (secondary, same seeds): repeat A vs C on the Z_32
register harness from `step_jepa2_action_test.py` (train 1..3, test
2/3/6/8, n=1000). Primary verdict rests on Z_64; Z_32 guards against
harness-specific artifacts.

### Metrics and gates (primary metric first)

1. **Depth gate (primary):** exact final-value accuracy at d6, P=8
   (latent arms: trained thought count, plus sweep below). PASS iff
   C beats A by at least 10 points on the 3-seed mean AND every seed
   beats A on that seed AND C d6 mean is at least 0.30 AND C beats
   A at d8 by at least 5 points. Threshold 0.30 sits above every
   local d6 record (best .084 checkpoint, .057 JEPA mean, .047 B-none)
   and below the old JEPA gate of 0.70, which no arm has approached.
2. **Seen-depth sanity:** C d2/d3 within 5 points of A mean. A latent
   win bought by collapsing seen depths is not a win.
3. **Thought-count sweep:** accuracy vs latent count k = 0..12 at d6
   (Coconut Fig. 3 protocol: fix `<eot>` position at inference).
   Report the full curve; a monotone rise then plateau is the Huginn
   signature, a cliff at trained length is memorization.
4. **Pass curve (arm D):** accuracy at P = 1..16, 32 at d6. Expected:
   flat at chance per local record. Included so a pass-axis gain is
   never misreported as depth generalization.
5. **Efficiency (secondary, never a substitute for gate 1):** tokens
   generated at inference (A vs B/C/E), wall-clock per eval batch at
   matched accuracy.

Statistical discipline: n=500/depth gives SE about 2.2 pts near
p=.4 and 0.9 pts near p=.04 per seed. The 10-point gate is roughly
4 SE on the mean; seed-consistency is required because local JEPA
runs showed seed swings of 40 points at d3 (0.096 vs 0.500). Any arm
with a dead seed (loss stuck above 3.0 at step 4000) is reported as
failed, not dropped.

### Stop rules

- C fails gate 1: thesis dead. Close the latent-reasoning line;
  remaining latent use is the auxiliary predictive objective only
  (supported by LATENT-COMPRESS AUC result).
- C passes gate 1 but E (pause) matches C within 3 points at d6:
  continuity claim dead; extra compute helps, latent form does not
  matter. Report as pause-token result, not latent reasoning.
- B passes and C fails: curriculum beats distillation at this scale;
  thesis inverted, CODI-at-scale claim does not transfer down.
- Any arm passes accuracy but fails the spec-sheet checker: FAIL
  overall (decorative or collapsed latents). Accuracy never overrides
  the checker.

## Spec sheet: latent collapse invariants and mandatory checker

No latent result is reportable until `tools/latent_verify.py` runs
green on the checkpoint. The checker is a gate, not a diagnostic:
exit code nonzero on any FAIL, JSON output archived with the run,
accuracy fields are not read until invariants pass. Thresholds are
anchored to measured healthy/failing values above.

| # | Invariant | Measurement | PASS band | Local anchor |
|---|---|---|---|---|
| 1 | Non-collapse, per-dim std | Batch std per latent dim, gold-encoder and predicted latents separately, at d3 and d6 | Median dim std at least 0.50; at most 5% of dims below 0.05 | Healthy 0.87-0.97 (JEPA-FAITHFUL); collapsed constant control is the failure mode SIGReg tests |
| 2 | Effective rank | Participation ratio (sum sigma)^2 / sum sigma^2 of latent batch matrix | At least 16 of 64 dims | Guards against rank-1 latents that pass std checks via one dominant direction |
| 3 | Step movement (not frozen, not noise) | Mean cosine distance between consecutive-step latents (flattened chain, as coded in JEPA eval) | In [0.10, 1.50]; FAIL below 0.05 (frozen) | Healthy gold 0.52-0.79, predicted 0.32-0.48 (JEPA-FAITHFUL); LATENT-COMPRESS consecutive 0.0191 is the frozen-mean-pool failure |
| 4 | Input determination | Two-input distance after 8 passes (different inputs) vs same-input distance (same input, perturbed latent start), pooled | Diff distance above 1.0 AND same-input below diff-input (relative diff at least 0.3) | A0 h0=0 pure: diff exactly 0.0. Injection arms: input-determined fixed point, same-input 0.13 vs diff 3.58 (LOOP-INJECT) |
| 5 | Gradient flow to first thought | Median Frobenius norm of d(CE at final pass)/d(h_1) on fixed d3 batch | At least 1e-3, and pass1/pass8 ratio at least 1e-3 | Pure arms attenuate 1.5-2x per pass, grad_h1 at most 1e-3 (vanishing); B-none 0.24. Healthy gradient with chance accuracy still fails gate 1, but vanishing gradient fails here first |
| 6 | Norm stability under iteration | Pooled state norm at P=32 vs P=8 (arm D) and latent norm vs thought count (arms B/C) | Ratio below 3.0 | CAP8 ratio 3.50 FAIL; MAX-to-32 norm 118 to 448 over passes. Post-LN passes this and fails seen depths; both halves required |
| 7 | State carriage (shortcut detector) | Linear probe: decode true intermediate register/value from latent at each position; plus aux probe on (op, arg) | Value probe at least 50% at d2/d3 AND above 3x chance at d6; FAIL automatically if value probe at chance while JEPA/distillation loss near zero | JEPA pilot shortcut: MSE to 0.01 with decode at chance, latents carried (op,arg) only. Fixed by L_cot + slow ramp. LATENT-COMPRESS token top-1 10.6% is the same detector at paragraph scale |
| 8 | Shuffle ablation (mandatory) | Roll predicted latent chain across batch before readout/answer head; also roll z_0; also zero-out thoughts | Shuffled accuracy within 5 points of chance; zeroed-thought accuracy drops at least 20 points vs intact | JEPA shuffle: 0.028-0.040 vs chance 0.031 (load-bearing). If shuffled matches intact within 10 points, latents are decorative: FAIL regardless of gate 1 |
| 9 | Counter check | Counters: latent forward passes executed, teacher loss, student loss, KD loss logged per step | All counters strictly positive and decreasing over training (final-50 mean below first-50 mean); missing counter aborts run | Dormouse rule: flag on means counter moved, else run does not start. KDA precedent: 3126 forward, 0 backward, all tests green |

Checker contract: `latent_verify.py --ckpt <path> --arm <A-E>
--seeds 0,1,2 --out research/latent-verify-<arm>.json` prints one
line per invariant (PASS/FAIL + measured value + band), writes JSON,
exits 1 on any FAIL. The experiment summary must quote the checker
file path next to every accuracy table. A run without a green
checker JSON is reported as "no result", not as a pass or a fail.

Known confounds the checker cannot see (state them in every report):
seed variance at this scale is large (JEPA d3 range 0.096-0.500);
mid-cosine checkpoints understate annealed endpoints (LOOP-INJECT
LONG note); harness parity between proto and production blocks must
be re-pinned by unit test if either changes (JEPA-FAITHFUL parity
test pattern).

## What would change the local roadmap

- C passes gates 1-2 with a green checker: CODI-style self-distillation
  becomes the named latent mechanism, curriculum Coconut is retired
  at this scale, and the next experiment is thought-count scaling
  (gate 3 curve) plus the Z_32 cross-check at production width.
- C fails, B fails, D replicates d6 at chance: depth generalization
  stays closed for latent and looped forms alike. Remaining open
  lever per local record is the training-depth distribution itself
  (train to 6, test 8 was never run because the beat-depth trigger
  never fired), not another latent variant.
- E matches C: invest in pause/filler compute allocation, drop the
  continuity claim.

## Reproduction sketch (to be written with the checker)

```
cd /home/sehaxe/dormouse2/train
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/latent_depth_proto.py \
  --steps 4000 --seeds 0,1,2 --batch 64 --lr 3e-3 --eval-n 500 \
  --arms A,B,C,D,E --out research/latent-depth-results.json
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/latent_verify.py \
  --ckpt <arm-ckpt> --arm C --seeds 0,1,2 \
  --out research/latent-verify-C.json   # must exit 0 before quoting accuracy
```

Sources: Hao et al., arXiv:2412.06769 (Coconut, Table 1 numbers);
Shen et al., arXiv:2502.21074 (CODI, 3.1x compression, +28.2%);
Geiping et al., arXiv:2502.05171 (Huginn, mean recurrence 33,
TBPTT k=8, 3.5B/800B tokens); local: `train/research/LOOP-INJECT.md`,
`LOOPS-BEAT-DEPTH.md`, `JEPA-FAITHFUL.md`, `LATENT-COMPRESS.md`.

## harness build (2026-12-13, CODI Z_64)

Files: `tools/latent_z64_proto.py` (harness, arms A-E), `tools/latent_verify.py`
(checker; `verify/` at repo root holds only `sparse_mass_oracle.py`, so checker
lives in `tools/` pending verify/ promotion). No src edits, no commit.

Spec mapping: generator/block reused from `tools/loop_inject_proto.py`
(`gen_batch` Z_64 add/sub 1..15, mul 2..5, mod 64; `LoopBlock` d=160 pre-norm
ALiBi). Train depths uniform 1..3, eval `Random(777000+depth)` n=500/depth.
Explicit chain `[BOS,v0,(op,arg,val)*,ANS]`, CE at arg positions; A eval is
greedy intermediate decode. Layout left-aligned (relative ALiBi distances
identical to loop_inject left-pad). Deviations, stated: CODI KD is L1 between
teacher/student `norm_f` hiddens at ANS (one block, so all-layer = this block);
thought inputs are previous-position hiddens via prefix forwards (Coconut
feedback); thought sweep is a single k-thought block before ANS (Fig.3 style);
checker inv5 uses grad wrt ancestor tensors (thought vecs / pass states /
detached input leaves for A/E) — stacked/sliced siblings are not in the loss
graph; inv9 requires KD counters only for arm C (other arms log their primary
CE as teacher/student). Params: 333,344 every arm (iso-parameter exact;
332,544 spec base + 480 BOT/EOT/PAUSE rows + 320 norm_f). Chance 1/64=0.0156.

Bugs found by smoke-C verify and fixed before any full run (flagged here per
protocol): shuffle-branch unpack in `forward_latent`; inv5 ancestor-grad
revision; A/E latent-input leaves; eval depths extended to include d1.

Smoke (CPU threads=4, 100 steps, seed0, eval-n=128; accuracies are smoke
artefacts, no claims): A wall 42.7s loss 3.746 d2/d3/d6/d8
.055/.039/.031/.008; B 44.2s 4.118 .031/.023/.047/.008; C 38.7s 7.901
.023/.039/.047/.016; D 28.0s 4.075 .039/.008/.039/.016; E 18.8s 4.129
.039/.031/.016/.031. CPU step mean 0.34s.

Selftests: `latent_verify --selftest` PASS = both negative controls FAIL
overall (untrained fails std/movement/input/grad/probe/shuffle/counters;
zeroed fails std/rank/input/grad/probe/shuffle/counters). Determinism: arm C
20-step CPU repeat cell identical param checksum (338.984455101192) and final
loss. Smoke-C verify (exit 1, `research/latent-verify-C-smoke.json`): PASS
input_determination, norm_ratio; FAIL std, rank, movement, grad_h1, probe,
shuffle_zero, counters (kd first50 .041 -> final50 .064). Expected at 100 steps.

Checker contract as spec: one line per invariant, JSON out, exit 1 on any
FAIL, accuracy null in JSON unless overall pass (accuracy-unread rule).
Full-run command (4000 steps, seeds 0,1,2, GPU1 pinned after verifying others
<2GiB; priority order A,C,E,B,D, 115min cap-stop between arms):
`CUDA_VISIBLE_DEVICES=1 .venv/bin/python tools/latent_z64_proto.py --steps 4000
--seeds 0,1,2 --batch 64 --lr 3e-3 --eval-n 500 --arms <ARM> --threads 4
--device cuda --thought-sweep --ckpt-dir runs/latent_z64/ckpts --out
runs/latent_z64/results-<ARM>.json`, verify per checkpoint immediately after
each arm. Pre-run wall ESTIMATE from GPU timing (A 0.136s/step, C 0.192s/step
at 100-step probe): A ~27min, C ~38min per 3-seed arm; CPU-equivalent ~340min
total. Decisive-run results follow in the next section.

## decisive run (2026-12-13, CODI Z_64 full)

Device/wall: GPU1 (RTX 5060 Ti) pinned after verifying other tenants at
1814MiB (<2GiB; never killed), threads=4, 4000 steps, batch 64, lr 3e-3,
seeds 0,1,2, eval n=500/depth. Order A,C,E,B,D (priority); verify ran
immediately after each arm, before any accuracy was read. Total wall 5533s
(92.2min): A train+eval 738s, C 2793s, E 1922s, verify ~9s/checkpoint.
CAPSTOP before B at elapsed 5533s (projected B 2200s exceeds the 115min cap
budget 6900s), so B and D are NOT RUN. Completed arms only below.

Verify verdicts (checker: `runs/latent_z64/verify-<ARM>-s<seed>.json`, quoted
next to this table per spec; exit 1 = FAIL overall, accuracy UNREAD):

| Arm | Seed | Verify | Failed invariants |
|---|---|---|---|
| A | 0,1,2 | FAIL | shuffle_zero_ablation (all 3 seeds; other 8 pass) |
| C | 0 | FAIL | state_carriage_probe, counters |
| C | 1 | FAIL | grad_h1, state_carriage_probe, shuffle_zero_ablation, counters |
| C | 2 | FAIL | grad_h1, counters |
| E | 0 | FAIL | std, grad_h1, state_carriage_probe, shuffle_zero_ablation |
| E | 1 | FAIL | std, rank, grad_h1, state_carriage_probe, shuffle_zero_ablation |
| E | 2 | FAIL | std, grad_h1, state_carriage_probe, shuffle_zero_ablation |
| B, D | 0,1,2 | NOT RUN | cap-stop (see above) |

C counters detail (s0): latent forwards 32000 positive, teacher
4.112->0.016, student 4.190->0.713 decreasing, but KD 0.043->0.675 increasing
— inv9 requires every counter decreasing, so C fails inv9 on all seeds.
No dead seeds: final losses A ~0.000/0.000/0.001, C 1.488/1.783/0.462,
E 1.580/1.781/1.634 (none stuck above 3.0).

Accuracy table (exact final value; ALL UNREAD — verify failed, per
accuracy-unread rule no numbers are quoted from `runs/latent_z64/results-*.json`):

| Arm-seed | d1 | d2 | d3 | d6 (primary) | d8 (secondary) |
|---|---|---|---|---|---|
| A s0,s1,s2 | UNREAD | UNREAD | UNREAD | UNREAD | UNREAD |
| C s0,s1,s2 | UNREAD | UNREAD | UNREAD | UNREAD | UNREAD |
| E s0,s1,s2 | UNREAD | UNREAD | UNREAD | UNREAD | UNREAD |
| B, D | NOT RUN | NOT RUN | NOT RUN | NOT RUN | NOT RUN |

Baselines (eval sets `Random(777000+depth)`, n=500): chance 0.0156 all
depths; majority d1 .030, d2 .030, d3 .036, d6 .034, d8 .034.

Gate/kill-rule verdicts, applied literally:
- Gate 1 (C d6 >= A+10pts mean, every seed C>A, C d6 mean >=0.30, C>A at d8
  by >=5pts): FAIL. Accuracy is UNREAD for both A and C (checker exit 1), so
  no accuracy condition can be certified; spec stop rule "any arm passing
  accuracy but failing the checker: FAIL overall" applies to C (and A).
- Gate 2 (seen-depth sanity): NOT EVALUABLE (UNREAD), moot after gate 1.
- Kill rule 1 (C fails gate 1 -> thesis dead, latent line closes, remaining
  latent use = auxiliary predictive objective only): TRIGGERED.
- Kill rule 2 (C passes but E within 3pts at d6 -> continuity claim dead):
  NOT EVALUABLE (C did not pass; both accuracies UNREAD). Closure rests on
  rule 1/checker, not on an E-match claim.
- Kill rule 3 (B passes, C fails -> thesis inverted): NOT EVALUABLE, B NOT RUN.
- Thought sweep (gate 3) and D pass curve (gate 4): computed inside results
  JSON for C/E where coded, but UNREAD with accuracy; D NOT RUN.

Artifacts (12MB): `runs/latent_z64/run_full.sh`, `run.log`, `results-A.json`,
`results-C.json`, `results-E.json`, `verify-{A,C,E}-s{0,1,2}.json`,
`ckpts/latent-{A,C,E}-s{0,1,2}.pt`. To finish B and D later:
`CUDA_VISIBLE_DEVICES=1 .venv/bin/python tools/latent_z64_proto.py --steps 4000
--seeds 0,1,2 --batch 64 --lr 3e-3 --eval-n 500 --arms B --threads 4 --device
cuda --thought-sweep --ckpt-dir runs/latent_z64/ckpts --out
runs/latent_z64/results-B.json` then same with `--arms D` (no sweep needed),
each followed immediately by `tools/latent_verify.py` per checkpoint.
Confounds (spec): seed variance large at this scale; checker inv8 for arm A
zeroes value tokens while ops/args remain in prompt (A fails inv8 only);
inv9 KD-decreasing requirement fails C by construction tendency as teacher
fits faster than student (KD .043->.675). These are checker-design notes for
any future revision; under the pre-registered checker the verdict above stands.

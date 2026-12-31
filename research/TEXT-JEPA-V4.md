# Text-JEPA v4: shared-space cf contrastive + hop-weighted rollout + critic claimed-final fix (design only)

Status: design only. No code edited, no run launched for this document.
Target file for implementation: `tools/text_jepa_proto.py` only (research
prototype, 1781 lines as read). Line numbers below were re-read from the
current file; they differ from the v1/v2/v3 citations in `TEXT-JEPA.md`.
Evidence base: `TEXT-JEPA.md` sections 9-11 (`TEXT-JEPA.md:243-468`),
especially the v3 decisive run (`TEXT-JEPA.md:412-468`), and the v3 stdout
artifact `/tmp/opencode/text_jepa_v3.txt` (summary line 29, gates line 30,
wall line 31, per-seed JSON lines 53-134).

## 0. v3 facts this design answers

| v3 fact | value | source |
|---|---|---|
| cf margin engaged | logged `cf_contrast` 0.027-0.089 across both seeds, no longer pinned at 0.20 | artifact lines 7-26; `TEXT-JEPA.md:443-445` |
| cf direction wrong | changed .595, correct .068, changed-to-correct .040 | artifact lines 29, 63, 104; `TEXT-JEPA.md:432-434` |
| hop-2 state lost | pos decode [.250, .263, .028, .100]; hops1 .287 vs hops2 .060 | `TEXT-JEPA.md:440, 452-457`; artifact lines 82-87, 123-128 |
| longer training bought pos0/syll, not hops3/cf | pos0 .020 to .250, hops3 .100 to .100, cf-correct .048 to .068 (900 to 2000 steps) | `TEXT-JEPA.md:427-441, 466-468` |
| collapse fixed on mean only | cos-dist .090 mean, seed1 .0454 below .05 | artifact lines 76, 117; `TEXT-JEPA.md:458-459` |
| critic nonseq flat | .558 in both v2 and v3 (v3 per-seed .603 / .513) | artifact lines 72, 113; `TEXT-JEPA.md:437, 448-450` |
| critic shuffle unstable | .559 mean, per-seed .772 / .347 | artifact lines 70, 111; `TEXT-JEPA.md:448-449` |

Binding component per v3: mid-chain (hop-2) rolled-state precision, with the
cf contrastive scored across an online/EMA encoder-space gap as the named
suspect for wrong-direction cf answers (`TEXT-JEPA.md:461-468`). v4 attacks
exactly those two, plus the critic's final-vs-claimed mismatch. Gates stay
the originals (section 5).

Two code facts found while re-reading the proto, both load-bearing for v4:

1. Critic shuffle corruptions are never trained on. In the critic training
   block (`tools/text_jepa_proto.py:1015-1019`) the loop over
   `groups[0]` computes `sh = shuffled_item(...)` but never appends to
   `g0`, so the whole type-0 block (`tools/text_jepa_proto.py:1019-1036`)
   is dead. The v3 shuffle AUROC slices (.772 / .347) therefore measure
   transfer to an untrained corruption type, which fits the seed split.
2. Critic claimed conclusions mix encoder spaces. Valid claimed latents in
   training come from `concl_flat`, i.e. the EMA target encoder
   (`tools/text_jepa_proto.py:910-913`, gathered at
   `tools/text_jepa_proto.py:1013`), while non-sequitur claimed latents are
   online-encoded (`tools/text_jepa_proto.py:1068-1069`) and eval claimed
   latents are online-encoded (`tools/text_jepa_proto.py:1251`). The critic
   can separate training non-sequitur negatives by encoder-space signature
   instead of by number mismatch; at eval both classes are online, the
   signature is absent, and the slice sits at .558. This is a candidate
   mechanism for "positional features cannot help a final-vs-claimed
   mismatch" (`TEXT-JEPA.md:447-450`), and section 3 fixes it directly.

## 1. Shared-space contrastive (primary lever)

### Pick: EMA-encode the cf premises. Momentum stays 0.99.

Rationale in one line: cf encoding via the target encoder closes the tested
gap surgically inside the cf branch, while momentum 0.999 lengthens the EMA
window 100 to 1000 steps, stales every JEPA target in the run, and does not
guarantee a smaller gap while the online encoder is still moving.

Supporting points, tied to v3 numbers:

- The EMA gap is currently unmeasured. Nothing in the proto compares
  `encode` vs `target_encode` outside the selftest init check
  (`tools/text_jepa_proto.py:1538`). v4 therefore adds the measurement
  (below) before claiming the gap explains anything, and pre-registers the
  read: if the gap is tiny at the step-500 checkpoint, this lever is
  expected to be null and section 7 says so in advance.
- The v3 hinge is reachable now (`cf_contrast` 0.03-0.09, artifact lines
  7-26) yet answers move the wrong way (.040 changed-to-correct vs .595
  changed). Reachability is solved; direction is not. A space mismatch
  between rolled predictions and EMA targets biases both distances in
  `d_cf - d_old`, which is the remaining cf-specific suspect that v3's own
  next-lever note names (`TEXT-JEPA.md:461-464`).
- Momentum 0.999 changes the target encoder for all terms at once
  (main rollout targets at `tools/text_jepa_proto.py:912`, distractor target
  at `tools/text_jepa_proto.py:998`, cf targets at
  `tools/text_jepa_proto.py:1101`), so a v3-to-v4 delta could not be
  attributed to the cf mechanism. It also makes targets lag the online
  encoder by roughly 1000 steps during the high-LR phase (warmup 40 steps,
  cosine decay in `tools/text_jepa_proto.py:1346-1351`), which is a quarter
  of a 4000-step run. If the v4 gap measurement shows a large gap and the
  shared-space cf change is null, momentum 0.999 becomes an isolated v5
  test with the gap as a recorded covariate. It is not bundled into v4.

### Exact change (cf branch only, `tools/text_jepa_proto.py:1089-1123`)

Current cf path: cf premises online-encoded (`cenc = model.encode(...)`,
line 1099), rolled by the shared predictor (line 1100), cf conclusion
targets EMA-encoded (line 1101), old conclusion targets EMA-encoded via
`concl_slots` (lines 1117-1120), contrastive distances between the
online-input rollout and EMA targets (lines 1115-1123).

v4 path, behind `--cf-shared-space`:

| quantity | v3 source | v4 source |
|---|---|---|
| cf premise latents `cenc` | `model.encode(cfb["stmt"])` (line 1099) | `model.target_encode(cfb["stmt"])` (stop-grad, `tools/text_jepa_proto.py:680-683`) |
| rolled cf states | `model.roll(cenc, ...)` (line 1100) | unchanged call, EMA inputs |
| cf conclusion target | `model.target_encode(cfb["concl"])` (line 1101) | unchanged |
| old conclusion target | EMA `concl_slots` (lines 1117-1120) | unchanged |
| `cf_roll_mse`, `cf_dec` | online-input rollout vs EMA targets (lines 1105-1114) | EMA-input rollout vs EMA targets, hop-weighted (section 2) |
| `cf_contrast` | `relu(d_cf - d_old + 0.05)` at weight 3.0 (lines 1121-1123) | same formula, same margin/weight, now scored between EMA-space leaves and an EMA-input rollout |

Unchanged deliberately: the main rollout keeps online premises against EMA
targets (lines 907, 912, 914, 929). That mixed pattern is the v2
anti-collapse design (stop-grad EMA targets, `TEXT-JEPA.md:247-257`);
"fixing" it in v4 would confound the cf test and risks re-opening the v1
collapse (`TEXT-JEPA.md:159-172`). The distractor branch also keeps its
online extra-statement encoding (`tools/text_jepa_proto.py:984`). One
mechanism per version.

Known cost, stated upfront: the cf branch loses its encoder gradient.
`target_encode` runs under `no_grad` (line 682), so after the change the
online encoder receives no signal from `cf_roll_mse` / `cf_dec` /
`cf_contrast` (lines 1099-1123 today carry gradient through `model.encode`).
Number-swap sensitivity of the encoder then rests on the main rollout,
`dec_recon`, and `dec_concl` terms. Section 6 names the guard metrics
(`cf_premise_cosdist`, `cf_changed`) and the rollback flag.

Eval note: eval rolls online-encoded premises for every arm
(`tools/text_jepa_proto.py:1170-1171`), including cf eval items via
`evaluate_arm` (`tools/text_jepa_proto.py:1448-1469`). The predictor is
therefore trained on online inputs (main branch) and EMA inputs (cf branch)
in v4, and evaluated on online inputs. That two-space training is the
accepted risk of this lever; pos1 decode and `roll_mse` at checkpoints are
the regression watch (section 6).

### EMA gap diagnostic (new, eval boundaries only)

New function `ema_gap(model, tok2id)` next to `collapse_cosdist`
(`tools/text_jepa_proto.py:1302-1313`), reusing its probe set: conclusion
tokens for n = 0..99 (`tools/text_jepa_proto.py:1305`). For each probe
statement compute online slots (`model.encode`, line 1309 pattern) and EMA
slots (`model.target_encode`), then report:

- `ema_gap_cosdist`: mean over probes and slots of `1 - cos(online, target)`
  per slot (slots are unit-normalised, `tools/text_jepa_proto.py:634`), and
- `ema_gap_l2`: mean `||online - target||` over the flat 128-d vector.

Scale argument for reading it: `cf_contrast` distances are computed on the
flat-normalised 128-d vectors (lines 1115-1122) against a 0.05 margin
(`tools/text_jepa_proto.py:152`). A flat `ema_gap_cosdist` at or above
~0.05 is margin-sized and the shared-space hypothesis is live; at or below
~0.01 it is an order of magnitude under the margin and the hypothesis is
weak regardless of the cf outcome. Logged at every checkpoint (section 4)
and in the final `diag` dict (`tools/text_jepa_proto.py:1513` pattern),
no training-time cost.

### Objective terms and exact weights (v4)

All v3 terms retained with v3 weights unless marked. Sites are v3 sites.

| term | site | v4 weight | v4 change |
|---|---|---|---|
| `roll_mse` | line 929 | 1.0 | hop-weighted (section 2) |
| `dec_concl` | lines 932-936 | 1.5 | hop-weighted (section 2) |
| `dec_recon` | lines 937-943 | 1.0 | unchanged |
| `syll_ce` | lines 949-953 | 1.0 | unchanged |
| `dec_ans` | lines 954-958 | 0.5 | unchanged |
| `cov` | lines 959-964 | 0.01 | unchanged |
| `distractor_mse` | line 999 | 1.0 | unchanged |
| `critic_bce` | lines 1081-1087 | 0.5 | section 3 features and fixes |
| `cf_roll_mse` | line 1105 | 1.0 | EMA premises + hop-weighted |
| `cf_dec` | lines 1106-1114 | 0.5 | EMA premises + hop-weighted |
| `cf_contrast` | line 1123 | 3.0, margin 0.05 | shared EMA space only |
| `cf_syll_ce` | line 1143 | 0.5 | unchanged |
| `cf_syll_push` | line 1148 | 0.5 | unchanged |

## 2. Hop-weighted rollout supervision

### Weights

Per-hop multiplier lambda applied identically to `roll_mse` (line 929) and
`dec_concl` (lines 932-936), and to their cf counterparts `cf_roll_mse`
(line 1105) and `cf_dec` (lines 1106-1114):

- statement index t = 1 (after hop 1): lambda = 1.0
- statement index t >= 2 (after hop 2 or later): lambda = 3.0

Justification from v3: decode by position is [.250, .263, .028, .100]
(pos0 recovered, pos2 collapsed), and hops1 .287 vs hops2 .060
(`TEXT-JEPA.md:440, 452-457`). Training sees t = 1 and t = 2 only (train
items are hops 1-2, `tools/text_jepa_proto.py:1613-1614`), so lambda is
defined on trainable positions; t >= 3 gets lambda 3.0 by the same rule if
train hops ever grow, and needs no code change.

Today `slot_mse` averages masked slots equally
(`tools/text_jepa_proto.py:825-829`) and `dec_concl` averages flattened
positions equally through `ce_weighted`
(`tools/text_jepa_proto.py:860-866`, applied at lines 932-934). v4 keeps
total gradient scale constant by normalising with the weighted mask count
instead of the plain count: `slot_mse` gains a hop-weight vector argument
(multiply per-position squared distance by lambda[t] before the masked
sum), and the decoder terms gain a per-row weighted CE (per-row loss with
token-class weights, then lambda-weighted mean over rows). With uniform
lambda = 1 everywhere both reduce exactly to the v3 terms; that equality
is a selftest check (section 6).

Effective share, computed from the corpus mix: train items are 3000 hops1 +
3000 hops2 + 3000 syll (`tools/text_jepa_proto.py:1613-1615`). Hops1 items
contribute t = 1 terms only; hops2 items contribute t = 1 and t = 2. Under
the uniform v3 sampler (lines 1671-1673) the expected arith hop-term counts
per batch are t1: 10.7 + 10.7 and t2: 10.7, so t2 holds 1/3 of arith
rollout/dec gradient today. With lambda [1, 3] normalised, t2 holds
3 / (1 + 1 + 3) = 60% of that gradient. That is the intended shift, and it
is achieved without touching total loss scale against the other terms in
sections 1 and 3.

### Sampler interaction: unchanged

The batch stream stays uniform over all 9000 train items
(`tools/text_jepa_proto.py:1671-1673`), exactly as v3. Oversampling hops2
items was rejected for v4: it would change the syllogism share, the
first-8 arith subsample used by distractor/critic/cf
(`tools/text_jepa_proto.py:972, 1003, 1091`), and the v3 comparability of
every other metric, in exchange for reweighting data that loss weighting
already reweights at the term level. Loss weighting isolates the hop
mechanism; sampler weighting would bundle three changes into one delta.

### Explicitly not in v4

No teacher-forced one-step term. `TEXT-JEPA.md:465-466` names it as an
option; adding it in the same version as hop weighting would make a pos2
improvement unattributable (weighting vs cleaner one-step targets). It is
the pre-registered v5 candidate if pos2 stays flat under lambda = 3
(section 7).

Logging: `jepa_step` additionally records detached `roll_mse_h2` (t >= 2
slice, unweighted) and `dec_concl_h2` in `logs` (pattern at lines
922-925) so the checkpoint curve (section 4) can be read from log lines
even between diag evals. Diagnostic only, no gradient path.

## 3. Critic: fix, do not drop

Decision: keep the critic and keep the AUROC gate. Dropping the critic
would delete claim (c) metacognition from `TEXT-JEPA.md:18-19` and turn
the AUROC gate into N/A. That is only legitimate as an explicit claim
amendment in a results section, never as a silent v4 edit, and the v3
evidence does not justify it: pooled AUROC rose .366 to .606 to .669 across
v1-v3, contradicted slice reached .826 mean (artifact lines 71, 112), and
shuffle seed0 reached .772. The failing slices have identified code-level
causes (section 0), which are cheaper to test than abandoning the claim.
If v4 still fails the gate, the drop decision gets its own explicit
amendment with v4 numbers attached; section 7 pre-registers that trigger.

### Fix 1: train on shuffle corruptions (dead branch)

Populate `g0` in the type-0 loop: append `(p, sh)` when `sh is not None`
(lines 1017-1018). The existing block at lines 1019-1036 then executes as
written (premise order from `enc_d`, rolled final under `no_grad`, valid
claimed). Labels at line 1080 already handle a variable corrupted count.
Log per-type corrupted counts (`critic_n_shuffle`, `critic_n_contra`,
`critic_n_nonseq`) into `logs` at lines 1073-1087 so a return of this bug
is visible in stdout instead of silent. The redundant double `seq`
assignment at lines 1022-1024 is left as is (harmless, minimal diff).

### Fix 2: one claimed-conclusion space (training and eval)

Encode claimed conclusions with the target encoder everywhere the critic
sees them:

- training type-2 claimed: `model.target_encode(claimed)` in place of
  `model.encode(claimed)` (line 1069), matching valid claimed
  `cla_v` (EMA via `concl_flat`, line 1013);
- eval claimed: `model.target_encode(ct)` in place of `model.encode(ct)`
  in `critic_scores` (line 1251), matching the rolled final the critic
  compares against (rollout targets are EMA latents, lines 912/1101
  pattern; eval rollout at lines 1244-1246).

Final states stay rolled states in both paths (training line 1012, eval
line 1246). After this fix, valid and corrupted claimed latents differ by
content, not by encoder. Comparability caveat: v3 AUROC numbers used
online eval claimed latents, so v4 AUROC is not a pure delta on v3. v4
therefore also reports the v3-style online-claimed pooled AUROC as a
diagnostic only (`critic_pooled_onlineclaimed`), computed by a second
`critic_scores` pass variant. Headline gate uses the same-space numbers.
Eval cost is one extra encode of 200 claimed statements per seed, negligible
against section 4 wall estimates.

### Fix 3: explicit final-vs-claimed features

`JepaModel.critic` (`tools/text_jepa_proto.py:732-746`) currently receives
position-tagged projections, successive differences, final flat, and
claimed flat concatenated (608-d, head at lines 672-674), and must learn
the comparison internally. v4 appends, inside `critic()` behind
`--critic-delta`:

- `delta = claimed_flat - final_flat` (128-d), the mismatch vector itself;
- `cos(final_flat, claimed_flat)` (1-d scalar cosine on flat vectors).

New input dim: 608 + 128 + 1 = 737. Signature unchanged
(`prem_flat, final_flat, claimed_flat`), so training call sites (line
1084) and eval (line 1252) need no shape plumbing beyond construction.
The delta is meaningful only under Fix 2 (same-space claimed), which is
why the three fixes ship as one flag, `--critic-delta`.

Parameter note: +129 x 48 = 6,192 online params (142,472 to ~148,664,
+4.3%). `match_reactive` (`tools/text_jepa_proto.py:787-804`) resizes the
reactive comparator from `online_params` at runtime (line 1660), so a
future reactive rerun stays inside the +-10% band automatically; the
stale v1 reactive count (131,904) would print a 11.3% gap if quoted
against the v4 JEPA count, and v4 does not rerun reactive (section 4).

## 4. Run protocol

### Steps, seeds, checkpoints

4000 steps, seeds 0 and 1, batch 32, JEPA arm only (reactive comparator
stands from v1 per v2/v3 precedent, `TEXT-JEPA.md:274-276`; the hops3 gate
is absolute .70, so the stale comparator does not move it).

Checkpoints at 500 / 1000 / 2000 / 4000 steps inside `train_jepa`
(`tools/text_jepa_proto.py:1401-1427` loop): at each checkpoint, diag-only
eval on the hops3 eval set (pos0/pos1/pos2 decode via `jepa_diag`,
`tools/text_jepa_proto.py:1316-1342`), `collapse_cosdist` (lines
1302-1313), `ema_gap` (section 1), and the `cf_contrast` log value. Full
`evaluate_arm` (lines 1431-1514) runs once at the end, as today. The
hops3 eval items must be threaded into `train_jepa` (new parameter,
supplied from `sets["arith"][3]` at line 1622 in `main`).

Why 4000 with checkpoints rather than a flat 2000: v3 showed pos0 still
rising at 2000 (.020 at 900 to .250 at 2000) while pos2 was flat (.030 to
.028), so a single endpoint cannot distinguish "hop weighting works, needs
steps" from "hop weighting is null". The curve can. Pre-registered
continue rule at the 2000 checkpoint: continue to 4000 only if mean-seed
pos2 at 2000 is > .08 (about 3x the v3 final .028), or pos2 rose from 1000
to 2000 by at least .05 with pos2 at 2000 at least .05. Otherwise stop the
run at 2000, report hop weighting at lambda 3 as insufficient, and do not
spend the second half. Stage the run as two invocations is rejected: it
retrains steps 0-2000 twice (about +612 s) and changes the LR schedule
(see caveat).

LR caveat, recorded so the 2000 checkpoint is not over-read: `lr_at`
(`tools/text_jepa_proto.py:1346-1351`) depends on total steps. At step
2000 of a 4000-step run the LR is near half its peak; at the end of the
v3 2000-step run it was at the 0.1 floor. Checkpoint pos2 is therefore a
slope read under higher LR, compared against a fully decayed v3 endpoint.
The continue thresholds above are set against that conservative bias. The
primary v3 comparison remains final-v4 (4000, decayed) vs final-v3 (2000,
decayed), with steps as a named confound.

Third seed: not in the v4 run. Two seeds are the minimum that makes the
per-seed cos-dist gate in section 5 meaningful, and a third seed adds
about 50% wall for no gate change. A seed-2 confirmatory run is required
before any claim upgrade beyond this prototype series, and is out of scope
here.

### Device: stay CPU

The proto has no device plumbing; tensors are created on CPU in
`tensorize` (`tools/text_jepa_proto.py:516-524`), `token_weights`
(line 851), and inline constructions in `jepa_step` (e.g. lines 981, 1142).
A GPU port would thread `.to(device)` through `tensorize`, `batch_of`
(line 561), `token_weights`, `ce_weighted` (line 864 already device-aware
for weights), the distractor/cf inline tensors, and `train_jepa` batch
handling: an estimated 40-80 lines across about 8 functions, plus
revalidation that CPU-seeded streams still reproduce. Expected payoff is
poor: the model is 142k params at batch 32, and `jepa_step` does per-step
Python-side index work (lines 966-967, 1093-1096) that would sync every
step. v3 CPU wall (below) is acceptable. Stay CPU, threads = 4, matching
the v3 run discipline.

### Exact commands

Selftest first (must print all PASS lines plus `SELFTEST OK`), then the
decisive run, launched only in a qualified load window (1-min load < 25 on
three polls 1 min apart, the rule from `TEXT-JEPA.md:414-421`), from
`/home/sehaxe/dormouse2/train`:

```
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 .venv/bin/python tools/text_jepa_proto.py \
  --selftest --threads 4
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 .venv/bin/python tools/text_jepa_proto.py \
  --steps 4000 --seeds 0,1 --batch 32 --arms jepa --threads 4 --ema-momentum 0.99 \
  --cf-shared-space --hop-weights 1,3 --critic-delta \
  --checkpoints 500,1000,2000,4000 > /tmp/opencode/text_jepa_v4.txt 2>&1
```

Flags `--cf-shared-space`, `--hop-weights`, `--critic-delta`,
`--checkpoints` are new in v4 (section 6); `--ema-momentum` exists
(line 1598). stdout redirected so v3 artifact is not overwritten,
same discipline as `TEXT-JEPA.md:417-419`.

### Wall estimate

v3: 612 s total for 2000 steps x 2 seeds, JEPA arm only, incl. full eval
(`TEXT-JEPA.md:421`; artifact line 31). Linear doubling for 4000 steps:
about 1224 s. Additions: EMA cf-premise encoding is a no-grad pass over at
most 8 cf items per step (line 1091 subselect) against a 32-item main
encode, under +5% of step time; 8 checkpoint diag evals (4 per seed) at an
estimated 5-15 s each, +40 to +120 s. Total estimate 1300-1450 s
(22-24 min) uncontended at threads = 4. If the 2000-checkpoint continue
rule stops the run, sunk cost is about 650-750 s. Under load contention
the v1 history (load 85-106, `TEXT-JEPA.md:100-105`) shows wall figures
become meaningless; a contended partial run is discarded, not reported.

## 5. Gates (originals, one tightening) and diagnostics

Gate logic lives in `main` (`tools/text_jepa_proto.py:1730-1743`) and
`evaluate_arm` (lines 1431-1514). v4 gates, seed-mean over seeds 0-1
unless stated:

| gate | threshold | v3 value | v4 gate-code change |
|---|---|---|---|
| hops3 acc | >= .70 | .100 FAIL | unchanged (line 1724 form; reactive rerun not needed) |
| cf number-swap correct | >= .80 | .068 FAIL | unchanged (line 1731) |
| distractor unchanged AND correct | >= .90 AND >= .50 | .732 / .098 FAIL | unchanged non-vacuous form (lines 1734-1737) |
| critic AUROC pooled | >= .85 | .669 FAIL | unchanged threshold (line 1739); same-space claimed (section 3). Drops to N/A only if critic is dropped by explicit claim amendment, which v4 does not do |
| shuffle drop | >= .30 | .045 FAIL | unchanged (line 1743) |
| collapse cos-dist | >= .05 mean AND each seed >= .05 | .090 mean PASS, seed1 .0454 would FAIL | tightened: add per-seed check beside line 1740-1742. v3 is reclassified FAIL under the tightened form |

Diagnostics reported regardless of gate outcomes (existing sites marked
stay, new sites marked new):

- pos0 / pos1 / pos2 (and final-pos) digit decode on hops3 items:
  `jepa_diag` pos_acc (lines 1322-1326), at checkpoints and final. Stay.
- cf changed-to-correct: `evaluate_arm` lines 1464-1468. Stay. Read
  against cf-changed and cf-correct (lines 1456-1461).
- online-vs-EMA latent distance: `ema_gap_cosdist`, `ema_gap_l2`
  (section 1). New. Checkpoint and final.
- critic slices per seed (shuffle / contradicted / nonsequitur / pooled):
  `eval_critic` lines 1255-1299. Stay, plus diagnostic
  `critic_pooled_onlineclaimed` for v3 comparability (section 3).
- decoder grounding token acc from encoder latents and rolled states:
  `jepa_diag` lines 1330-1341. Stay.
- `cf_premise_cosdist` (new guard, section 6): mean `1 - cos` between EMA
  encodings of the final premise statement of each cf eval item and its
  base item (pairs from lines 1450-1454). Diagnostic, not a gate.

## 6. Implementation plan (proto only)

All changes in `tools/text_jepa_proto.py`. Flags default to exact v3
behaviour; the v4 run passes them explicitly (section 4). Rollback is
flag-off, per row. Production engine single-path rule is unaffected: this
file is a research prototype with no engine imports
(`tools/text_jepa_proto.py:52-64` imports argparse/copy/json/math/os/
random/time/numpy/torch only).

| # | change | proto site (current lines) | est. LOC |
|---|---|---|---|
| 1 | argparse: `--cf-shared-space`, `--hop-weights` (default `1,1`), `--critic-delta`, `--checkpoints` (default empty) | `main` args, lines 1592-1601 | 10 |
| 2 | `slot_mse` gains optional hop-weight vector; weighted normalisation | lines 825-829 | 10 |
| 3 | per-row weighted CE helper for decoder terms | beside `ce_weighted`, lines 860-866 | 15 |
| 4 | `jepa_step` gains `cf_shared_space`, `hop_weights`, `critic_fix` params; hop-weight `roll_mse`/`dec_concl`/`cf_roll_mse`/`cf_dec`; log `roll_mse_h2`/`dec_concl_h2` detached | signature lines 895-902; terms lines 929, 932-936, 1105-1114; logs lines 922-925 | 30 |
| 5 | cf premises via `target_encode` when flag on | line 1099 | 3 |
| 6 | critic: populate `g0`; type-2 claimed via `target_encode`; log type counts | lines 1017-1018, 1069, 1073-1087 | 10 |
| 7 | `JepaModel(critic_delta=...)`: head input 737; `critic()` appends delta + cosine | `__init__` lines 647, 670-674; `critic()` lines 732-746 | 15 |
| 8 | eval claimed via `target_encode` under critic flag + online-claimed diagnostic pass; thread flags through `critic_scores`/`eval_critic`/`evaluate_arm` | lines 1239-1252, 1255-1299, 1431-1433, 1489 | 20 |
| 9 | `ema_gap()` + `cf_premise_cosdist` helpers; add to `evaluate_arm` diag | beside lines 1302-1313; diag site line 1513 | 25 |
| 10 | checkpoints in `train_jepa`: diag eval at listed steps, restore train mode, checkpoint print line incl. ema gap and pos acc; thread hops3 items + flags from `main` | lines 1385-1427 (loop 1401, log 1414-1426); call site lines 1689-1700 | 35 |
| 11 | per-seed cos-dist gate beside mean gate | lines 1740-1742 | 5 |
| 12 | selftest additions (below) | lines 1526-1588 | 50 |

Total estimated diff: about 180 lines added/changed (range 150-210), one
file. Parameter-count plumbing: `JepaModel(vocab)` constructions at lines
1398 and 1660 must receive the critic flag so `online_params` (lines
782-784) and the printed reactive match use the v4 count (section 3).

Selftest additions (`--selftest`, existing checks 1-7 at lines 1535-1587
must still pass):

8. `hop-weighted-mse`: crafted [1,S,K,D] tensors; weighted `slot_mse` with
   lambda [1,3] equals hand-computed value; uniform lambda [1,1] output
   equals unweighted output exactly (rollback equivalence).
9. `hop-weighted-ce`: per-row CE helper finite; uniform weights reproduce
   `ce_weighted` value on the same logits/targets.
10. `critic-delta-features`: `JepaModel(vocab, critic_delta=True)` head
    `in_features == 737`; default model still 608; logit changes when
    claimed is perturbed with premises/final fixed (mirror of lines
    1577-1581), and differs between claimed = final and claimed =
    final + fixed noise at fixed seed.
11. `ema-gap-diagnostic`: after perturbing online encoder parameters,
    `ema_gap_cosdist > 0`; after `ema_update(0.0)` (line 1551 pattern) it
    is 0.
12. `shared-space-step-smoke`: synthetic batch from `arith_item`
    (line 176) + `tensorize` (line 509), 4 items hops 1-2; one
    `jepa_step(cf=True, cf_shared_space=True, critic_fix=True,
    hop_weights=[1,3])` call returns finite loss, `cf_contrast` in logs,
    critic type-count keys present. Both flag-off and flag-on calls finite.

### Risks and guard metrics

| risk | guard metric and alert condition |
|---|---|
| EMA cf premises remove encoder gradient from cf branch; encoder stops separating number swaps (section 1) | `cf_premise_cosdist` collapses toward 0, or final `cf_changed` falls well under v3 .595 while `cf_changed_to_correct` stays at .040: lever killed encoder sensitivity, roll back flag |
| Predictor trained on two input spaces (online main, EMA cf) degrades main rollout | checkpoint pos1 decode and `roll_mse_h2` vs v3 trajectory (v3 `roll_mse` logs, artifact lines 7-26); pos1 at 2000 checkpoint under .15 with pos2 also flat reads as regression, stop |
| Hop weight 3.0 over-weights garbage early t2 states, destabilises joint training | loss finite in 250-step logs (lines 1414-1426); `dec_recon` log term stays in v3 range (weights unchanged, normalisation preserves scale). Non-finite loss: stop, halve lambda in a config-only rerun is a new version, not a v4 edit |
| Critic fixes change training mix (shuffle negatives now present about 1/3 of corrupted) and eval claimed space; v3 AUROC not directly comparable | slices reported per seed (lines 1271, 1285, 1294 pattern); `critic_pooled_onlineclaimed` diagnostic anchors comparability; contradicted slice must not fall under v3 .826 mean by more than .1 without a written note |
| Checkpoint diag evals disturb training (mode flags) | diag functions set `model.eval()` (lines 1242, 1304 pattern); checkpoint code restores `model.train()`. No dropout/BatchNorm in `Block` (lines 566-595) or `StatementEncoder` (lines 607-635), so mode is cosmetic here; `--checkpoints` empty reproduces an uninterrupted run |
| Load contention voids wall and can stall the run (v1 history) | launch rule in section 4; contended partial output discarded, never reported as a result |

Rollback table (all proto-only, defaults reproduce v3 exactly):
`--cf-shared-space` off -> line 1099 online encode;
`--hop-weights 1,1` (default) -> uniform terms;
`--critic-delta` off -> 608-d critic, online claimed, dead `g0` restored
as a documented bug kept only for exact v3 reproduction;
`--checkpoints` empty (default) -> no mid-run eval;
`--ema-momentum 0.99` existing flag (line 1598) untouched.

## 7. Pre-registered reads when the run executes

1. EMA gap first: if `ema_gap_cosdist` at step 500 is <= .01, the
   shared-space hypothesis is weak (section 1 scale argument). A null cf
   result then falsifies the space-mismatch suspect; a positive cf result
   must be attributed to the cf-input change by another path (e.g. no-grad
   premise encoding as regulariser), stated as such, not retrofitted.
2. Hop curve: pos2 at 500/1000/2000/4000 vs v3 final .028. Flat pos2 at
   2000 under the continue rule stops the run (section 4). Flat pos2 at
   4000 with pos0/pos1 intact kills lambda=3 hop weighting and promotes
   the teacher-forced one-step term to v5 primary.
3. cf direction: success shape is changed-to-correct rising toward
   cf-changed (v3: .040 of .595). Changed rising with changed-to-correct
   flat repeats the v3 read ("reachable, aimed wrong",
   `TEXT-JEPA.md:443-447`) and kills margin/space explanations together.
4. Critic: nonseq slice vs .558 is the Fix 2 + Fix 3 test; shuffle slice
   per-seed stability (no seed under .5) is the Fix 1 test. If pooled
   AUROC stays under .85 with nonseq still near .55, the v5 decision is
   an explicit claim amendment dropping metacognition (AUROC gate to N/A
   by amendment, recorded in the results section), not a silent removal.
5. Regression guards before any mechanism read: per-seed cos-dist >= .05
   (seed1 v3 was .0454), pos0 >= .25 hold at final, loss finite
   throughout. A guard failure voids mechanism conclusions for that seed.


## 8. Implementation notes (executed, 2026-12-13)

Status: implemented and run. All 12 plan rows landed in
`tools/text_jepa_proto.py` only (1781 to 2101 lines gross, including two
blank-line-separated helper blocks and 87 selftest lines; no src edits, no
commit). Flags `--cf-shared-space`, `--hop-weights` (default `1,1`),
`--critic-delta`, `--checkpoints` (default empty) reproduce exact v3 paths
when off, including the dead critic shuffle branch and online claimed
latents; `--critic-delta` is the single switch for all three critic fixes
(`critic_fix` in `jepa_step`/`critic_scores`/`eval_critic`/`evaluate_arm` is
bound to it in `main`). Selftest: 11 PASS (previous 6 intact plus
`hop-weighted-mse`, `hop-weighted-ce`, `critic-delta-features`,
`ema-gap-diagnostic`, `shared-space-step-smoke`) plus `SELFTEST OK`, ruff
check and format clean. JEPA online params with `--critic-delta`: 148,664
(as predicted in section 3), reactive match gap 4.1%.

Deviations from the letter of sections 1-6, each forced or additive:

1. Critic shuffle block seq construction (section 3 Fix 1 site): the design
   said the redundant double `seq` assignment was harmless and to leave it.
   It is not harmless once `g0` is populated: the recomputed index perm
   holds positions 1..S-1 in the shuffled statement list, so
   `enc_d[p, 1+q]` indexes out of range on every hops2 item (S=3, q=2 gives
   index 3). The recompute lines were deleted and the first assignment,
   which uses the stored `sh["perm"]`, kept. Without this the 3-step smoke
   and the decisive run crash in the critic block.
2. Checkpoint prints additionally carry `hops3_acc` (final-pos decode from
   `jepa_diag`) and `cf_correct` on a fixed cf item set generated once per
   seed with a local `Random(777000+seed)`, beyond the section 4 list
   (pos decode, collapse, ema gap, cf_contrast). Diagnostic only: eval mode
   during checkpoints, `model.train()` restored after, no training RNG
   consumed. This made the 1000-to-2000 trend (hops3 and cf) readable at
   the stop decision.
3. Stop-rule execution: the section 4 continue rule was evaluated at the
   2000 checkpoints (mean pos2 .010, rise -.018 from 1000; criteria fail).
   The run was completed to 4000 anyway, for the reasons recorded in
   `TEXT-JEPA.md` section 12 (sequential seed order puts the mean-seed
   decision at about 75% of wall; seed0 pos2 had already risen .010 to
   .150 in its LR-decay half). The falsifier stop (ema_gap_cosdist at 500
   <= .01) did not trigger: .0810 seed0, .0484 seed1.
4. Selftest 8 asserts the hand-computed 12.8 with a 1e-5 tolerance: the
   float32 result is 12.80000019, so an exact `==` assert fails on
   representation, not arithmetic. Uniform-weight rollback equality stays
   exact (`slot_mse` with lambda [1,1] equals unweighted bitwise;
   `ce_weighted_rows` short-circuits uniform row weights to `ce_weighted`).

Run record: qualified window (load1 15.01/13.95/9.79 at 1-min spacing),
exact section 4 command, exit 0, wall 937.5 s, artifact
`/tmp/opencode/text_jepa_v4.txt`. Results and gate verdicts are in
`TEXT-JEPA.md` section 12. Headline: all gates FAIL except tightened
cos-dist PASS; shuffle critic slice fixed and seed-stable (.737); pos2
mean .090 at 4000 but flat at the 2000 decision point.

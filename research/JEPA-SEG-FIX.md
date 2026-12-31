# StepJEPA segmentation fix: tool-call segments do not separate real latents

Verdict: **negative by the pre-declared gate.** The synthetic package arm wins
by ~95 points, but on real data tool-call-segment latents are 4.5x *more*
alike consecutively than turn latents, not less. The gate required both
clauses. Do not integrate tool-call segmentation.

All runs CPU (`CUDA_VISIBLE_DEVICES=`), no production code touched, nothing
committed. New files only: `tools/step_jepa_seg_proto.py`, this report.

## 1. Real data: turn vs tool-call segment latents

Backbone `runs/cont_v1_init.pt` (pre-JEPA), loaded into the
`step_jepa_b2_arm.toml` config with `step_jepa_weight=0`; one freshly seeded
production `StepJepaHead` encoder applied to both segmentations (missing keys
on load: 3 `head.*`, unused by `_hidden`). Windows: `SFTBin.batch_masked(step,
4, 1024, seed=7)` (the training stream seed), 72 windows until both pair
targets (80) were met. (a) turn = SFT-mask runs, mean-pooled hidden (current
production). (b) tool-call = `<tool_call>` 6-BPE-token open pattern
`[30,86,1099,22044,590,32]` to `</tool_call>` close, span inside a turn,
mean-pooled hidden over the span only.

| Quantity | (a) turn | (b) tool-call |
|---|---|---|
| segments / consecutive pairs | 242 / 170 | 113 / 81 |
| segment len mean / median (tokens in window) | 121.7 / 60.5 | 64.0 / 49.0 |
| raw pooled std (mean per-dim) | 0.127 | 0.053 |
| slot latent std (mean per-dim) | 0.134 | 0.057 |
| consecutive cosine dist, raw | 0.0133 | 0.0028 |
| consecutive cosine dist, slots (mean / median) | 0.0131 / 0.0055 | 0.0029 / 0.0020 |
| random-pair cosine dist, slots | 0.0224 | 0.0042 |
| identity-predictor MSE (slots, consecutive) | 0.0263 | 0.0058 |

Hypothesis (b) separates steps far more: **false on this corpus.** Tool-call
latents are nearer-identical than turn latents by every measure, before any
predictor is involved. Why: the spans are template-dominated. Of 1652 calls in
`data-posttrain`, 1195 (72%) are tool `shell` with the fixed
`{"name":"shell","arguments":{"command":...}}` skeleton, and many consecutive
calls repeat near-identical commands (`ls` recurs verbatim in the first spans
decoded). Median tool span is 49 tokens but most of that mass is shared
template; turn pools include varied assistant prose, which separates more.
Identity is already near-optimal for tool-call segments at a fresh head
(MSE 0.0058, vs production turn MSE 0.050 at step 0 collapsing to 0.002).

## 2. Synthetic decisive test

Harness after `tools/step_jepa_proto.py`: chained ops in Z_64, train depth
1..3, test 2/3/6/8, exact final value, n=500/depth, same eval sets all arms.
Each step is a segment of *frozen* random token embeddings, mean-pooled
(frozen so long segments cannot escape dilution by inflating signal norms;
the production hidden stream is norm-controlled likewise). Short segment =
3 signal tokens (value, incoming op, arg). Long segment = 24 per-chain
boilerplate context tokens + the same 3 signal tokens. Both arms share
encoder/decoder/predictor, decoder CE on encoder+rollout latents, one-step +
rollout MSE, production VICReg weights 0.01/0.02. Arms differ as charged:
`turn` = long + zero-init predictor output + no contrastive term;
`toolcall` = short + small-random-init predictor output (std 0.05) + InfoNCE
(weight 1.0, temp 0.1, in-batch negatives) on one-step predictions.
`shortplain` (seed 0 only) = short + zero-init + no InfoNCE, the ablation.

1500 steps, batch 64, lr 3e-3 cosine, seeds 0,1,2. Chance 0.016.

| Arm | depth 2 | depth 3 | depth 6 | depth 8 | enc consec cosdist (d8) |
|---|---|---|---|---|---|
| turn (mean of 3 seeds) | 0.042 | 0.039 | 0.041 (0.036-0.050) | 0.045 (0.042-0.048) | 0.18-0.19 |
| toolcall (mean of 3 seeds) | 1.000 | 1.000 | 0.995 (0.986-1.000) | 0.985 (0.970-0.996) | 0.70-0.83 |
| shortplain (seed 0) | 0.936 | 0.760 | 0.392 | 0.250 | 0.78 |

Training traces match the production failure shape for `turn`: one-step MSE
at init 0.015-0.018 (identity already near-optimal), decoder CE stuck near
chance (3.5-3.9 at step 1499), accuracy at chance at every depth. `toolcall`
reaches decode CE ~0.000 and rollout MSE 0.07-0.11. Ablation attribution
(seed 0): segmentation alone (shortplain vs turn) is worth +0.36/+0.20 at
depth 6/8; the init+InfoNCE package adds a further +0.59/+0.72. Both matter
in this synthetic; the package matters more.

Model mismatch, stated plainly: synthetic short segments are signal-dense by
construction (value+op+arg, no template), which real tool-call spans are not
(section 1). The synthetic turn arm is also a harsher dilution than
production (frozen embeddings vs contextual hidden states), so its failure
is undecodability under dilution where production's was identity-optimality
at MSE 0.050. The synthetic result therefore does not transfer to the real
segmentation question; section 1 is the measurement that decides it.

## 3. Verdict gate

| Clause | Required | Measured | Pass |
|---|---|---|---|
| synthetic depth 6/8, toolcall minus turn | >= +10 pts | +95 pts (6), +94 pts (8) | yes |
| real consecutive cosine dist (b) vs (a), slots | materially larger | 0.0029 vs 0.0131 (0.22x) | **no** |

Negative. Tool-call mean-pool segmentation does not fix the StepJEPA
integration failure on real data; it worsens the near-identity it was meant
to cure. Production `step_jepa_weight` stays 0.

## 4. Commands

```
cd /home/sehaxe/dormouse2/train
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/step_jepa_seg_proto.py --mode real
# 72 windows, 146 s; REAL_JSON line in output
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/step_jepa_seg_proto.py --mode synth --steps 1500 --seeds 0,1,2 --arms turn,toolcall --eval-n 500
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/step_jepa_seg_proto.py --mode synth --steps 1500 --seeds 0 --arms shortplain --eval-n 500
```

Pilots run before the decisive pass (300-step three-arm pilot; 1500-step
seed-0 pilot) are not reported as evidence; numbers above are the 3-seed run.

## 5. Deliberately not done

- Last-token / end-of-span pooling instead of mean-pool: causal end hidden
  may encode the JSON arguments better than the template-dominated mean.
  Untested here; the charge specified mean-pool for both segmentations.
- InfoNCE + non-identity predictor on *turn* segments in production: the
  synthetic ablation says this package is the larger term, and it needs no
  segmentation change. Not tested on the GPU model (GPU busy, charge was
  segmentation).
- Conditioning segment (tool result between calls), dedup of repeated
  identical calls, and any production head change. All out of scope here.

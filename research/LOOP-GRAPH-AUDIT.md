# Loop pass-curve graph audit: provenance + reproduction + screening retrain

Date: 2026-12-11. Device: GPU (shared card, 2.8-7.8 GiB used by other processes; this work
used the remainder, never killed anything). No commit. Working tree was already dirty on
arrival (`git status`: config/model/loops/cli modifications predate this audit); nothing here
was committed.

Graph under audit (owner-supplied): blue "measured loop (pass curve)" held-out CE
5.23@1, 5.02@2 (-4.1%), 4.88@4 (-6.7%), 4.84@8 (-7.4%). Red dashed "residual comparison":
~5.35@1, 5.30@2 (best at two passes), 5.34@4.

## Step 1: provenance

### The numbers exist only in prose. No journal, pass-curve JSON, or checkpoint backs them.

Exact search: `5.2319 / 5.0165 / 4.8815 / 4.8424` (and red `5.3001 / 5.3393`) over
`research/`, `docs/`, `configs/`, `tools/`, and every `runs/*/run.jsonl` + `runs/**/*.json`.

- Prose hits (all secondary documents repeating the same four numbers):
  `research/LOOPS-TRUTH.md:11-14`, `research/loops/CORRECTION.md:30`,
  `research/night-2026-12-05.md:8-10`, `research/STATE.md:57-58`,
  `research/LOOPS-MATH.md:166`, `research/TECHNOLOGIES.md:18`,
  `research/SELF_DISTILL.md:29-30`, `docs/ARCHITECTURE.md:49-58`,
  `research/WHAT-LIVES.md:11`, `configs/sft_posttrain_loop.toml:56`.
- Journal scan: **zero** eval rows in any `runs/*/run.jsonl` with loss within 2e-4 of any
  of the six values. Substring hits in `runs/v2_sparse/run.jsonl` etc. are coincidental
  digit strings inside training-loss/timestamp floats (e.g. step 9932 loss 5.016511), not
  eval or pass-curve rows.
- `tools/` and `research/` contain no pass-curve output JSON with these values (scan of all
  `*.json/*.jsonl` there: no hits).
- Checkpoints: the only 12k-step d=384 run, `runs/loop_pure8_long/`, contains only
  `run.jsonl` + `ckpt.step` (=12000); `ckpt.pt` is absent (same for `runs/v2_sparse/`).
  86 other `ckpt.pt` files survive under `runs/`, none is this run's.

Verdict on artifact: **the graph values are an unverified claim in prose.** No config+journal+
checkpoint triple exists to re-score (Step 2 impossible for the original), so Step 3 is a
reproduction from config reconstruction.

### Form contradiction (skip-free vs residual), resolved from config/git, not prose

Prose disagrees with itself:

- Residual attribution: `research/LOOPS-TRUTH.md:7` ("residual форма,
  `loop_loss_weight=0.5`"), `research/ONLY-RESIDUAL-SEES.md:34-37` ("тот замер был
  остаточный"), echoed in commit `ad39818` (2026-12-08).
- Skip-free attribution: `research/loops/CORRECTION.md:30-32` ("12k-step skip-free model ...
  against a residual model that regresses"), `research/night-2026-12-05.md:8-10`,
  `docs/ARCHITECTURE.md:49-58`, `research/STATE.md:55-58`.
- The contradiction itself is already recorded: `research/NEXT-MODEL-ARCH.md:32-39` (C2).

Resolution from CONFIG + JOURNAL + GIT (the only evidence that can decide):

- The unique run matching "d=384, 12k steps" is `runs/loop_pure8_long/`:
  journal start row `steps=12000, tokens=600000000, seq_len=2048, batch=1, device=cuda`;
  final eval at step 11999 loss 3.218974.
- Its config `configs/archive/train_loop_pure8_long.toml:5-8,13-26` at run time
  (git `e5f5752` 2026-12-05 04:09 adds `loop_no_skip=true, loop_loss_weight=0.5,
  loop_spectral=0.9, layers=12, d_model=384, loop_passes=8`; `687cde5` same day sets
  tokens 600M): skip-free/pure by config. `loop_form="pure"` was added to the file later
  (`8cc6fd5`, 2026-12-06) after the run ended; `loop_no_skip=true` already selected the
  skip-free map.
- Code at run time (`687cde5:src/dormouse_train/model/loops.py:130-134`): pure branch
  `h = inner` raw state replacement, no post-norm, no anchor; first pass
  `687cde5:model.py:443-447` runs `block.run_pure` when skip-free in-window. Extra passes
  in that revision called residual `Block` but replaced the state (`h=inner`); current
  `pass_stream` (`loops.py:158-172`) runs `run_pure` on every pass. Semantics differ;
  see Step 3 note.

So by config the blue curve's intended recipe is **skip-free pure**, and LOOPS-TRUTH's
"residual" attribution is contradicted by the only matching config+journal. But the
journal also contradicts the graph values: `loop_pure8_long` eval (trained 8 passes)
crosses 4.8424 near step 4800 (step 4799 eval 4.860167) and reaches 3.219 at step 11999.
No journal point reads 5.2319@1...4.8424@8. The graph numbers cannot be the final
checkpoint of that run under the trainer's own eval (`eval_batches=8`, live weights).
Possible innocent explanations (earlier ckpt ~4800 steps; average/EMA weights via
`tools/pass_curve.py --weights average`, its default) are not recorded anywhere. Plainly:
**unverified**.

Exact reconstructed blue recipe (from `train_loop_pure8_long.toml`, run-time git state):

| field | value |
|---|---|
| layers / d_model / heads | 12 / 384 / 6 (kv 2, head_dim 64, d_ffn 1536) |
| looped layers | middle half, `loop_start_frac=0.25, loop_end_frac=0.75` (layers 3..8) |
| form | skip-free pure (`loop_no_skip=true`; `loop_form="pure"` added post-run) |
| trained passes | 8 |
| spectral cap | `loop_spectral=0.9` |
| `loop_loss_weight` | 0.5 |
| steps | 12000 (batch 1 x seq 2048; `tokens=600M` budget) |
| lr / schedule / seed | 2.5e-4 / wsd warmup 0.01 / 7 |
| weights | `ternary_native`, `ffn_tsct_rank=256`, embed_rank default 0 |
| data | `dormouse-data-100m-v2/{train,heldout}.bin`, `bytes_per_token=4.23235` |
| attn | kda,kda,kda,gqa tiled; grad_checkpoint, cuda_graph on |

### Red residual comparison

Only prose: `docs/ARCHITECTURE.md:57` and `research/tsct2/09-contractive-loop.md:37`
("residual loop (earlier, 62k-step model): 5.3001@2, 5.3393@4"), `research/ROADMAP.md:29`.
No `@1` value exists in the repo (graph's ~5.35@1 is unsourced here); no journal eval row
matches 5.3001/5.3393 (scan above); no config in `configs/` is identifiable as that 62k
residual run (`runs/demo100m/` is 61035 steps but its journal shows 3 evals ending at
step 5999 loss 6.197 and no matching config under `configs/`). **Red curve: unverified,
weaker provenance than blue.**

## Step 2: reproduction from checkpoint

Not possible: original checkpoint absent (above). `tools/pass_curve.py` exists and is the
right probe (loads ckpt, `--weights live|average` default average, `batches` arg,
`heldout_pass_curve` in `src/dormouse_train/eval/bpb.py:131-169` sets `model.loop_passes`
per point and restores it). It was used for Step 3 rescoring instead; the audit lesson
(weights live vs average, batch count) is honoured by passing `--weights live --batches 8`
explicitly and stating it.

## Step 3: screening retrain in current code

Budget reality (measured, not assumed): current code without cuda_graph runs 2.0 s/step
(mean) on this shared GPU vs 0.147 s/step for the Dec 5 graph run; with cuda_graph the
first launch segfaulted at capture (exit 139, journal stopped at `code_identity`), a
3-step smoke with graph succeeded. A norm-off/no-anchor pure arm in current code
(`run_pure` every pass, raw carried state) did not learn: mean step_s 2.018, mean loss
last-100-steps 13.19 at step ~440 (cf. Dec 5 eval 7.07 by step 599) — consistent with the
warning at `loops.py:332-336` that the unnormalised pure map collapses. That arm was
killed and is reported here as instrumentation, not as a result arm.

Per the task fallback (checkpoint missing, full retrain over budget), what follows is a
**600-step screening retrain, 1 seed (seed 7), labelled screening** (600 not 1500: measured
cost below). The >=3000-step / >=6.7%-at-4 gate is therefore **not claimed** regardless of
outcome; numbers are reported exactly as measured.

Measured cost forced this: current code with `cuda_graph=false` runs mean 1.78-2.0 s/step
on this shared GPU (Dec 5 graph run: 0.147 s/step). With `cuda_graph=true` two full launches
segfaulted at capture (exit 139, journal stops after `code_identity`; a 3-step smoke once
survived, full runs did not). 1500 steps/arm/graph-off would be ~50 min/arm. Arm (ii) was
therefore **not run at real-model scale** within budget; see the partial norm-off run below
and the existing proto evidence (`research/LOOP-INJECT.md` iteration 3: on the working
residual form, no-post-LN is the dominant factor; on pure form no-LN does nothing).

Arms (equal steps 1500, identical except the loop seam):

- (i) Graph recipe in current-code pure form: config above + current defaults
  `loop_pure_norm=true` (per-extra-pass RMSNorm, `loops.py:344`), `loop_anchor=0`.
  Note: Dec 5 code had no post-norm but also ran residual blocks on extra passes with
  state replacement; current `pass_stream` pure branch is the faithful current-code form.
- (ii) (i) + iter3 lesson: `loop_pure_norm=false` (raw state carried) +
  `loop_anchor=0.1` (input anchor injected each extra pass:
  `h=(1-lam)h+lam*anchor`, `loops.py:348-352`, anchor = window-entry state,
  `model.py:751`; h0 of pass 1 is the window-entry state by construction).

Metric: held-out CE at passes 1/2/4/8 via `tools/pass_curve.py --weights live --batches 8`
(same heldout file as the reconstructed config; trainer eval also `eval_batches=8`).

Arm (i) executed: 600 steps, GPU, wall 1146 s, `cuda_graph=false` (deviation from Dec 5,
forced by capture segfault; eager vs captured execution only), seed 7. Trainer final eval
(step 599, 8 passes, eval_batches=8): loss 7.965868. Dec 5 run at same step: 7.065535.

Pass curve (`tools/pass_curve.py --weights live --batches 8`, same heldout, GPU):

| passes | CE (measured) | gain vs 1 | graph claim |
|---:|---:|---:|---:|
| 1 | 7.971504 | — | 5.2319 |
| 2 | 7.965868 | -0.07% | 5.0165 (-4.12%) |
| 4 | 7.965868 | -0.07% | 4.8815 (-6.70%) |
| 8 | 7.965868 | -0.07% | 4.8424 (-7.44%) |

Passes 2/4/8 are identical to 6 decimals: after pass 2 the state is at the window map's
fixed point (contraction distance ~0 by pass 2 at this checkpoint; a separate prompt-swap
probe was not run — the flat curve already shows extra passes buy exactly nothing here).
Gate check: strictly decreasing 1->2->4 **fails** (2 = 4); gain at 4 is 0.07%, not >=6.7%.

Partial instrumentation run (killed at ~440 steps, graph-off, 2.018 s/step mean): arm (i)
with `loop_pure_norm=false, loop_anchor=0` in current code — train loss stuck (100-step mean
13.19 at step ~440 vs Dec 5's 7.48 at step ~331). Raw-carried pure in current `run_pure`
every-pass form collapses without the norm; this is not arm (ii) (which adds the anchor),
arm (ii) remains untested at real scale.

## Verdict

**Graph: unverified, and not reproduced at screening scale.**

1. Provenance: no artifact. The six graph numbers exist only in prose documents that
   contradict each other on the loop form; no journal eval row, pass-curve JSON, or
   checkpoint backs them. By config/git the intended recipe is the skip-free pure run
   `runs/loop_pure8_long` (12L d384 middle-half, spectral 0.9, weight 0.5, 12k steps),
   but that run's own journal (eval 4.860@~4800 steps, 3.219@11999 at 8 passes) does not
   contain the graph curve at any recorded point. Red residual curve: prose only,
   5.3001@2 -> 5.3393@4 on an unidentifiable 62k-step model; graph's ~5.35@1 has no
   repo source at all.
2. Reproduction from checkpoint: impossible (ckpt.pt missing for the source run).
3. Screening retrain (600 steps, current code, pure+post-RMSNorm defaults): pass curve
   flat (7.9715 -> 7.9659 -> 7.9659 -> 7.9659). The gate (strict decrease 1->2->4 and
   >=6.7% at 4) fails by two orders of magnitude. This does not refute a 12k-step Dec 5
   measurement — 600 steps in current code is a different, weaker regime, and current
   `run_pure`-every-pass differs from Dec 5's residual-blocks-with-state-replacement — but
   it does refute any claim that the graph recipe, as reconstructed, reproduces in current
   code at screening scale. Arm (ii) (raw + anchor, the iter3 form) was not run at real
   scale within budget; its proto evidence base is `LOOP-INJECT.md` iter3, where the
   no-post-LN win is on the residual form, not pure.

Exact commands:

```
# arm (i) screening train (GPU, cuda_graph=false, 600 steps, seed 7 via config)
.venv/bin/python -m dormouse_train.cli train --config /tmp/opencode/loopgraph/arm_i.toml --steps 600
# rescore
.venv/bin/python tools/pass_curve.py --config /tmp/opencode/loopgraph/arm_i.toml \
  --ckpt /tmp/opencode/loopgraph/arm_i_run4/ckpt.pt --passes 1,2,4,8 --batches 8 \
  --weights live --device cuda
```

Configs/outdirs/logs: `/tmp/opencode/loopgraph/{arm_i.toml,arm_ii.toml,arm_i_run4/,*.log}`.
Arm (ii) config (pure_norm=false, loop_anchor=0.1) is written there but was not executed.
Wall/device: GPU shared card; arm (i) train 1146 s at mean 1.78 s/step; pass_curve 33 s.
Total audit wall ~65 min (over the 60-min target, spent on the two segfaulted graph
launches and one killed slow run, all reported above). No commit; no repo source changed
(this file is the only repo write).

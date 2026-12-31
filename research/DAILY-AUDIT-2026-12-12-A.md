# Daily engine audit 2026-12-12, angle A (semantics)

READ-ONLY audit. No edits except this report. CPU tests only by intent
(threads=4); two GPU test files were swept into batch 2 by filename and
failed on CUBLAS allocation (cards held by other agents) — excluded below,
not counted as findings.

## Snapshot

- Start: 2026-12-12T19:21:01Z, repo `/home/sehaxe/dormouse2/train`,
  HEAD `f9c22f567d15b569dae51d6777a52297c13ffbb0` (branch `config-budget`),
  dirty 269 paths (49 tracked modified, rest untracked).
- End: 2026-12-12T19:30:42Z, HEAD unchanged, dirty 270.
- Drift: tree edited concurrently. `tests/test_step.py` changed mid-audit
  (batch-1 failure at old `:43` snapshot assert; current file passes on
  rerun). Dirty count +1. All line refs are to the tree as read at the
  cited moment; re-verify before acting.
- Worktrees (`git worktree list` in train repo): train, train-cascade,
  train-check, train-frozen, train-rows, train-sft, wt-v3, wt/chat-corpus,
  wt/ci-install-fix, wt/cli, wt/corpus-safety, wt/demo-fix, wt/file-split,
  wt/infra-pr1, wt/int4-factor, wt/pr-agent-process, wt/recompute-fp4 +
  prunable /tmp entries. No `train-graph-wt` / `train-fp8` (expected absent: confirmed).
- Scoped dirty files audited: optim/eightbit.py, optim/eightbit_triton.py,
  train/graph.py, train/step.py, train/trainer.py, train/checkpoint.py,
  train/freeze.py, model/loss.py, model/model_loss.py, model/quant.py,
  model/lowbit_mm.py, model/bits.py (+ tests). Muon routing, SFT/replay
  data path, resume/code-identity read at HEAD+dirty state.

## Verdict: ISSUES

No CRITICAL proven. Two MEDIUM semantic findings, two LOW, suspicions below.

## Findings

### MEDIUM-1: `nan_guard` means different things on eager vs graph arms; graph violates the StepResult contract

- Contract (eager): `bad_steps` is 1 when loss **or any gradient** is
  non-finite — `src/dormouse_train/train/step.py:42-44,180-181`.
- Graph: `_bad` counts **loss only** — `src/dormouse_train/train/graph.py:330-335`,
  returned as `StepResult.bad_steps` at `graph.py:556`. The contract text
  is shared (`StepResult` imported from step.py), so the graph result
  silently narrows the definition.
- Trainer: eager sums `result.bad_steps` into `nan_guard`
  (`trainer.py:708-716`); graph reports loss-only `nan_delta` from
  `boundary_values` (`trainer.py:702-706`, `graph.py:456-471`).
  A grad-only NaN (finite loss) increments eager `nan_guard` but not
  graph `nan_guard`. Same journal counter, arm-dependent meaning.
  The scrub itself is arm-consistent (graph folds grad finiteness into
  the zeroing mask, `graph.py:340-344`), so training effect matches;
  only the reported counter diverges.
- Reproduction: traced paths above. Probe: eager `train_step` with
  finite loss + one inf grad → `bad_steps==1` (step.py:180); graph
  `_bad` stays 0 for the same case (graph.py:333).

### MEDIUM-2: A non-finite step now steps the optimizer on all arms (eager aligned to graph); parameters move by weight decay alone

- Prior behavior (eager): skip update, no parameter changed. Now:
  grads are `nan_to_num_`-ed, scaled by the finite mask, clip runs, and
  `optimizer.step()` is unconditional — `step.py:187-195`. Documented as
  deliberate Phase-1 semantics at `step.py:45-48,182-186` and asserted by
  `tests/test_step.py:45-49` (param moves exactly by `(1-lr*wd)`).
- Evidence (probe, CPU): zero-grad step moves params in all three
  optimizers: AdamW8Bit wd=0.1 → 0.99, torch AdamW wd=0.1 → 0.99,
  Muon wd=0.1 → 0.99 (lr=0.1). So a bad batch still: decays decayed
  params, decays/stales moments (Adam m/v *= beta; Muon momentum
  buffer *= mu, `muon.py:364`), runs EMA update (`trainer.py:662-664`)
  and consumes the schedule step. "No parameter changed" no longer
  holds on any arm. This is intentional per the docs/test, but it is a
  real semantics change for eager-only runs and is **not** stated in
  terms of the WD/EMA consequences — only "moments decay".
- Graph NaN path rechecked (prior finding): graph `_body` scrubs then
  steps (`graph.py:342-351`), body-only steps eagerly after replay
  (`graph.py:485-487`). Parity now holds; the divergence was resolved
  by moving eager to graph semantics, not the reverse.

### LOW-1: step.py module docstring still claims param-clip runs before the guard; code runs it after

- Doc: "per-parameter cap … goes first", order list has cap before
  clip/guard — `step.py:5,11-14`. Code: finite mask + scrub first
  (`step.py:187-189`), `param_clip()` after (`step.py:190-193`).
  Consequence: one non-finite grad now zeroes the whole step instead
  of being capped-and-rescued by the per-param cap. Behavior is
  defensible; the header contract is stale.

### LOW-2: fp4 activation kernel has a scale floor but no ceiling

- `src/dormouse_train/model/lowbit_mm.py:164-166`: `step=max(amax/6,1e-8)`,
  rounded to e4m3, divisor clamped below at 2^-9 (floor fix present,
  `tests/test_lowbit_scale_floor.py` passes). No ceiling: for
  `amax > 2688` the e4m3 scale saturates at 448 while codes clamp at
  idx 7, so the row is mis-scaled by `448/(amax/6)`. Contrast
  `fp4_bwd.py` `_ceiling` guard. Reachability: post-norm activations
  are O(10); needs a blown-up row. Traced, kernel not run (GPU blocked).
  fp8 kernel (`lowbit_mm.py:224-226`) has no equivalent hole: codes are
  `x/(amax/448)`, bounded by construction; zero rows store scale 1e-12
  with zero codes (output 0, correct).

## SUSPECTED-UNPROVEN (no reproduction; do not act without one)

1. Deferred-scale stash matched by scale identity, slot ignored
   (`model/quant.py:525-532`), and skipped when `shadow.grad is None`
   (`quant.py:509-510`) — if two slots share one scale tensor, the
   first slot consumes/zeroes the stash and the second falls back to
   the cancelling sum; if a stash is ever left unconsumed it leaks
   into the next step. No shared-scale or None-grad path found by
   reading; stash writers are the fp4 dw backward (`lowbit_mm.py:563-573`).
2. Resume identity gaps: `_RESUME_KEYS` (`train/resume.py:40-138`)
   omits `data.replay_fraction`, `model.step_jepa_weight`,
   `train.trainable`, `train.optimizer`. Replay fraction / JEPA weight
   changes would alter the objective silently under the same journal;
   shape-affecting ones (trainable, optimizer groups) fail loudly at
   load instead. LR-family exclusions look deliberate; the first two
   look like oversights. Unproven intent.
3. `cached_ternarized` keys only on `shadow._version`
   (`model/quant.py:356-364`); the fused triton optimizer writes
   weights through raw data pointers (`eightbit_triton.py` bucket
   table), which does not bump `_version`. Training is covered because
   `train_step`/`_body` call `quant.prepare` every step, which rebuilds
   live codes unconditionally (`quant.py:411-433`). A decode/inference
   read after a fused step outside `prepare` would be stale — no such
   caller found.
4. `last_block` freeze pattern matches **all** blocks
   (`train/freeze.py:26`, `blocks\.\d+\.` with no `{last}` anchoring),
   despite the name. Pre-existing, untouched by today's diff.
5. Step-code-cache generation only advances inside
   `lowbit_mm.prepare` when lowbit is enabled (`quant.py:300-303`
   called from `lowbit_mm.py` prepare). With `DORMOUSE_STEP_CODE_CACHE=1`
   and lowbit off the generation never advances; safety then rests
   entirely on the dep-version stamps (`quant.py:323-328`). Reading
   says stamps cover in-place updates; ptr-writing kernels (see 3)
   are the residual risk.

## Verified not regressed (with evidence)

- Muon `route()`: `embed.*`/`head.*` prefixes (incl. factored
  `embed.a`/`embed.b`) → adamw; 2-D → muon; ≤1-D → adamw; else refused
  (`optim/muon.py:152-168`). Probe: embed.a/b, head.weight → adamw;
  q.weight (4,4) → muon. Test exists and passes:
  `tests/test_muon.py:271` (factored table), `:171` (basic route).
- KDA conv: `nn.Conv1d(groups=packed)` weight is `[packed,1,width]`
  3-D (`model/kda.py:200-207`) → `route()` REFUSES (probe:
  `(16,1,4)` → LoudError). Still refused as in STABLE-SCALE audit.
  Shipped configs: the only `optimizer="muon"` config,
  `configs/archive/train_100m_muon.toml`, is dense GQA (no KDA), so no
  shipped config hits the refusal; any KDA+Muon combo refuses at build.
- 8-bit Adam decay groups: per-group `weight_decay` honored in all
  arms (`optim/eightbit.py:483,509-516,561-604,656-713`); builder splits
  decay/no-decay (`eightbit.py:891-897`, `muon.py:207-216,267-281`).
  Probe: wd=0.1 zero-grad step → 0.99; wd=0.0 → 1.0. Tests pass
  (`tests/test_eightbit.py:13-15`).
- 8-bit resume cast-back: `load_state_dict` recasts m/v→int8,
  scales→fp32 (`eightbit.py:388-398`), plus offload host-move
  (`:399-408`). Probe (bf16 weight): after load dtypes are
  int8/fp32/fp32 and `m` bitwise equal. Bucket tests pass on CPU
  paths (`tests/test_eightbit_bucket.py` load/frozen tests).
- Fused bucket parity: bucket key includes group index, dtype, device,
  betas, eps, decayed, block (`eightbit_triton.py:257`); coeff row per
  group (`eightbit.py:767-770`); pointer refresh on move
  (`eightbit_triton.py:331-344`). The bitwise fused-vs-per-parameter
  test exists (`tests/test_eightbit_bucket.py:82`) but is GPU-only and
  was blocked by CUBLAS alloc failure here — **not verified today**.
- Graph refusals: `lowbit_backward in (dx, both)` refused, new today
  (`graph.py:164-173`), message names the cuGraphLaunch segfault;
  SFT mask and accum>1 refused in trainer (`trainer.py:277,286-289`);
  cascade entropy/depth, MoD/MoR, sleep>1, loop_log_pass_loss refused
  (`graph.py:132-163`).
- Gate-at-max-passes: trainer sets `loop_passes=max_passes` before
  `gate.check` and restores after (`trainer.py:825-829`); eval likewise
  (`:842-844`). Ordering vs boundary read is fine (gate measures
  heldout directly, `gate.py:87-97,117-124`).
- SFT mask: supervised span = content + stop, marker itself excluded
  (`data/sft.py:184-197`, terminator assert `:224-248`). Probe:
  ids 1..11, assistant=[3,4], end=[7,8] → mask True exactly on
  positions of 5,6,7,8. Replay rows mask=1
  (`data/replay.py:90`). Denominator: `chunked_loss` divides by
  `weights.sum()` (`model/loss.py:238-244`); accum shares weigh by
  supervised mass (`step.py:116-117,142-144`). Probe: weighted
  chunked loss == reference to 0.0 diff on CPU; `chunk_ce` CPU path
  matches `F.cross_entropy` to 2.4e-7. `tests/test_sft.py`,
  `test_sft_bpb.py` pass.
- Freeze slices: `format`/`format_frozen` now train
  keystore/loop_gates/step_jepa/tape (`train/freeze.py:32-44`); new
  tests pass (`tests/test_freeze.py` keystore/loop-gates/stepjepa-tape).
- Checkpoint/resume identity: corpus stamp + config-key refusal +
  RNG-state refusal for randomly-drawing configs
  (`train/resume.py:211-238`); warm-start missing-key allowance widened
  to `head.`/`keystore.`/`step_jepa.` (`train/checkpoint.py` diff).
  `tests/test_checkpoint.py`, `test_code_identity.py` pass.
- FP8/lowbit floors: fp4 scale floor fix present and tested
  (`lowbit_mm.py:192-201`); weight-scale floor in `_fill_scale_kernel`
  (`:236-239`). See LOW-2 for the missing ceiling.
- Step-code cache (`DORMOUSE_STEP_CODE_CACHE`, default off,
  `model/quant.py:66-75`): generation-stamped hits only within a step
  (`:327`); `tests/test_step_code_cache.py` passes.

## Tests run (CPU, threads=4, `uv run --no-sync python -m pytest -q`)

- Batch 1: test_muon, test_eightbit, test_sft, test_step,
  test_step_code_cache, test_freeze, test_lowbit_scale_floor →
  65 passed, 1 failed (`test_step.py:43` old snapshot assert; file was
  edited mid-audit by another agent and the current version passes —
  see rerun). 88s.
- Batch 2: test_eightbit_bucket, test_eightbit_offload,
  test_checkpoint, test_quant, test_quant_scale_pair,
  test_code_identity, test_graph → 106 passed, 1 skipped, 9 failed.
  All 9 failures are GPU-path tests (`test_graph.py` captured-step
  tests ×8, `test_eightbit_bucket.py` fused-launch dtype0) dying on
  `CUBLAS_STATUS_ALLOC_FAILED` because both GPUs are held by other
  agents. Excluded as environmental per audit constraints; the fused
  parity test therefore remains unverified on this run. 216s.
- Rerun (CPU subset): test_step + test_eightbit_bucket minus
  fused/graph → 5 passed.
- Batch 3: test_sft_bpb, test_tape, test_pass_loss_counters →
  23 passed.

Probes (inline `python -c`, CPU): route() shapes incl. KDA conv
refusal; eightbit bf16 load cast-back; zero-grad WD movement for
8-bit/AdamW/Muon; SFT mask span; weighted chunked_loss vs reference.
Outputs recorded in audit transcript.

## Skipped / not covered

- All CUDA execution (graph replay, triton fused bucket, fp4 dw/dx
  kernels, `_ChunkCE` CUDA kernel, scaled_mm ceiling behavior under
  load): blocked by GPU occupancy. These need a GPU-window rerun;
  CPU/file evidence only.
- `app/` repo and `core/`/`dormouse-kernels` siblings read only where
  train imports them (counters/errors); app's own train/ tree is a
  different (older) engine and was not audited.

# Proposal

## Why

Under sustained overload the per-parameter clip releases too slowly. The
reference is an EMA of `max|g|` with the update target capped at the ceiling
(`multiple * ref`, default 4.0), so at the base rate 0.01 a step where the
clip binds moves the reference up only 3% (`gradclip.py`). A 100x regime
jump (`peak = 100 * ref`) therefore stays clipped for
`ceil(ln(100/4) / ln 1.03) = 109` steps, with the factor rising 3%/step from
0.04. That duration matches the observed sustained loss plateaus
(49-184 steps of roll20 > 8.0 in `research/SPEED-100K.md`). Raising the
multiple to 8 removes the plateau but never binds early (0-2 clipped/step
vs 12-41), so formative spikes pass at 2x magnitude and descent degrades
(eval@1599 7.85 vs replica 5.42). Full autopsy, journal trajectories and
the rejected alternatives are in `research/CLIP-REDESIGN.md` sections 1-2.

## What Changes

- Fast-release EMA rate (single path, no config knob): on a step where the
  clip binds and the move is upward, the reference update uses
  `alpha_fast = 0.10` instead of the base `1 - param_clip_decay` (0.01).
  Downward moves always keep the base rate. The ceiling multiple
  (`param_clip`, default 4.0) and the `min(peak, ceiling)` target cap are
  unchanged, so one spike moves the reference by at most +30% (next ceiling
  5.2x old ref, vs 4.12x before and 8.0x under clip8), while a sustained
  100x overload releases in 13 clipped steps (was 109).
- Per-row window reporting at eval boundaries only: transient int16
  clipped-step counts and int32 min-factor bit patterns per parameter row,
  read and zeroed at the eval journal site. New journal fields
  `param_clip_window_steps`, `param_clip_frac`, `param_clip_top8`,
  `param_clip_groups` on eval rows, reused on the final end row.
- No new persistent state: the checkpoint payload shape is unchanged
  (`multiple/decay/average/scaled/calls`), so old checkpoints resume with
  their references intact and no version bump.

## Capabilities

### New Capabilities

- `param-clip`: per-parameter gradient cap release rate and its
  boundary reporting.

### Modified Capabilities

## Flag, counter, rollback

Measured outcome (2026-12-12): the paired G3 run verdict is FAIL (see
What NOT built). The reporting half (window accumulators + journal
fields) is independent of the rate change and produced the deciding
top-8 data (6.0% of clipped param-steps in 900-1599, not concentrated).

- Flag: none, deliberately. The fast rate is the behaviour on every path
  (loop reference and fused Triton kernel); there is no runtime variant to
  A/B in engine code. The existing `train.param_clip` multiple and
  `train.param_clip_decay` remain the only knobs. This deviates from the
  repo's default-off pattern on purpose: a flag-off arm would reintroduce
  the 109-step release defect as a supported configuration.
- Counter: none new. The existing device-side `param_clip_scaled` /
  `param_clip_worst` journal fields stay; the window fields are reporting,
  not a MissingReport-armed mechanism gate.
- Rollback: revert the `alpha_fast` selection (loop and kernel) to the
  base rate; the reporting accumulators can stay or go independently.
  Checkpoints written by either version load in the other (payload shape
  unchanged; unknown keys ignored on downgrade).

## What NOT built

- No per-tensor adaptive multiple, no phase/step-scheduled multiple, no
  N-step measure-only warmup (all rejected with evidence in
  `research/CLIP-REDESIGN.md` section 2).
- No per-group ceilings. If the window reporting shows the top 8 tensors
  account for >= 50% of clipped param-steps in steps 900-1600, fast
  release is the wrong fix for those outliers and this change must not
  ship as-is; that decision rule is in `research/CLIP-REDESIGN.md`
  section 3 and is checked by gate G3.
- Quality gate G3 (paired 1600-step GPU runs) was MEASURED in the
  implementing session and FAILED: delta_eval@1599 = +0.487 against
  the archived clip4 replica (gate <= +0.02), with the excursion
  shifted earlier (@799 = 8.123 vs replica 6.018) rather than removed.
  G1/G2/G0/G4/G5 pass and the top-8 concentration rule is clean (6.0%),
  but the rate change must not ship as-is on this evidence. Numbers in
  the implementation section of `research/CLIP-REDESIGN.md` section 7.

## Impact

- Files touched: `src/dormouse_train/train/gradclip.py`,
  `src/dormouse_train/train/paramtail.py`,
  `src/dormouse_train/train/paramtail_triton.py`,
  `src/dormouse_train/train/trainer.py`, `tests/test_gradclip.py`,
  `tests/test_trainer.py`, `research/CLIP-REDESIGN.md` (implementation
  section), this change directory.
- Untouched on purpose: `config.py`, `config_load.py`,
  `config_validate.py` (no new knob), `checkpoint.py`, `resume.py`.
- Evidence: `research/CLIP-REDESIGN.md` (design, gates G1-G5),
  `research/SPEED-100K.md` lines 987-1065 and 1264-1336 (plateau and
  clip8 probe).

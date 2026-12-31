# Tasks

## 1. Fast-release rate (single path)

- [x] 1.1 `gradclip.py`: `_FAST_ALPHA = 0.10` module constant; loop path
  selects it only when `factor < 1` and the clipped target exceeds the
  reference (upward-move guard, binds only for `multiple < 1`).
- [x] 1.2 `paramtail.py` / `paramtail_triton.py`: `alpha_fast` argument;
  `factor_kernel` selects `where(factor < 1 and end > kept, fast, base)`.
  No config field, no env gate in engine code.
- [x] 1.3 Verify the bounds on the loop path: growth <= 1.30x/step at the
  default multiple, decay >= 0.99x/step, ref <= max peak seen (tests 3.1-3.3).

## 2. Window reporting (boundary only)

- [x] 2.1 `gradclip.py`: optional `names` parallel to `parameters`
  (length-asserted, follows the requires-grad filter); per-table int16
  `clip_count` + int32 `clip_min_bits`; device `window_steps` counter;
  `capture()` entries; `snapshot_window()` copy+zero; reset in `load_state`.
- [x] 2.2 `paramtail.py` Table fields + `clip_step` signature;
  `factor_kernel` count/min updates beside the `scaled` atomic.
- [x] 2.3 `trainer.py`: pass `named_parameters()` names at construction;
  snapshot once per eval boundary; journal `param_clip_window_steps`,
  `param_clip_frac`, `param_clip_top8`, `param_clip_groups` on eval rows
  and reuse the last snapshot on the end row. No per-step host reads.

## 3. Tests

- [x] 3.1 G1 synthetic (`tests/test_gradclip.py`):
  `test_sustained_overload_releases_within_13_steps` (J=100 clipped
  steps <= 13), `test_one_spike_moves_ref_by_at_most_30_percent`,
  `test_a_downward_move_keeps_the_decay_floor`.
- [x] 3.2 `test_snapshot_window_counts_min_factor_and_resets` and
  `test_names_must_align_with_the_parameters` (loop path).
- [x] 3.3 Tiny-trainer journal test
  (`test_eval_journal_reports_the_clip_window` in `tests/test_trainer.py`).
- [x] 3.4 G2 suites CPU: `tests/test_gradclip.py tests/test_trainer.py`
  (counts recorded in the implementation section of
  `research/CLIP-REDESIGN.md`); G5 ruff + mypy on touched files.

## 4. A/B quality gate (G3, pending a free GPU window)

- [x] 4.1 Paired 1600-step run measured (GPU1 verified free; replica
  config, only `out=` renamed; exit 0, 976 s). Verdict FAIL:
  `delta_eval@1599 = +0.487` (gate <= +0.02), `delta@799 = +2.106`;
  per-step roll20 UNRESOLVED (step loss logged 16/1600 in both arms),
  eval-proxy excursion bump absent but elevation shifted to @799.
  Split-half NOT SUPPORTED (`eval_batches=8`, no per-half losses).
  Numbers in `research/CLIP-REDESIGN.md` section 7.
- [x] 4.2 Top-8 concentration rule measured: top-8 share in 900-1599 is
  352/5843 = 6.0%, below the 50% stop threshold. Clipping is diffuse;
  no per-group re-scoping on this evidence. Fast release still must not
  ship as-is because of the 4.1 quality failure.

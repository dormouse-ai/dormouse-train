# CLIP-REDESIGN: per-parameter clip release for sustained overload

2026-12-12. Design only; no code changed. Evidence: `src/dormouse_train/train/gradclip.py`,
`paramtail.py`, `paramtail_triton.py`, `trainer.py`, `step.py`, `graph.py`, `config.py`,
and the stability section of `research/SPEED-100K.md` (excursion investigation
lines 987-1065, probe results lines 1264-1336). Journal rates below recomputed
this session from `runs/speed100k/*/run.jsonl` (CPU, read-only).

## 0. Verified facts, and corrections to the brief's line numbers

- Production default unchanged: `param_clip=4.0`, `param_clip_decay=0.99`
  (`src/dormouse_train/config.py:589`, `:592`; validated `config_validate.py:117-121`).
- Constructed at `trainer.py:220-228` (not `:216`); invoked per step at
  `step.py:190-191` (eager) and `graph.py:345-346` (captured).
- `nan_to_num_` is at `gradclip.py:208` in the loop path now, and at
  `paramtail_triton.py:205` in the fused scale kernel (after the scale, so
  `inf * 0` clears instead of propagating). Prior-audit `:205` refers to the
  Triton file, not `gradclip.py`.
- Counters: device-side `scaled`/`calls` int32 scalars (`gradclip.py:92-93`),
  incremented per clipped (parameter, step) at `gradclip.py:200` (loop) and
  `paramtail_triton.py:172-173` (fused `atomic_add`). Journalled only at eval
  boundaries as cumulative `param_clip_scaled` plus last-step `param_clip_worst`
  (`trainer.py:972-973`; final row `trainer.py:1074`). `alpha_clamped`
  (`trainer.py:884-886`) is unrelated: the KDA decay-floor flag
  (`model/clamp.py:1-6`), routine every 100 steps in all arms
  (`SPEED-100K.md:1010-1011`).

## 1. Current mechanism autopsy

Per parameter tensor `p` (one row per dtype table, `paramtail.py:105-129`):

```
peak_t     = max|g_t|                                     gradclip.py:186 / paramtail_triton peak_kernel
ceiling_t  = M * ref_{t-1},  M = param_clip = 4.0         gradclip.py:198 / paramtail_triton.py:157
factor_t   = min(1, ceiling_t / max(peak_t, 1e-30))       gradclip.py:199 / paramtail_triton.py:158-161
g_t       *= factor_t;  g_t = nan_to_num_(g_t, 0)         gradclip.py:208 / paramtail_triton.py:202-207
ref_t      = ref_{t-1} + (1-decay) * (min(peak_t, ceiling_t) - ref_{t-1}),  1-decay = 0.01
                                                          gradclip.py:203 / paramtail_triton.py:163-168
```

It is an EMA of the parameter's own `max|g|` (not RMS, not a norm), with the
update target capped at the ceiling so one spike moves `ref` by at most
`0.01 * (4*ref - ref) = 3%` (`gradclip.py:20-23`). Seeding: first step per
parameter only measures (`ref = peak`, no scaling, `gradclip.py:187-191`,
`paramtail_triton.py:167`); a zero first peak re-seeds from the first nonzero
peak (`gradclip.py:192-204`). Direction within a tensor is untouched (one
scalar factor, `gradclip.py:11-13`); relative weighting across tensors is not.

**Catch-up arithmetic (the defect).** Under sustained overload
(`peak = J * ref_0`, `J > 4`), every step is clipped, `target = ceiling`, and

```
ref_t = ref_{t-1} * (1 + 0.01*(M-1)) = 1.03 * ref_{t-1}
steps clipped until ceiling_t >= peak  =  ceil(ln(J/4) / ln 1.03)
J=10 -> 31 steps | J=100 -> 109 steps | J=1000 -> 187 steps
```

So a 100x regime jump clips the affected tensors for ~109 steps, with
`factor` rising only 3%/step from 0.04. That duration matches the observed
sustained plateaus (49-184 steps of roll20 > 8.0, `SPEED-100K.md:994-1001`).
While clipped, the tensor's effective gradient is the ceiling, i.e. shrunk
by `factor` relative to the gradient the (still-high) loss is asking for;
the loss stays high, peaks stay high, and the ceiling chases at 3%/step.
Clip8 removes the plateau (probe P1, `SPEED-100K.md:1304-1308`) because
`J/8` needs far less catch-up, but it also never binds early
(0-2 clipped/step vs 12-41), so formative spikes pass at 2x magnitude and
descent degrades everywhere (eval@1599 7.85 vs replica 5.42).

**Journal trajectory (recomputed, per-100-step eval diffs of
`param_clip_scaled`, median/max clipped tensors per step over ~395 rows):**

| arm | steps 0-899 | 900-1199 | 1200-1599 |
|---|---:|---:|---:|
| ctrl_a clip4 | 17.1/34.6 | 36.2/40.6 | 21.3/22.7 |
| ctrl_b clip4 | 19.4/48.0 | 33.2/37.6 | 21.2/25.8 |
| ctrl2k clip4 | 17.9/31.2 | 17.9/60.8 | 25.2/29.9 |
| dw4k fp4-dw | 26.7/58.1 | 24.9/30.5 | 21.8/33.6 |
| dw2k fp4-dw | 23.8/29.9 | 26.9/38.1 | 18.3/32.8 |
| probe clip8 | 0.0/1.5 | 0.4/0.9 | 0.2/0.6 |
| probe replica clip4 | 18.9/40.1 | 30.0/54.2 | 17.0/40.0 |

Reading: window-averaged clipped fraction peaks at 60.8/395 = 15.4%, median
~5-9%. There is no 90%-of-params saturation in the count. ctrl arms do rise
pre-onset (17 -> 36/step) while dw4k is flat, but dw2k rises (27 -> 38)
without a plateau (`SPEED-100K.md:1021-1029`, H3 weak-moderate). The count
also cannot show *which* tensors are clipped repeatedly, or for how long:
`param_clip_worst` is only the last step's minimum factor (`gradclip.py:94-97,144-145`),
not a window minimum. The saturation that matters is therefore temporal and
per-tensor (same tensors clipped step after step while `ref` lags), and it
is currently unobservable. That gap drives section 3.

## 2. Primary design: conditional fast-up EMA (single path)

Keep `M = param_clip` (default 4.0) and the target cap. Change only the EMA
rate on steps where the clip actually binds:

```
alpha_t  = 0.10  if factor_t < 1   (peak_t > ceiling_t: sustained-overload evidence)
           1 - decay  (= 0.01)  otherwise
ref_t    = ref_{t-1} + alpha_t * (min(peak_t, ceiling_t) - ref_{t-1})
```

`factor_t` is already computed device-side before the update
(`paramtail_triton.py:159` before `:165`; `gradclip.py:199` before `:203`),
so the selection is one `where` in the kernel and one branch in the loop
reference. No config field, no runtime variant: `alpha_fast = 0.10` is a
module constant in `gradclip.py`, passed beside `alpha` exactly as today
(`gradclip.py:142`, `paramtail.py:140-148`). Discrimination is by duration:
an isolated spike gets the old protection for that step and moves `ref` by
at most +30% (next ceiling 5.2x old ref, vs 4.12x today and 8.0x under
clip8); a sustained regime (clipped step after step) releases quickly:

```
steps clipped until ceiling >= peak:   J=10 -> 4 | J=100 -> 13 | J=1000 -> 22   (1.30x/step vs 1.03x)
```

**Hard bounds.**

- Growth: `ref_t <= 1.30 * ref_{t-1}` always (clipped: `0.10*(4ref-ref)`;
  unclipped: `target <= ceiling = 4ref`, rate 0.01, so `<= 1.03 * ref`).
- Decay: `ref_t >= 0.99 * ref_{t-1}` (downward moves always use 0.01,
  since `factor < 1` implies `target = ceiling > ref`). No zero-step
  collapse: seeded nonzero `ref` stays positive; the empty-reseed path
  (`gradclip.py:197-204`) is unchanged.
- No explosion: `ref_t` is a convex combination of `ref_{t-1}` and
  `target <= peak_t`, so `ref_t <= max` peak ever seen for that tensor.
- Multiple bounds: the ceiling multiple against `ref_{t-1}` is exactly
  `param_clip` every step; against a stale `ref` it grows at most 1.30x/step
  and only while clipped. Finite peaks always get `factor > 0`; non-finite
  peaks keep today's clear-to-zero semantics (`gradclip.py:208`).

**Initialisation (deliberately unchanged, no N-step measure-only warmup).**
First-nonzero-peak seeding stays (`gradclip.py:187-197`). An N-step
measure-only warmup is rejected on evidence: clip8's harm is already visible
at eval@99 (+1.49 vs replica, `SPEED-100K.md:1299-1300`), i.e. the early
ceiling is load-bearing, and the EMA horizon is ~100 steps
(`0.99^100 = 0.37`, `0.99^300 = 0.05`), so initialisation cannot cause a
step-1000 excursion. A device-side per-tensor observation counter to gate
`alpha_fast` for the first 100 steps was costed and rejected: +1 int8
byte/tensor-row and a kernel branch to protect a regime already forgotten
by step ~300.

**Rejected alternatives.** Phase-dependent multiple: the excursion window is
absolute-step (950-1600 in both 2000- and 4000-step runs,
`SPEED-100K.md:1004-1009`) and seed-dependent (seed8: no plateau,
`:1315-1317`); a schedule keyed to either overfits seed 7 and does not
transfer to a 146k-step production run. Per-tensor adaptive multiple in
[4, 8]: extra bf16 state/tensor, more kernel surface, and slower catch-up
once the cap binds (ref still grows only 3%/step). Both rejected in favour
of the one-line rate change above.

**State bytes (per parameter tensor row, not per element; ~395 rows in the
production shape).**

| state | dtype | bytes/row | persistent? |
|---|---|---:|---|
| `ref` (existing, `gradclip.py:85`) | table dtype (bf16 prod) | 2 | checkpointed |
| `seeded` (existing, `:86`) | int32 | 4 | checkpointed indirectly |
| window clip count (new, section 3) | int16 | 2 | transient, reset at eval |
| window min-factor bits (new, section 3) | int32 | 4 | transient, reset at eval |
| fast-up extra persistent state | none | 0 | n/a |

No fp32 bulk added (existing per-block fp32 scratch `block_max`,
`gradclip.py:88-90`, unchanged). Scalars `scaled`/`calls` stay device int32
(`gradclip.py:92-93`). Amortised over 191M elements the persistent cost is
~1.2e-5 B/element (2370 B total over ~395 rows).

## 3. Alternating-hypothesis guard: per-tensor reporting first

The count trajectory does not segregate ctrl from dw (section 1 table), so
saturation may be symptom: a few outlier tensors (the `beta.scale` spike
class in the module docstring, `gradclip.py:5-6`) clipped every step could
account for most clipped param-steps, with the rest of the plateau caused
by dense-dw grad distribution itself (`SPEED-100K.md:1041-1047`: not
decidable from logs).

Ship reporting (phase A, behaviour unchanged) before the rate change
(phase B). Device-side per-row window accumulators, updated in
`factor_kernel` beside the existing `scaled` atomic
(`paramtail_triton.py:172-174`) and in the loop at `gradclip.py:200`:
`clip_count` int16 (atomic_add when `factor < 1`) and `clip_min_bits` int32
(atomic_min on the factor bit pattern, the existing `worst_bits` trick,
`gradclip.py:97`). Both included in `capture()` (`gradclip.py:211-221`) so
graph capture undo stays exact (`graph.py:361,418-419`). Read and zeroed
only at the eval journal site (`trainer.py:972`), where the trainer already
syncs (`int(clip.scaled)`); no per-step host reads anywhere.

`PerParamClip` gains an optional `names` list parallel to `parameters`
(host strings only; trainer passes `named_parameters()` at
`trainer.py:221-222`, lengths asserted). New eval-journal fields:

- `param_clip_window_steps`: steps since last reset (host int).
- `param_clip_frac`: window clipped param-steps / (rows x window steps), 4dp.
- `param_clip_top8`: up to 8 rows `[name, shape, clip_count_window, min_factor_window]`, sorted by count.
- `param_clip_groups`: `{embedding, attn, mlp, norm_scale, other}` clipped
  param-step totals over the window (host prefix rules on names; boundary only).

**Decision rule:** if the top 8 tensors account for >= 50% of window clipped
param-steps in the 900-1600 window of a fresh 1600-step ctrl run, stop:
the cause is concentrated outliers, fast-up is the wrong fix for them
(it would release a clipped outlier's ceiling 30%/step), and the follow-up
is a per-group ceiling change scoped by the names in `param_clip_top8`.
Otherwise proceed to phase B. Reporting fields stay after phase B (they are
the clip-rate trajectory gate in section 4).

## 4. Parity and quality gates

Commands run from `/home/sehaxe/dormouse2/train`. The ±0.01 @800 gate as
briefed is below the measured same-device noise floor
(eval@8-batch swings ±0.3-0.5 early; identical-config spreads ±0.04-0.125,
`SPEED-100K.md:141-147,643-645`); it is kept but only resolvable under the
averaging protocol in G3, else the verdict is UNRESOLVED, not PASS.

| gate | command / protocol | pass |
|---|---|---|
| G0 reporting sanity | 1600-step ctrl run; recompute `param_clip_frac` and group sums from `param_clip_scaled` diffs | fields consistent; top8 sums <= window scaled delta |
| G1 synthetic release | new tests `test_sustained_overload_releases_within_13_steps`, `test_one_spike_moves_ref_by_at_most_30_percent` in `tests/test_gradclip.py`: seed ref, inject `peak = 100*ref` sustained (loop path, CPU); J=100 hard-jump analogue of the step-~1000 injection | clipped steps <= 13 (old: 109); after 1 spike step `ref <= 1.30*ref_0` and next ceiling `<= 5.2*ref_0` |
| G2 existing suites | `uv run --no-sync python -m pytest tests/test_gradclip.py tests/test_trainer.py -q` | all pass (incl. `test_trainer.py:245` resume-restores-clip, `:265` refuses-without-clip-state); fused-kernel parity via existing graph tests where a GPU is present |
| G3 quality (paired) | 1600-step ctrl new-code vs archived clip4 replica (`SPEED-100K.md:1334-1336`, `PYTHONSAFEPATH=1`, GPU1 claim file); primary: plateau criterion = sustained roll20 > 8.0 run >= 49 steps in 900-1600 (`:1053-1054`). Secondary: eval@799 and eval@1599 deltas on 3-checkpoint means with `eval_batches=32`, split-half halves agreeing within 0.01 (method `:881-886`) | no plateau; `delta_eval@1599 <= +0.02` one-sided (non-inferiority form recommended at `:901-907,1056-1064`); two-sided abs-delta <= 0.01 @800 only if split-half precondition holds, else UNRESOLVED; eval@99 not degraded > +0.02 (clip8 early-harm signature, `:1306-1308`) |
| G4 trajectory | journal `param_clip_frac` per window | no 100-step window >= 90% rows clipped (hard bound; observed max 15.4%); alarm + phase-A re-read if >= 25% sustained 300 steps |
| G5 lint/types | `uv run --no-sync ruff check <touched>` + `ruff format --check`, `mypy src/dormouse_train/train` | clean |

## 5. Implementation plan (no code in this task)

OpenSpec change name: `clip-fast-release` (`openspec/changes/clip-fast-release/`).

Phase A (reporting only, behaviour bit-identical):

- `gradclip.py`: `names` kwarg + alignment assert (`__init__` `:65-76`);
  allocate `clip_count`/`clip_min_bits` per table (`:83-90`); loop updates
  (`:200` area); `capture()` entries (`:211-221`); new boundary-only
  `snapshot_window()` (copy + zero; called only from `trainer.py` eval site).
- `paramtail.py`: `Table.clip_count/clip_min` fields (`:58-79` area);
  `clip_step` signature (`:140-148`) passes the two new buffers.
- `paramtail_triton.py`: `factor_kernel` adds count/min updates at
  `:172-174`.
- `trainer.py`: pass names (`:221-222`); journal fields at `:972-973`
  (reuse the snapshot for the final row `:1074`).

Phase B (rate change, single path):

- `gradclip.py`: `_FAST_ALPHA = 0.10` constant; pass `alpha_fast` at
  `:135-143`; loop branch at `:198-204`.
- `paramtail.py` / `paramtail_triton.py`: `alpha_fast` arg; `alpha` select
  in `factor_kernel` between `:159` and `:165` (`where(factor < 1, fast, base)`).

Untouched on purpose: `config.py`, `config_load.py`, `config_validate.py`
(no new knob); `checkpoint.py`, `resume.py` (see resume note below).

Tests: the two G1 tests, a `snapshot_window` count/min/reset unit test
(loop path), a names-alignment test, and a tiny-trainer journal-field test
following the existing patterns in `test_trainer.py`. Estimated delta:
~110 lines production (A ~85 + B ~25), ~120 lines tests.

**Resume compatibility: old checkpoints load, no version bump, no refusal.**
Phase B adds zero persistent state, so the payload shape is unchanged
(`state()` `gradclip.py:223-233`: `multiple/decay/average/scaled/calls`;
`load_state` `:235-257` reads exactly those, tolerant of missing counters
via `_as_int` `:48-50`). An old checkpoint resumes with its refs intact and
the new update applies from the resume step; provenance is already recorded
by the checkpoint code blob (`checkpoint.py:116-118`). Window counters are
transient: reset on restore, first post-resume window reports its true
`param_clip_window_steps`. Downgrade to old code also loads (unknown keys
ignored). Justification: the alternative (refuse) would block every
in-flight run for a change whose entire state is the existing `ref` rows.

## 6. Open risks

- AdamW8Bit is partly scale-invariant per element, so releasing `factor`
  may not translate 1:1 into step recovery; G3 (loss/plateau on the real
  1600-step arm) is the deciding gate, G1 only proves the factor trajectory.
- Burst spikes lasting 2-3 steps (shared spike windows last ~30 steps,
  `SPEED-100K.md:870-873`) will fast-release; ceilings inflate 30%/step
  during bursts. G3's eval@99 and G4 alarms watch for clip8-like harm.
- bf16 `ref` rounding: base 1% updates are near bf16 ulp (existing);
  10% fast updates are well above it, so release is not lost to rounding.
- If phase A shows concentrated outliers (section 3 rule), phase B must not
  ship; the fix re-scopes to per-group ceilings for the named tensors.
- dw arms recover without any clip change (`SPEED-100K.md:1319-1321`);
  if phase A shows identical top-8 tensors in ctrl and dw, the dense-dw
  interaction remains partly unexplained and fast-up is a mitigation
  proven only by G3, not a root-cause cure for dw.


## 7. Implementation (2026-12-12, same session tree)

Phase A and Phase B shipped together in one change (briefed that way):
reporting (section 3) plus the fast rate (section 2). OpenSpec change
`clip-fast-release/` created (`bunx @fission-ai/openspec validate
--strict clip-fast-release`: valid).

Files changed (vs HEAD; `trainer.py` was already dirty from other work,
my hunks there are +33/-1 inside that diff, built on the working tree,
nothing overwritten; `gradclip.py`/`paramtail*.py` were clean):

- `gradclip.py` +126/-6: `_FAST_ALPHA = 0.10`; `names` kwarg (length
  asserted, follows the requires-grad filter); per-table int16
  `clip_count` + int32 `clip_min_bits`; device `window_steps`;
  `snapshot_window()` copy+zero; `capture()` entries; window reset in
  `load_state`. `state()` payload unchanged (verified: still exactly
  `multiple/decay/average/scaled/calls`).
- `paramtail.py` +9/-0: `Table.clip_count/clip_min_bits`;
  `clip_step(..., alpha_fast)`.
- `paramtail_triton.py` +11/-1: `alpha_fast` arg, `alpha_eff` select,
  count/min updates in `factor_kernel`.
- `trainer.py` +33/-1 (my hunks): names passed from `named_parameters()`;
  one `snapshot_window()` per eval boundary (line ~955); eval-row fields
  beside `param_clip_scaled/worst`; end row reuses the last snapshot.
  No per-step host reads added (`snapshot_window` has exactly one
  caller, the eval site); no runtime flag anywhere in engine code.

Two deviations from the sketch equations, both forced:

1. Upward guard. The fast rate applies only when `factor < 1` AND
   `min(peak, ceiling) > ref`. At `multiple >= 1` (production 4.0) this
   is identical to the design rule. It binds only for `multiple < 1`,
   where a clipped target can sit below the reference and the plain
   rule would fall 9%/step, breaking the stated 0.99 decay floor.
2. int16 count update in Triton. Attempt 1 of the GPU probe died at
   graph capture: `atomic_add does not support int16`. Storage stays
   int16 per spec; the kernel grid is one program per row, so the count
   update is a per-row load/add/store (no other program touches that
   row). The min-bits update keeps `atomic_min` on int32.

No env/config gate was added anywhere, including probe scripts: the
control arm is the archived replica journal (see G3).

### Gates

- G1 PASS. `test_sustained_overload_releases_within_13_steps` and
  `test_one_spike_moves_ref_by_at_most_30_percent` in
  `tests/test_gradclip.py` (plus decay-floor, snapshot and names tests).
  Measured: J=100 sustained overload clips exactly 13 steps (old: 109);
  one spike moves ref 1.0 -> 1.300 (fp32: 1.29999995).
- G2 PASS. `pytest tests/test_gradclip.py tests/test_trainer.py -q`
  (CPU, threads=2): 31 passed (10 gradclip + 21 trainer), 0 failed,
  0 skipped in the summary line. Includes resume-restores-clip and the
  new tiny-trainer journal-field test. Re-ran gradclip suite after the
  int16-kernel fix: 10 passed.
- G5 PASS. `ruff check` clean on all touched files; `ruff format`
  applied to touched files only (trainer diff limited to my hunks);
  `mypy` on the 4 touched source files: no issues.
- G0 PASS (from the G3 run's journal). Per-window group totals equal
  the `param_clip_scaled` diffs at every eval boundary; top8 sums are
  below the group totals in all 16 windows.
- G4 PASS. Max 100-step window `param_clip_frac` = 0.042 (hard bound
  0.90; alarm 0.25 sustained-300 not approached).
- Kernel parity (probe script, GPU1): loop vs fused over 30 steps with
  a 10-step 100x burst, fp32 and bf16. fp32: max grad diff 0.0, refs
  and snapshots identical. bf16: refs and snapshots identical, max
  grad diff 0.125 (one bf16 ulp at burst magnitude). Fast-alpha
  selection matches between paths.
- G3 FAIL (quality), measured 2026-12-12 23:04-23:20 +03:00 on GPU1
  (verified free at launch: 27 MiB, no compute apps; claim file
  `/tmp/opencode/g1fix/gpu1.holder`). Paired protocol exactly as
  designed: replica config (`probe_ctrl_replica.toml`, seed 7,
  `param_clip=4.0`, `eval_batches=8`, graph on) with only `out=`
  renamed to `runs/speed100k/probe_ctrl_fastrel_r2`, 1600 steps,
  `PYTHONSAFEPATH=1`, exit 0 in 976 s. Control is the archived replica
  journal (finished 22:53 same evening). Confound check: start records
  differ only in `config_sha` (the `out=` rename), the dirty-file list
  (adds the 4 touched files) and timestamp; an mtime scan shows only
  the 4 touched files changed under `src/` between the two launches.
  The comparison is clean.

  | eval loss | @99 | @799 | @1599 |
  |---|---:|---:|---:|
  | fast-release (new code) | 8.680 | 8.123 | 5.904 |
  | replica clip4 (archived) | 8.686 | 6.018 | 5.417 |
  | delta | -0.006 | +2.106 | +0.487 |

  One-sided gate `delta@1599 <= +0.02`: FAIL by +0.467. Reference clip4
  arms cluster at @799 = 5.95-6.62 (2k/4k ctrls and dw arms); the new
  arm's 8.123 sits >1.5 above that cluster, and its descent stalls
  @699-1199 (6.42 -> 8.12 -> 8.15 -> 7.35 -> 7.14 -> 7.12) before
  recovering. eval@99 is unharmed (-0.006; the clip8 early-harm
  signature is absent).

  Plateau criterion: FORMAL roll20 verdict UNRESOLVED from these
  journals - both arms log step loss at only 16 of 1600 step rows
  (eval steps, SAFEPATH/graph arm), so a per-step roll20 run length is
  not computable. On the eval proxy used for the P1/replica arms in
  `SPEED-100K.md`, the replica excursion bump (+1.93 @899, +0.58 @999)
  is absent in the new arm (max rise +0.03) - but the new arm is
  already elevated from @799, i.e. the excursion moved earlier rather
  than disappearing. Split-half: NOT SUPPORTED by this instrument
  (single eval loss per boundary at `eval_batches=8`; no half-batch
  losses journalled, no @799 checkpoint saved), so the two-sided
  @800 gate is UNRESOLVED per the G3 precondition, with the
  cluster comparison above as the context.

  Top-8 rule (section 3): windows ending 999-1599 (steps 900-1599)
  hold 5843 clipped param-steps; the top-8 rows hold 352 = 6.0%,
  far below the 50% stop threshold. Clipping is diffuse, not
  concentrated outliers; that part of the design expectation holds.

### Verdict

Implementation matches the design equations on both paths (G1, parity)
and the reporting works end-to-end on GPU (G0, G4, top-8 rule). The
quality gate fails: at the specified alpha_fast=0.10 the paired
1600-step arm ends +0.487 eval loss behind its replica and passes
through a worse @799 excursion, consistent with the section 6 burst
risk (shared spike windows fast-release, ceilings inflate 30%/step,
large gradients pass while the loss is high). Do not ship the rate
change as-is on this evidence; the reporting half stands on its own
and produced the deciding data. A retry would need a different release
rule (e.g. fast rate only after consecutive clipped steps, which the
design rejected for cost - that rejection should be revisited with
these numbers), not a re-measure of this one.


## 8. v2: bounds only, no alpha split (2026-12-12)

v1's fast rate was removed entirely: `_FAST_ALPHA` deleted from
`gradclip.py` (loop is back to
`reference.lerp_(min(peak, ceiling), 1-decay)` for every move),
`alpha_fast` deleted (not pinned) from `paramtail.clip_step` and from
`factor_kernel` (`_fma(alpha, ...)` again). Reporting is unchanged:
int16 `clip_count` (per-row load/store in the kernel), int32
`clip_min_bits`, `window_steps`, `snapshot_window()`, capture entries,
trainer eval/end journal fields. No other src file changed.

### Bounds after the revert: emergent, and tighter than the caps

With the single base rate 0.01 and target `min(peak, ceiling)`:

- Growth: unclipped `target = peak <= ceiling = 4*ref`; clipped
  `target = ceiling`. Either way `ref_new <= ref + 0.01*(4*ref - ref)
  = 1.03 * ref` at the default multiple - inside the 1.30x cap, which
  therefore never binds upward at alpha 0.01 (it would need
  `multiple > 31`).
- Decay floor: `target >= 0`, so `ref_new >= ref - 0.01*ref =
  0.99 * ref` for every multiple, including `multiple < 1` where a
  clipped target sits below the reference (the case v1's upward guard
  existed for). No guard code is needed at a single rate.
- Ceiling: `ref_new` is a convex combination of `ref_old` (<= largest
  peak so far, by induction from seeding) and `target <= peak_t`, so
  `ref <= max peak ever seen` still holds.

Honest consequence: bounds-only at alpha 0.01 is mathematically the
pre-v1 baseline plus reporting. The caps are properties to test, not
mechanisms that change any step.

### G1 recomputed (loop path, fp32, multiple 4.0, decay 0.99)

- Sustained J=100: `ceil(ln(100/4)/ln(1.03)) = 109` clipped steps
  (measured exactly 109; test renamed
  `test_sustained_overload_releases_at_base_rate_in_109_steps`).
- One spike: ref 1.0 -> 1.030 (bound test retained as regression).
- Decay floor and a new all-bounds test
  (`test_reference_stays_within_the_step_bounds`) pass, including the
  `multiple = 0.5` downward case.
- Suites: `pytest tests/test_gradclip.py tests/test_trainer.py -q`
  (CPU threads=2): 32 passed (11 + 21), 0 failed/skipped. Ruff and
  mypy on touched files clean.

### Probe (paired replica protocol, GPU1)

Paired replica protocol: `out=` renamed only
(`runs/speed100k/probe_ctrl_boundsonly_r2`, 1600 steps,
`PYTHONSAFEPATH=1`, graph on, exit 0 in 963 s, 23:27-23:43 +03:00).
GPU1 at launch held one foreign tenant (pid 226048,
abstract_puzzles proto, 1137 MiB, ~5% GPU util - inside the <2 GiB
pinned-card criterion; the run then held the card exclusively in
practice at 4523 MiB total). Control: archived replica. Confounds:
src files changed between the v1 probe finish (23:20) and this launch
are exactly `gradclip.py`, `paramtail.py`, `paramtail_triton.py`
(the alpha lines); none changed during the run; start records differ
from the replica only in `config_sha` (the `out=` rename), the dirty
list and timestamp.

| eval loss | @99 | @799 | @1599 |
|---|---:|---:|---:|
| v2 bounds-only | 8.734 | 7.497 | 5.206 |
| replica clip4 | 8.686 | 6.018 | 5.417 |
| delta v2-rep | +0.049 | +1.480 | -0.211 |
| v1 fast-release (for scale) | 8.680 | 8.123 | 5.904 |

One-sided gate `delta@1599 <= +0.02`: passes numerically (-0.211).
But this pass is not evidence: v2 math is identical to the replica's,
yet the trajectories diverge by +1.480 @799 and -0.211 @1599 purely
from run-to-run nondeterminism amplified in the unstable region
(the v2 arm bumps @799 and @1399, the replica @899-999). The
identical-math rerun spread measured by this pair exceeds the gate
width, so this probe cannot distinguish v2 from baseline at either
@799 or @1599. Symmetrically, v1's +0.487 @1599 failure exceeded
that spread, so the v1 harm conclusion stands, with magnitude
uncertain by roughly the spread.

Plateau (eval proxy; per-step roll20 UNRESOLVED, step loss logged
16/1600 in all arms; split-half unsupported at `eval_batches=8`):
max 100-step eval rise in 900-1599 is +1.086 @1399 (v2) vs +1.933
@899 (replica) vs +0.031 (v1). Bounds-only does not remove the
excursion; it reproduces baseline behaviour, bumps included.
G0 holds (group totals = scaled diffs, all windows); G4 holds
(max window frac 0.109 < 0.25 alarm); top-8 share 900-1599 is
1025/14793 = 6.9%, still diffuse, with attn `*.scale` rows recurrent
at the top of individual windows.

### Verdict

No-ship as a clip redesign: bounds-only is baseline math plus
reporting, and the probe proves it cannot be distinguished from
baseline while the excursion persists. Ship only the reporting and
the bound tests if wanted; the alpha revert itself is safe by
construction (it restores the replica's update rule).

Next design from this data (design only, not implemented): the
missing signal is duration, not magnitude - v1 fast release helped
sustained overload (G1) but harmed on bursts (G3 @799), and v2 shows
onset timing itself is chaotic under rerun. Gate any future fast
rate on a per-row consecutive-clipped streak (fast only after, say,
5+ consecutive clipped steps; a transient int16 streak counter beside
the existing window count, reset on an unclipped step, not at eval
boundaries), and judge it with a same-week replica rerun pair to
measure the noise floor before comparing arms. Per-group ceilings
for the recurrent attn `*.scale` rows remain the fallback if streak
gating also fails, despite the diffuse 6.9% top-8 share.

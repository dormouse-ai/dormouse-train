# Spec Delta

## ADDED Requirements

### Requirement: Fast release under sustained overload

When a step's peak exceeds the ceiling (`factor < 1`) and the clipped
target `min(peak, ceiling)` exceeds the reference, the reference update
SHALL use rate 0.10; otherwise it SHALL use `1 - decay`. The ceiling
multiple stays `param_clip` (default 4.0) every step on both the loop
and fused-kernel paths, with no runtime variant. Under sustained
overload at `peak = 100 * ref` the clip SHALL release within 13 clipped
steps.

#### Scenario: Sustained 100x overload releases in 13 steps

- **WHEN** a parameter seeded with `ref = 1` receives `peak = 100`
  every step at `multiple = 4.0`, `decay = 0.99`
- **THEN** at most 13 of the steps are clipped before `ceiling >= peak`

#### Scenario: One spike moves the reference by at most 30%

- **WHEN** a parameter seeded with `ref = 1` receives one step at
  `peak = 100` and then ordinary steps
- **THEN** after the spike step `ref <= 1.30` and the next ceiling is
  at most `5.2 * ref_at_seed`

### Requirement: Reference bounds

The reference SHALL NOT grow by more than 1.30x in one step at the
default multiple, SHALL NOT fall below 0.99x of its previous value in
one step for any multiple, and SHALL NOT exceed the largest peak ever
seen for that parameter.

#### Scenario: Downward moves keep the base rate

- **WHEN** `multiple < 1` makes a clipped target sit below the
  reference
- **THEN** the reference falls by at most the base rate (1%), not the
  fast rate

### Requirement: Boundary-only window reporting

Per parameter row, the clip SHALL accumulate a transient int16 count of
clipped steps and an int32 minimum factor bit pattern, read and zeroed
only at eval journal boundaries (`snapshot_window()`), never per step.
Graph capture undo SHALL restore the accumulators exactly.

#### Scenario: Snapshot resets the window

- **WHEN** `snapshot_window()` is called twice with no steps between
- **THEN** the second call reports 0 steps, fraction 0.0 and no top rows

#### Scenario: Capture undo restores reporting state

- **WHEN** a CUDA-graph capture warms up and is undone
- **THEN** `clip_count`, `clip_min_bits` and the window-step counter
  return to their pre-capture values

### Requirement: Eval journal window fields

Eval rows SHALL carry `param_clip_window_steps`, `param_clip_frac`,
`param_clip_top8` and `param_clip_groups`; the end row SHALL reuse the
last eval snapshot. `param_clip_frac` is clipped param-steps divided
by rows x window steps. `param_clip_top8` holds up to 8 rows of
`[name, shape, clip_count_window, min_factor_window]` sorted by count.
`param_clip_groups` holds per-group clipped param-step totals.

#### Scenario: Eval row carries the window

- **WHEN** a run with the clip on writes an eval row
- **THEN** the four window fields are present, the group totals sum to
  the window's clipped param-steps, and the top8 counts sum to no more
  than that total

### Requirement: Checkpoint payload unchanged

`state()` SHALL keep writing exactly
`multiple/decay/average/scaled/calls`. A checkpoint written before this
change SHALL load with references intact, and the window accumulators
SHALL reset on restore (they are transient, not checkpointed).

#### Scenario: Old checkpoint resumes

- **WHEN** `load_state` restores a pre-change payload
- **THEN** references match the payload and the first post-resume
  window covers only post-resume steps

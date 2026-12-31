# Design

## Context

`Tape.move` mixes a 3-way shift of the current head distribution with the
content address through a learned scalar gate (tape.py:117-128), and
`apply_tape` reads at the resulting head position. Walking works for copy
(sequential access) and fails for reverse (needs the last-written cell
first, then the one before it: content order, not position order): 0/200
exact at length 32.

## Goals / Non-Goals

**Goals:**

- Read weights selectable by content over all cells, query = current state.
- Shift behaviour bit-identical behind the default flag value.
- Counters that grow with sequence length, so a silent content path is
  impossible when enabled.

**Non-Goals:**

- Write-path changes, hard reads, more cells as a substitute for addressing.

## Decisions

- Addressing is a mode flag orthogonal to `tape_read_mode` (scaling) and to
  `tape_cells` (on/off), because the three measured failure axes are
  presence, scale and addressing and must stay separable in A/Bs.
- Content read reuses `Tape.content_address` (cosine key x8, softmax) as
  built; no new projection. Cost is one [cells x width] score per read,
  already paid in `move` today.
- `apply_tape` is the single integration point: both loop forms that call
  it get the mode without call-site changes.

## Risks / Trade-offs

- [Soft content read blurs cells at length 32] -> The reverse32 gate
  measures exactly this; temperature stays at the built-in x8 until the
  gate says otherwise.
- [Content read ignores position and breaks copy] -> copy32 >= 0.80 is a
  joint gate, not an alternative.

## Migration Plan

Land with `tape_address_mode = "shift"` (today). Flip to `"content"` only
in probe/A-B configs after the synthetic gate passes; archive with the
probe numbers recorded.

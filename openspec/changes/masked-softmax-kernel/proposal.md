# Proposal

## Why

A causal attention row at position zero is fully masked. The old project has already treated that row as a zero vector, which is a different value from the undefined softmax the mathematics requires. v3 states the rule before any kernel exists.

## What Changes

- Add `v3/reference/softmax.py`: a float64 oracle over a boolean mask.
- Add `v3/kernel/softmax.py`: a float32 row-wise kernel.
- Add a comparison that treats an all-masked row as a refusal, not a zero vector.
- Add core-Lean lemmas: an all-false mask has a zero denominator and therefore an undefined softmax.

## Capabilities

### New Capabilities

- `masked-softmax`: row-wise softmax over a boolean mask, with exactly-zero masked entries and an explicit all-masked refusal.

### Modified Capabilities

## Impact

- New tree only; no existing module is changed.
- CPU only.

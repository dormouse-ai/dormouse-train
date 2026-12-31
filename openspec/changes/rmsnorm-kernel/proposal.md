# Proposal

## Why

The v3 rewrite must be proven against an independent oracle before it is optimised. RMSNorm is the first operation: every decoder block applies it twice, and a silent dtype or epsilon drift moves every downstream activation.

## What Changes

- Add `v3/reference/rmsnorm.py`: a float64 numpy oracle written as an explicit row loop.
- Add `v3/kernel/rmsnorm.py`: a float32 vectorised kernel.
- Add `v3/compare`: max absolute and relative error against the tolerance this change declares.
- Add `v3/lean`: core-Lean lemmas for the zero row and the shared ternary quantiser.

## Capabilities

### New Capabilities

- `rmsnorm`: root-mean-square normalisation over the last axis with an explicit dtype, epsilon floor and comparison tolerance.

### Modified Capabilities

## Impact

- New tree only; no existing module is changed.
- CPU only; no Triton or CUDA path.

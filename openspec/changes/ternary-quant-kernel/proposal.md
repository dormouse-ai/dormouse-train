# Proposal

## Why

Ternary weights are the shipped low-bit arm, and three of its rules have already produced bugs: the zero scale, the rounding tie, and the clamp boundary. v3 needs one oracle that states those rules before a kernel is allowed to optimise them.

## What Changes

- Add `v3/reference/ternary.py`: a float64 oracle that separates scale, code and dequantisation.
- Add `v3/kernel/ternary.py`: a float32 vectorised kernel.
- Add `v3/compare` for the dequantised weights and the integer codes.
- Add core-Lean proofs for clamp idempotence, rounding idempotence and zero-scale dequantisation.

## Capabilities

### New Capabilities

- `ternary-quant`: symmetric ternary quantisation with an abs-mean scale, half-even ties, a clamped code alphabet and an explicit zero-scale rule.

### Modified Capabilities

## Impact

- New tree only; no existing module is changed.
- CPU only; numpy, no torch.

# Design

## Context

The old engine keeps the fp32 shadow, computes a detached abs-mean threshold and reads `scale * code`. v3 separates the three steps so the oracle can test each rule alone. See proposal.md for motivation.

## Goals / Non-Goals

**Goals:**

- Scale, code and dequantisation are separate functions in both the reference and the kernel.
- The tie and the zero scale are stated and tested, not left to the host language.
- Lean proves clamp idempotence, rounding idempotence and zero-scale dequantisation.

**Non-Goals:**

- Training, straight-through gradients, packing, and the learned scale of the old engine's training arm.
- Replacing `quant.ternary_codes` in the old engine.

## Decisions

- `numpy.rint` is the rounding primitive. It is half-to-even, the same rule as IEEE 754 and `torch.round`.
- The zero scale returns a zero code and a zero dequantisation before any division. The old engine instead clamps the scale to `1e-8`; the divergence is reported, not copied.
- Codes are integers, so the comparison requires exact equality; only the dequantised value carries a float tolerance.

## Risks / Trade-offs

- [A weight vector whose mean magnitude is below `1e-8`] -> The reference keeps the code; the old engine's clamp zeros it. The report names the engine as the deviating side.
- [float32 `w / s` can sit next to a tie differently from float64] -> Test vectors put the tie exactly on a representable value; random vectors cannot land on it.

## Migration Plan

The kernel replaces the code builder only after the comparison is green on CPU and the GPU path is separately measured.

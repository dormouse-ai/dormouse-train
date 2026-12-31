# Design

## Context

`v3/` is a new tree at the repository root. The gate runs on CPU with numpy only; the old engine is torch and is not imported by the gate. See proposal.md for motivation.

## Goals / Non-Goals

**Goals:**

- One literal float64 oracle and one vectorised float32 kernel with a machine-readable tolerance.
- Explicit edge cases: zero row, non-positive epsilon, output dtype.

**Non-Goals:**

- CUDA, Triton, a backward pass, and a Lean proof of the square root.
- Replacing the old engine's call sites.

## Decisions

- Reference in float64. A float32 oracle would share the kernel's rounding and stop being independent.
- Kernel multiplies by `1 / sqrt(...)` (rsqrt) to match the old engine's eager path. The spec writes division; the two are algebraically identical and the tolerance covers the last bit.
- Both implementations reject `eps <= 0`, so a zero row cannot become `0 / 0`.

## Risks / Trade-offs

- [fp32 `x^2` overflows above 3.4e38] -> Inputs are normalised activations; the oracle reports the overflow instead of hiding it.
- [float32 rsqrt differs in the last bit from float64 division] -> Tolerance is set from the measured error with a 10x margin.

## Migration Plan

The kernel replaces `fused.norm` only after the comparison passes in CI. That replacement is a later change.

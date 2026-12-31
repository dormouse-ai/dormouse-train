# Design

## Context

Attention masks are boolean in v3, not additive `-inf`. A boolean mask makes the all-masked row detectable, which an additive mask cannot do without inspecting `-inf`. See proposal.md for motivation.

## Goals / Non-Goals

**Goals:**

- Masked entries are exactly zero.
- An all-masked row raises, so a caller cannot mistake it for a zero distribution.
- Lean states the denominator is zero and therefore the softmax is undefined.

**Non-Goals:**

- Fused attention, dropout, and backward passes.
- Matching the old engine's additive-mask path.

## Decisions

- Refuse the all-masked row with `ValueError`. Returning NaN would propagate silently; returning zero would be a wrong probability vector.
- Compute the max over unmasked entries only. A masked `-inf` does not enter the maximum.

## Risks / Trade-offs

- [A caller relies on the old zero-vector behaviour] -> It must handle the explicit error instead; that is the point of the change.
- [float32 `exp` differs from float64 in the last bits] -> Tolerance is measured on the oracle and documented here.

## Migration Plan

The attention call sites move to the boolean mask only after the reference and the comparison exist.

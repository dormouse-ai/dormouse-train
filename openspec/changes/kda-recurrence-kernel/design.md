# Design

## Context

The old engine implements a gated delta rule (`S <- a S - beta k k^T S + beta k v^T`) and returns a state built from `q.new_zeros`, so the state dtype follows the input dtype. The v3 spec is the plain linear recurrence `S <- a S + k v^T` and fixes the state at float32. See proposal.md for motivation.

## Goals / Non-Goals

**Goals:**

- One float64 oracle that spells out the token loop.
- A float32 kernel whose state and update are explicitly float32.
- Lean proves the affine update and its linear homogeneous part.

**Non-Goals:**

- The delta-rule correction, chunked forms, FLA, and backward passes.
- Reproducing the old engine's dtype choice.

## Decisions

- Accumulate the update in float32 even when the inputs are bf16. bf16 has 8 mantissa bits; a state carried over thousands of tokens in bf16 loses the write.
- Keep `y_t = q_t^T S_t` in float32 and cast the output only at the end.

## Risks / Trade-offs

- [float32 state accumulates error over long sequences] -> The oracle is float64 and the tolerance is checked per step, so the drift is measured, not assumed.
- [The old engine's delta rule has more terms] -> Not comparable operation-by-operation; the report names the difference instead of claiming parity.

## Migration Plan

The kernel replaces `_chunks` only after the comparison passes and the delta-path decision is recorded.

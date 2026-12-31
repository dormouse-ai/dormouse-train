# Design

## Context

Production passes iterate `h <- norm(Block(h))` (with gate blending in
`run_loop`). Measured on the real loop, distinct inputs converge to the same
state (distance 1.9e-6) and per-pass accuracy is flat from pass 2: the loop
map has an attracting fixed point that does not depend on the input, so
later passes cannot add computation about the input.

## Goals / Non-Goals

**Goals:**

- Every pass is a function of (state, input, pass index), not state alone.
- Bit-identical behaviour with the flag off; no new parameters when off.
- The contraction probe and the synthetic depth gate become standing tests.

**Non-Goals:**

- Replacing cascade/stagger/scan routing; a new loop form beside `run_loop`.

## Decisions

- Injection lives in `run_loop` (the shared entry both `run_loop` and
  `run_dual` pass through), not per caller, so all call sites get it.
- Pass identity reuses `loop_pass_signal = "embed"` (learned vector per
  pass, exact identity at step 0 by construction of the existing arms)
  instead of a second embedding table.
- `h0`: the prototype used h0 = 0 with injection; production keeps
  h0 = x behind the same flag until the prototype verdict says otherwise
  (task 2.2). This is the one open design point and it is gated on evidence,
  not preference.

## Risks / Trade-offs

- [Injection makes passes re-read x and ignore accumulated state] -> The
  contraction probe measures input-dependence, and the depth gate measures
  whether accumulated work still helps; both must pass.
- [Warm-start breakage] -> No parameters are built when the flag is off;
  the embed table already exists behind `loop_pass_signal`.

## Migration Plan

Land flag-off. Enable only in the A/B configs for the gate in tasks.md 4.2;
promote in a shipped config only after the gate passes and the prototype
verdict file lands.

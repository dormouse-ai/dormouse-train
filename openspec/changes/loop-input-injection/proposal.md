# Proposal

## Why

The plain loop `h <- norm(Block(h))` without input injection contracts to an
input-independent fixed point: two different inputs end 1.9e-6 apart after
repeated passes and accuracy is flat from pass 2 (measured on the real
model; see `research/CONTRACTION-IS-BLINDNESS.md` and
`tools/loop_depth_sweep.sh`). Extra passes then buy compute, not depth. The
fix direction is input injection per pass plus a pass embedding, so each
pass sees the input (`x`) and which pass it is; the CPU prototype
`tools/loop_inject_proto.py` (arms A plain / B injection / C injection +
pass embedding) is running and its verdict is pending.

## What Changes

- `run_loop` re-adds the pass-0 input `x` at every pass under the new flag
  (`h <- norm(Block(h + x))`), optionally with a learned per-pass embedding
  (`loop_pass_signal = "embed"` already exists for the pass-identity half).
- A contraction probe (two inputs, distance after 8 passes) becomes a test,
  so the fixed-point collapse cannot regress silently.
- The synthetic depth-generalisation gate (depth 6/8) is re-run with the
  injection arms and recorded next to the plain baseline.

## Capabilities

### New Capabilities

- `loop-injection`: per-pass input re-injection in the shared-block loop.

### Modified Capabilities

## Flag, counter, rollback

- Flag (default-off): new `model.loop_input_injection: bool = False`. The
  pass-embedding half reuses existing `model.loop_pass_signal = "embed"`
  (default `"off"`). With the flag off the loop is bit-identical to today.
- Counter (MissingReport-armed when the flag is on): existing `loop_fwd`
  proves passes ran but not injection; new `loop_inject` SHALL be counted
  once per injected pass and armed alongside it.
- Rollback: set `loop_input_injection = False` (and
  `loop_pass_signal = "off"`). No new parameters are built when off, so
  warm-start checkpoints load unchanged.

## What NOT built

- No change to pass routing (cascade, stagger, scan, Krylov, omega, anchor
  forms keep their current semantics; injection composes with the residual
  form first, other forms only via the same shared `run_loop` entry).
- No synthetic verdict claimed: `tools/loop_inject_proto.py` is running;
  there is no `research/LOOP-INJECT-PROTO.md` yet. Loop criteria below are
  NOT-YET-MEASURED.
- The prototype's h0 = 0 start is a research question (task 2.2 decides
  h0 = x vs h0 = 0 for the production form); this proposal does not bake
  the prototype start into production by default.

## Impact

- Files touched (planned): `src/dormouse_train/model/loops.py` (`run_loop`,
  `pass_stream`), `src/dormouse_train/model/model.py` (wiring),
  `src/dormouse_train/config.py`, `src/dormouse_train/config_load.py`,
  `src/dormouse_train/config_validate.py`, `src/dormouse_train/train/wiring.py`
  (counter arming), loop tests under `tests/`, `tools/loop_inject_proto.py`.
- Evidence: `research/CONTRACTION-IS-BLINDNESS.md` (root cause),
  `research/LOOPS-MATH.md`, `tools/loop_inject_proto.py` (running);
  verdict file `research/LOOP-INJECT-PROTO.md` PENDING — not yet landed.

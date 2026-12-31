# Spec Delta

## Purpose

Per-pass input injection in the shared-block loop. Plain
`h <- norm(Block(h))` contracts distinct inputs to 1.9e-6 apart (an
input-independent fixed point); injected passes remain a function of the
input at every pass.

## ADDED Requirements

### Requirement: Default-off gate

`model.loop_input_injection` SHALL default to False. With it False, the
loop SHALL build no new parameters, count no `loop_inject`, and produce
bit-identical output to the pre-change loop on the same seed.

#### Scenario: Flag off is the old loop

- **WHEN** `loop_input_injection = False` and `loop_passes >= 2`
- **THEN** state-dict keys, one-step loss and pass outputs equal the
  pre-change values

### Requirement: Counter fires when enabled

When `loop_input_injection = True`, `loop_inject` SHALL be counted once per
injected pass and SHALL be armed in the MissingReport set, so an
enabled-but-silent injection refuses to start a run.

#### Scenario: Enabled injection is counted

- **WHEN** a run with `loop_passes = 4` and injection on completes one step
- **THEN** `loop_inject` has grown by the number of injected passes in
  that step and `loop_fwd` by the number of loop forwards

### Requirement: No input-independent fixed point

Two distinct inputs `x1 != x2` run through 8 passes with injection on SHALL
end more than 1e-3 apart in mean per-element state distance (plain
iteration measured 1.9e-6). NOT-YET-MEASURED: the prototype
(`tools/loop_inject_proto.py`) is running; no verdict file has landed.

#### Scenario: Distance survives 8 passes

- **WHEN** the contraction probe runs 8 injected passes on two inputs
- **THEN** final mean distance > 1e-3

### Requirement: Depth generalisation improves

On the synthetic depth task, the injection arm SHALL reach exact accuracy
at depth 6 and depth 8 at least 10 points above the plain-iteration
baseline on the same seed set. NOT-YET-MEASURED pending the prototype
verdict (no `research/LOOP-INJECT-PROTO.md` yet).

#### Scenario: Depth 6 and 8 gate

- **WHEN** `tools/loop_inject_proto.py` reports depth 6/8 exact for arms
  A (plain) and B/C (injection)
- **THEN** B/C minus A >= 0.10 at both depths

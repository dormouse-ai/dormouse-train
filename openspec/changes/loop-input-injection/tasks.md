# Tasks

## 1. Flag + counter first

- [ ] 1.1 Add `model.loop_input_injection: bool = False` to `config.py`,
  `config_load.py` (loader pass-through) and `config_validate.py`
  (refuse incompatible combos by name); verify an off-config is
  bit-identical: state dict keys and one-step loss unchanged in loop tests.
- [ ] 1.2 Count `loop_inject` once per injected pass in `loops.py` and arm
  it in `train/wiring.py` when the flag is on (MissingReport); verify a run
  with the flag on but zero injections refuses to start.

## 2. Mechanism

- [ ] 2.1 In `run_loop`, when the flag is on, add the pass-0 input `x` at
  every pass before the block and count `loop_inject`; keep the gate-blend
  and norm order otherwise unchanged. Verify with a two-input probe test
  (task 3.1) before any training run.
- [ ] 2.2 Decide h0 = x vs h0 = 0 from the prototype verdict
  (`tools/loop_inject_proto.py`, arms A/B/C); record the decision and the
  numbers in the pending `research/LOOP-INJECT-PROTO.md`. If the verdict
  file does not exist yet, STOP here and report; do not guess.

## 3. Tests

- [ ] 3.1 Contraction probe test: two distinct inputs through 8 passes;
  distance after pass 8 > 1e-3 (baseline plain iteration measured 1.9e-6).
- [ ] 3.2 Flag-off regression: no `loop_inject` count, no new parameters,
  same one-step loss as pre-change on a fixed seed.

## 4. A/B gate

- [ ] 4.1 Synthetic (CPU): `tools/loop_inject_proto.py` arms A/B/C at
  depth 6 and 8; gate is injection arm >= plain baseline + 10 points exact.
  NOT-YET-MEASURED until the prototype run lands.
- [ ] 4.2 Real-model A/B (follow-up approval): control vs injection
  (+ pass embed), same seed/steps; promote only if held-out is not worse
  than control. NOT-YET-MEASURED.

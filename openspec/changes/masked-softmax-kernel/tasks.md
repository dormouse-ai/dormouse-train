# Tasks

## 1. Oracle

- [ ] 1.1 Write `v3/reference/softmax.py` over a boolean mask with the all-masked refusal; verify `python3 -m unittest v3/reference/tests/test_softmax.py` passes.

## 2. Kernel

- [ ] 2.1 Write `v3/kernel/softmax.py` in float32; verify `python3 v3/compare/run.py softmax` passes.

## 3. Comparison

- [ ] 3.1 Compare unmasked probabilities inside the spec tolerance and require masked entries to be exactly zero.

## 4. Lean

- [ ] 4.1 Prove `all_masked_undefined` in `v3/lean/V3.lean`; verify `lake build` succeeds.

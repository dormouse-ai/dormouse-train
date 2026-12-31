# Tasks

## 1. Oracle

- [ ] 1.1 Write `v3/reference/kda.py` as a float64 token loop from the zero state; verify `python3 -m unittest v3/reference/tests/test_kda.py` passes.

## 2. Kernel

- [ ] 2.1 Write `v3/kernel/kda.py` with a float32 state; verify `python3 v3/compare/run.py kda` passes.

## 3. Comparison

- [ ] 3.1 Compare per-step outputs and the final state inside the spec tolerance.

## 4. Lean

- [ ] 4.1 Prove `hom_add` and `step_add` in `v3/lean/V3.lean`; verify `lake build` succeeds.

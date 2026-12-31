# Tasks

## 1. Oracle

- [x] 1.1 Write `v3/reference/rmsnorm.py` as a float64 row loop with the epsilon guard; verify `python3 -m unittest v3/reference/tests/test_rmsnorm.py` passes.

## 2. Kernel

- [x] 2.1 Write `v3/kernel/rmsnorm.py` in float32; verify `python3 v3/compare/run.py rmsnorm` passes.

## 3. Comparison

- [x] 3.1 Read the tolerance from this spec in `v3/compare`; verify the harness prints the tolerance it parsed and a PASS verdict.

## 4. Lean

- [x] 4.1 Prove the zero-row lemma in `v3/lean/V3.lean`; verify `lake build` succeeds.

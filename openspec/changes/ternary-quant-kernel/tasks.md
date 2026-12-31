# Tasks

## 1. Oracle

- [x] 1.1 Write `v3/reference/ternary.py` with separate `scale`, `codes` and `dequant` functions and the zero-scale rule; verify `python3 -m unittest v3/reference/tests/test_ternary.py` passes.

## 2. Kernel

- [x] 2.1 Write `v3/kernel/ternary.py` in float32; verify `python3 v3/compare/run.py ternary` passes.

## 3. Comparison

- [x] 3.1 Require exact code equality and the spec tolerance on the dequantised weights; verify the harness prints both checks.

## 4. Lean

- [x] 4.1 Prove `clamp_idem`, `code_idem` and `dequant_zero_scale` in `v3/lean/V3.lean`; verify `lake build` succeeds.

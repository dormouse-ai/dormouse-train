"""Compare kernel against reference for every implemented operation.

Every verdict is the tolerance parsed from that operation's OpenSpec delta.
A comparison without a tolerance is not a comparison, so this module refuses to
run when the spec has no ``TOLERANCE:`` line.
"""

from __future__ import annotations

import sys
from pathlib import Path

V3 = Path(__file__).resolve().parents[1]
if str(V3) not in sys.path:
    sys.path.insert(0, str(V3))

import numpy as np
from kernel import rmsnorm as kernel_rmsnorm
from kernel import ternary as kernel_ternary
from reference import rmsnorm as reference_rmsnorm
from reference import ternary as reference_ternary

from compare import spec


def _errors(got: np.ndarray, want: np.ndarray) -> tuple[float, float]:
    got64 = np.asarray(got, dtype=np.float64)
    want64 = np.asarray(want, dtype=np.float64)
    diff = np.abs(got64 - want64)
    rel = diff / np.maximum(np.abs(want64), 1e-12)
    return float(diff.max(initial=0.0)), float(rel.max(initial=0.0))


def _within(got: np.ndarray, want: np.ndarray, atol: float, rtol: float) -> bool:
    got64 = np.asarray(got, dtype=np.float64)
    want64 = np.asarray(want, dtype=np.float64)
    return bool(np.all(np.abs(got64 - want64) <= atol + rtol * np.abs(want64)))


def compare_rmsnorm() -> bool:
    atol, rtol, dtype = spec.contract("rmsnorm")
    print(f"[rmsnorm] {dtype} vs float64, spec {spec.spec_path('rmsnorm')}")
    print(f"[rmsnorm] tolerance atol={atol:g} rtol={rtol:g}")
    rng = np.random.default_rng(0)
    cases = [rng.normal(size=(2, 8)), rng.normal(size=(3, 4, 16)), np.zeros((1, 8))]
    mixed = rng.normal(size=(2, 8))
    mixed[1, :] = 0.0
    cases.append(mixed)

    ok = True
    for index, x in enumerate(cases):
        w = rng.normal(size=x.shape[-1])
        want = reference_rmsnorm.rmsnorm(x, w)
        got = kernel_rmsnorm.rmsnorm(x.astype(np.float32), w.astype(np.float32))
        abs_err, rel_err = _errors(got, want)
        passed = _within(got, want, atol, rtol)
        ok = ok and passed
        print(
            f"[rmsnorm] case {index} shape={x.shape} max_abs={abs_err:.3e} "
            f"max_rel={rel_err:.3e} {'PASS' if passed else 'FAIL'}"
        )
        if index == 2:
            zero = bool(np.all(got == 0.0))
            ok = ok and zero
            print(f"[rmsnorm] case 2 zero row is exactly zero: {'PASS' if zero else 'FAIL'}")
        self_dtype = got.dtype == np.float32
        ok = ok and self_dtype
    print(f"[rmsnorm] output dtype float32: {'PASS' if self_dtype else 'FAIL'}")
    return ok


def compare_ternary() -> bool:
    atol, rtol, dtype = spec.contract("ternary")
    print(f"[ternary] {dtype} vs float64, spec {spec.spec_path('ternary')}")
    print(f"[ternary] tolerance atol={atol:g} rtol={rtol:g}")
    rng = np.random.default_rng(1)
    cases = [
        rng.normal(size=(8, 8)),
        rng.normal(size=(3, 5, 7)),
        np.zeros((4, 4)),
        np.array([0.5, 1.5, 1.0, 1.0]),
        np.array([1e-9, -1e-9]),
    ]

    ok = True
    for index, w in enumerate(cases):
        want_q, want_w = reference_ternary.quantise(w)
        got_q, got_w = kernel_ternary.quantise(w.astype(np.float32))
        codes_exact = bool(np.array_equal(got_q, want_q))
        abs_err, rel_err = _errors(got_w, want_w)
        passed = codes_exact and _within(got_w, want_w, atol, rtol)
        ok = ok and passed
        print(
            f"[ternary] case {index} shape={w.shape} codes_exact={codes_exact} "
            f"max_abs={abs_err:.3e} max_rel={rel_err:.3e} {'PASS' if passed else 'FAIL'}"
        )

    ties = np.array([0.5, 1.5, 2.5, -0.5, -1.5, -2.5])
    tie_exact = bool(
        np.array_equal(
            kernel_ternary.nearest_even(ties.astype(np.float32)),
            reference_ternary.nearest_even(ties),
        )
    )
    print(f"[ternary] tie scenario [0,2,2,0,-2,-2]: {'PASS' if tie_exact else 'FAIL'}")
    ok = ok and tie_exact

    clamp_values = np.array([-3, -2, -1, 0, 1, 2, 3])
    clamp_exact = bool(
        np.array_equal(
            kernel_ternary.clamp_code(clamp_values),
            reference_ternary.clamp_code(clamp_values),
        )
    )
    print(f"[ternary] clamp scenario [-1,-1,-1,0,1,1,1]: {'PASS' if clamp_exact else 'FAIL'}")
    ok = ok and clamp_exact

    zero_q, zero_s = kernel_ternary.codes(np.zeros((2, 3), dtype=np.float32))
    zero_ok = (
        zero_s == 0.0
        and bool(np.all(zero_q == 0))
        and not bool(np.isnan(kernel_ternary.dequant(zero_q, zero_s)).any())
    )
    print(f"[ternary] zero scale -> zero code and zero value: {'PASS' if zero_ok else 'FAIL'}")
    return ok and zero_ok


IMPLEMENTED = {"rmsnorm": compare_rmsnorm, "ternary": compare_ternary}
PENDING = {"softmax": "masked-softmax", "kda": "kda-recurrence"}


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    requested = args[0] if args else "all"
    if requested == "all":
        names = list(IMPLEMENTED)
    elif requested in IMPLEMENTED:
        names = [requested]
    elif requested in PENDING:
        print(f"[{requested}] PENDING: spec exists, kernel not in this change")
        return 2
    else:
        print(f"unknown operation {requested!r}; choose all, {', '.join(IMPLEMENTED)}")
        return 2

    results = {name: IMPLEMENTED[name]() for name in names}
    for name, passed in results.items():
        print(f"[{name}] {'PASS' if passed else 'FAIL'}")
    for name in PENDING:
        print(f"[{name}] PENDING: spec only, no kernel yet")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())

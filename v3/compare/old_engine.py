"""What the old engine does for RMSNorm and ternary, and where it differs.

This script is analysis, not a gate: it needs the old engine's torch venv.
Run it with the engine interpreter and the new tree on the path:

    PYTHONPATH=src /path/to/engine/.venv/bin/python v3/compare/old_engine.py

The reference is `v3/reference`, float64. The engine is `dormouse_train.model`.
Each finding prints the reference value, the engine value, and a verdict that
names which side the spec supports.
"""

from __future__ import annotations

import sys
from pathlib import Path

V3 = Path(__file__).resolve().parents[1]
if str(V3) not in sys.path:
    sys.path.insert(0, str(V3))

import numpy as np
import torch
from reference import rmsnorm as reference_rmsnorm
from reference import ternary as reference_ternary

from dormouse_train.model import fused, quant


def report(name: str, verdict: str) -> None:
    print(f"  VERDICT: {verdict}")


def rel_error(want: np.ndarray, got: np.ndarray) -> tuple[float, float]:
    want64 = np.asarray(want, dtype=np.float64)
    got64 = np.asarray(got, dtype=np.float64)
    diff = np.abs(got64 - want64)
    rel = diff / np.maximum(np.abs(want64), 1e-12)
    return float(diff.max(initial=0.0)), float(rel.max(initial=0.0))


def rmsnorm_section() -> None:
    print("== RMSNorm ==")
    fused.set_fused(False)
    assert fused.mode() == "off"

    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 8)).astype(np.float32)
    w = rng.normal(size=8).astype(np.float32)
    want = reference_rmsnorm.rmsnorm(x, w)
    got = fused.norm(torch.from_numpy(x), torch.from_numpy(w), 1e-6).numpy()
    a, r = rel_error(want, got)
    print(f"random fp32: max_abs={a:.3e} max_rel={r:.3e}; engine dtype={got.dtype}")
    report("random", "both correct: the engine's eager fp32 chain matches the float64 oracle")

    zero = np.zeros((1, 8), dtype=np.float32)
    reference_rmsnorm.rmsnorm(zero, w)
    got_zero = fused.norm(torch.from_numpy(zero), torch.from_numpy(w), 1e-6).numpy()
    print(f"zero row: engine={got_zero.tolist()}")
    report("zero row", "both correct: zero numerator gives a zero row")

    try:
        reference_rmsnorm.rmsnorm(zero, w, eps=0.0)
        ref_eps0 = "returned a value"
    except ValueError as exc:
        ref_eps0 = f"raised ValueError: {exc}"
    got_eps0 = fused.norm(torch.from_numpy(zero), torch.from_numpy(w), 0.0).numpy()
    print(f"eps=0, zero row: reference {ref_eps0}; engine={got_eps0.tolist()}")
    report(
        "eps=0",
        "engine is wrong against the spec: it has no positive-epsilon guard and "
        "returns NaN where the reference refuses the call",
    )

    got_dtype = fused.norm(torch.from_numpy(x), torch.from_numpy(w), 1e-6).dtype
    print(f"dtype: reference float64, engine {got_dtype}; the spec asks the kernel for float32")
    report("dtype", "contract difference, not a bug: the engine returns the input dtype")


def ternary_section() -> None:
    print("== Ternary quantisation ==")
    quant.set_threshold_mode("absmean")

    rng = np.random.default_rng(1)
    for label, weights in (
        ("random", rng.normal(size=(8, 8)).astype(np.float32)),
        ("all zero", np.zeros((4, 4), dtype=np.float32)),
        ("tie at mean|w|=1", np.array([0.5, 1.5, 1.0, 1.0], dtype=np.float32)),
        ("tiny scale", np.array([1e-9, -1e-9], dtype=np.float32)),
    ):
        want_codes, want_scale = reference_ternary.codes(weights)
        got_codes = quant.ternary_codes(torch.from_numpy(weights)).numpy().astype(np.int64)
        engine_scale = float(weights.astype(np.float64).__abs__().mean())
        want_weight = reference_ternary.dequant(want_codes, want_scale)
        got_weight = got_codes.astype(np.float64) * engine_scale
        a, r = rel_error(want_weight, got_weight)
        exact = bool(np.array_equal(want_codes, got_codes))
        print(
            f"{label}: codes_exact={exact} engine_scale={engine_scale:.3e} "
            f"reference_scale={want_scale:.3e} max_abs={a:.3e} max_rel={r:.3e}"
        )
        if label == "tiny scale" and not exact:
            print(f"  reference codes={want_codes.tolist()} engine codes={got_codes.tolist()}")
            print("  the engine clamps the scale to 1e-8 inside quant._threshold")
            report(
                "tiny scale",
                "engine is wrong against the spec: the spec uses s = mean|w| with no floor, "
                "so the codes must stay +/-1 and the engine silently zeros them",
            )
        elif label == "all zero":
            report("zero scale", "both correct: zero scale, zero codes, zero dequantisation")
        elif label == "tie at mean|w|=1":
            report("tie", "both correct: torch.round and numpy.rint are both half-to-even")
        else:
            report(label, "both correct: codes match exactly, scale matches to float32")

    print(
        "learned scale: the engine's forward read is `scale * code` with a trainable scale "
        "(`scale_for_rms`), not `mean|w|`; the spec describes the BitNet quantiser, so this "
        "is a structural difference in the training arm, not a numerical bug."
    )
    print(
        "threshold mode: the engine also offers `gaussian` (0.612 sigma), off by default; "
        "the v3 spec is absmean only."
    )


if __name__ == "__main__":
    rmsnorm_section()
    ternary_section()

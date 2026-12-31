"""Read the numerical contract from the OpenSpec delta spec.

The tolerance is a property of the spec, not of this harness: loosening it in
code without editing the spec is impossible.
"""

from __future__ import annotations

import re
from pathlib import Path

V3 = Path(__file__).resolve().parents[1]
ROOT = V3.parent

#: operation -> (change directory, capability path)
CAPABILITIES = {
    "rmsnorm": ("rmsnorm-kernel", "rmsnorm"),
    "ternary": ("ternary-quant-kernel", "ternary-quant"),
    "softmax": ("masked-softmax-kernel", "masked-softmax"),
    "kda": ("kda-recurrence-kernel", "kda-recurrence"),
}

_TOLERANCE = re.compile(r"REQUIREMENTS:.*?TOLERANCE:\s*atol=([0-9eE.+-]+)\s+rtol=([0-9eE.+-]+)")
_DTYPE = re.compile(r"dtype=([0-9A-Za-z_]+)")


def spec_path(op: str) -> Path:
    """Return the delta spec that owns `op`'s numerical contract."""
    change, capability = CAPABILITIES[op]
    return ROOT / "openspec" / "changes" / change / "specs" / capability / "spec.md"


def contract(op: str) -> tuple[float, float, str]:
    """Return ``(atol, rtol, dtype)`` parsed from the spec."""
    path = spec_path(op)
    if not path.is_file():
        raise FileNotFoundError(f"no spec for {op!r}: {path}")
    text = path.read_text(encoding="utf-8")
    tol = _TOLERANCE.search(text)
    if tol is None:
        raise ValueError(f"{path} has no TOLERANCE: atol=... rtol=... line")
    dtype = _DTYPE.search(text)
    if dtype is None:
        raise ValueError(f"{path} has no dtype=... line")
    return float(tol.group(1)), float(tol.group(2)), dtype.group(1)

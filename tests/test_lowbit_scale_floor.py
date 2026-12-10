"""The e4m3 scale floor must be the value the codes were divided by.

The quantiser divides a row by `max(round_to_e4m3(amax/6), 2^-9)` and then stores a
scale the GEMM multiplies back. If it stores the unclamped rounding, a row whose
amax/6 rounds to zero (amax below 0.00586) has its codes divided by 2^-9 but is
scaled by 0, so the projection returns zeros.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

torch = pytest.importorskip("torch")

FLOOR = 0.001953125  # 2^-9, the smallest e4m3 subnormal


def _reference(amax: float) -> tuple[float, float]:
    """The stored scale and the divisor, as the kernel computes them."""
    step = max(amax / 6.0, 1e-8)
    rounded = float(np.float32(_to_e4m3(step)))
    return rounded, max(rounded, FLOOR)


def _to_e4m3(value: float) -> float:
    tensor = torch.tensor([value], dtype=torch.float32)
    return float(tensor.to(torch.float8_e4m3fn).to(torch.float32))


@pytest.mark.parametrize("amax", [0.005, 0.001, 1e-6, 0.0058])
def test_a_tiny_row_keeps_its_scale_rather_than_zero(amax: float) -> None:
    rounded, divisor = _reference(amax)
    assert rounded == 0.0, f"{amax} was expected to round to zero in e4m3"
    assert divisor == FLOOR
    # the bug: storing `rounded` multiplies the row by 0
    assert divisor != rounded


#: Triton picks the interpreter when the kernel is decorated, so the kernel has to be
#: imported in a fresh process with the flag already set. The script drives the real
#: `quantise` launch: one row whose amax/6 rounds to zero in e4m3.
_KERNEL_SCRIPT = textwrap.dedent(
    """
    import json
    import sys

    import torch

    from dormouse_train.model import lowbit_mm

    row = torch.tensor([[0.005] + [0.0] * 63], dtype=torch.float32)
    codes, scales = lowbit_mm.quantise(row, "fp4")
    stored = float(scales.to(torch.float32)[0])
    low = int(codes.view(torch.uint8)[0, 0]) & 0x0F
    level = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)[low & 0x07]
    json.dump({"scale": stored, "decoded": level * stored}, sys.stdout)
    """
)


def test_the_kernel_stores_the_floor_and_the_row_survives_the_decode() -> None:
    """Run the quantiser on a row too small for an e4m3 scale and read the pack back.

    Storing the raw rounding stores 0.0: the codes were divided by the clamped 2^-9, so
    the GEMM multiplies every one of them by zero and the projection vanishes.
    """
    pytest.importorskip("triton")
    done = subprocess.run(
        [sys.executable, "-c", _KERNEL_SCRIPT],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "TRITON_INTERPRET": "1"},
    )
    assert done.returncode == 0, done.stderr[-2000:]
    pack = json.loads(done.stdout.strip().splitlines()[-1])
    assert pack["scale"] == FLOOR, "the stored scale must be the clamped divisor"
    assert pack["decoded"] == pytest.approx(3.0 * FLOOR), (
        "the decoded row was zeroed by a zero scale"
    )


def test_a_normal_row_is_unchanged(amax: float = 3.0) -> None:
    rounded, divisor = _reference(amax)
    assert rounded > 0.0
    assert divisor == rounded


def test_construction_chooses_the_configured_arithmetic() -> None:
    """A model must mean the same function wherever it is built.

    The mode is a process global that only the trainer set, so every evaluation and every
    server ran the dense branch while the journal recorded the quantised one: one
    checkpoint scored one point zero six bits per byte through `dorm eval` and zero point
    nine seven in its own journal, a fifth of a nat apart.
    """
    import dataclasses

    from dormouse_train.config_load import load_config
    from dormouse_train.model import lowbit_mm
    from dormouse_train.model.model import DormouseModel

    config = load_config("configs/train138m.toml")
    lowbit_mm.set_mode("off")
    assert lowbit_mm.mode() == "off"
    DormouseModel(
        dataclasses.replace(config.model, layers=3, d_model=128, d_ffn=256, n_heads=4, seq_len=64)
    )
    assert lowbit_mm.mode() == "fp4", "the configured nvfp4 path was not selected"
    lowbit_mm.set_mode("off")

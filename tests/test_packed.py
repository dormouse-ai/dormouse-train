"""The packed weight read: byte layout, exactness, and the decode it must not change.

The layout tests are the ones that catch a packing bug. A four-value byte is the kind
of thing where `+1` and `-1` end up swapped at the wrong bit offset and every weight is
still "a valid code": the byte-level expectations below pin each offset, and the
int4 test pins which nibble is the even index.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from dormouse_train.model import lowbit, packed, quant, tsct

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="packed read needs CUDA")


def test_ternary_byte_layout() -> None:
    """Four codes per byte at shifts 0, 2, 4, 6, with `-1` in bit 1 and `+1` in bit 0."""
    codes = torch.tensor([[1.0, -1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
    out = packed.pack_ternary(codes)
    assert out.dtype == torch.uint8
    assert out.tolist() == [[0b01001001], [0]]
    assert packed.unpack_ternary(out, 4).tolist() == codes.tolist()


def test_ternary_bit_order_is_not_swapped() -> None:
    """A row that is `+1` at k=0 only must not read as `+1` at k=3."""
    row = torch.zeros(1, 8)
    row[0, 0] = 1.0
    byte = packed.pack_ternary(row)
    assert byte.tolist() == [[0b00000001, 0]]
    back = packed.unpack_ternary(byte, 8)
    assert back.tolist() == row.tolist()


def test_int4_nibble_order() -> None:
    """Low nibble of a byte is the even index, high nibble the odd one."""
    nibble = torch.tensor([[1, 2, 3, 4]])
    out = packed.pack_int4(nibble)
    assert out.tolist() == [[0x21, 0x43]]
    assert packed.unpack_int4(out, 4).tolist() == nibble.tolist()


@needs_cuda
def test_ternary_gemv_equals_dense_read() -> None:
    """The kernel's logits equal `scale·code` against the same input, to reassociation."""
    torch.manual_seed(0)
    shadow = torch.randn(96, 256, device="cuda")
    codes = quant.ternary_codes(shadow)
    scale = torch.tensor(0.37, device="cuda")
    x = torch.randn(1, 256, device="cuda")
    want = torch.nn.functional.linear(x, codes * scale)
    got = packed.ternary_matmul(x, packed.pack_ternary(codes), scale)
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4)


@needs_cuda
def test_int4_gemv_equals_dense_read() -> None:
    """The int4 kernel reads the same `E2M1` level and group scale the dense arm does."""
    torch.manual_seed(0)
    shadow = torch.randn(64, 128, device="cuda")
    module = type("M", (), {"_reads": {}})()
    nibble, scales = packed.int4_codes(module, "w", shadow)
    x = torch.randn(1, 128, device="cuda")
    want = torch.nn.functional.linear(x, packed.dense_int4(nibble, scales))
    got = packed.int4_matmul(x, nibble, scales)
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4)


@needs_cuda
def test_unpacked_codes_are_the_dequantised_weights() -> None:
    """Bit-exact: every unpacked code is one of the values the dense read uses."""
    torch.manual_seed(0)
    shadow = torch.randn(32, 128, device="cuda")
    codes = quant.ternary_codes(shadow)
    back = packed.unpack_ternary(packed.pack_ternary(codes), 128)
    assert torch.equal(back, codes)


@needs_cuda
@pytest.mark.parametrize(("in_features", "out_features"), [(256, 64), (64, 128), (1280, 64)])
def test_fused_fp4_ternary_gemv_matches_scaled_mm(in_features: int, out_features: int) -> None:
    """The fused one-row fp4-quant + 2-bit GEMV matches cutlass `_scaled_mm`."""
    from dormouse_train.model import lowbit_mm

    old_mode = lowbit_mm.mode()
    lowbit_mm.set_mode("fp4")
    packed.set_packed(False)
    try:
        torch.manual_seed(0)
        layer = quant.NativeTernaryLinear(in_features, out_features).to(
            device="cuda", dtype=torch.bfloat16
        )
        x = torch.randn(1, in_features, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            fast = layer(x)
        with torch.enable_grad():
            ref = layer(x).detach()
    finally:
        lowbit_mm.set_mode(old_mode)
        packed.set_packed(True)
    d = (fast.float() - ref.float()).abs()
    assert float(d.norm() / ref.float().norm().clamp_min(1e-6)) < 1e-2
    assert int(fast.argmax()) == int(ref.argmax()) or float(d.max()) < 0.05


@needs_cuda
def test_module_forward_matches_dense_arm() -> None:
    """A `NativeTernaryLinear` reads packed codes without changing its output."""
    torch.manual_seed(0)
    layer = quant.NativeTernaryLinear(128, 64).cuda()
    x = torch.randn(1, 128, device="cuda")
    packed.set_packed(False)
    try:
        want = layer(x)
    finally:
        packed.set_packed(True)
    got = layer(x)
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4)


@needs_cuda
def test_factor_forward_matches_dense_arm() -> None:
    """The factorised arm's `x @ u @ v` reads transposed packed codes exactly once."""
    torch.manual_seed(0)
    layer = tsct.NativeFactorLinear(128, 64, 32, std=0.02, bits=2).cuda()
    x = torch.randn(1, 128, device="cuda")
    packed.set_packed(False)
    try:
        want = layer(x)
        again = layer(x)
    finally:
        packed.set_packed(True)
    got = layer(x)
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4)
    assert torch.equal(again, want)


@needs_cuda
def test_int4_module_matches_dense_arm() -> None:
    """`NativeInt4Linear` and the packed nibbles are the same matrix."""
    torch.manual_seed(0)
    layer = lowbit.NativeInt4Linear(128, 64).cuda()
    x = torch.randn(1, 128, device="cuda")
    packed.set_packed(False)
    try:
        want = layer(x)
    finally:
        packed.set_packed(True)
    got = layer(x)
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4)


@needs_cuda
def test_packed_batch_falls_back_to_dense() -> None:
    """A batch reads the dense arm on purpose: the packed kernel is a one-row lever."""
    torch.manual_seed(0)
    layer = nn.Linear(128, 64, bias=False).cuda()
    layer.__class__ = quant.NativeTernaryLinear
    with torch.no_grad():
        layer.scale = nn.Parameter(torch.tensor(0.5, device="cuda"))
    x = torch.randn(4, 128, device="cuda")
    packed.set_packed(False)
    try:
        want = layer(x)
    finally:
        packed.set_packed(True)
    assert torch.equal(layer(x), want)

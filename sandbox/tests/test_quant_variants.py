"""Tests for the sandboxed quant arms moved out of the engine (quant_variants).

Every assertion here ran in the engine suite before the move; the arms left
because no shipped config can select them (census: lowbit int8 0, fp8 0;
weight_qat never binary; no gaussian threshold field).
"""

from __future__ import annotations

import torch
from dormouse_sandbox import quant_variants

from dormouse_train.model import quant


def test_the_eight_bit_weight_operand_is_exact() -> None:
    """`int8` and `fp8` must both carry `-1/0/+1` with no error of their own."""
    t = torch.tensor([[-1, 0, 1, 1], [0, -1, 0, 1]])
    for mode in ("int8", "fp8"):
        assert torch.equal(quant_variants.weight_codes(t, mode).to(torch.float32), t.float())


def test_the_eight_bit_quantiser_roundtrips_a_row() -> None:
    """Codes times the stored scale reconstruct the row inside each grid's error."""
    torch.manual_seed(0)
    x = torch.randn(4, 64)
    for mode, rel in (("int8", 0.01), ("fp8", 0.1)):
        codes, scale = quant_variants.quantise(x, mode)
        got = codes.to(torch.float32) * scale.unsqueeze(1)
        assert (got - x).abs().max() <= rel * x.abs().max()


def test_the_binary_linear_state_dict_is_weight_and_scale() -> None:
    assert set(quant_variants.NativeBinaryLinear(8, 4).state_dict()) == {"weight", "scale"}


def test_the_binary_read_keeps_the_shadow_rms() -> None:
    torch.manual_seed(0)
    shadow = torch.randn(64, 128)
    scale = quant.scale_for_rms(shadow)
    read = quant_variants.binarize(shadow, scale)
    assert set(read.unique().tolist()) <= {-1.0 * float(scale), float(scale)}
    assert abs(float(read.pow(2).mean().sqrt()) - float(shadow.pow(2).mean().sqrt())) < 0.35


def test_the_binary_backward_moves_the_shadow_and_the_scale() -> None:
    shadow = torch.randn(16, 32, requires_grad=True)
    scale = torch.tensor(0.1, requires_grad=True)
    quant_variants.binarize(shadow, scale).sum().backward()
    assert shadow.grad is not None and torch.count_nonzero(shadow.grad) > 0
    assert scale.grad is not None


def test_the_optimal_ternary_boundary_beats_bitnet_on_a_gaussian() -> None:
    """The whole point of the gaussian mode: 0.612 sigma spends the alphabet better."""
    torch.manual_seed(0)
    w = torch.randn(4096, 256)
    a = quant.ternarized(w, quant.scale_for_rms(w))
    g = quant_variants.gaussian_codes(w) * quant_variants.gaussian_scale_for_rms(w)

    def mse(x: torch.Tensor, y: torch.Tensor) -> float:
        """Mean squared error."""
        return float((x - y).pow(2).mean())

    assert mse(w, g) < mse(w, a) * 0.90
    #: The optimal three-level rule zeroes *more* weights than BitNet's: the boundary is
    #: 0.612 sigma against BitNet's effective 0.399 sigma. Sparsity is not the objective;
    #: squared error is.
    assert (g == 0).float().mean() > (a == 0).float().mean()

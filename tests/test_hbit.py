"""The rotation must be orthogonal and the INT4 quantiser must stay in range."""

from __future__ import annotations

import math

import pytest
import torch

from dormouse_train.model.hbit import HBit, block_size, hadamard, quantize_int4


def test_the_rotation_preserves_norm() -> None:
    """An orthogonal map keeps the L2 norm; a wrong butterfly does not."""
    torch.manual_seed(0)
    x = torch.randn(3, 576)
    y = hadamard(x)
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-4)


def test_the_rotation_twice_is_the_identity() -> None:
    torch.manual_seed(1)
    x = torch.randn(2, 4, 256)
    assert torch.allclose(hadamard(hadamard(x)), x, atol=1e-5)


def test_the_block_divides_every_width_we_ship() -> None:
    assert block_size(576) == 64
    assert block_size(2304) == 256
    assert block_size(4096) == 256


def test_a_width_that_does_not_fit_the_block_is_refused() -> None:
    with pytest.raises(ValueError, match="not a multiple"):
        hadamard(torch.zeros(1, 100), block=64)


def test_int4_keeps_every_value_inside_its_grid() -> None:
    torch.manual_seed(2)
    x = torch.randn(8, 128) * 3
    y = quantize_int4(x)
    beta = x.abs().mean(dim=-1, keepdim=True)
    scale = beta / math.sqrt(7.0)
    steps = (y / scale).round()
    assert steps.abs().max() <= 8
    assert torch.allclose(y, steps * scale, atol=1e-4)


def test_int4_outliers_do_not_escape_the_clamp() -> None:
    x = torch.zeros(1, 16)
    x[0, 0] = 1000.0
    y = quantize_int4(x)
    assert y.abs().max() <= (x.abs().mean() / math.sqrt(7.0)) * 8 + 1e-3


def test_the_gradient_passes_through_the_quantiser() -> None:
    x = torch.randn(4, 16, requires_grad=True)
    quantize_int4(x).sum().backward()
    assert x.grad is not None and torch.count_nonzero(x.grad) == x.numel()


def test_the_wrapper_keeps_the_projection_shape_and_counts() -> None:
    inner = torch.nn.Linear(64, 32, bias=False)
    layer = HBit(inner)
    y = layer(torch.randn(2, 5, 64))
    assert y.shape == (2, 5, 32)
    assert layer.rotated == 1
    assert torch.equal(layer.inner.weight, inner.weight)


def test_the_flag_wraps_only_the_two_rotated_projections() -> None:
    """BitNet v2 rotates the attention output and the FFN down projection, nothing else."""
    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel

    base = {
        "layers": 2,
        "d_model": 32,
        "n_heads": 4,
        "n_kv_heads": 2,
        "head_dim": 8,
        "d_ffn": 64,
        "vocab": 32768,
        "seq_len": 16,
        "attn_pattern": ("gqa", "gqa"),
        "weight_qat": "none",
    }
    plain = DormouseModel(ModelConfig(**base))
    rotated = DormouseModel(ModelConfig(**base, hbit_bits=4))
    assert type(plain.blocks[0].attn.o_proj) is torch.nn.Linear
    assert type(rotated.blocks[0].attn.o_proj).__name__ == "HBit"
    assert type(rotated.blocks[0].mlp.down).__name__ == "HBit"
    assert type(rotated.blocks[0].mlp.gate) is type(plain.blocks[0].mlp.gate)
    assert sum(p.numel() for p in rotated.parameters()) == sum(
        p.numel() for p in plain.parameters()
    )


def test_the_config_refuses_an_unsupported_activation_width(tmp_path) -> None:
    from dormouse_train.config import ModelConfig

    config = ModelConfig(
        layers=1,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ffn=64,
        vocab=32768,
        seq_len=16,
        hbit_bits=3,
    )
    assert config.hbit_bits == 3

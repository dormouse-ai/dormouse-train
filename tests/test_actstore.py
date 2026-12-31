"""The fp4 activation store: codes on the E2M1 grid, and a straight-through backward."""

from __future__ import annotations

import pytest
import torch
from dormouse_core.errors import LoudError

from dormouse_train.model import actstore


def test_the_codes_land_on_the_e2m1_grid() -> None:
    """Every upcast value is a level times its group scale, nothing between levels."""
    torch.manual_seed(0)
    x = torch.randn(4, 64)
    packed, scales = actstore.store_fp4(x)
    back = actstore.load_fp4(packed, scales, tuple(x.shape), x.dtype)
    normal = back.reshape(-1, 32) / scales.reshape(-1, 1).float()
    distance = (normal.abs().unsqueeze(-1) - torch.tensor(actstore.E2M1_LEVELS)).abs()
    assert float(distance.min(dim=-1).values.max()) < 1e-3


def test_a_uniformly_small_group_survives_fp4_but_not_a_plain_e4m3_cast() -> None:
    """A whole tensor below E4M3's normal range: the group scale is what saves it."""
    torch.manual_seed(0)
    x = torch.randn(4, 64) * 1e-4
    fp4 = actstore.fp4_error(x)
    fp8 = actstore.fp8_error(x)
    assert fp4["zeroed_frac"] < fp8["zeroed_frac"]
    assert fp4["rel_l2"] < fp8["rel_l2"]


def test_one_large_value_zeroes_the_small_tail_of_its_group() -> None:
    """The measured failure mode: absmax/6 is too coarse once a group spans orders."""
    x = torch.zeros(1, 32)
    x[0, 0] = 8.0
    x[0, 1:] = torch.linspace(-1e-3, 1e-3, 31)
    fp4 = actstore.fp4_error(x)
    assert fp4["small_zeroed_frac"] == 1.0
    assert fp4["rel_l2"] > 1e-3


def test_the_checkpoint_passes_the_gradient_through_the_store() -> None:
    """The stored form changes the forward; the gradient still reaches the input."""
    torch.manual_seed(1)
    weight = torch.randn(64, 64)
    x = torch.randn(3, 64, requires_grad=True)

    def fn(value: torch.Tensor) -> torch.Tensor:
        return (value @ weight).square().mean()

    plain = fn(x)
    plain.backward()
    want = x.grad.clone()

    stored_x = x.detach().clone().requires_grad_(True)
    out = actstore.fp4_checkpoint(fn, stored_x)
    out.backward()
    got = stored_x.grad
    assert got is not None
    cosine = torch.nn.functional.cosine_similarity(want.flatten(), got.flatten(), dim=0)
    assert float(cosine) > 0.99


def test_the_checkpoint_saves_four_bit_codes_not_the_bf16_tensor() -> None:
    """The saved input is packed codes+scales, a quarter of bf16's bytes."""
    x = torch.randn(2, 64, requires_grad=True)
    out = actstore.fp4_checkpoint(lambda value: value * 2.0, x)
    assert out.grad_fn is not None
    saved = out.grad_fn.saved_tensors  # type: ignore[attr-defined]
    packed = next(t for t in saved if t.dtype == torch.uint8)
    scales = next(t for t in saved if t.dtype == torch.bfloat16)
    assert packed.numel() == x.numel() // 2
    assert scales.numel() == x.numel() // actstore.GROUP
    saved_bytes = sum(t.numel() * t.element_size() for t in saved)
    assert saved_bytes <= x.numel() * x.element_size() // 3


def test_a_width_that_does_not_tile_the_group_is_refused() -> None:
    with pytest.raises(LoudError, match="not tiled by 32"):
        actstore.store_fp4(torch.randn(2, 40))


needs_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="fused decode is a Triton kernel"
)


@needs_cuda
def test_the_cuda_decode_is_the_torch_decode() -> None:
    """Same codes, same bf16 rounding: the fused load is bitwise the eager chain."""
    torch.manual_seed(0)
    x = torch.randn(4096, 64, device="cuda", dtype=torch.bfloat16)
    packed, scales = actstore.store_fp4(x)
    want = actstore.load_fp4(packed.cpu(), scales.cpu(), tuple(x.shape), torch.bfloat16).cuda()
    got = actstore.load_fp4(packed, scales, tuple(x.shape), torch.bfloat16)
    assert torch.equal(got, want)


@needs_cuda
def test_the_cuda_decode_does_not_materialise_the_eager_chain() -> None:
    """Peak allocation is about the output, not the eager fp32 [n] temporaries."""
    torch.manual_seed(0)
    x = torch.randn(8192, 768, device="cuda", dtype=torch.bfloat16)
    packed, scales = actstore.store_fp4(x)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = actstore.load_fp4(packed, scales, tuple(x.shape), torch.bfloat16)
    peak = torch.cuda.max_memory_allocated() - base
    assert out.dtype == torch.bfloat16
    assert peak <= out.nbytes * 2, f"decode peaked at {peak} bytes for {out.nbytes} out"

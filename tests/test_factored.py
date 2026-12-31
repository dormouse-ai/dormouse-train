"""Factored-v and GaLore-projected AdamW8Bit: reference steps and state rules."""

from __future__ import annotations

import copy

import torch

from dormouse_train.optim import eightbit
from dormouse_train.optim.factored import AdamW8BitFactored
from dormouse_train.optim.galore import GaLoreAdamW8Bit

SHAPES = [(128, 256), (256, 128), (768,), (8, 8), (128,)]


def _zoo(dtype: torch.dtype = torch.float32) -> list[torch.nn.Parameter]:
    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(7)
    params = [
        torch.nn.Parameter(torch.randn(shape, generator=generator) * 0.02) for shape in SHAPES
    ]
    for param in params:
        param.data = param.data.to(dtype)
        param.grad = (torch.randn_like(param) * 1e-3).to(dtype)
    return params


def test_unfactored_shapes_match_the_eightbit_loop_bit_for_bit() -> None:
    """Below the factored state rule the arms are the same optimizer."""

    def small_zoo() -> list[torch.nn.Parameter]:
        torch.manual_seed(0)
        gen = torch.Generator().manual_seed(7)
        params = [
            torch.nn.Parameter(torch.randn(shape, generator=gen) * 0.02)
            for shape in [(768,), (8, 8), (128,), (64, 64), (32, 512), ()]
        ]
        for param in params:
            param.grad = torch.randn_like(param) * 1e-3
        return params

    reference = small_zoo()
    factored = small_zoo()
    ref_opt = eightbit.AdamW8Bit(reference, lr=1e-4, mode="loop")
    fac_opt = AdamW8BitFactored(factored, lr=1e-4)
    for _ in range(3):
        ref_opt.step()
        fac_opt.step()
    assert all(torch.equal(a, b) for a, b in zip(reference, factored, strict=False))


def test_factored_state_rule_and_bytes() -> None:
    """128x256 factors; the 8x8 and 1-D tensors keep per-element v."""
    params = _zoo()
    opt = AdamW8BitFactored(params, lr=1e-4)
    opt.step()
    big = opt.state[params[0]]
    assert big["v_row"].shape == (128, 1)
    assert big["v_col"].shape == (1, 256)
    assert "v" not in big and "v_row" in big
    for param in params[2:]:
        assert "v" in opt.state[param]
    # Factored v bytes: 4 * (128 + 256) against 128*256 int8 codes.
    factored_bytes = big["v_row"].numel() * 4 + big["v_col"].numel() * 4
    assert factored_bytes == 4 * (128 + 256)
    assert factored_bytes < params[0].numel() // 20


def test_factored_first_step_matches_the_reference_formula() -> None:
    """One step, no momentum: row/col means, `v_ij = row_i col_j / mean(row)`."""
    torch.manual_seed(3)
    weight = torch.randn(128, 256) * 0.02
    grad = torch.randn(128, 256) * 1e-3
    for first_moment in (True, False):
        param = torch.nn.Parameter(weight.clone())
        param.grad = grad.clone()
        opt = AdamW8BitFactored([param], lr=1e-3, first_moment=first_moment, weight_decay=0.0)
        opt.step()
        beta2 = 0.95
        v_row = (1 - beta2) * grad.square().mean(dim=1, keepdim=True)
        v_col = (1 - beta2) * grad.square().mean(dim=0, keepdim=True)
        v_hat = v_row * v_col / v_row.mean()
        denom = v_hat.sqrt() / ((1 - beta2) ** 0.5) + 1e-8
        expected = weight - 1e-3 * grad / denom
        assert torch.allclose(param.detach(), expected, atol=1e-7, rtol=1e-5), first_moment


def test_factored_resume_roundtrips_within_the_class() -> None:
    """Own-class resume is exact; keys differ from AdamW8Bit's by design."""
    params = _zoo()
    opt = AdamW8BitFactored(params, lr=1e-4)
    opt.step()
    opt.step()
    resumed_params = [torch.nn.Parameter(p.detach().clone()) for p in params]
    for resumed, original in zip(resumed_params, params, strict=False):
        resumed.grad = original.grad.clone()
    resumed = AdamW8BitFactored(resumed_params, lr=1e-4)
    resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
    opt.step()
    resumed.step()
    assert all(torch.equal(a, b) for a, b in zip(params, resumed_params, strict=False))


def test_galore_state_rule_basis_and_resume() -> None:
    """Eligible matrices project with an orthonormal basis; others stay full."""
    params = _zoo()
    opt = GaLoreAdamW8Bit(params, lr=1e-4, rank=64, reproj_every=2)
    projected_ids = {id(p) for p in opt.projected_params()}
    assert id(params[0]) in projected_ids  # 128x256, cols 256 > rank 64
    assert id(params[1]) in projected_ids  # 256x128, cols 128 > rank 64
    assert id(params[2]) not in projected_ids  # 1-D
    assert id(params[3]) not in projected_ids  # below the numel floor
    for _ in range(3):
        opt.step()
    assert opt.reproj_count >= 2  # both projected params reset at step 2
    basis = opt.state[params[0]]["proj"].float()
    gram = basis.t() @ basis
    # The basis is stored e4m3: orthonormality survives to fp8 rounding, not fp32.
    assert torch.allclose(gram, torch.eye(gram.shape[0]), atol=0.15)
    assert opt.state[params[0]]["m"].numel() < params[0].numel()
    resumed_params = [torch.nn.Parameter(p.detach().clone()) for p in params]
    for resumed, original in zip(resumed_params, params, strict=False):
        resumed.grad = original.grad.clone()
    resumed = GaLoreAdamW8Bit(resumed_params, lr=1e-4, rank=64, reproj_every=2)
    resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
    opt.step()
    resumed.step()
    assert all(torch.equal(a, b) for a, b in zip(params, resumed_params, strict=False))


def test_galore_reduces_moment_bytes_on_a_big_matrix() -> None:
    """Projected moments + basis bytes are a fraction of the full int8 moments."""
    torch.manual_seed(1)
    param = torch.nn.Parameter(torch.randn(768, 3168) * 0.02)
    param.grad = torch.randn_like(param) * 1e-3
    opt = GaLoreAdamW8Bit([param], lr=1e-4, rank=128)
    opt.step()
    held = eightbit.state_bytes(opt)
    full = 2 * param.numel() + 8 * (param.numel() // 2048 + 1)
    moments = opt.state[param]["m"].numel() + opt.state[param]["v"].numel()
    assert moments < full // 16  # projected moments alone are a small fraction
    assert held < full // 2  # the fp32 basis is most of what remains

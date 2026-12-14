"""GaLore: the shape rule, the fp8 basis, and rotation of moments on re-projection."""

from __future__ import annotations

import torch
from dormouse_sandbox.galore import GaLoreAdamW8Bit, _basis
from torch import nn

from dormouse_train.optim.eightbit import dequantize


def _stepped(
    rotate: bool, steps: int = 3, rank: int = 8, every: int = 2
) -> tuple[GaLoreAdamW8Bit, nn.Parameter]:
    torch.manual_seed(0)
    param = nn.Parameter(torch.randn(64, 256))
    opt = GaLoreAdamW8Bit([param], rank=rank, reproj_every=every, rotate=rotate)
    for _ in range(steps):
        param.grad = torch.randn_like(param)
        opt.step()
    return opt, param


def test_only_large_two_d_matrices_project_and_the_basis_is_fp8() -> None:
    torch.manual_seed(0)
    big = nn.Parameter(torch.randn(64, 512))
    small = nn.Parameter(torch.randn(16, 16))
    vector = nn.Parameter(torch.randn(512))
    opt = GaLoreAdamW8Bit([big, small, vector], rank=128)
    for _ in range(1):
        for param in (big, small, vector):
            param.grad = torch.randn_like(param)
        opt.step()
    state = opt.state[big]
    assert state["proj"].dtype == torch.float8_e4m3fn
    assert state["m"].dtype == torch.int8 and state["v"].dtype == torch.int8
    assert state["m_scale"].dtype == torch.bfloat16
    assert "proj" not in opt.state[small] and "proj" not in opt.state[vector]


def test_reprojection_rotates_the_first_moment_instead_of_resetting_it() -> None:
    """m_new is exactly m_old @ (P_old^T P_new); the reset arm zeroes it instead."""
    opt, param = _stepped(rotate=True, steps=1, rank=8, every=2)
    state = opt.state[param]
    block = opt.defaults["block_size"]
    old = state["proj"].float()
    m_before = dequantize(state["m"], state["m_scale"].float(), block)[: 64 * 8].reshape(64, 8)
    grad = torch.randn_like(param)
    new = _basis(grad.float(), 8)
    expected = m_before @ (old.t() @ new)
    opt._reproject(state, grad.float(), block)
    m_after = dequantize(state["m"], state["m_scale"].float(), block)[: 64 * 8].reshape(64, 8)
    error = (m_after - expected).abs().max() / expected.abs().max()
    assert float(error) < 0.05, float(error)
    assert opt.reproj_count == 1 and opt.reset_count == 0


def test_the_reset_control_zeroes_the_moments_and_counts_the_reset() -> None:
    opt, param = _stepped(rotate=False, steps=1, rank=8, every=2)
    state = opt.state[param]
    opt._reproject(state, torch.randn_like(param).float(), opt.defaults["block_size"])
    assert opt.reset_count == 1
    assert not state["m"].any() and not state["v"].any()


def test_eps_defaults_to_the_measured_floor() -> None:
    """int8 v rounds small elements to zero; at eps=1e-8 the denominator collapses."""
    param = nn.Parameter(torch.randn(64, 256))
    opt = GaLoreAdamW8Bit([param], rank=8)
    assert opt.defaults["eps"] == 1e-4


def test_projected_state_round_trips_through_state_dict() -> None:
    opt, param = _stepped(rotate=True, steps=2)
    payload = opt.state_dict()
    fresh = GaLoreAdamW8Bit([param], rank=8, reproj_every=2)
    fresh.load_state_dict(payload)
    state = fresh.state[param]
    assert state["proj"].dtype == torch.float8_e4m3fn
    assert state["m"].dtype == torch.int8 and state["m_scale"].dtype == torch.bfloat16

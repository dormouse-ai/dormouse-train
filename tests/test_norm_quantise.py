"""Norm+quantise epilogue (`fp4_bwd.norm_quantise*`): CPU parity of the Function math.

The CUDA kernel writes the bf16 normed tensor and both fp4 packs from one read of
the raw row; on CPU the same Function runs the torch formulation, so output values
and both gradients must match an independent manual RMSNorm reference to fp32
rounding. The pack registration itself is CUDA-only (low-bit refuses CPU tensors).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from dormouse_train.model import fp4_bwd


def _manual_norm(inp: torch.Tensor, gain: torch.Tensor, eps: float) -> torch.Tensor:
    xf = inp.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * gain).to(torch.bfloat16)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = b.double().norm().clamp_min(1e-30)
    return float((a.double() - b.double()).norm() / denom)


def test_norm_quantise_matches_manual_rmsnorm() -> None:
    gen = torch.Generator().manual_seed(2)
    inp = torch.randn(2, 3, 768, generator=gen, requires_grad=True)
    gain = torch.randn(768, generator=gen).abs().requires_grad_(True)
    upstream = torch.randn(2, 3, 768, generator=gen)

    got = fp4_bwd.norm_quantise(inp, gain, 1e-6)
    (got.float() * upstream).sum().backward()

    inp2 = inp.detach().clone().requires_grad_(True)
    gain2 = gain.detach().clone().requires_grad_(True)
    want = _manual_norm(inp2, gain2, 1e-6)
    (want.float() * upstream).sum().backward()

    assert got.dtype == torch.bfloat16
    assert torch.equal(got, want)
    assert _rel(inp.grad, inp2.grad) <= 1e-6
    assert _rel(gain.grad, gain2.grad) <= 1e-6
    assert _rel(got.float(), F.rms_norm(inp.detach(), (768,), gain.detach(), 1e-6)) <= 4e-3


def test_residual_norm_quantise_matches_manual() -> None:
    gen = torch.Generator().manual_seed(4)
    x = torch.randn(16, 768, generator=gen, requires_grad=True)
    delta = torch.randn(16, 768, generator=gen).to(torch.bfloat16).requires_grad_(True)
    gain = torch.ones(768, requires_grad=True)
    up_res = torch.randn(16, 768, generator=gen)
    up_norm = torch.randn(16, 768, generator=gen)

    residual, normed = fp4_bwd.residual_norm_quantise(x, delta, gain, 1e-6)
    (residual.float() * up_res + normed.float() * up_norm).sum().backward()

    x2 = x.detach().clone().requires_grad_(True)
    delta2 = delta.detach().clone().float().requires_grad_(True)
    gain2 = gain.detach().clone().requires_grad_(True)
    res_ref = x2 + delta2.to(x2.dtype)
    norm_ref = _manual_norm(res_ref, gain2, 1e-6)
    (res_ref * up_res + norm_ref.float() * up_norm).sum().backward()

    assert torch.equal(residual, res_ref.detach())
    assert torch.equal(normed, norm_ref.detach())
    assert _rel(x.grad, x2.grad) <= 1e-6
    # grad_delta is bf16 by contract (delta is bf16): compare after the same rounding.
    assert _rel(delta.grad.float(), delta2.grad.to(torch.bfloat16).float()) <= 1e-6
    assert _rel(gain.grad, gain2.grad) <= 1e-6

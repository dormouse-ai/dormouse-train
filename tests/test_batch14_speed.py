"""Batch-14 speed regressions: fused KDA WY forward and shared first-half sum."""

from __future__ import annotations

import importlib.util

import pytest
import torch

_HAVE_FLA = importlib.util.find_spec("fla") is not None


def test_kda_intra_wy_env_escape(monkeypatch: pytest.MonkeyPatch) -> None:
    from dormouse_train.model.kda import _intra_wy_requested

    monkeypatch.delenv("DORMOUSE_KDA_INTRA_WY", raising=False)
    assert _intra_wy_requested() is False
    monkeypatch.setenv("DORMOUSE_KDA_INTRA_WY", "1")
    assert _intra_wy_requested() is True
    monkeypatch.setenv("DORMOUSE_KDA_INTRA_WY", "0")
    assert _intra_wy_requested() is False


def _bf16_ulp_max(a: torch.Tensor, b: torch.Tensor) -> int:
    """Max distance in bf16 representable steps (sign-magnitude -> ordered)."""

    def ordered(x: torch.Tensor) -> torch.Tensor:
        u = x.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        mag = u & 0x7FFF
        return torch.where(u >= 0x8000, -mag, mag)

    # Ignore pairs straddling zero where no finite ULP distance is meaningful.
    same = (a >= 0) == (b >= 0)
    oa, ob = ordered(a), ordered(b)
    diff = (oa - ob).abs()[same]
    return int(diff.max().item()) if diff.numel() else 0


@pytest.mark.gpu
@pytest.mark.skipif(
    not (_HAVE_FLA and torch.cuda.is_available()),
    reason="fused KDA WY forward needs CUDA and flash-linear-attention",
)
def test_kda_fused_wy_matches_fla_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    """The assembled fused-WY forward/backward matches FLA's chunk_kda path."""
    from dormouse_train.model.kda import _ChunkKdaNorm

    torch.manual_seed(0)
    device = "cuda"
    batch, seq, heads, dim = 1, 128, 2, 64
    q0 = torch.randn(batch, seq, heads, dim, device=device, dtype=torch.bfloat16)
    k0 = torch.randn_like(q0)
    v0 = torch.randn_like(q0)
    q0 = (q0.float() / (q0.float().square().sum(-1, keepdim=True) + 1e-6).sqrt()).bfloat16()
    k0 = (k0.float() / (k0.float().square().sum(-1, keepdim=True) + 1e-6).sqrt()).bfloat16()
    g0 = torch.randn(batch, seq, heads, dim, device=device, dtype=torch.float32) * 0.2 + 0.3
    beta0 = torch.sigmoid(
        torch.randn(batch, seq, heads, device=device, dtype=torch.float32)
    ).bfloat16()
    qr0 = (q0.float().square().sum(-1) + 1e-6).rsqrt()
    kr0 = (k0.float().square().sum(-1) + 1e-6).rsqrt()
    dout = torch.randn_like(q0)
    dht = torch.randn(batch, heads, dim, dim, device=device, dtype=torch.float32)

    def run(env: str) -> tuple[torch.Tensor, ...]:
        monkeypatch.setenv("DORMOUSE_KDA_INTRA_WY", env)
        q = q0.clone().requires_grad_(True)
        k = k0.clone().requires_grad_(True)
        v = v0.clone().requires_grad_(True)
        g = g0.clone().requires_grad_(True)
        beta = beta0.clone().requires_grad_(True)
        o, state = _ChunkKdaNorm.apply(q, k, v, g, beta, qr0, kr0, 64)
        loss = (o.float() * dout.float()).sum() + (state * dht).sum()
        grads = torch.autograd.grad(loss, (q, k, v, g, beta))
        return (o.detach(), state.detach(), *grads)

    ref = run("0")
    got = run("1")
    assert torch.equal(got[1], ref[1])  # fp32 state
    assert _bf16_ulp_max(got[0], ref[0]) <= 1
    for index in (2, 3, 4, 6):
        assert _bf16_ulp_max(got[index], ref[index]) <= 1, index
    for index in (5,):  # fp32 gate gradient
        scale = max(float(ref[index].abs().max()), 1e-6)
        assert float((got[index] - ref[index]).abs().max()) / scale <= 1e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="shared mix accumulation needs CUDA")
def test_attnres_shared_intermediate_sum_matches_autograd() -> None:
    """Sharing the first-half sum's gradient buffer must be bitwise autograd-equal."""
    from dormouse_train.model import attnres_mix

    torch.manual_seed(31)
    device = "cuda"
    batch, seq, width = 2, 32, 128
    q0 = torch.randn(width, device=device, dtype=torch.float32)
    if not attnres_mix.can_accumulate(
        torch.empty((batch, seq, width), device=device, dtype=torch.bfloat16)
    ):
        pytest.skip("fused mix accumulation disabled or unsupported on this device")

    def run(shared: bool) -> tuple[torch.Tensor, ...]:
        torch.manual_seed(32)
        q = q0.clone().requires_grad_(True)
        a = torch.randn(batch, seq, width, device=device, dtype=torch.bfloat16, requires_grad=True)
        b = torch.randn(batch, seq, width, device=device, dtype=torch.bfloat16, requires_grad=True)
        u = torch.randn(batch, seq, width, device=device, dtype=torch.bfloat16, requires_grad=True)
        running2 = a + b
        cand: object = attnres_mix.shared(running2) if shared else running2
        total = running2.float().square().sum()
        for i in range(5):
            mixed = attnres_mix.mix(q, [cand, u] if i % 2 else [cand, u, a])
            total = total + mixed.float().square().sum()
        grads = torch.autograd.grad(total, (a, b, u, q))
        return (total.detach(), *grads)

    ref = run(False)
    got = run(True)
    assert torch.equal(ref[0], got[0])
    for want, have in zip(ref[1:], got[1:], strict=True):
        assert torch.equal(want, have)

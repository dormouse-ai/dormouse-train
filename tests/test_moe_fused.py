"""GPU parity for the fused MoE/router kernels (skipped without CUDA)."""

from __future__ import annotations

import pytest
import torch

from dormouse_train.model import fused, moe

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="fused MoE kernels need CUDA"),
]


def test_router_pick_margins_kernel_matches_torch() -> None:
    torch.manual_seed(1)
    for temp in (1.0, 0.5):
        raw = torch.randn(64, 16, device="cuda", dtype=torch.float32) * 2
        raw[3] = raw[3, 0]  # duplicate max: argmax/topk tie break
        bias = torch.randn(16, device="cuda", dtype=torch.float32) * 0.1
        chosen = torch.empty((64, 1), device="cuda", dtype=torch.long)
        margins = torch.empty_like(raw)
        moe._router_pick_margins_kernel[(64,)](
            raw,
            bias,
            chosen,
            margins,
            16,
            TEMP=temp,
            BLOCK_E=16,
            num_warps=4,
        )
        scaled = raw if temp == 1.0 else raw / temp
        ref_chosen = (scaled + bias).argmax(dim=-1, keepdim=True)
        cutoff = (scaled + bias).topk(2, dim=-1).values[:, 1]
        ref_margins = scaled - cutoff.unsqueeze(-1)
        assert torch.equal(chosen, ref_chosen)
        assert torch.equal(margins, ref_margins)


def test_column_quantile_kernel_matches_torch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(moe, "_FUSED_COLQ", True)
    torch.manual_seed(2)
    for rows, cols, q in ((512, 8, 0.7), (2048, 16, 63 / 64)):
        values = torch.randn(rows, cols, device="cuda", dtype=torch.float32) * 3
        values[3, 1] = values[7, 1] = 0.25
        got = moe.MoEFFN._column_quantile(None, values, q)
        transposed = values.t().contiguous()
        pos = q * (rows - 1)
        lo, hi = int(pos // 1), int(-(-pos // 1))
        want = torch.kthvalue(transposed, lo + 1, dim=-1).values
        if hi != lo:
            v_hi = torch.kthvalue(transposed, hi + 1, dim=-1).values
            want = want + (v_hi - want) * (pos - lo)
        assert torch.equal(got, want), f"maxdiff {float((got - want).abs().max())}"


def test_fused_swiglu_ternary_matches_unfused_path() -> None:
    torch.manual_seed(3)
    experts, rows, n, k = 2, 128, 64, 32
    x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
    g_shadow = torch.randn(experts, n, k, device="cuda", dtype=torch.bfloat16) * 0.05
    u_shadow = torch.randn(experts, n, k, device="cuda", dtype=torch.bfloat16) * 0.05
    g_thresh = g_shadow.abs().mean(dim=(-2, -1)).clamp_min(1e-8).to(torch.bfloat16)
    u_thresh = u_shadow.abs().mean(dim=(-2, -1)).clamp_min(1e-8).to(torch.bfloat16)
    g_scale = torch.rand(experts, device="cuda", dtype=torch.float32) * 0.02 + 1e-3
    u_scale = torch.rand(experts, device="cuda", dtype=torch.float32) * 0.02 + 1e-3
    offsets = torch.tensor([0, 64, 128], device="cuda", dtype=torch.int32)
    tile_offsets = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32)
    max_tiles = 4
    coef = torch.randn(rows, n, device="cuda", dtype=torch.bfloat16)

    def leaves() -> tuple[torch.Tensor, ...]:
        return (
            x.detach().clone().requires_grad_(True),
            g_shadow.detach().clone().requires_grad_(True),
            u_shadow.detach().clone().requires_grad_(True),
            g_scale.detach().clone().requires_grad_(True),
            u_scale.detach().clone().requires_grad_(True),
        )

    fx, fg, fu, fgs, fus = leaves()
    hidden, _, _ = moe._TernarySwiGLU.apply(
        fx,
        fg,
        fu,
        g_thresh,
        u_thresh,
        fgs,
        fus,
        offsets,
        tile_offsets,
        max_tiles,
        None,
        None,
        "swiglu",
    )
    (hidden * coef).sum().backward()

    rx, rg, ru, rgs, rus = leaves()
    gate = moe._TernaryGroupedGemm.apply(
        rx, rg, g_thresh, rgs, offsets, tile_offsets, max_tiles, None
    )
    up = moe._TernaryGroupedGemm.apply(
        rx, ru, u_thresh, rus, offsets, tile_offsets, max_tiles, None
    )
    ref = fused.glu(gate, up, act="swiglu")
    (ref * coef).sum().backward()

    assert torch.equal(hidden, ref)
    assert torch.allclose(fx.grad, rx.grad, atol=2e-2, rtol=2e-2)
    assert torch.allclose(fg.grad, rg.grad, atol=2e-2, rtol=2e-2)
    assert torch.allclose(fu.grad, ru.grad, atol=2e-2, rtol=2e-2)
    assert torch.allclose(fgs.grad, rgs.grad, atol=1e-4, rtol=1e-3)
    assert torch.allclose(fus.grad, rus.grad, atol=1e-4, rtol=1e-3)

"""Batch-13 speed regressions: fused zero_grad and direct-overwrite skip."""

from __future__ import annotations

import pytest
import torch


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="zero_grad fast path needs CUDA")
def test_zero_grad_skip_overwrite_leaves_direct_grads() -> None:
    from dormouse_train.optim.eightbit import AdamW8Bit

    device = "cuda"
    normal = torch.nn.Parameter(torch.randn(4096, device=device, dtype=torch.bfloat16))
    direct = torch.nn.Parameter(torch.randn(4096, device=device, dtype=torch.bfloat16))
    direct._direct_overwrite = True  # type: ignore[attr-defined]
    normal.grad = torch.randn_like(normal)
    direct.grad = torch.full_like(direct, 3.0)
    keep = direct.grad.clone()
    optimizer = AdamW8Bit([normal, direct], lr=1e-4, mode="triton")
    optimizer.zero_grad(set_to_none=False, skip_overwrite=True)
    torch.cuda.synchronize()
    assert torch.count_nonzero(normal.grad).item() == 0
    assert torch.equal(direct.grad, keep)
    optimizer.zero_grad(set_to_none=False, skip_overwrite=False)
    torch.cuda.synchronize()
    assert torch.count_nonzero(direct.grad).item() == 0


def test_stacked_ternary_experts_are_marked_direct_overwrite() -> None:
    from dormouse_train.model.moe import _StackedExperts

    stacked = _StackedExperts(
        2,
        64,
        32,
        kind="ternary",
        act="silu",
        write_std=0.02,
        init_seed=0,
        init_name="test",
        paired_init=False,
    )
    for weight in (stacked.gate_weight, stacked.up_weight, stacked.down_weight):
        assert getattr(weight, "_direct_overwrite", False) is True

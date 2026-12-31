"""CPU check of the installed `_RotSwiGLU` wrapper (the CUDA training path
that previously bypassed the rotation): forward and backward must match the
dense unrotated gate/up SwiGLU when weights are folded W@M and input x is rotated.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "research/rotquant"))

from dormouse_train.model import moe as moe_mod  # noqa: E402
import rotquant_screen as rqs  # noqa: E402


class FakeSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, wg, wu):
        gate = x @ wg.t()
        up = x @ wu.t()
        hidden = F.silu(gate) * up
        ctx.save_for_backward(x, wg, wu, gate, up)
        return hidden, gate, up

    @staticmethod
    def backward(ctx, gh, _gg, _gu):
        x, wg, wu, gate, up = ctx.saved_tensors
        sig = torch.sigmoid(gate)
        d_gate = gh * (sig + gate * sig * (1.0 - sig)) * up
        d_up = gh * (gate * sig)
        dx = d_gate @ wg + d_up @ wu
        dwg = d_gate.t() @ x
        dwu = d_up.t() @ x
        return dx, dwg, dwu


def main() -> int:
    # install captures the current _TernarySwiGLU and replaces it with _RotSwiGLU
    orig = moe_mod._TernarySwiGLU
    moe_mod._TernarySwiGLU = FakeSwiGLU
    rqs.install("had64", rotate_router=False, global_rot=False)
    try:
        torch.manual_seed(7)
        x = torch.randn(16, 192)
        wg = torch.randn(48, 192) * 0.1
        wu = torch.randn(48, 192) * 0.1

        xr = x.clone().requires_grad_(True)
        wgr = rqs._rotate_weight(wg.clone(), "had64").requires_grad_(True)
        wur = rqs._rotate_weight(wu.clone(), "had64").requires_grad_(True)
        hr, gr, ur = moe_mod._TernarySwiGLU.apply(xr, wgr, wur)
        hr.sum().backward()

        xb = x.clone().requires_grad_(True)
        wgb = wg.clone().requires_grad_(True)
        wub = wu.clone().requires_grad_(True)
        gate_b = xb @ wgb.t()
        up_b = xb @ wub.t()
        hidden_b = F.silu(gate_b) * up_b
        hidden_b.sum().backward()

        print(f"fwd max_abs_diff={float((hr - hidden_b).abs().max()):.8g}")
        print(f"dx  max_abs_diff={float((xr.grad - xb.grad).abs().max()):.8g}")
        dwg_diff = float((wgr.grad - rqs._rotate_weight(wgb.grad, "had64")).abs().max())
        dwu_diff = float((wur.grad - rqs._rotate_weight(wub.grad, "had64")).abs().max())
        print(f"dwg max_abs_diff={dwg_diff:.8g}")
        print(f"dwu max_abs_diff={dwu_diff:.8g}")
        ok = max(
            float((hr - hidden_b).abs().max()),
            float((xr.grad - xb.grad).abs().max()),
            dwg_diff,
            dwu_diff,
        ) <= 1e-4
        print("SWIGLU_PARITY_OK" if ok else "SWIGLU_PARITY_FAIL")
        return 0 if ok else 1
    finally:
        moe_mod._TernarySwiGLU = orig


if __name__ == "__main__":
    raise SystemExit(main())

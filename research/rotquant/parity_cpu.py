"""CPU forward parity: RotQuant Had64 (rotated weights + rotated activations)
must equal the unrotated dense-shadow model after the consistency fix.

Both models are put in dense-shadow mode (ternary weights read directly as fp32,
stacked experts read their shadows) so the check measures basis consistency of
the rotation plumbing rather than ternary quantisation error. Block 0 (nvfp4)
and the router are unrotated in both arms and stay on their normal path.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "research/rotquant"))

from dormouse_train.config_load import load_config  # noqa: E402
from dormouse_train.model import moe as moe_mod  # noqa: E402
from dormouse_train.model import quant as quant_mod  # noqa: E402
from dormouse_train.model.model import DormouseModel  # noqa: E402
import rotquant_screen as rqs  # noqa: E402


def dense_ternary_forward(self, x):  # type: ignore[no-untyped-def]
    return F.linear(x, self.weight, self.bias)


def main() -> int:
    cfg = load_config(ROOT / "research/latentmoe/bisect_scc0.toml")
    torch.manual_seed(1234)
    model_b = DormouseModel(cfg.model, init_seed=7, paired_init=True).eval()
    model_b.requires_grad_(False)

    orig_effective = moe_mod._StackedExperts.effective_weights

    def dense_effective(self, dtype):  # type: ignore[no-untyped-def]
        if self.kind == "ternary":
            return (
                self.gate_weight.to(dtype),
                self.up_weight.to(dtype),
                self.down_weight.to(dtype),
            )
        return orig_effective(self, dtype)

    quant_mod.NativeTernaryLinear.forward = dense_ternary_forward
    moe_mod._StackedExperts.effective_weights = dense_effective

    gen = torch.Generator().manual_seed(2026)
    tokens = torch.randint(0, cfg.model.vocab, (1, 64), generator=gen)
    with torch.no_grad():
        out_b = model_b(tokens)

    # install() captures the current (dense) methods, rotates the module weights
    # and wraps forwards with the rotation; init hook does the weight folding.
    rqs.install("had64", rotate_router=False, global_rot=False)
    model_a = DormouseModel(cfg.model, init_seed=7, paired_init=True).eval()
    model_a.requires_grad_(False)
    with torch.no_grad():
        out_a = model_a(tokens)

    print(f"hidden dtype={out_b.dtype} shape={tuple(out_b.shape)}")
    diff = (out_a - out_b).abs()
    print(f"max_abs_diff={float(diff.max()):.8g}")
    print(f"mean_abs_diff={float(diff.mean()):.8g}")
    print(f"max_ref={float(out_b.abs().max()):.8g}")
    ok = float(diff.max()) <= 1e-4
    print("PARITY_OK" if ok else "PARITY_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

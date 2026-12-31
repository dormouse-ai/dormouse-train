"""Isolate which backward primitive is nondeterministic on the dense model."""

from __future__ import annotations

import os

import torch
from torch.nn import functional as F

from dormouse_train.config_load import load_config
from dormouse_train.model.model import DormouseModel


def d(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max())


def param_diff(module: torch.nn.Module, x: torch.Tensor) -> tuple[float, float]:
    """Run a module twice (same weights/input), return out and max param-grad diff."""
    module.zero_grad(set_to_none=True)
    x1 = x.detach().clone().requires_grad_(True)
    o1 = module(x1)
    o1.float().pow(2).mean().backward()
    g1 = {n: p.grad.detach().clone() for n, p in module.named_parameters() if p.grad is not None}
    ix1 = x1.grad.detach().clone()
    module.zero_grad(set_to_none=True)
    x2 = x.detach().clone().requires_grad_(True)
    o2 = module(x2)
    o2.float().pow(2).mean().backward()
    g2 = {n: p.grad.detach().clone() for n, p in module.named_parameters() if p.grad is not None}
    ix2 = x2.grad.detach().clone()
    pd = max((d(g1[n], g2[n]) for n in g1), default=0.0)
    return max(d(o1.detach(), o2.detach()), d(ix1, ix2)), pd


def simple_linear_pair(m: int, k: int, n: int, dtype: torch.dtype) -> tuple[float, float]:
    torch.manual_seed(4)
    x = torch.randn(m, k, device="cuda", dtype=dtype, requires_grad=True)
    w = torch.randn(n, k, device="cuda", dtype=dtype, requires_grad=True)
    grads = []
    for _ in range(2):
        if x.grad is not None:
            x.grad = None
            w.grad = None
        y = F.linear(x, w)
        y.float().pow(2).mean().backward()
        grads.append((x.grad.clone(), w.grad.clone()))
    x = torch.randn(m, k, device="cuda", dtype=dtype, requires_grad=True)
    return d(grads[0][0], grads[1][0]), d(grads[0][1], grads[1][1])


def main() -> None:
    torch.manual_seed(0)
    cfg = load_config("research/latentmoe/dense_e64_l192.toml")
    model = DormouseModel(cfg.model, grad_checkpoint=False).to("cuda").to(torch.bfloat16)
    model.eval()
    dev = torch.device("cuda")
    h = torch.randn(1, 2048, cfg.model.d_model, device=dev, dtype=torch.bfloat16) * 0.1
    z = torch.randn(1, 2048, cfg.model.d_model, device=dev, dtype=torch.bfloat16) * 0.1

    for (m, k, n) in ((2048, 768, 768), (2048, 768, 501), (2048, 501, 768), (8192, 768, 768)):
        for dtype in (torch.bfloat16, torch.float32):
            print("linear", m, k, n, dtype, "dx/dw", simple_linear_pair(m, k, n, dtype))

    print("pre-norm block0 norm1", param_diff(model.blocks[0].norm1, h))
    print("block0 mlp", param_diff(model.blocks[0].mlp, h))
    print("block2 attn gqa", param_diff(model.blocks[2].attn, h))
    print("block0 attn kda", param_diff(model.blocks[0].attn, z))

    # GQA with SDPA math backend forced.
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel(SDPBackend.MATH):
        print("block2 attn gqa math", param_diff(model.blocks[2].attn, h))

    # KDA with the local eager core.
    os.environ["DORMOUSE_KDA_FLA"] = "0"
    print("block0 attn kda eager", param_diff(model.blocks[0].attn, z))
    os.environ.pop("DORMOUSE_KDA_FLA")

    # Full model backward with lowbit off.
    from dormouse_train.model import lowbit_mm

    def full_grad_pair(label: str) -> None:
        model.zero_grad(set_to_none=True)
        x = torch.randint(0, cfg.model.vocab, (1, 2048), device=dev)
        y = torch.randint(0, cfg.model.vocab, (1, 2048), device=dev)
        l = model.loss(x, y)
        l.backward()
        g1 = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
        model.zero_grad(set_to_none=True)
        l = model.loss(x, y)
        l.backward()
        g2 = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
        changed = sum(1 for n in g1 if d(g1[n], g2[n]) > 0)
        print(label, "changed", changed, "top", max((d(g1[n], g2[n]) for n in g1), default=0.0))

    lowbit_mm.set_mode("off")
    full_grad_pair("full lowbit off")
    lowbit_mm.set_mode("fp4")


if __name__ == "__main__":
    main()

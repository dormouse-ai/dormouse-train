"""Locate the run-to-run nondeterminism in the dense 1000-step train path."""

from __future__ import annotations

import copy
import os

import torch
from torch.nn import functional as F

from dormouse_train.config_load import load_config
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.step import train_step
from dormouse_train.train.gradclip import PerParamClip


def diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max())


def grad_pair(fn, x: torch.Tensor) -> tuple[float, float]:
    """Run fn(x).backward() twice on the same weights/inputs; return loss diff, grad diff."""
    x1 = x.detach().clone().requires_grad_(True)
    x2 = x.detach().clone().requires_grad_(True)
    y1 = fn(x1)
    y2 = fn(x2)
    (y1.float().pow(2).mean()).backward()
    (y2.float().pow(2).mean()).backward()
    g1 = x1.grad.detach() if x1.grad is not None else y1
    g2 = x2.grad.detach() if x2.grad is not None else y2
    return diff(y1.detach(), y2.detach()), diff(g1, g2)


def main() -> None:
    torch.manual_seed(0)
    cfg = load_config("research/latentmoe/dense_e64_l192.toml")
    model = DormouseModel(cfg.model, grad_checkpoint=False).to("cuda").to(torch.bfloat16)
    model.eval()
    dev = torch.device("cuda")
    torch.manual_seed(1)
    x = torch.randint(0, cfg.model.vocab, (1, 2048), device=dev)
    y = torch.randint(0, cfg.model.vocab, (1, 2048), device=dev)

    model.zero_grad(set_to_none=True)
    l1 = model.loss(x, y)
    l1.backward()
    g1 = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    l2 = model.loss(x, y)
    l2.backward()
    g2 = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    print("full loss diff", float((l1 - l2).abs()), "loss", float(l1.detach()), float(l2.detach()))
    changed = sorted((diff(g1[n], g2[n]), n) for n in g1 if diff(g1[n], g2[n]) > 0)
    print("changed grads count", len(changed), "of", len(g1))
    print("non-scale changed", [n for _, n in changed if not n.endswith(".scale")])
    print("top10", changed[-10:])

    h = torch.randn(1, 2048, cfg.model.d_model, device=dev, dtype=torch.bfloat16) * 0.1
    for layer in (0, 2):
        block = model.blocks[layer]
        block.zero_grad(set_to_none=True)
        d_out, d_in = grad_pair(lambda t: block.attn(t), h)
        print(f"layer{layer} kind={'kda' if layer == 0 else 'gqa'} attn out/in diff", d_out, d_in)

    gate = model.blocks[0].mlp.gate
    z = torch.randn(1, 2048, gate.in_features, device=dev, dtype=torch.bfloat16) * 0.1
    gate.zero_grad(set_to_none=True)
    d_out, d_in = grad_pair(
        lambda t: gate(t.reshape(-1, t.shape[-1])).reshape(1, 2048, gate.out_features), z
    )
    print("lowbit gate out/in diff", d_out, d_in)
    print("gate weight.grad max", float(gate.weight.grad.abs().max()) if gate.weight.grad is not None else None)

    # Optimizer step twice from the same weights, manually cloning model state.
    from dormouse_train.optim.eightbit import AdamW8Bit

    opt = AdamW8Bit(list(model.parameters()), lr=1e-5, mode="triton")
    clip = PerParamClip(list(model.parameters()), multiple=4.0, decay=0.99)
    snap = {n: p.detach().clone() for n, p in model.named_parameters()}
    res = []
    for attempt in range(2):
        with torch.no_grad():
            for n, p in model.named_parameters():
                p.copy_(snap[n])
        model.zero_grad(set_to_none=True)
        r = train_step(model, opt, x, y, clip=1.0, param_clip=None)
        res.append(
            (
                float(r.loss.detach()),
                {n: p.detach().clone() for n, p in model.named_parameters()},
            )
        )
        # fresh optimizer state for the next attempt
        opt = AdamW8Bit(list(model.parameters()), lr=1e-5, mode="triton")
    print("step loss", res[0][0], res[1][0])
    step_changed = sorted((diff(res[0][1][n], res[1][1][n]), n) for n in res[0][1])
    print("step changed count", sum(1 for d, _ in step_changed if d > 0), "top5", step_changed[-5:])


if __name__ == "__main__":
    main()

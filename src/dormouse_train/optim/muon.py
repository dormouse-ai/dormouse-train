"""Muon on matrices, AdamW on vectors and the token table (Jordan 2024, arXiv:2409.16986).

    m = mu*m + (1-mu)*g;  Q = polar(m)  (Higham quintic, 5 iters, spectral prescale)
    R = ColRow(Q);  W = W*(1-lr*decay) - lr*sqrt(n)*R

ColRow makes every row unit-norm (`RMS(R)=1/sqrt(n)`), so one lr means one per-element
step in both arms. ROUTING: 2-D -> Muon, except embed/head (incl. factored `embed.a/b`)
-> AdamW; <=1-D -> AdamW; anything else (e.g. 3-D KDA conv) is refused, not guessed.
State keys `momentum` (Muon) / `step,exp_avg,exp_avg_sq` (AdamW) are unchanged on disk.
"""

from __future__ import annotations

from typing import Any, cast

import torch
from dormouse_core.errors import LoudError
from torch import nn
from torch.optim import Optimizer

from ..config import Config
from .adana import _closure_loss, _run_adamw_group, decay_groups

__all__ = [
    "ADAMW_BETAS",
    "BETAS",
    "COLROW_EPS",
    "MUON_MOMENTUM",
    "NS_COEFFS",
    "NS_EPS",
    "NS_POWER_ITERS",
    "NS_STEPS",
    "WEIGHT_DECAY",
    "Muon",
    "build_optimizer",
    "colrow",
    "polar",
    "route",
    "spectral_bound",
]

BETAS = (0.9, 0.95)  # LLM beta2 for the Muon arm's AdamW (not torch's 0.999)
ADAMW_BETAS = (0.9, 0.999)  # plain-AdamW control arm (ADana paper Table 2)
WEIGHT_DECAY = 0.1
MUON_MOMENTUM = 0.95
NS_STEPS = 5
NS_COEFFS = (1.875, -1.25, 0.375)  # Higham quintic p(x)=x(15-10x^2+3x^4)/8 as (a,b,c)
NS_POWER_ITERS = 3
NS_BLOCK = 4  # max-norm rows in the power block; largest Ritz value bounds sigma_max below
NS_EPS = 1e-7
COLROW_EPS = 1e-7


def spectral_bound(x: torch.Tensor, iters: int = NS_POWER_ITERS) -> torch.Tensor:
    """Lower bound on sigma_max(x) from a 4-row block power iteration (device-side, no sync)."""
    if x.ndim != 2:
        raise LoudError(
            f"spectral_bound takes a matrix, got shape {tuple(x.shape)}", "run one matrix at a time"
        )
    rows = x.norm(dim=-1)
    count = min(NS_BLOCK, x.shape[0], x.shape[1])
    if count == 0:
        return x.new_zeros(())
    block, _ = torch.linalg.qr(x[rows.topk(count).indices].transpose(-2, -1))
    for _ in range(max(iters, 1)):
        block, _ = torch.linalg.qr(x.transpose(-2, -1) @ (x @ block))
    projected = x @ block
    gram = projected.transpose(-2, -1) @ projected
    return cast(torch.Tensor, torch.linalg.eigvalsh(gram)[-1].clamp_min(0.0).sqrt())


def polar(x: torch.Tensor, steps: int = NS_STEPS) -> torch.Tensor:
    """Orthogonal factor of `x` on the short side, fp32 (fp64 downcast)."""
    if steps < 1:
        raise LoudError(f"polar ns steps={steps} runs no iteration", "5 is the recipe's")
    if x.ndim != 2:
        raise LoudError(
            f"polar takes a matrix, got shape {tuple(x.shape)}", "run one matrix at a time"
        )
    # smax < NS_EPS: the clamp undershoots (scaled sigma < 1, NS stops partway, not 1);
    # measured factor pinned by test_wave1b_m6, behaviour intentionally unchanged.
    work = x.to(torch.float32) / spectral_bound(x.to(torch.float32)).clamp_min(NS_EPS)
    transposed = work.shape[0] > work.shape[1]
    if transposed:
        work = work.transpose(-2, -1)
    a, b, c = NS_COEFFS
    for _ in range(steps):
        gram = work @ work.transpose(-2, -1)
        work = a * work + (c * (gram @ gram) + b * gram) @ work
    return work.transpose(-2, -1) if transposed else work


def colrow(x: torch.Tensor, eps: float = COLROW_EPS) -> torch.Tensor:
    """Scale columns to unit norm, then rows — in place."""
    x.div_(x.norm(dim=0, keepdim=True) + eps)
    x.div_(x.norm(dim=1, keepdim=True) + eps)
    return x


def route(name: str, param: torch.Tensor) -> str:
    """Which rule owns `name`. Embed/head incl. factored (`embed.a/b`) -> AdamW (oracle f9c22f5)."""
    if name.startswith(("embed.", "head.")) or name.endswith(("embed.weight", "head.weight")):
        return "adamw"
    if param.ndim == 2:
        return "muon"
    if param.ndim <= 1:
        return "adamw"
    raise LoudError(
        f"{name} has shape {tuple(param.shape)}, which neither arm claims",
        "Muon is 2-D matrices and AdamW is vectors and tables (3-D KDA conv refused)",
    )


def build_optimizer(model: nn.Module, config: Config, total_steps: int | None = None) -> Optimizer:
    """Build AdamW, 8-bit AdamW, ADana, FlipOpt, or the Muon+AdamW pair, from `train.optimizer`."""
    train = config.train
    if train.optimizer == "adana":
        from .adana import build_adana

        horizon = (
            total_steps
            if total_steps is not None
            else train.tokens // (train.batch * config.model.seq_len)
        )
        return build_adana(model, config, horizon)
    if train.optimizer == "adamw":
        decay, no_decay = decay_groups(model)  # already live-only (decay_groups skips frozen)
        gate = [
            p for n, p in model.named_parameters() if n.startswith("selfcost.") and p.requires_grad
        ]
        gate_ids = {id(p) for p in gate}
        groups: list[dict[str, Any]] = [
            {"params": [p for p in decay if id(p) not in gate_ids], "weight_decay": WEIGHT_DECAY},
            {"params": [p for p in no_decay if id(p) not in gate_ids], "weight_decay": 0.0},
        ]
        if gate:  # self-cost gates: architecture decisions, own rate, no decay
            groups.append(
                {"params": gate, "weight_decay": 0.0, "lr": train.gate_lr, "peak_lr": train.gate_lr}
            )
        return torch.optim.AdamW(groups, lr=train.lr, betas=ADAMW_BETAS)
    if train.optimizer == "adamw8bit":
        from .eightbit import build_8bit

        return build_8bit(model, config)
    if train.optimizer == "flip":
        from .flip import build_flip

        return build_flip(model, config)
    if train.optimizer != "muon":
        raise LoudError(
            f"optimizer={train.optimizer!r} is not a rule this stack has",
            "use adamw (default), adana, adamw8bit, muon or flip",
        )
    muon_params: list[nn.Parameter] = []
    adamw_params: list[nn.Parameter] = []
    live = {id(p) for p in model.parameters() if p.requires_grad}
    for name, param in model.named_parameters():
        if id(param) not in live:  # a frozen param owns no optimizer state
            continue
        (muon_params if route(name, param) == "muon" else adamw_params).append(param)
    if not muon_params:
        raise LoudError(
            "no parameter routed to Muon",
            "a stack of matrices must have at least one 2-D non-table weight",
        )
    decay, _ = decay_groups(model)  # same decay partition on both arms
    decay_ids = {id(p) for p in decay}  # decay_groups already returns live params only
    groups = []
    for use_muon, params in ((True, muon_params), (False, adamw_params)):
        for decayed in (True, False):
            selected = [p for p in params if (id(p) in decay_ids) == decayed]
            if not selected:
                continue
            rate = train.lr_muon if use_muon else train.lr_adamw
            groups.append(
                {
                    "params": selected,
                    "use_muon": use_muon,
                    "lr": rate,
                    "peak_lr": rate,
                    "weight_decay": WEIGHT_DECAY if decayed else 0.0,
                }
            )
    return Muon(groups, betas=BETAS)


class Muon(Optimizer):
    """One Optimizer, two arms: `use_muon` groups run Muon, others AdamW."""

    def __init__(
        self,
        params: Any,
        *,
        momentum: float = MUON_MOMENTUM,
        betas: tuple[float, float] = BETAS,
        weight_decay: float = 0.0,
        eps: float = 1e-8,
        steps: int = NS_STEPS,
    ) -> None:
        if not 0.0 <= momentum < 1.0:
            raise LoudError(f"muon momentum={momentum} is not in [0, 1)", "0.95 is the reference's")
        if steps < 1:
            raise LoudError(f"muon ns steps={steps} runs no iteration", "5 is the recipe's")
        if not 0.0 < betas[0] < 1.0 or not 0.0 < betas[1] < 1.0:
            raise LoudError(
                f"adamw betas={betas} must both be in (0, 1)", "the recipe uses (0.9, 0.95)"
            )
        super().__init__(
            params,
            {
                "lr": 0.0,
                "peak_lr": 0.0,
                "momentum": momentum,
                "betas": betas,
                "weight_decay": weight_decay,
                "eps": eps,
                "steps": steps,
                "use_muon": False,
            },
        )

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = _closure_loss(closure)
        for group in self.param_groups:
            if group["use_muon"]:
                self._muon_step(group)
            else:
                _run_adamw_group(self, group)
        return loss

    def _muon_step(self, group: dict[str, Any]) -> None:
        group.setdefault("weight_decay", 0.0)  # same loaded-group default as the AdamW arm
        lr, mu, decay, steps = group["lr"], group["momentum"], group["weight_decay"], group["steps"]
        for param in group["params"]:
            if param.grad is None:
                continue
            if param.ndim != 2:
                raise LoudError(
                    f"a Muon group holds a {param.ndim}-D parameter of shape {tuple(param.shape)}",
                    "route vectors and tables to the AdamW group",
                )
            state = self.state[param]
            if "momentum" not in state:
                state["momentum"] = torch.zeros_like(param)
            buffer = state["momentum"]
            buffer.mul_(mu).add_(param.grad, alpha=1.0 - mu)
            if decay:
                param.mul_(1.0 - lr * decay)
            param.add_(colrow(polar(buffer, steps=steps)), alpha=-lr * param.shape[1] ** 0.5)

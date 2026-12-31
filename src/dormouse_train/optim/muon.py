"""Muon on matrices, AdamW on vectors and the token table (Jordan 2024, arXiv:2409.16986).

    m = mu*m + (1-mu)*g;  Q = polar(m);  R = ColRow(Q);  W = W*(1-lr*decay) - lr*sqrt(n)*R

ROUTING: 2-D -> Muon, except embed/head (incl. factored) -> AdamW; <=1-D -> AdamW;
anything else (e.g. 3-D KDA conv) is refused. State keys are unchanged on disk.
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
    "decay_groups",
    "polar",
    "route",
    "spectral_bound",
]

BETAS = (0.9, 0.95)  # LLM beta2 for the Muon arm's AdamW (not torch's 0.999)
ADAMW_BETAS = (0.9, 0.999)  # plain-AdamW control arm
WEIGHT_DECAY = 0.1
MUON_MOMENTUM = 0.95
NS_STEPS = 5
NS_COEFFS = (1.875, -1.25, 0.375)  # Higham quintic p(x)=x(15-10x^2+3x^4)/8 as (a,b,c)
NS_POWER_ITERS = 3
NS_BLOCK = 4  # max-norm rows; the largest Ritz value bounds sigma_max below
NS_EPS = 1e-7
COLROW_EPS = 1e-7


def spectral_bound(x: torch.Tensor, iters: int = NS_POWER_ITERS) -> torch.Tensor:
    """Lower bound on sigma_max(x) from a block power iteration (no device sync).

    Batched over leading dims: a 3-D stacked-expert tensor is E matrices.
    """
    if x.ndim < 2:
        raise LoudError(
            f"spectral_bound takes matrices, got shape {tuple(x.shape)}",
            "one stack at a time, [..., rows, cols]",
        )
    count = min(NS_BLOCK, x.shape[-2], x.shape[-1])
    if count == 0:
        return x.new_zeros(x.shape[:-2])
    norm_idx = x.norm(dim=-1).topk(count, dim=-1).indices
    gather_idx = norm_idx.unsqueeze(-1).expand(*x.shape[:-2], count, x.shape[-1])
    block = torch.gather(x, -2, gather_idx).transpose(-2, -1)
    block = block / block.norm(dim=-2, keepdim=True).clamp_min(1e-30)
    for _ in range(max(iters, 1)):
        block = x.transpose(-2, -1) @ (x @ block)
        block = block / block.norm(dim=-2, keepdim=True).clamp_min(1e-30)
    projected = x @ block
    return cast(torch.Tensor, projected.norm(dim=-2).max(dim=-1).values)


def polar(x: torch.Tensor, steps: int = NS_STEPS) -> torch.Tensor:
    """Orthogonal factor of each matrix in `x` on the short side, fp32 (fp64 downcast)."""
    if steps < 1:
        raise LoudError(f"polar ns steps={steps} runs no iteration", "5 is the recipe's")
    if x.ndim < 2:
        raise LoudError(
            f"polar takes matrices, got shape {tuple(x.shape)}",
            "one stack at a time, [..., rows, cols]",
        )
    # smax < NS_EPS: the clamp undershoots and NS stops partway (pinned by test_wave1b_m6).
    bound = spectral_bound(x.to(torch.float32)).clamp_min(NS_EPS).unsqueeze(-1).unsqueeze(-1)
    work = x.to(torch.float32) / bound
    transposed = work.shape[-2] > work.shape[-1]
    if transposed:
        work = work.transpose(-2, -1).contiguous()
    a, b, c = NS_COEFFS
    for _ in range(steps):
        gram = work @ work.transpose(-2, -1)
        work = a * work + (c * (gram @ gram) + b * gram) @ work
    return work.transpose(-2, -1) if transposed else work


def colrow(x: torch.Tensor, eps: float = COLROW_EPS) -> torch.Tensor:
    """Scale columns to unit norm, then rows, in place (per matrix in a stack)."""
    x.div_(x.norm(dim=-2, keepdim=True) + eps)
    x.div_(x.norm(dim=-1, keepdim=True) + eps)
    return x


def route(name: str, param: torch.Tensor) -> str:
    """Which rule owns `name`. Embed/head incl. factored (`embed.a/b`) -> AdamW."""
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


def _arm(name: str, param: torch.Tensor) -> str:
    """Builder routing: Muon owns 2-D matrices and 3-D stacked experts; rest AdamW."""
    if name.startswith(("embed.", "head.")) or name.endswith(("embed.weight", "head.weight")):
        return "adamw"
    if param.ndim == 2:
        return "muon"
    # Stacked routed experts [E, f, in]: one 2-D matrix per expert, polar batched over E.
    if param.ndim == 3 and "experts_list" in name:
        return "muon"
    # 3-D/4-D auxiliary tensors (KDA depthwise conv, AttnRes gates) and vectors go to AdamW.
    return "adamw"


def build_optimizer(model: nn.Module, config: Config, total_steps: int | None = None) -> Optimizer:
    """Build AdamW, 8-bit AdamW, or the Muon+AdamW pair from `train.optimizer`."""
    train = config.train
    if train.optimizer == "adamw":
        decay, no_decay = decay_groups(model)  # already live-only (skips frozen)
        groups: list[dict[str, Any]] = [
            {"params": decay, "weight_decay": WEIGHT_DECAY},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=train.lr, betas=ADAMW_BETAS)
    if train.optimizer == "adamw8bit":
        from .eightbit import build_8bit

        return build_8bit(model, config)
    if train.optimizer != "muon":
        raise LoudError(
            f"optimizer={train.optimizer!r} is not a rule this stack has",
            "use adamw (default), adamw8bit or muon",
        )
    muon_params: list[nn.Parameter] = []
    adamw_params: list[nn.Parameter] = []
    live = {id(p) for p in model.parameters() if p.requires_grad}
    for name, param in model.named_parameters():
        if id(param) not in live:  # a frozen param owns no optimizer state
            continue
        (muon_params if _arm(name, param) == "muon" else adamw_params).append(param)
    if not muon_params:
        raise LoudError(
            "no parameter routed to Muon", "a stack of matrices needs one 2-D non-table weight"
        )
    decay_ids = {id(p) for p in decay_groups(model)[0]}
    groups = []
    for use_muon, params in ((True, muon_params), (False, adamw_params)):
        for decayed in (True, False):
            selected = [p for p in params if (id(p) in decay_ids) == decayed]
            if selected:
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
            raise LoudError(f"adamw betas={betas} must both be in (0, 1)", "recipe (0.9, 0.95)")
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
        #: Per-group fused Triton plan and workspaces; rebuilt if params or state buffers change.
        self._fused_plans: dict[int, tuple[Any, Any]] = {}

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
        active: list[torch.Tensor] = []
        for param in group["params"]:
            if param.grad is None:
                continue
            if param.ndim not in (2, 3):
                raise LoudError(
                    f"a Muon group holds a {param.ndim}-D parameter of shape {tuple(param.shape)}",
                    "route vectors, tables and auxiliary tensors to the AdamW group",
                )
            state = self.state[param]
            if "momentum" not in state:
                state["momentum"] = torch.zeros_like(param)
            active.append(param)
        if not active:
            return
        if self._fused_step(group, active, lr=lr, mu=mu, decay=decay, steps=steps):
            return
        for param in active:
            assert param.grad is not None
            buffer = self.state[param]["momentum"]
            buffer.mul_(mu).add_(param.grad, alpha=1.0 - mu)
            if decay:
                param.mul_(1.0 - lr * decay)
            param.add_(colrow(polar(buffer, steps=steps)), alpha=-lr * param.shape[-1] ** 0.5)

    def _fused_step(
        self,
        group: dict[str, Any],
        active: list[torch.Tensor],
        *,
        lr: float,
        mu: float,
        decay: float,
        steps: int,
    ) -> bool:
        """Run the fused Triton path when the group is fp32 contiguous CUDA; else False."""
        if not torch.cuda.is_available():
            return False
        device = active[0].device
        if device.type != "cuda" or any(param.device != device for param in active):
            return False
        try:
            from . import muon_triton
        except ImportError:
            return False
        momenta = {id(param): self.state[param]["momentum"] for param in active}
        key = tuple((id(param), id(momenta[id(param)])) for param in active)
        gid = id(group)
        cached = self._fused_plans.get(gid)
        if cached is not None and cached[0] == key:
            plan = cached[1]
        else:
            plan = muon_triton.build_plan(active, momenta, device)
            self._fused_plans[gid] = (key, plan)
        if plan is None:
            return False
        muon_triton.run(
            plan,
            lr=lr,
            momentum=mu,
            decay=decay,
            steps=steps,
            ns_coeffs=NS_COEFFS,
            bound_eps=NS_EPS,
            colrow_eps=COLROW_EPS,
        )
        return True

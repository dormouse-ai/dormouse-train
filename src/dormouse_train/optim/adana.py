"""ADana: AdamW with log-time momentum, damped Nesterov, log-time decay (arXiv:2602.05298 Alg. 1).

    beta(t) = 1 - delta/(delta+t)   delta=8        (t 0-based, so beta(0)=0)
    lambda(t) = omega/(T/10 + t)    omega=4        (T/10 saturates step 0)
    alpha(t) = alpha_tilde*(1+t)^(1-kappa)         kappa=0.85, alpha_tilde=1
    theta -= gamma(t)*(gamma**(g + alpha*m)/(sqrt(v)+eps) + lambda(t)*theta)

No bias correction (none needed under this schedule). State: `exp_avg`/`exp_avg_sq`,
same keys and bytes as AdamW. `lr` is already gamma**gamma(t); `peak_lr` recovers gamma(t).
"""

from __future__ import annotations

from typing import Any

import torch
from dormouse_core.errors import LoudError
from torch import nn
from torch.optim import Optimizer

from ..config import Config

__all__ = [
    "ALPHA_TILDE",
    "DELTA",
    "EPS",
    "KAPPA",
    "OMEGA",
    "WD_WARMUP_FRACTION",
    "ADana",
    "build_adana",
    "decay_groups",
]

DELTA = 8.0
KAPPA = 0.85
OMEGA = 4.0
ALPHA_TILDE = 1.0
EPS = 1e-8
WD_WARMUP_FRACTION = 0.1


_ADAMW_STATE_KEYS = ("step", "exp_avg", "exp_avg_sq")


def _init_adamw_state(param: torch.Tensor, state: dict[str, Any]) -> None:
    if not state:
        state["step"] = 0
        state["exp_avg"] = torch.zeros_like(param)
        state["exp_avg_sq"] = torch.zeros_like(param)
        return
    missing = [key for key in _ADAMW_STATE_KEYS if key not in state]
    if missing:
        raise KeyError(f"partial AdamW state is missing {missing}: refusing to re-initialise")


def _run_adamw_group(optimizer: Optimizer, group: dict[str, Any]) -> None:
    # eb34394 Flip's setdefault, kept for groups a load_state_dict left without wd.
    group.setdefault("weight_decay", 0.0)
    for param in group["params"]:
        if param.grad is not None:
            _adamw_update(param, optimizer.state[param], group)


def _closure_loss(closure: Any) -> Any:
    if closure is None:
        return None
    with torch.enable_grad():
        return closure()


def _adamw_update(param: torch.Tensor, state: dict[str, Any], group: dict[str, Any]) -> None:
    """One decoupled AdamW step on `param` (grad present); shared by Muon and FlipOpt arms.

    State keys `step`/`exp_avg`/`exp_avg_sq` are the on-disk format: unchanged from the
    old per-class copies, so a state_dict written by the old code loads here.
    """
    _init_adamw_state(param, state)
    state["step"] += 1
    beta1, beta2 = group["betas"]
    exp_avg, exp_avg_sq, grad = state["exp_avg"], state["exp_avg_sq"], param.grad
    assert grad is not None
    exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
    corr1 = 1.0 - beta1 ** state["step"]
    denom = exp_avg_sq.sqrt().div_((1.0 - beta2 ** state["step"]) ** 0.5).add_(group["eps"])
    if group["weight_decay"]:
        param.mul_(1.0 - group["lr"] * group["weight_decay"])
    param.addcdiv_(exp_avg, denom, value=-group["lr"] / corr1)


class ADana(Optimizer):
    """Two fp32 moments, one global step counter; grad-less params still decay."""

    def __init__(
        self,
        params: Any,
        *,
        lr: float = 0.0,
        total_steps: int,
        delta: float = DELTA,
        kappa: float = KAPPA,
        omega: float = OMEGA,
        alpha_tilde: float = ALPHA_TILDE,
        eps: float = EPS,
    ) -> None:
        if total_steps <= 0:
            raise LoudError(
                f"adana total_steps={total_steps} is not a horizon",
                "lambda(t) needs the run's step count",
            )
        if delta <= 0.0:
            raise LoudError(
                f"adana delta={delta} must be positive",
                "beta(t)=1-delta/(delta+t) starts at 0 only for delta>0",
            )
        if not 0.0 < kappa < 1.0:
            raise LoudError(
                f"adana kappa={kappa} is not in (0, 1)", "0.85 is the paper's spectral dimension"
            )
        if omega < 0.0:
            raise LoudError(f"adana omega={omega} is negative", "0 disables weight decay")
        if alpha_tilde <= 0.0:
            raise LoudError(
                f"adana alpha_tilde={alpha_tilde} must be positive",
                "the damping schedule scales the momentum term",
            )
        super().__init__(
            params,
            {
                "lr": lr,
                "peak_lr": lr,
                "total_steps": total_steps,
                "delta": delta,
                "kappa": kappa,
                "omega": omega,
                "alpha_tilde": alpha_tilde,
                "eps": eps,
            },
        )
        self._step = 0

    def load_state_dict(self, state_dict: Any) -> None:
        super().load_state_dict(state_dict)
        self._step = max((int(s["step"]) for s in self.state.values() if "step" in s), default=0)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = _closure_loss(closure)
        self._step += 1
        t = self._step - 1
        for group in self.param_groups:
            lr, peak = float(group["lr"]), float(group["peak_lr"])
            warm = group["total_steps"] * WD_WARMUP_FRACTION
            decay_scale = (lr / peak) * float(group["omega"]) if peak > 0.0 else 0.0
            beta = 1.0 - float(group["delta"]) / (float(group["delta"]) + t)
            alpha = float(group["alpha_tilde"]) * (1.0 + t) ** (1.0 - float(group["kappa"]))
            for param in group["params"]:
                if param.grad is None:
                    if decay_scale:
                        param.mul_(1.0 - decay_scale / (warm + t))
                    continue
                if param.grad.is_sparse:
                    raise LoudError(
                        "adana does not take a sparse gradient", "the moments are dense; densify"
                    )
                state = self.state[param]
                _init_adamw_state(param, state)
                state["step"] = t + 1
                exp_avg, exp_avg_sq, grad = state["exp_avg"], state["exp_avg_sq"], param.grad
                exp_avg.mul_(beta).add_(grad, alpha=1.0 - beta)
                exp_avg_sq.mul_(beta).addcmul_(grad, grad, value=1.0 - beta)
                denom = exp_avg_sq.sqrt().add_(float(group["eps"]))
                if decay_scale:
                    param.mul_(1.0 - decay_scale / (warm + t))
                param.addcdiv_(grad, denom, value=-lr)
                param.addcdiv_(exp_avg, denom, value=-lr * alpha)
        return loss


def decay_groups(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """(decay, no-decay): decay reaches 2-D non-table weights only (paper App. F.2).

    The token table (`embed.*`), every norm gain and every bias (incl. KDA `beta.bias`,
    `a_bias`) is no-decay. Frozen params are excluded from both lists.
    """
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim != 2 or name.startswith("embed.") or name.endswith("bias"):
            no_decay.append(param)
        else:
            decay.append(param)
    return decay, no_decay


def build_adana(model: nn.Module, config: Config, total_steps: int) -> Optimizer:
    """ADana with decay on attention/FFN matrices, none on tables, gains or biases."""
    decay, no_decay = decay_groups(model)
    lr = config.train.lr
    groups = [
        {"params": decay, "lr": lr, "peak_lr": lr, "omega": config.train.omega},
        {"params": no_decay, "lr": lr, "peak_lr": lr, "omega": 0.0},
    ]
    return ADana(groups, lr=lr, total_steps=total_steps, omega=config.train.omega)

"""ADana: AdamW with log-time momentum, damped Nesterov, and log-time weight decay.

The update is Algorithm 1 of Ferbach et al. (2026), "Logarithmic-time Schedules for
Scaling Language Models with Momentum" (arXiv:2602.05298), with the appendix defaults:

    beta1(t) = beta2(t) = 1 - delta/(delta + t)        delta = 8
    lambda(t) = omega/(T/10 + t)                       omega = 4
    alpha(t)  = alpha_tilde * (1 + t)^(1 - kappa)      kappa = 0.85, alpha_tilde = 1
    theta_{t+1} = theta_t - gamma(t) * (
        gamma* * (g_{t+1} + alpha(t) * m_{t+1}) / (sqrt(v_{t+1}) + eps)
        + lambda(t) * theta_t)

`t` is 0-based, so the first step uses beta(0) = 0: `m_1 = g_1` and `v_1 = g_1^2`.
There is no bias correction, and the paper needs none with this schedule. The
`T/10` term is the paper's saturation on `omega/t`; without it step 0 divides by
zero. `gamma(t)` is the trainer's unit-free schedule fraction, so the group's `lr`
is already `gamma* * gamma(t)`; `peak_lr` recovers `gamma(t)` for the decay term.

State is `m` and `v` in fp32, the same two tensors and the same bytes as AdamW.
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

#: Log-time momentum constant; the paper's "typically 8".
DELTA = 8.0

#: Spectral dimension of the damping schedule; optimal at 0.85 in the paper.
KAPPA = 0.85

#: Weight-decay scale in `omega/(T/10 + t)`; robust at 4.0 across scales.
OMEGA = 4.0

#: Damping constant; the paper observes about 1 at batch 32.
ALPHA_TILDE = 1.0

#: Numerical stability, inside neither root nor square.
EPS = 1e-8

#: The saturation on `omega/t`: `T/10` keeps step 0 finite.
WD_WARMUP_FRACTION = 0.1


class ADana(Optimizer):
    """Log-time AdamW: two fp32 moments, one step, no matrix preconditioner."""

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
        """Bind the paper's constants and the horizon `lambda(t)` saturates on."""
        if total_steps <= 0:
            raise LoudError(
                f"adana total_steps={total_steps} is not a horizon",
                "lambda(t)=omega/(T/10+t) needs the number of steps the run ends at",
            )
        if delta <= 0.0:
            raise LoudError(
                f"adana delta={delta} must be positive",
                "beta(t)=1-delta/(delta+t) starts at 0 only for delta>0",
            )
        if not 0.0 < kappa < 1.0:
            raise LoudError(
                f"adana kappa={kappa} is not in (0, 1)",
                "0.85 is the paper's spectral dimension",
            )
        if omega < 0.0:
            raise LoudError(f"adana omega={omega} is negative", "0 disables weight decay")
        if alpha_tilde <= 0.0:
            raise LoudError(
                f"adana alpha_tilde={alpha_tilde} must be positive",
                "the damping schedule scales the momentum term",
            )
        defaults = {
            "lr": lr,
            "peak_lr": lr,
            "total_steps": total_steps,
            "delta": delta,
            "kappa": kappa,
            "omega": omega,
            "alpha_tilde": alpha_tilde,
            "eps": eps,
        }
        super().__init__(params, defaults)
        #: One `t` per optimizer step, not per parameter: the paper's schedules run on
        #: the iteration index, and a parameter without a gradient still decays.
        self._step = 0

    def load_state_dict(self, state_dict: Any) -> None:
        """Restore the moments and recover the global step `t` from them."""
        super().load_state_dict(state_dict)
        self._step = max(
            (int(state["step"]) for state in self.state.values() if "step" in state),
            default=0,
        )

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        """Advance every parameter that carries a gradient."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._step += 1
        t = self._step - 1
        for group in self.param_groups:
            lr = float(group["lr"])
            peak = float(group["peak_lr"])
            warm = group["total_steps"] * WD_WARMUP_FRACTION
            delta = float(group["delta"])
            kappa = float(group["kappa"])
            omega = float(group["omega"])
            alpha_tilde = float(group["alpha_tilde"])
            eps = float(group["eps"])
            decay_scale = (lr / peak) * omega if peak > 0.0 else 0.0
            for param in group["params"]:
                if param.grad is None:
                    if decay_scale:
                        param.mul_(1.0 - decay_scale / (warm + t))
                    continue
                if param.grad.is_sparse:
                    raise LoudError(
                        "adana does not take a sparse gradient",
                        "the moments are dense; use the sparse variant or densify",
                    )
                state = self.state[param]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(param)
                    state["exp_avg_sq"] = torch.zeros_like(param)
                state["step"] = t + 1
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                grad = param.grad
                beta = 1.0 - delta / (delta + t)
                exp_avg.mul_(beta).add_(grad, alpha=1.0 - beta)
                exp_avg_sq.mul_(beta).addcmul_(grad, grad, value=1.0 - beta)
                alpha = alpha_tilde * (1.0 + t) ** (1.0 - kappa)
                denom = exp_avg_sq.sqrt().add_(eps)
                if decay_scale:
                    param.mul_(1.0 - decay_scale / (warm + t))
                param.addcdiv_(grad, denom, value=-lr)
                param.addcdiv_(exp_avg, denom, value=-lr * alpha)
        return loss


def decay_groups(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Split parameters into (decay, no-decay) by the paper's Appendix F.2 list.

    Decay reaches 2-D weights only: the token table, every norm gain and every bias
    (including KDA's `beta.bias` and `a_bias`) is excluded. In this stack every
    remaining 2-D parameter is an attention or FFN matrix.
    """
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_table = name.endswith("embed.weight")
        if param.ndim != 2 or is_table or name.endswith("bias"):
            no_decay.append(param)
        else:
            decay.append(param)
    return decay, no_decay


def build_adana(model: nn.Module, config: Config, total_steps: int) -> Optimizer:
    """ADana with decay on attention/FFN matrices and none on tables, gains or biases."""
    decay, no_decay = decay_groups(model)
    lr = config.train.lr
    groups = [
        {"params": decay, "lr": lr, "peak_lr": lr, "omega": config.train.omega},
        {"params": no_decay, "lr": lr, "peak_lr": lr, "omega": 0.0},
    ]
    return ADana(
        groups,
        lr=lr,
        total_steps=total_steps,
        omega=config.train.omega,
    )

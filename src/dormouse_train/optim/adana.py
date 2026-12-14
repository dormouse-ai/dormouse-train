"""Shared AdamW arm helpers and the decay partition (was ADana's module; the ADana arm is gone)."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer

__all__ = ["decay_groups"]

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


def _closure_loss(closure: Any) -> Any:
    if closure is None:
        return None
    with torch.enable_grad():
        return closure()


def _run_adamw_group(optimizer: Optimizer, group: dict[str, Any]) -> None:
    group.setdefault("weight_decay", 0.0)  # a hand-truncated loaded group has none
    for param in group["params"]:
        if param.grad is not None:
            _adamw_update(param, optimizer.state[param], group)


def _adamw_update(param: torch.Tensor, state: dict[str, Any], group: dict[str, Any]) -> None:
    """One decoupled AdamW step on `param` (grad present); state keys are the on-disk format."""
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


def decay_groups(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """(decay, no-decay): decay reaches 2-D non-table weights only; frozen params excluded."""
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

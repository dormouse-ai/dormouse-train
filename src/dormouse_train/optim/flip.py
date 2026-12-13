"""FlipOpt: a ternary code is a discrete state; its update is a flip, not a delta.

    e = gamma*e + (1-gamma)*g   (signed evidence);  flip when |e|>tau and sign(e)!=code
    tau = train.flip_tau * mean|g0| per tensor (first step sets the units)

After step 1 the fp32 shadow is overwritten with the code itself (`shadow=code`), so the
forward's rounding returns the code for any carrier. Scales stay continuous (AdamW arm).
`flip_budget>0` caps flips/tensor/step to the largest-|e| candidates. State keys
`evidence,prev_code,ever,flips,reversals,tau` are unchanged from the old format.
Per-step counters live on device: no host sync in `step` (only `take_stats`/`stats` read).
"""

from __future__ import annotations

import math
from typing import Any

import torch
from dormouse_core.errors import LoudError
from torch import nn
from torch.optim import Optimizer

from ..config import Config
from .adana import _closure_loss, _run_adamw_group, decay_groups
from .muon import ADAMW_BETAS, WEIGHT_DECAY

__all__ = ["FlipOpt", "build_flip"]


class FlipOpt(Optimizer):
    """AdamW on scales/non-ternary params; flip on ternary codes. `lr` ignored for flip groups."""

    def __init__(
        self,
        param_groups: list[dict[str, Any]],
        *,
        lr: float = 1e-4,
        betas: tuple[float, float] = ADAMW_BETAS,
        eps: float = 1e-8,
    ) -> None:
        for group in param_groups:
            if group.get("flip", False) or "flip_tau" in group or "flip_gamma" in group:
                tau = float(group.get("flip_tau", 1.0))
                if not math.isfinite(tau) or tau <= 0.0:
                    raise LoudError(
                        f"flip_tau={tau} must be finite and > 0",
                        "tau is in units of the first step's mean |gradient|; nan/inf never flips",
                    )
                # evidence = gamma*e + (1-gamma)*g (_flip_group): gamma=1 freezes it,
                # gamma>1 makes (1-gamma) negative, gamma<0 oscillates the sign; [0, 1) only.
                gamma = float(group.get("flip_gamma", 0.9))
                if not 0.0 <= gamma < 1.0:
                    raise LoudError(
                        f"flip_gamma={gamma} is not in [0, 1)",
                        "at 1 the evidence never takes a new gradient and no flip can happen",
                    )
        super().__init__(param_groups, {"lr": lr, "betas": betas, "eps": eps, "weight_decay": 0.0})
        self._step_flips: torch.Tensor | None = None
        self._step_reversals: torch.Tensor | None = None

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = _closure_loss(closure)
        for group in self.param_groups:
            if group.get("flip", False):
                self._flip_group(group)
            else:
                _run_adamw_group(self, group)
        return loss

    def _flip_group(self, group: dict[str, Any]) -> None:
        gamma = float(group.get("flip_gamma", 0.9))
        tau_scale = float(group.get("flip_tau", 1.0))
        budget = int(group.get("flip_budget", 0))
        cautious = bool(group.get("flip_cautious", False))
        for param in group["params"]:
            grad = param.grad
            if grad is None:
                continue
            state = self.state[param]
            if "evidence" not in state:
                self._init_code(param, state, grad, tau_scale)
            evidence = state["evidence"]
            agrees = grad.sign() == evidence.sign()  # cautious gate reads pre-step evidence
            evidence.mul_(gamma).add_(grad, alpha=1.0 - gamma)
            candidate = (evidence.abs() > state["tau"]) & (evidence.sign() != param)
            if cautious:
                candidate &= agrees
            if budget > 0:
                candidate = self._budget(candidate, evidence, budget)
            new, old = evidence.sign(), param[candidate]
            reversals = (new[candidate] == state["prev_code"][candidate]).sum()
            count = candidate.sum()
            param[candidate] = new[candidate]
            state["prev_code"][candidate] = old
            state["ever"][candidate] = 1.0
            state["flips"].add_(count.to(state["flips"].dtype))
            state["reversals"].add_(reversals.to(state["reversals"].dtype))
            if self._step_flips is None or self._step_reversals is None:
                self._step_flips = torch.zeros((), dtype=torch.int64, device=param.device)
                self._step_reversals = torch.zeros((), dtype=torch.int64, device=param.device)
            self._step_flips.add_(count)
            self._step_reversals.add_(reversals)

    @staticmethod
    def _budget(candidate: torch.Tensor, evidence: torch.Tensor, budget: int) -> torch.Tensor:
        score = torch.where(candidate, evidence.abs(), torch.full_like(evidence, -1.0))
        indices = torch.topk(score.reshape(-1), min(budget, score.numel())).indices
        chosen = torch.zeros_like(candidate).reshape(-1)
        chosen[indices] = True
        return chosen.reshape_as(candidate) & candidate

    def _init_code(
        self, param: torch.Tensor, state: dict[str, Any], grad: torch.Tensor, tau_scale: float
    ) -> None:
        from ..model import quant

        code = quant.ternary_codes(param)
        param.copy_(code)
        state["evidence"] = torch.zeros_like(param)
        state["prev_code"] = code.clone()
        state["ever"] = torch.zeros_like(param)
        state["flips"] = torch.zeros((), dtype=torch.float32, device=param.device)
        state["reversals"] = torch.zeros((), dtype=torch.float32, device=param.device)
        state["tau"] = (grad.abs().mean().clamp_min(1e-12) * tau_scale).reshape(())

    def take_stats(self) -> dict[str, int]:
        """This step's flips/reversals (one host read each), then reset the counters."""
        if self._step_flips is None or self._step_reversals is None:
            return {"flips": 0, "reversals": 0}
        flips, reversals = int(self._step_flips.item()), int(self._step_reversals.item())
        self._step_flips.zero_()
        self._step_reversals.zero_()
        return {"flips": flips, "reversals": reversals}

    def stats(self) -> dict[str, Any]:
        """Cumulative flips/reversals, ever-flipped count, numel, and current scale values."""
        flips = reversals = ever = 0.0
        numel = 0
        scales: list[float] = []
        for group in self.param_groups:
            if group.get("flip_scale", False):
                scales.extend(float(p.detach()) for p in group["params"])
            if not group.get("flip", False):
                continue
            for param in group["params"]:
                numel += param.numel()
                state = self.state.get(param)
                if state and "flips" in state:
                    flips += float(state["flips"])
                    reversals += float(state["reversals"])
                    ever += float(state["ever"].sum())
        return {
            "flips": int(flips),
            "reversals": int(reversals),
            "ever": int(ever),
            "numel": numel,
            "scales": scales,
        }


def build_flip(model: nn.Module, config: Config) -> FlipOpt:
    """FlipOpt from the model's registered ternary shadows and scales."""
    train = config.train
    shadows: list[nn.Parameter] = []
    scales: list[nn.Parameter] = []
    seen: set[int] = set()
    for module in model.modules():
        for shadow, scale in getattr(module, "_code_slots", {}).values():
            if id(shadow) not in seen:
                shadows.append(shadow)
                seen.add(id(shadow))
            if id(scale) not in seen:
                scales.append(scale)
                seen.add(id(scale))
    if not shadows:
        raise LoudError(
            "optimizer=flip found no ternarised weights",
            "use weight_qat=ternary_native, or optimizer=adamw",
        )
    decay, no_decay = decay_groups(model)
    groups: list[dict[str, Any]] = [
        {
            "params": shadows,
            "flip": True,
            "lr": 0.0,
            "weight_decay": 0.0,
            "flip_gamma": train.flip_gamma,
            "flip_tau": train.flip_tau,
            "flip_budget": train.flip_budget,
            "flip_cautious": train.flip_cautious,
        },
        {"params": scales, "flip_scale": True, "weight_decay": 0.0},
    ]
    other_decay = [p for p in decay if id(p) not in seen]
    other_no_decay = [p for p in no_decay if id(p) not in seen]
    if other_decay:
        groups.append({"params": other_decay, "weight_decay": WEIGHT_DECAY})
    if other_no_decay:
        groups.append({"params": other_no_decay, "weight_decay": 0.0})
    return FlipOpt(groups, lr=train.lr, betas=ADAMW_BETAS)

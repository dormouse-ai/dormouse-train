"""FlipOpt: a ternary code is a discrete state, and its update is a flip.

THE PROBLEM WITH ADAMW HERE. Every weight the forward reads is one of
`{-1, 0, +1}`; AdamW updates an fp32 shadow that the forward rounds. Most of its
steps produce sub-threshold deltas that rounding discards, and one flip changes the
function more than a thousand such steps. The continuous rule has no notion of that.

THE RULE, per ternary element:

    e_t = gamma * e_{t-1} + (1 - gamma) * g_t      signed evidence, not a square
    flip when |e_t| > tau and sign(e_t) != code_t
    code_t+1 = sign(e_t)                            one discrete move

`e` is a signed, decayed gradient: direction is what decides a flip, so a squared
second moment (Adam's `v`) would answer the wrong question. `tau` is the flip
threshold, the analogue of a learning rate. It is set once, per tensor, to
`train.flip_tau * mean|g_0|`: the first step's gradient gives every tensor its own
units, so one dimensionless config value serves a 64x768 projection and a 768x256
factor. The scale stays continuous and is updated by AdamW exactly as before.

THE SHADOW IS ONLY A CARRIER. The model reads codes computed from an fp32 shadow.
After the first step this optimizer writes the code itself into the shadow
(`shadow = code`), which makes `round(shadow / mean|shadow|)` return the same code
for any positive carrier magnitude. The forward, the low-bit kernels and the
checkpoint therefore see the same tensor layout they always did, while the state
that changes is the discrete code.

THE SCALE SPLITS MAGNITUDE FROM DIRECTION. A flip changes which way a weight
points; the per-tensor scale changes how large that direction is. AdamW entangles
the two in one continuous parameter. Here the scale is an ordinary AdamW parameter,
and the flip count is the only thing that changes the codes.

FREEZING AND THRASHING. A threshold that is too high stops every flip and the
model stops learning direction; one that is too low flips weights back and forth.
The optimizer reports per-step flips and reversals, the fraction of weights that
ever flipped, and the scale values, so both failure modes are visible in the
journal instead of inferred from the loss. `flip_budget > 0` caps flips per tensor
per step: only the `k` elements with the largest `|e|` among the candidates move.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from dormouse_core.errors import LoudError
from torch import nn
from torch.optim import Optimizer

from ..config import Config
from .adana import decay_groups
from .muon import ADAMW_BETAS, WEIGHT_DECAY

__all__ = ["FlipOpt", "build_flip"]


class FlipOpt(Optimizer):
    """AdamW on scales and every non-ternary parameter, flips on ternary codes.

    `param_groups` carry `flip=True` for the shadow matrices, `flip_scale=True` for
    the per-tensor scales, and ordinary AdamW options for everything else. A flip
    group reads `flip_gamma`, `flip_tau`, `flip_budget` and `flip_cautious`; its
    `lr` is ignored because a flip has no step size.
    """

    def __init__(
        self,
        param_groups: list[dict[str, Any]],
        *,
        lr: float = 1e-4,
        betas: tuple[float, float] = ADAMW_BETAS,
        eps: float = 1e-8,
    ) -> None:
        """Bind the groups; every continuous group updates exactly as AdamW."""
        super().__init__(
            param_groups,
            {"lr": lr, "betas": betas, "eps": eps, "weight_decay": 0.0},
        )
        #: Per-step counters live on the device so a step does not sync per tensor;
        #: `take_stats` reads both once. `None` until the first flip group runs.
        self._step_flips: torch.Tensor | None = None
        self._step_reversals: torch.Tensor | None = None

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        """Run one optimizer step: AdamW on continuous groups, flips on codes."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            if group.get("flip", False):
                self._flip_group(group)
            else:
                self._adamw_group(group)
        return loss

    def _adamw_group(self, group: dict[str, Any]) -> None:
        """The ordinary AdamW update, one parameter at a time, in fp32."""
        beta1, beta2 = group["betas"]
        lr = group["lr"]
        eps = group["eps"]
        decay = group["weight_decay"]
        for parameter in group["params"]:
            grad = parameter.grad
            if grad is None:
                continue
            state = self.state[parameter]
            if "exp_avg" not in state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(parameter)
                state["exp_avg_sq"] = torch.zeros_like(parameter)
            state["step"] += 1
            exp_avg = state["exp_avg"]
            exp_avg_sq = state["exp_avg_sq"]
            if decay:
                parameter.mul_(1.0 - lr * decay)
            exp_avg.lerp_(grad, 1.0 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
            bias1 = 1.0 - beta1 ** state["step"]
            bias2 = 1.0 - beta2 ** state["step"]
            denom = (exp_avg_sq.sqrt() / math.sqrt(bias2)).add_(eps)
            parameter.addcdiv_(exp_avg, denom, value=-lr / bias1)

    def _flip_group(self, group: dict[str, Any]) -> None:
        """Accumulate signed evidence and flip the codes whose direction it contradicts."""
        gamma = float(group.get("flip_gamma", 0.9))
        tau_scale = float(group.get("flip_tau", 1.0))
        budget = int(group.get("flip_budget", 0))
        cautious = bool(group.get("flip_cautious", False))
        for parameter in group["params"]:
            grad = parameter.grad
            if grad is None:
                continue
            state = self.state[parameter]
            if "evidence" not in state:
                self._init_code(parameter, state, grad, tau_scale)
            evidence = state["evidence"]
            #: The cautious gate reads the evidence from before this step: a fast
            #: gradient that disagrees with the slow direction is a turn, not a flip.
            agrees = grad.sign() == evidence.sign()
            evidence.mul_(gamma).add_(grad, alpha=1.0 - gamma)
            code = parameter
            tau = state["tau"]
            candidate = (evidence.abs() > tau) & (evidence.sign() != code)
            if cautious:
                candidate &= agrees
            if budget > 0:
                candidate = self._budget(candidate, evidence, budget)
            new = evidence.sign()
            old = code[candidate]
            previous = state["prev_code"][candidate]
            reversals = (new[candidate] == previous).sum()
            count = candidate.sum()
            #: `prev_code` keeps the code from before the most recent flip, so a return
            #: to it is a reversal: 0 -> +1 -> 0 or +1 -> -1 -> +1.
            parameter[candidate] = new[candidate]
            state["prev_code"][candidate] = old
            state["ever"][candidate] = 1.0
            state["flips"].add_(count.to(state["flips"].dtype))
            state["reversals"].add_(reversals.to(state["reversals"].dtype))
            flips = self._step_flips
            reversals_counter = self._step_reversals
            if flips is None or reversals_counter is None:
                flips = torch.zeros((), dtype=torch.int64, device=parameter.device)
                reversals_counter = torch.zeros((), dtype=torch.int64, device=parameter.device)
                self._step_flips = flips
                self._step_reversals = reversals_counter
            flips.add_(count)
            reversals_counter.add_(reversals)

    @staticmethod
    def _budget(candidate: torch.Tensor, evidence: torch.Tensor, budget: int) -> torch.Tensor:
        """Keep only the `budget` candidates with the largest `|e|`."""
        score = torch.where(candidate, evidence.abs(), torch.full_like(evidence, -1.0))
        keep = min(budget, score.numel())
        indices = torch.topk(score.reshape(-1), keep).indices
        chosen = torch.zeros_like(candidate).reshape(-1)
        chosen[indices] = True
        return chosen.reshape_as(candidate) & candidate

    def _init_code(
        self, parameter: torch.Tensor, state: dict[str, Any], grad: torch.Tensor, tau_scale: float
    ) -> None:
        """Write the first code into the shadow and start the evidence at zero."""
        from ..model import quant

        code = quant.ternary_codes(parameter)
        parameter.copy_(code)
        state["evidence"] = torch.zeros_like(parameter)
        state["prev_code"] = code.clone()
        state["ever"] = torch.zeros_like(parameter)
        state["flips"] = torch.zeros((), dtype=torch.float32, device=parameter.device)
        state["reversals"] = torch.zeros((), dtype=torch.float32, device=parameter.device)
        state["tau"] = (grad.abs().mean().clamp_min(1e-12) * tau_scale).reshape(())

    def take_stats(self) -> dict[str, int]:
        """Return this step's flips and reversals, then reset the counters."""
        counter = self._step_flips
        reversals_counter = self._step_reversals
        if counter is None or reversals_counter is None:
            return {"flips": 0, "reversals": 0}
        flips = int(counter.item())
        reversals = int(reversals_counter.item())
        counter.zero_()
        reversals_counter.zero_()
        return {"flips": flips, "reversals": reversals}

    def stats(self) -> dict[str, Any]:
        """Return the cumulative flip record and the current scale values."""
        flips = 0.0
        reversals = 0.0
        ever = 0.0
        numel = 0
        scales: list[float] = []
        for group in self.param_groups:
            if group.get("flip_scale", False):
                scales.extend(float(parameter.detach()) for parameter in group["params"])
            if not group.get("flip", False):
                continue
            for parameter in group["params"]:
                numel += parameter.numel()
                state = self.state.get(parameter)
                if not state or "flips" not in state:
                    continue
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
    """Build FlipOpt from the model's registered ternary shadows and scales."""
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
            "the flip rule updates codes; a dense model has none. Use weight_qat="
            "ternary_native, or use optimizer=adamw",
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
    other_decay = [parameter for parameter in decay if id(parameter) not in seen]
    other_no_decay = [parameter for parameter in no_decay if id(parameter) not in seen]
    if other_decay:
        groups.append({"params": other_decay, "weight_decay": WEIGHT_DECAY})
    if other_no_decay:
        groups.append({"params": other_no_decay, "weight_decay": 0.0})
    return FlipOpt(groups, lr=train.lr, betas=ADAMW_BETAS)

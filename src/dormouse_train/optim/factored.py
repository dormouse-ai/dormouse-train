"""AdamW8Bit with a factored (Adafactor-style) second moment for 2-D matrices.

The per-element `v` is the second of the two int8 moments AdamW8Bit stores:
2 bytes per parameter before scales. For a large matrix `W (r, c)` the
second moment is well approximated by its row and column means (Adafactor,
Shazeer & Stern 2018): keep `v_row (r, 1)` and `v_col (1, c)` in fp32 and
read `v_ij ~= v_row_i * v_col_j / mean(v_row)`. That state is
`4 * (r + c)` bytes against `r * c` for the int8 codes -- `4 * (1/c + 1/r)`
bytes per parameter, about 0.007 B/p for a 768 x 3168 matrix.

STATE RULE (which parameters factor). A parameter factors iff its group marks
`\"factored\"` (the builder marks the decay partition: attention/FFN matrices)
and it is 2-D with both dimensions >= 64 and >= 16384 elements. Everything
else -- 1-D gains and biases, 0-D scales, small matrices, and the token
table the builder leaves in the no-decay group -- keeps the per-element
int8 `v`, because a factored second moment couples rows an embedding lookup
never shares, and a 64-wide axis has too few entries per factor to average.

FIRST MOMENT. Kept by default as the same block int8 `m` AdamW8Bit stores, so
the only approximation against the resident arm is `v`. `first_moment=False`
drops it (pure Adafactor shape: the update numerator is the gradient itself,
no bias correction), which is the ~0.05 B/p state column.

This is a per-parameter loop arm written for correctness, not a fused
kernel: it is not CUDA-graph capturable and its launch count is the loop
arm's. `state_dict` keys differ from `AdamW8Bit`'s where a parameter
factors (`v_row`/`v_col` instead of `v`/`v_scale`); a resume must load into
the same class. Within the class, round-trips are exact.

Reference-harness role: the new engine's single optimizer path is the
GaLore/TernaryMaster stack (`galore.py`, `ternarymaster.py`). This module
and the resident `AdamW8Bit` stay outside the engine as the external
parity references the gates measure against; nothing in the engine
imports them as a fallback.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer

from ..config import Config
from .eightbit import BLOCK_SIZE, dequantize, quantize, stochastic_round_bf16_
from .muon import BETAS, WEIGHT_DECAY

__all__ = [
    "FACTOR_MIN_DIM",
    "FACTOR_MIN_NUMEL",
    "AdamW8BitFactored",
    "build_factored",
]

#: Smallest axis a factored second moment may average over.
FACTOR_MIN_DIM = 64

#: Smallest tensor (elements) worth factoring; below it the factors are a
#: noticeable fraction of the codes they replace.
FACTOR_MIN_NUMEL = 1 << 14

#: State keys that are moments, per layout; used by `load_state_dict`'s recast.
_LAYOUT = (
    ("m", torch.int8),
    ("v", torch.int8),
    ("m_scale", torch.float32),
    ("v_scale", torch.float32),
    ("v_row", torch.float32),
    ("v_col", torch.float32),
)


def _factors(param: nn.Parameter, group: dict[str, Any]) -> bool:
    """Whether this parameter takes the factored second moment (the state rule)."""
    if not group.get("factored", True):
        return False
    return (
        param.dim() == 2
        and min(param.shape) >= FACTOR_MIN_DIM
        and param.numel() >= FACTOR_MIN_NUMEL
    )


class AdamW8BitFactored(Optimizer):
    """AdamW8Bit whose eligible 2-D second moments are row/column factored.

    Everything else -- the int8 first moment (when kept), decoupled decay,
    the bf16 stochastic-rounding write-back, the block quantisation -- is
    `AdamW8Bit`'s loop arm verbatim, so a run with no eligible parameter is
    bit-identical to it.
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        betas: tuple[float, float] = BETAS,
        eps: float = 1e-8,
        weight_decay: float = WEIGHT_DECAY,
        block_size: int = BLOCK_SIZE,
        first_moment: bool = True,
    ) -> None:
        """Bind the AdamW numbers; `first_moment=False` selects the pure factored shape."""
        if lr < 0.0:
            raise ValueError(f"lr={lr} is negative")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"betas={betas} must both be in [0, 1)")
        if block_size < 1:
            raise ValueError(f"block_size={block_size} is not a positive block")
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "block_size": block_size,
            "factored": True,
        }
        super().__init__(params, defaults)
        self.first_moment = first_moment

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore moments, recasting codes/scales the base loader widened."""
        super().load_state_dict(state_dict)
        for state in self.state.values():
            for key, dtype in _LAYOUT:
                value = state.get(key)
                if torch.is_tensor(value) and value.dtype != dtype:
                    state[key] = value.to(dtype)

    def _init_state(
        self, state: dict[str, Any], param: nn.Parameter, block: int, factored: bool
    ) -> None:
        """Allocate one parameter's moments at power-on, block-padded int8 codes."""
        size = param.numel()
        padded = size + (-size) % block
        blocks = (size + block - 1) // block
        state["step"] = 0
        if self.first_moment:
            state["m"] = torch.zeros(padded, dtype=torch.int8, device=param.device)
            state["m_scale"] = torch.zeros(blocks, dtype=torch.float32, device=param.device)
        if factored:
            rows, cols = param.shape
            state["v_row"] = torch.zeros((rows, 1), dtype=torch.float32, device=param.device)
            state["v_col"] = torch.zeros((1, cols), dtype=torch.float32, device=param.device)
        else:
            state["v"] = torch.zeros(padded, dtype=torch.int8, device=param.device)
            state["v_scale"] = torch.zeros(blocks, dtype=torch.float32, device=param.device)

    @torch.no_grad()
    def step(  # type: ignore[override]
        self, closure: Callable[[], torch.Tensor] | None = None
    ) -> torch.Tensor | None:
        """Apply one AdamW step; factored parameters read `v` from their factors."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            decay = float(group["weight_decay"])
            block = int(group["block_size"])
            for param in group["params"]:
                if param.grad is None:
                    continue
                grad = param.grad
                if grad.is_sparse:
                    raise RuntimeError("AdamW8BitFactored does not support sparse gradients")
                factored = _factors(param, group)
                state = self.state[param]
                if not state:
                    self._init_state(state, param, block, factored)
                elif factored and "v_row" not in state:
                    raise RuntimeError(
                        "state layout does not match this parameter's factored rule; "
                        "resume into the same optimizer class and grouping"
                    )
                size = param.numel()
                state["step"] = int(state["step"]) + 1
                k = int(state["step"])
                grad32 = grad.to(torch.float32)
                if self.first_moment:
                    m = dequantize(state["m"], state["m_scale"], block)[:size].reshape_as(param)
                    m.mul_(beta1).add_(grad32, alpha=1.0 - beta1)
                    numerator = m
                else:
                    numerator = grad32.reshape_as(param)
                if factored:
                    squared = grad32.reshape_as(param).square()
                    state["v_row"].mul_(beta2).add_(
                        squared.mean(dim=1, keepdim=True), alpha=1.0 - beta2
                    )
                    state["v_col"].mul_(beta2).add_(
                        squared.mean(dim=0, keepdim=True), alpha=1.0 - beta2
                    )
                    mean_row = state["v_row"].mean().clamp_min(torch.finfo(torch.float32).tiny)
                    v_hat = state["v_row"] * state["v_col"] / mean_row
                    denom = (v_hat.sqrt() / (1.0 - beta2**k) ** 0.5).add_(eps)
                else:
                    v = dequantize(state["v"], state["v_scale"], block)[:size].reshape_as(param)
                    v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                    denom = (v.sqrt() / (1.0 - beta2**k) ** 0.5).add_(eps)
                    state["v"], state["v_scale"] = quantize(v, block)
                rate = -lr / (1.0 - beta1**k) if self.first_moment else -lr
                if param.dtype == torch.bfloat16:
                    new = param.detach().float()
                    if decay:
                        new.mul_(1.0 - lr * decay)
                    new.addcdiv_(numerator, denom, value=rate)
                    stochastic_round_bf16_(param, new)
                else:
                    if decay:
                        param.mul_(1.0 - lr * decay)
                    param.addcdiv_(numerator, denom, value=rate)
                if self.first_moment:
                    state["m"], state["m_scale"] = quantize(numerator, block)
        return loss

    def factored_params(self) -> list[nn.Parameter]:
        """The parameters currently taking the factored second moment."""
        out: list[nn.Parameter] = []
        for group in self.param_groups:
            for param in group["params"]:
                if _factors(param, group):
                    out.append(param)
        return out


def build_factored(model: nn.Module, config: Config, *, first_moment: bool = True) -> Optimizer:
    """Build factored-v AdamW8Bit on the same decay partition `build_8bit` uses.

    The decay group (attention/FFN matrices) is marked `factored`; the
    no-decay group (token table, norms, biases) is not, which is the
    embedding/small-tensor exclusion in the state rule. Frozen parameters
    never enter either group (`decay_groups` already skips them).
    """
    from .adana import decay_groups
    from .muon import ADAMW_BETAS, WEIGHT_DECAY

    decay, no_decay = decay_groups(model)
    if not decay and not no_decay:
        raise ValueError(
            "the optimizer was handed a model with no trainable parameter: "
            "train.trainable selected a slice that matches nothing"
        )
    groups: list[dict[str, Any]] = [
        {"params": decay, "weight_decay": WEIGHT_DECAY, "factored": True},
        {"params": no_decay, "weight_decay": 0.0, "factored": False},
    ]
    return AdamW8BitFactored(
        groups, lr=config.train.lr, betas=ADAMW_BETAS, first_moment=first_moment
    )

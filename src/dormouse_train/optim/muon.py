"""Muon on matrices, AdamW on vectors and the token table.

The update, as implemented (Jordan 2024, arXiv:2409.16986 §3):

    m_t = mu*m_{t-1} + (1-mu)*g_t
    Q_t = polar(m_t)                    # 5th-order Newton-Schulz, 5 iterations
    R_t = ColRow(Q_t)                   # columns to unit norm, then rows
    W_t = W_{t-1}*(1 - lr*decay) - lr*sqrt(n)*R_t

POLAR is the orthogonal factor `U V^T` of the SVD, computed by Higham's quintic
`p(x) = x(15 - 10x^2 + 3x^4)/8` (Bernstein & Newhouse; Higham 1986). Its fixed point at
1 is superattracting, so five iterations cross from 0.1 to ~1e-9 when the spectrum is
inside the basin. A power iteration on the Gram (`spectral_bound`) places sigma_max inside
that basin first: the reference's Frobenius prescale puts sigma_max at 2 on square shapes,
where the quintic diverges.

COLROW makes every row unit-norm, so `norm(R_t)_F = sqrt(m)` for every shape and one learning
rate serves both a `[576, 576]` and a `[2304, 576]`. Without it the step magnitude is a
function of the spectrum, not the shape. It also lands on the reference's normalised RMS:
`RMS(R_t) = 1/sqrt(n)`. The reference's `max(1, m/n)^(1/2)` turns the raw polar factor's
`1/sqrt(max(m, n))` into that same `1/sqrt(n)`, so applying it on top of ColRow corrects
columns twice and makes a tall matrix `sqrt(m/n)` too hot. With the double count removed,
`sqrt(n)` is the remaining shape-general calibration: AdamW's first update is `sign(g)`
with RMS 1, so one `lr` then means one per-element step in both arms.

ROUTING: a 2-D matrix goes to Muon, except the token table (tied to the head here); a
1-D parameter goes to AdamW. Anything else is refused, not guessed: a table trained by
the wrong rule for 3000 steps is silent.
"""

from __future__ import annotations

from typing import Any, cast

import torch
from dormouse_core.errors import LoudError
from torch import nn
from torch.optim import Optimizer

from ..config import Config
from .adana import decay_groups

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

#: AdamW moments for this recipe; 0.95 is the LLM beta2, not torch's 0.999 default.
BETAS = (0.9, 0.95)

#: AdamW control for the ADana comparison; Table 2 of arXiv:2602.05298 uses beta2=0.999.
ADAMW_BETAS = (0.9, 0.999)

#: Decoupled weight decay for the AdamW arm; the recipe's 0.1.
WEIGHT_DECAY = 0.1

#: Muon momentum; the reference's 0.95.
MUON_MOMENTUM = 0.95

#: Newton-Schulz iterations. Five is the recipe's; fewer leave the quintic short.
NS_STEPS = 5

#: `p(x) = x(15 - 10x^2 + 3x^4)/8`, as `(a, b, c)` in `p(x) = ax + bx^3 + cx^5`.
NS_COEFFS = (1.875, -1.25, 0.375)

#: Power iterations used to place sigma_max inside the quintic's stable interval.
NS_POWER_ITERS = 3

#: Columns in the power block. Four max-norm rows span a clustered top spectrum that
#: one starting row can miss; the largest Ritz value is still a lower bound.
NS_BLOCK = 4

#: Floor under the spectral prescale: a zero gradient returns zero, not NaN.
NS_EPS = 1e-7

#: Floor inside the two ColRow divisions; never divide by a zero row.
COLROW_EPS = 1e-7


def spectral_bound(x: torch.Tensor, iters: int = NS_POWER_ITERS) -> torch.Tensor:
    """Return a lower bound on `sigma_max` from a block power iteration.

    The old single-vector chain started at the max-norm row and returned the
    Rayleigh quotient. A momentum whose top singular values are clustered can leave
    that start with a small top component: the bound came back at 4.75e-4 against a
    true 8.13e-4, the prescaled sigma_max was 1.71, and the quintic ran to NaN.

    Four max-norm rows, orthonormalised, make the block span more of the top
    subspace. The largest eigenvalue of the `4x4` Ritz Gram is a lower bound on
    `sigma_max^2` (Rayleigh-Ritz), so the returned value stays a lower estimate while
    tracking a clustered spectrum. No host sync and no SVD: the block is fixed and
    the small Gram is solved on device.
    """
    if x.ndim != 2:
        raise LoudError(
            f"spectral_bound takes a matrix, got shape {tuple(x.shape)}",
            "a 3-D optimizer state is a batch: run one matrix at a time",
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
    """Return the orthogonal factor of `x`, on the short side, in fp32."""
    if x.ndim != 2:
        raise LoudError(
            f"polar takes a matrix, got shape {tuple(x.shape)}",
            "run one matrix at a time",
        )
    work = x.to(torch.float32)
    bound = spectral_bound(work)
    work = work / bound.clamp_min(NS_EPS)
    transposed = work.shape[0] > work.shape[1]
    if transposed:
        work = work.transpose(-2, -1)
    a, b, c = NS_COEFFS
    for _ in range(steps):
        gram = work @ work.transpose(-2, -1)
        poly = c * (gram @ gram) + b * gram
        work = a * work + poly @ work
    return work.transpose(-2, -1) if transposed else work


def colrow(x: torch.Tensor, eps: float = COLROW_EPS) -> torch.Tensor:
    """Scale columns to unit norm, then rows — in place."""
    x.div_(x.norm(dim=0, keepdim=True) + eps)
    x.div_(x.norm(dim=1, keepdim=True) + eps)
    return x


def route(name: str, param: torch.Tensor) -> str:
    """Which update rule owns `name`, refusing a shape neither rule claims."""
    #: The token table is whatever the table is called: the dense `embed.weight`, a tied
    #: or separate `head.weight`, or the two factors of `FactoredEmbedding`
    #: (`embed.a`, `embed.b`), whose names have no `*.weight` suffix. Routing by shape
    #: alone sent both factors to Muon, which is the rule for a body matrix.
    if name.startswith(("embed.", "head.")) or name.endswith(("embed.weight", "head.weight")):
        return "adamw"
    if param.ndim == 2:
        return "muon"
    if param.ndim <= 1:
        return "adamw"
    raise LoudError(
        f"{name} has shape {tuple(param.shape)}, which neither arm claims",
        "Muon is 2-D matrices and AdamW is vectors and tables: say which rule this "
        "shape obeys instead of training it at the wrong scale",
    )


def _live(model: nn.Module) -> set[int]:
    """Ids of the parameters that may move.

    A frozen parameter must not own optimizer state: at twenty bytes per parameter the
    difference is whether a run fits, and the eight-bit and fused paths take explicit
    gradient lists that a `None` would break.
    """
    return {id(p) for p in model.parameters() if p.requires_grad}


def build_optimizer(model: nn.Module, config: Config, total_steps: int | None = None) -> Optimizer:
    """Build AdamW, 8-bit AdamW, ADana, or the Muon + AdamW pair, from `train.optimizer`."""
    train = config.train
    if train.optimizer == "adana":
        from .adana import build_adana

        horizon = total_steps
        if horizon is None:
            horizon = train.tokens // (train.batch * config.model.seq_len)
        return build_adana(model, config, horizon)
    if train.optimizer == "adamw":
        # The comparison is only about the update rule if both arms skip decay on the
        # same tensors: the token table, norm gains and biases.
        decay, no_decay = decay_groups(model)
        live = _live(model)
        decay = [p for p in decay if id(p) in live]
        no_decay = [p for p in no_decay if id(p) in live]
        #: The self-cost gates are architecture decisions, not weights: a logit has to
        #: travel from +3 to below zero inside one short run, so they get their own rate
        #: and no decay. Everything else stays on the task schedule.
        gate = [
            p
            for name, p in model.named_parameters()
            if name.startswith("selfcost.") and p.requires_grad
        ]
        gate_ids = {id(p) for p in gate}
        adamw_groups: list[dict[str, Any]] = [
            {
                "params": [p for p in decay if id(p) not in gate_ids],
                "weight_decay": WEIGHT_DECAY,
            },
            {
                "params": [p for p in no_decay if id(p) not in gate_ids],
                "weight_decay": 0.0,
            },
        ]
        if gate:
            adamw_groups.append(
                {
                    "params": gate,
                    "weight_decay": 0.0,
                    "lr": train.gate_lr,
                    "peak_lr": train.gate_lr,
                }
            )
        return torch.optim.AdamW(
            adamw_groups,
            lr=train.lr,
            betas=ADAMW_BETAS,
        )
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
    live = _live(model)
    for name, param in model.named_parameters():
        #: A frozen matrix must not land in either pair: the muon arm would give it an
        #: update rule and the invariant "the optimizer owns no frozen parameter" would
        #: hold only on the adamw arm, which is the arm the test happened to run.
        if id(param) not in live:
            continue
        (muon_params if route(name, param) == "muon" else adamw_params).append(param)
    if not muon_params:
        raise LoudError(
            "no parameter routed to Muon",
            "a stack of matrices must have at least one 2-D non-table weight",
        )
    # Both arms take the same decay partition: the token table, norm gains and biases
    # are excluded there. The Muon arm used to decay nothing while its AdamW arm
    # decayed the table, so the A/B differed in two things, not one.
    live = _live(model)
    decay, _ = decay_groups(model)
    decay = [p for p in decay if id(p) in live]
    decay_ids = {id(param) for param in decay}
    groups: list[dict[str, Any]] = []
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
    """Momentum, the polar factor, ColRow, and one step of `lr*sqrt(n)` on matrices.

    Two arms share one `Optimizer` so the trainer keeps one `param_groups` list, one
    `state_dict` and one `step()`. A group with `use_muon=True` runs the Muon update;
    every other group runs AdamW. `peak_lr` is the schedule's base rate for the group,
    so a `[lr_muon, lr_adamw]` pair survives the per-step schedule write.
    """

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
        """Bind the numbers every group inherits unless it sets its own."""
        if not 0.0 <= momentum < 1.0:
            raise LoudError(
                f"muon momentum={momentum} is not in [0, 1)",
                "0.95 is the reference's; 1.0 never forgets the first gradient",
            )
        if steps < 1:
            raise LoudError(
                f"muon ns steps={steps} runs no iteration",
                "5 is the recipe's, and the parity test prices fewer",
            )
        if not 0.0 < betas[0] < 1.0 or not 0.0 < betas[1] < 1.0:
            raise LoudError(
                f"adamw betas={betas} must both be in (0, 1)",
                "the recipe uses (0.9, 0.95)",
            )
        defaults = {
            "lr": 0.0,
            "peak_lr": 0.0,
            "momentum": momentum,
            "betas": betas,
            "weight_decay": weight_decay,
            "eps": eps,
            "steps": steps,
            "use_muon": False,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        """Advance every parameter that carries a gradient."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            if group["use_muon"]:
                self._muon_step(group)
            else:
                self._adamw_step(group)
        return loss

    def _muon_step(self, group: dict[str, Any]) -> None:
        """The polar direction for one group of matrices, scaled by `sqrt(fan-in)`."""
        lr = group["lr"]
        mu = group["momentum"]
        decay = group["weight_decay"]
        steps = group["steps"]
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
            direction = colrow(polar(buffer, steps=steps))
            # ColRow already gives the reference's normalised RMS 1/sqrt(n), so
            # max(1, m/n)**0.5 would correct a tall matrix a second time. sqrt(n)
            # is what is left to match AdamW's first step, whose RMS is 1.
            scale = param.shape[1] ** 0.5
            if decay:
                param.mul_(1.0 - lr * decay)
            param.add_(direction, alpha=-lr * scale)

    def _adamw_step(self, group: dict[str, Any]) -> None:
        """Torch's decoupled AdamW for one group of vectors and tables."""
        lr = group["lr"]
        beta1, beta2 = group["betas"]
        decay = group["weight_decay"]
        eps = group["eps"]
        for param in group["params"]:
            if param.grad is None:
                continue
            state = self.state[param]
            if not state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(param)
                state["exp_avg_sq"] = torch.zeros_like(param)
            exp_avg = state["exp_avg"]
            exp_avg_sq = state["exp_avg_sq"]
            state["step"] += 1
            grad = param.grad
            exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
            correction1 = 1.0 - beta1 ** state["step"]
            correction2 = 1.0 - beta2 ** state["step"]
            denom = exp_avg_sq.sqrt().div_(correction2**0.5).add_(eps)
            if decay:
                param.mul_(1.0 - lr * decay)
            param.addcdiv_(exp_avg, denom, value=-lr / correction1)

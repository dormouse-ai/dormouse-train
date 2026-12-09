"""Multi-token prediction: a shared head by default, separate heads as the fallback.

At position `t` the ordinary loss scores `y[t]` (the token at `t+1`). With
`mtp_tokens = K` the same hidden state is also scored against `y[t+1] .. y[t+K]`,
which are the tokens at `t+2 .. t+1+K`.

`mtp_mode = "shared"` applies the one tied head to every horizon, so the head GEMM
is paid once per chunk and the only extra work is one `[rows, K+1]` gather and the
backward through the shared logits. The measured result of that design is a loss
in next-token BPB, not a gain; `mtp_mode = "separate"` is the prescribed fallback,
with one untied full-vocabulary head per horizon and decaying weights
`1, 1/2, 1/4, ...`, normalised to sum to one.

THE TARGET STREAM IS FLAT BUT THE WINDOW IS NOT. `y` is the flattened window
`[batch, seq]` in the same order as the hidden rows, and a shift is only valid
inside one document. Row `i = b*seq + j` may read target `i+k` only while
`j+k < seq`; otherwise it would read the next document's first token. Invalid
rows carry weight zero, so they neither enter the mean nor the gradient.

Each horizon is a mean over its own supervised targets and the total is
`sum(w_k * CE_k) / sum(w_k)`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch
from dormouse_core.errors import LoudError
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..config import ModelConfig
from .loss import LOSS_CHUNK

__all__ = ["MtpSpec", "build_mtp", "chunked_mtp_loss"]


@dataclass(frozen=True)
class MtpSpec:
    """The built mechanism: extra horizons, their weights, and the head layout."""

    tokens: int
    #: `weights[k]` belongs to the target `k` steps beyond the ordinary one, so the
    #: main next-token term is `weights[0]`.
    weights: tuple[float, ...]
    mode: str = "shared"

    @property
    def normalized(self) -> tuple[float, ...]:
        """The weights as they enter the loss, summing to one."""
        total = sum(self.weights)
        return tuple(weight / total for weight in self.weights)


def build_mtp(config: ModelConfig) -> MtpSpec:
    """Build the mechanism or refuse the combination; never return an ignored flag."""
    conflict = config.mtp_conflict()
    if conflict is not None:
        raise LoudError(
            conflict,
            "set mtp_tokens = 0, or drop the mechanism the message names",
        )
    tokens = int(config.mtp_tokens)
    if tokens == 0:
        weights: tuple[float, ...] = (1.0,)
    elif config.mtp_mode == "separate":
        #: The prescribed fallback schedule. It is fixed before the run, not fitted
        #: after a result, and the main next-token head keeps over half the weight.
        weights = tuple(0.5**index for index in range(tokens + 1))
    else:
        #: A shared head sends the same logits to every horizon; equal weights are
        #: what "only the loss changes" means. A future arm may damp a horizon, but
        #: the first measurement did not.
        weights = (1.0,) * (tokens + 1)
    return MtpSpec(tokens=tokens, weights=weights, mode=config.mtp_mode)


def _mtp_chunk_sum(
    head: nn.Module,
    extra_heads: nn.ModuleList | None,
    hidden: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """One chunk's summed CE per horizon: one head pass shared, or one per head."""
    if extra_heads is None:
        log_probs = F.log_softmax(cast(torch.Tensor, head(hidden)), dim=-1)
        #: ONE gather over `[rows, horizons]` rather than one per horizon, so the
        #: backward scatters the whole horizon block into the logits in one kernel.
        picked = log_probs.gather(1, target)
        return -(picked * weights).sum(dim=0)
    sums: list[torch.Tensor] = []
    for index, module in enumerate([head, *extra_heads]):
        log_probs = F.log_softmax(cast(torch.Tensor, module(hidden)), dim=-1)
        picked = log_probs.gather(1, target[:, index : index + 1]).squeeze(1)
        sums.append(-(picked * weights[:, index]).sum())
    return torch.stack(sums)


def chunked_mtp_loss(
    head: nn.Module,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    seq_len: int,
    spec: MtpSpec,
    weights: torch.Tensor | None = None,
    chunk: int = LOSS_CHUNK,
    extra_heads: nn.ModuleList | None = None,
) -> tuple[torch.Tensor, list[float]]:
    """Normalised sum of every horizon's mean CE, plus each horizon's own mean.

    `hidden` is `[rows, d_model]` in the same row order as `targets [rows]`;
    `weights [rows]` is the SFT mask on the *target* stream and is re-indexed by
    every shift. `rows` must tile `seq_len`; that is what makes the document
    boundary computable without passing the batch shape.
    """
    rows = hidden.shape[0]
    if seq_len < 1 or rows % seq_len:
        raise LoudError(
            f"mtp needs rows to tile seq_len={seq_len}, got {rows} hidden rows",
            "score a whole window, or turn mtp_tokens off",
        )
    if targets.shape[0] != rows:
        raise LoudError(
            f"mtp got {targets.shape[0]} targets for {rows} hidden rows",
            "pass the flattened y of the same window",
        )
    if spec.mode == "separate" and spec.tokens and extra_heads is None:
        raise LoudError(
            "mtp_mode='separate' has no heads to score the extra horizons",
            "build the model through DormouseModel, which creates them",
        )
    horizons = spec.tokens + 1
    device = hidden.device
    raw = torch.tensor(spec.weights, dtype=torch.float32, device=device)
    sums = hidden.new_zeros(horizons, dtype=torch.float32)
    masses = torch.zeros(horizons, dtype=torch.float32, device=device)
    replay = torch.is_grad_enabled() and hidden.requires_grad
    for start in range(0, rows, chunk):
        stop = min(start + chunk, rows)
        index = torch.arange(start, stop, device=device)
        position = index % seq_len
        target_parts: list[torch.Tensor] = []
        weight_parts: list[torch.Tensor] = []
        for shift, raw_weight in enumerate(spec.weights):
            inside = position + shift < seq_len
            #: Invalid rows point at themselves and are zeroed below, so the gather
            #: is in bounds by construction rather than by a clamp to an arbitrary row.
            source = torch.where(inside, index + shift, index)
            target_parts.append(targets[source])
            if weights is None:
                part = inside.to(torch.float32)
            else:
                part = torch.where(inside, weights[source], torch.zeros_like(weights[source]))
            weight_parts.append(part * raw_weight if raw_weight != 1.0 else part)
        target = torch.stack(target_parts, dim=1)
        weight = torch.stack(weight_parts, dim=1)
        piece = hidden[start:stop]
        if replay:
            sums = sums + checkpoint(
                _mtp_chunk_sum,
                head,
                extra_heads,
                piece,
                target,
                weight,
                use_reentrant=False,
            )
        else:
            sums = sums + _mtp_chunk_sum(head, extra_heads, piece, target, weight)
        masses = masses + weight.sum(dim=0).detach()
    if bool((masses <= 0.0).any()):
        empty = [index for index, mass in enumerate(masses.tolist()) if mass <= 0.0]
        raise LoudError(
            f"mtp horizon(s) {empty} have no supervised target in this batch",
            "the SFT mask is shorter than the horizon; widen the turns, lower "
            "mtp_tokens, or score a batch that carries a longer assistant span",
        )
    means = sums / masses
    total = (means * raw).sum() / raw.sum()
    return total, [float(value) for value in means.detach()]

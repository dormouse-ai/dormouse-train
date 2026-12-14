"""Give every loop pass a different function of the same block weights.

A shared block is one map, and the optimal strategy for a repeated map is to reach its
fixed point: the pure form moved the state by 5e-6 on the third pass, and the residual
form kept a cosine of 0.99+ between passes. The missing input is the pass index. Three
signals supply it, each zero-initialised so pass 0 and every arm are the same function
at step 0:

* `embed` adds one learned vector per pass to the state before the window's blocks.
* `film` scales and shifts the pass's output: `(1 + gamma_k) * B(h) + beta_k`.
* `adapter` adds a rank-4 delta to the pass's output, `x + (x @ down_k) @ up_k`.

The three differ in cost (d, 2d and 8d numbers per pass) and in what they can express.
A finding that they all converge to the same function is a finding, not a wiring bug:
`report` prints the per-pass vectors the arm learned.
"""

from __future__ import annotations

from typing import Any

import torch
from dormouse_core.errors import LoudError
from torch import nn

from dormouse_train.model.block import INIT_STD

__all__ = ["PassSignals"]

#: Rank of the `adapter` arm; four keeps the per-pass cost at 8d numbers.
RANK = 4


class PassSignals(nn.Module):
    """Per-pass identity: a vector, a scale-and-shift, or a rank-4 delta for each pass."""

    MODES = ("off", "embed", "film", "adapter")

    def __init__(self, d_model: int, passes: int, mode: str, rank: int = RANK) -> None:
        """Build only the named arm; every arm starts as the exact identity."""
        super().__init__()
        if mode not in self.MODES:
            raise LoudError(
                f"pass signal mode={mode!r}",
                f"use one of: {', '.join(self.MODES)}",
            )
        if d_model < 1 or passes < 1:
            raise LoudError(
                f"PassSignals(d_model={d_model}, passes={passes})",
                "the signal reads the stream width and one slot per pass",
            )
        self.mode = mode
        self.passes = int(passes)
        self.d_model = int(d_model)
        self.rank = int(rank)
        #: Private generator: the adapter's non-zero factor must not consume the global
        #: seed, or every arm would build its block weights from a different draw and
        #: the step-0 parity check would compare two models, not two signals.
        generator = torch.Generator().manual_seed(0)
        if mode == "embed":
            self.index = nn.Parameter(torch.zeros(passes, d_model))
        elif mode == "film":
            #: gamma and beta are vectors per pass; the hypothesis is that a different
            #: scale and offset is enough to make the same block useful twice.
            self.gamma = nn.Parameter(torch.zeros(passes, d_model))
            self.beta = nn.Parameter(torch.zeros(passes, d_model))
        elif mode == "adapter":
            #: `up` is zero, so the delta is zero at step 0; `down` is a fixed small draw
            #: so `up` receives a gradient. Standard LoRA initialisation, per pass.
            self.down = nn.Parameter(
                torch.randn(passes, d_model, rank, generator=generator) * INIT_STD
            )
            self.up = nn.Parameter(torch.zeros(passes, rank, d_model))

    def _check(self, pass_index: int) -> int:
        """Refuse an index the module was not built for, naming the eval extension."""
        if not 0 <= pass_index < self.passes:
            raise LoudError(
                f"pass signal index={pass_index} outside {self.passes} trained passes",
                "call `extend` before scoring more passes than the run trained",
            )
        return pass_index

    def add_index(self, h: torch.Tensor, pass_index: int) -> torch.Tensor:
        """Add the pass's vector before the block; identity for the other two arms."""
        if self.mode != "embed":
            return h
        index = self._check(pass_index)
        return h + self.index[index].to(h.dtype)

    def after(self, x: torch.Tensor, pass_index: int) -> torch.Tensor:
        """The pass's scale-and-shift or rank-4 delta; identity for `embed`."""
        index = self._check(pass_index)
        if self.mode == "film":
            gamma = self.gamma[index].to(x.dtype)
            return (1.0 + gamma) * x + self.beta[index].to(x.dtype)
        if self.mode == "adapter":
            low = torch.matmul(x, self.down[index].to(x.dtype))
            return x + torch.matmul(low, self.up[index].to(x.dtype))
        return x

    def extend(self, passes: int) -> None:
        """Repeat the last trained signal for passes past the budget (inference only).

        A pass curve that must reach 16 from an 8-pass run has no trained signal for the
        extra slots. Repeating the last one is the same rule `loop_omega` and the gate
        follow, and it is exact for the first eight passes.
        """
        if passes <= self.passes:
            return
        need = passes - self.passes
        with torch.no_grad():
            for name in ("index", "gamma", "beta", "down", "up"):
                value = getattr(self, name, None)
                if value is None:
                    continue
                last = value.detach()[-1:]
                extra = last.repeat((need,) + (1,) * (value.dim() - 1))
                setattr(self, name, nn.Parameter(torch.cat([value.detach(), extra])))
        self.passes = int(passes)

    def report(self) -> dict[str, Any]:
        """The learned per-pass numbers, so "the model ignored it" is visible."""
        if self.mode == "embed":
            index = self.index.detach().float()
            norms = index.norm(dim=-1)
            unit = index / norms.clamp_min(1e-12).unsqueeze(-1)
            cosine = unit @ unit.T
            off = cosine[~torch.eye(len(index), dtype=torch.bool)]
            return {
                "mode": self.mode,
                "index_norm": [round(float(value), 6) for value in norms],
                "index_pair_cosine_min": round(float(off.min()), 6),
                "index_pair_cosine_max": round(float(off.max()), 6),
            }
        if self.mode == "film":
            gamma = self.gamma.detach().float()
            beta = self.beta.detach().float()
            gamma_mean = gamma.mean(dim=-1)
            beta_mean = beta.mean(dim=-1)
            #: Mean L2 distance between the per-pass vectors. Zero means every pass
            #: learned the same gamma (or beta), which is the collapsed-signal finding.
            eye = torch.eye(len(gamma), dtype=torch.bool)
            gamma_distance = (gamma[:, None] - gamma[None, :]).norm(dim=-1)[~eye]
            beta_distance = (beta[:, None] - beta[None, :]).norm(dim=-1)[~eye]
            return {
                "mode": self.mode,
                "gamma_mean": [round(float(value), 6) for value in gamma_mean],
                "beta_mean": [round(float(value), 6) for value in beta_mean],
                "gamma_norm": [round(float(value), 6) for value in gamma.norm(dim=-1)],
                "beta_norm": [round(float(value), 6) for value in beta.norm(dim=-1)],
                "gamma_pair_distance": round(float(gamma_distance.mean()), 8),
                "beta_pair_distance": round(float(beta_distance.mean()), 8),
                #: Zero here means every pass learned the same mean scale, which is the
                #: "mechanism collapsed to a global scale" finding.
                "gamma_spread": round(float(gamma_mean.std(unbiased=False)), 8),
                "beta_spread": round(float(beta_mean.std(unbiased=False)), 8),
            }
        if self.mode == "adapter":
            return {
                "mode": self.mode,
                "down_norm": [
                    round(float(value), 6) for value in self.down.detach().float().norm(dim=(1, 2))
                ],
                "up_norm": [
                    round(float(value), 6) for value in self.up.detach().float().norm(dim=(1, 2))
                ],
            }
        return {"mode": self.mode}

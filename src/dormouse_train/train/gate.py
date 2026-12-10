"""The base-forgetting gate: a run aborts before its language is gone.

The measured failure: fine-tuning the 138M base at lr 5e-5 with the tied table trainable
moved held-out loss 2.385 -> 22.547 in 60 steps. Nothing in the loop noticed, because the
run only journaled the SFT loss it was optimising. This gate measures the pretraining
held-out split every `train.gate_every` steps and stops the run on three signals:

* loss above the starting baseline by more than 2% (2.385 -> 2.435 on the 138M base),
* one measurement more than 1.5x the previous one,
* the tied table's norm moving more than 1% relative to its starting value.

Each measurement is journaled as a `gate` event, so a run that survives leaves its trace
and a run that aborts leaves the number that stopped it.
"""

from __future__ import annotations

import torch
from dormouse_core.errors import LoudError
from dormouse_core.journal import Journal

from ..data.bin import TokenBin
from ..eval.bpb import heldout_loss
from ..model.model import DormouseModel

__all__ = ["GATE_JUMP", "GATE_NORM_TOLERANCE", "GATE_TOLERANCE", "BaseGate"]

#: Allowed rise over the starting base held-out loss. 2% of 2.385 is 0.0477.
GATE_TOLERANCE = 0.02

#: A single measurement this many times the last one is a spike, not drift.
GATE_JUMP = 1.5

#: The tied table is the head; a norm move this large means every output moved with it.
GATE_NORM_TOLERANCE = 0.01


def table_norm(model: DormouseModel) -> float:
    """L2 norm of the tied table, whether it is dense or factored, fp32 for the sum."""
    total = 0.0
    found = False
    for name, parameter in model.named_parameters():
        if name in ("embed.weight", "embed.a", "embed.b"):
            found = True
            total += float(parameter.detach().float().pow(2).sum().item())
    if not found:
        raise LoudError(
            "the gate found no tied table on this model",
            "the slice check expects `embed.weight` or `embed.a`/`embed.b`; a model "
            "without one has no head for the gate to watch",
        )
    return float(total**0.5)


class BaseGate:
    """Measure the base held-out loss and abort when the run forgets it."""

    def __init__(
        self,
        model: DormouseModel,
        tokens: TokenBin,
        *,
        batches: int,
        batch: int,
        seq_len: int,
        seed: int,
        device: torch.device | str = "cpu",
        tolerance: float = GATE_TOLERANCE,
        jump: float = GATE_JUMP,
        norm_tolerance: float = GATE_NORM_TOLERANCE,
    ) -> None:
        self.model = model
        self.tokens = tokens
        self.batches = batches
        self.batch = batch
        self.seq_len = seq_len
        self.seed = seed
        self.device = device
        self.tolerance = float(tolerance)
        self.jump = float(jump)
        self.norm_tolerance = float(norm_tolerance)
        #: The pretrained model's own number; every later measurement is judged by it.
        self.base_loss: float | None = None
        self.base_norm: float | None = None
        self.previous: float | None = None

    def measure(self) -> float:
        """The pretraining held-out loss at the current weights."""
        return heldout_loss(
            self.model,
            self.tokens,
            batches=self.batches,
            batch=self.batch,
            seq_len=self.seq_len,
            seed=self.seed,
            device=self.device,
        )

    def start(self, journal: Journal | None = None, *, step: int = 0) -> float:
        """Record the starting loss and table norm; return the baseline loss."""
        self.base_loss = self.measure()
        self.base_norm = table_norm(self.model)
        self.previous = self.base_loss
        if journal is not None:
            journal.write(
                "gate_base",
                step=step,
                loss=round(self.base_loss, 6),
                table_norm=round(self.base_norm, 6),
                tolerance=self.tolerance,
                jump=self.jump,
                norm_tolerance=self.norm_tolerance,
                limit=round(self.base_loss * (1.0 + self.tolerance), 6),
            )
        return self.base_loss

    def check(self, step: int, journal: Journal) -> float:
        """Measure and journal; raise `LoudError` when any of the three rules fires."""
        if self.base_loss is None or self.base_norm is None or self.previous is None:
            raise LoudError(
                "the gate was asked to check before `start` set a baseline",
                "call start() on the pretrained weights before the first step",
            )
        loss = self.measure()
        norm = table_norm(self.model)
        previous = self.previous
        limit = self.base_loss * (1.0 + self.tolerance)
        ratio = loss / self.base_loss
        change = loss / previous if previous else 1.0
        norm_change = abs(norm - self.base_norm) / self.base_norm if self.base_norm else 0.0
        ok = loss <= limit and change <= self.jump and norm_change <= self.norm_tolerance
        journal.write(
            "gate",
            step=step,
            loss=round(loss, 6),
            base=round(self.base_loss, 6),
            limit=round(limit, 6),
            ratio=round(ratio, 6),
            change=round(change, 6),
            table_norm=round(norm, 6),
            table_change=round(norm_change, 6),
            ok=ok,
        )
        self.previous = loss
        if loss > limit:
            raise LoudError(
                f"gate tripped at step {step}: base held-out loss {loss:.6f} is above "
                f"{limit:.6f} ({self.base_loss:.6f} + {self.tolerance:.0%})",
                "the run is forgetting the pretraining distribution; freeze the tied "
                "table (trainable='format_frozen'), lower the lr, or raise the replay share",
            )
        if change > self.jump:
            raise LoudError(
                f"gate tripped at step {step}: base held-out loss jumped {change:.2f}x in "
                f"one measurement ({previous:.6f} -> {loss:.6f}, limit {self.jump}x)",
                "one step moved the base distribution past the spike rule; stop the run "
                "and inspect the learning rate and the trainable set",
            )
        if norm_change > self.norm_tolerance:
            raise LoudError(
                f"gate tripped at step {step}: tied table norm moved {norm_change:.2%} "
                f"({self.base_norm:.6f} -> {norm:.6f}, limit {self.norm_tolerance:.0%})",
                "the table is the output head; a norm move this large rewrites every "
                "logit row. Freeze embed.a/embed.b (trainable='format_frozen')",
            )
        return loss

"""Run the trainer with the counters and the `.scale` gradient maxima journalled.

The trainer journals loss and grad norm but keeps its `Counters` local. This wrapper
does not change the training path: it records the instance the trainer built, appends
a `counters` event every 1000 steps, and samples per-parameter gradient maxima for
parameters whose name ends in `.scale` (the known spike site) every 50 steps.

Usage: PYTHONPATH=src:../core/src:../dormouse-kernels/src python tools/e2e_monitor.py \
           train --config configs/archive/e2e_production.toml [--steps N] [--resume]
"""

from __future__ import annotations

import sys
from typing import Any

import torch
from dormouse_core import journal as journal_mod
from dormouse_core.counters import Counters
from dormouse_core.journal import Journal

from dormouse_train import cli
from dormouse_train.model import quant
from dormouse_train.train import trainer as trainer_mod
from dormouse_train.train.graph import GraphStep

LAST: Counters | None = None
JOURNAL: Journal | None = None
STEP_NO = 0
SAMPLE_EVERY = 50
PREPARE_BUILT = 0

#: The counters the report must show even when their mechanism is off, so a zero is
#: visible as a zero and not as an omission.
WATCHED = (
    "fwd",
    "bwd",
    "clip",
    "graph_replay",
    "loop_fwd",
    "ckpt_blocks",
    "ternary_ste_bwd",
    "kda_fwd",
    "kda_bwd",
    "kda_chunks",
    "alpha_clamped",
    "nan_check",
    "nan_guard",
    "optim_steps",
    "slot_read",
    "slot_written",
    "memory_ffn_read",
    "gqa_fwd",
    "loop_loss",
)


class RecordingCounters(Counters):
    """The trainer's counters, with the last instance kept for the journal hook."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        global LAST
        LAST = self


def _counters_event(journal: Journal, step: int) -> None:
    if LAST is None:
        return
    Journal.write(
        journal,
        "counters",
        step=step,
        counts={key: LAST.counts.get(key, 0) for key in sorted(set(WATCHED) | set(LAST.counts))},
        enabled=sorted(LAST.enabled),
        prepare_built=PREPARE_BUILT,
    )


def _install() -> None:
    global PREPARE_BUILT

    journal_mod.KINDS = journal_mod.KINDS | {"counters", "scale_grad"}
    trainer_mod.Counters = RecordingCounters  # type: ignore[assignment]

    original_open = Journal.open

    def open_journal(cls: type[Journal], path: Any) -> Journal:
        global JOURNAL
        journal = original_open(path)
        JOURNAL = journal
        return journal

    Journal.open = classmethod(open_journal)  # type: ignore[method-assign]

    original_write = Journal.write

    def write(self: Journal, kind: str, **fields: Any) -> None:
        original_write(self, kind, **fields)
        step = fields.get("step")
        if kind == "eval" and isinstance(step, int) and LAST is not None:
            _counters_event(self, step)

    Journal.write = write  # type: ignore[method-assign]

    original_prepare = quant.prepare

    def prepare(model: Any) -> int:
        global PREPARE_BUILT
        built = original_prepare(model)
        if built:
            PREPARE_BUILT = built
        return built

    quant.prepare = prepare  # type: ignore[assignment]

    original_step = GraphStep.step

    def step(self: GraphStep, x: torch.Tensor, y: torch.Tensor, *, lr: float) -> Any:
        global STEP_NO
        result = original_step(self, x, y, lr=lr)
        STEP_NO += 1
        if STEP_NO % SAMPLE_EVERY == 0:
            scales: dict[str, dict[str, float]] = {}
            with torch.no_grad():
                for name, parameter in self.model.named_parameters():
                    if "scale" not in name or parameter.grad is None:
                        continue
                    grad = parameter.grad.detach()
                    scales[name] = {
                        "max": float(grad.abs().amax()),
                        "norm": float(grad.norm()),
                    }
            if JOURNAL is not None:
                #: The trainer journals the step after this call, so the last step
                #: record is the one before it: add one to name this step.
                last = JOURNAL.records[-1] if JOURNAL.records else None
                real = (
                    int(last["step"]) + 1
                    if last is not None and last.get("kind") == "step"
                    else STEP_NO
                )
                Journal.write(
                    JOURNAL,
                    "scale_grad",
                    step=real,
                    clip_bound=bool(result.grad_norm > self.clip),
                    grad_norm=round(result.grad_norm, 6),
                    scales=scales,
                )
        return result

    GraphStep.step = step  # type: ignore[method-assign]


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    _install()
    return cli.main(args)


if __name__ == "__main__":
    raise SystemExit(main())

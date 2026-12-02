"""The loop: deterministic batches → step → journal → periodic eval and checkpoint.

Every number the run will be judged by lands in `run.jsonl` as one JSON object per
line: `step` events carry loss, gradient norm, learning rate, seconds per step and
tokens per second; `eval` events carry held-out loss and BPB. A resumed run appends
to the same journal, so the record is the run and not a shell transcript.

RESUME MEANS THE SAME BATCHES. `TokenBin` derives a window from `(seed, step)` alone.
The checkpoint's `step` is the next step to run, so a restart after step 99 asks for
step 100 and reads exactly the windows the uninterrupted run would have read.

THE COUNTERS CLOSE THE WIRING. `grad_checkpoint=true` enables a mechanism whose only
proof is that `model._hidden` reported `ckpt_blocks`; if the flag never reached the
model, the first step raises `MissingReport` instead of quietly training at a third
of the activation memory.
"""

from __future__ import annotations

import time

import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from dormouse_core.journal import Journal

from ..config import Config
from ..data.bin import TokenBin
from ..eval.bpb import bpb, heldout_loss
from ..model.model import DormouseModel
from .checkpoint import FILENAME, load, save
from .schedule import lr_at
from .step import train_step

__all__ = ["Trainer"]

#: AdamW moments for this recipe; 0.95 is the LLM beta2, not torch's 0.999 default.
BETAS = (0.9, 0.95)

#: Decoupled weight decay; the recipe's 0.1.
WEIGHT_DECAY = 0.1


class Trainer:
    """Owns the model, the optimizer, the journal and the loop for one run."""

    def __init__(
        self,
        config: Config,
        *,
        device: torch.device | str | None = None,
        steps: int | None = None,
        resume: bool = False,
    ) -> None:
        """Bind one config; `steps` overrides the step budget, `resume` loads `ckpt.pt`."""
        self.config = config
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.steps = steps
        self.resume = resume

    def step_budget(self) -> int:
        """Absolute number of steps this run ends at: override, else tokens / step."""
        if self.steps is not None:
            return self.steps
        per_step = self.config.train.batch * self.config.model.seq_len
        return self.config.train.tokens // per_step

    def run(self) -> None:
        """Train until the budget, evaluating and checkpointing on the config's cadence."""
        config = self.config
        total = self.step_budget()
        if total <= 0:
            raise LoudError(
                f"the budget is {total} steps",
                "raise train.tokens above one step's token count, or pass --steps",
            )
        out = config.train.out
        out.mkdir(parents=True, exist_ok=True)
        journal = Journal.open(out / "run.jsonl")

        torch.manual_seed(config.train.seed)
        model = DormouseModel(
            config.model,
            grad_checkpoint=config.train.grad_checkpoint,
        ).to(self.device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.train.lr,
            betas=BETAS,
            weight_decay=WEIGHT_DECAY,
        )

        start = 0
        checkpoint_path = out / FILENAME
        if self.resume:
            checkpoint = load(checkpoint_path)
            model.load_state_dict(checkpoint.model)
            optimizer.load_state_dict(checkpoint.optimizer)
            start = checkpoint.step

        counters = Counters()
        if config.train.grad_checkpoint:
            counters.enable(
                "grad_checkpoint",
                counter="ckpt_blocks",
                why="each block is recomputed in the backward",
            )
        journal.write(
            "start",
            tokens=config.train.tokens,
            batch=config.train.batch,
            seq_len=config.model.seq_len,
            steps=total,
            start_step=start,
            device=str(self.device),
            grad_checkpoint=config.train.grad_checkpoint,
        )

        train_bin = TokenBin(config.data.train, config.data.dtype)
        heldout_bin = TokenBin(config.data.heldout, config.data.dtype)
        for step in range(start, total):
            lr = lr_at(
                step,
                total,
                config.train.lr,
                schedule=config.train.schedule,
                warmup=config.train.warmup,
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            began = time.perf_counter()
            x, y = train_bin.batch(
                step, config.train.batch, config.model.seq_len, config.train.seed
            )
            result = train_step(
                model,
                optimizer,
                x.to(self.device),
                y.to(self.device),
                clip=config.train.grad_clip,
                counters=counters,
            )
            counters.check()
            step_s = time.perf_counter() - began
            journal.write(
                "step",
                step=step,
                loss=round(result.loss, 6),
                grad_norm=round(result.grad_norm, 6),
                lr=lr,
                step_s=round(step_s, 4),
                tok_s=round(result.tokens / step_s, 1),
                tokens=result.tokens,
            )
            done = step + 1
            if done % config.train.eval_every == 0 or done == total:
                loss = heldout_loss(
                    model,
                    heldout_bin,
                    batches=config.train.eval_batches,
                    batch=config.train.batch,
                    seq_len=config.model.seq_len,
                    seed=config.train.seed,
                    device=self.device,
                )
                journal.write(
                    "eval",
                    step=step,
                    loss=round(loss, 6),
                    bpb=round(bpb(loss, config.train.bytes_per_token), 6),
                )
            if done % config.train.ckpt_every == 0 or done == total:
                save(
                    checkpoint_path,
                    model=model,
                    optimizer=optimizer,
                    step=done,
                    config=config,
                )
        journal.write("end", step=total)

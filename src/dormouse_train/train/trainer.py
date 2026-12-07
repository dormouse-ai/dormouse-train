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

import dataclasses
import time
from pathlib import Path
from typing import Any

import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from dormouse_core.journal import Journal

from ..config import Config
from ..data.bin import TokenBin
from ..data.sft import SFTBin
from ..eval.bpb import bpb, heldout_bytes_per_token, heldout_loss
from ..model import fused
from ..model.block import Block
from ..model.clamp import alpha_clamped, reset_alpha_clamped
from ..model.model import DormouseModel
from ..optim import ADAMW_BETAS, WEIGHT_DECAY, build_optimizer
from .checkpoint import (
    FILENAME,
    corpus_stamp,
    load,
    realign_optimizer,
    save,
    truncate_journal,
)
from .graph import GraphStep
from .schedule import lr_at
from .steering import HallucinationSteering
from .step import train_step

__all__ = ["Trainer"]

#: Keys a resume must not change: they move the optimizer or the data windows.
_RESUME_KEYS = (
    ("train", "lr"),
    ("train", "optimizer"),
    ("train", "tokens"),
    ("train", "batch"),
    ("train", "accum"),
    #: The windows come from `default_rng([seed, step])`, so a different seed is a different
    #: run: a resume that accepted one would continue from checkpoint C on data the run never
    #: saw, with no error. Reproduced: seed 7 -> 99 was accepted and carried on.
    ("train", "seed"),
    ("train", "schedule"),
    #: The packed window changes how many tokens a step reads; resuming across it would
    #: restart the budget with a different denominator.
    ("train", "pack_docs"),
    ("train", "warmup"),
    ("train", "min_lr_ratio"),
    ("train", "grad_clip"),
    ("model", "seq_len"),
    #: Pretraining and SFT read different files with different masks; resuming one as the other
    #: is a silent change of objective.
    ("data", "kind"),
    ("data", "dtype"),
    ("data", "train"),
    ("data", "heldout"),
    ("data", "tokenizer"),
    #: The objective switches: a resume may not turn the pass loss, the scan or the stagger on.
    ("model", "loop_loss_weight"),
    ("model", "loop_loss_passes"),
    ("model", "loop_scan"),
    ("model", "loop_stagger"),
    ("model", "loop_self_distill"),
    ("model", "loop_passes"),
    ("model", "loop_streams"),
    ("model", "loop_form"),
    ("model", "weight_qat"),
    #: A slot checkpoint is a different address space; resuming across a change would
    #: read slots the run never wrote.
    ("model", "slot_bits"),
    ("model", "slot_dim"),
    ("model", "slot_key_dim"),
    ("model", "slot_corpus_write"),
    ("model", "slot_copy_weight"),
    ("model", "slot_copy_sample"),
    #: The addressed FFN is an address space and a table shape; resuming across a
    #: change would gather rows the run never trained.
    ("model", "memory_ffn_rows"),
    ("model", "memory_ffn_shards"),
    ("model", "memory_ffn_act_before"),
    #: The merge shortens the block input and changes the mask; a resume across a
    #: different ratio or window is a different architecture.
    ("model", "token_merge_ratio"),
    ("model", "token_merge_window"),
)


def _graph_optimizer(
    model: DormouseModel, *, lr: float, device: torch.device
) -> torch.optim.Optimizer:
    """The captured step's AdamW: eager betas and decay, tensor lr, capturable."""
    # capturable=True keeps AdamW's step counter in a tensor; `.item()` during
    # capture synchronises, which capture refuses. The learning rate has to be a
    # tensor for the same reason: a float is baked into the captured arguments and
    # would freeze the schedule at capture.
    return torch.optim.AdamW(
        model.parameters(),
        lr=torch.tensor(lr, device=device),
        betas=ADAMW_BETAS,
        weight_decay=WEIGHT_DECAY,
        capturable=True,
    )


def _changed_config(saved: dict[str, Any], config: Config) -> list[str]:
    """Name every resume-critical key whose checkpoint value differs from `config`."""
    now = dataclasses.asdict(config)
    changes: list[str] = []
    for section, key in _RESUME_KEYS:
        table = saved.get(section)
        old = table.get(key) if isinstance(table, dict) else None
        new = now[section][key]
        if isinstance(new, Path):
            old, new = None if old is None else str(old), str(new)
        if old != new:
            changes.append(f"{section}.{key}: checkpoint={old!r}, config={new!r}")
    return changes


class Trainer:
    """Owns the model, the optimizer, the journal and the loop for one run."""

    def __init__(
        self,
        config: Config,
        *,
        device: torch.device | str | None = None,
        steps: int | None = None,
        resume: bool = False,
        reset_optimizer: bool = False,
        init_from: str | Path | None = None,
    ) -> None:
        """Bind one config; `steps` overrides the budget, `resume` continues `ckpt.pt`.

        `init_from` warm-starts the weights from another checkpoint without its
        optimizer state or step count, which is what pretrain → SFT is.
        """
        self.config = config
        #: Resume the weights but rebuild AdamW's moments; see `--reset-optimizer`.
        self.reset_optimizer = reset_optimizer
        #: The held-out split's own bytes per token, not the training stream's: they
        #: differ by 3.3% on the 100M mix, which is 3.3% on every reported BPB.
        self.heldout_bytes = heldout_bytes_per_token(
            config.data.heldout, config.train.bytes_per_token
        )
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.steps = steps
        self.resume = resume
        self.init_from = init_from

    def step_budget(self) -> int:
        """Absolute number of steps this run ends at: override, else tokens / step."""
        if self.steps is not None:
            return self.steps
        per_step = (
            self.config.train.batch
            * self.config.model.seq_len
            * self.config.train.pack_docs
            * self.config.train.accum
        )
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

        if config.train.cuda_graph and config.data.kind == "sft":
            raise LoudError(
                "cuda_graph and data.kind=sft are not captured together",
                "the assistant mask is a per-batch tensor; capture records one mask. "
                "Train SFT without cuda_graph.",
            )
        if config.train.cuda_graph and config.train.optimizer != "adamw":
            raise LoudError(
                f"cuda_graph needs optimizer=adamw, got {config.train.optimizer!r}",
                "Muon's Newton-Schulz and the 8-bit state are not the captured step; "
                "use adamw for the graph arm",
            )
        if config.train.cuda_graph and config.train.accum != 1:
            raise LoudError(
                f"cuda_graph captures one micro-batch, got accum={config.train.accum}",
                "run the graph arm with accum=1 or train without cuda_graph",
            )
        torch.manual_seed(config.train.seed)
        model = DormouseModel(
            config.model,
            grad_checkpoint=config.train.grad_checkpoint,
        ).to(self.device)
        initial = Path(self.init_from) if self.init_from is not None else config.train.init_from
        if initial is not None:
            model.load_state_dict(load(initial).model)
        if config.train.grad_checkpoint:
            #: A checkpointed block rebuilds its forward graph in the backward. A cached
            #: ternary code is a tensor the first forward built and the recompute would
            #: reuse, so the two graphs save different tensors and torch's checkpoint
            #: refuses the frame (83 vs 74 on the 100M stack). The cache is for scan
            #: slices and a captured step, neither of which is this path.
            from ..model.quant import set_code_cache

            set_code_cache(False)
        if config.train.cuda_graph:
            optimizer: torch.optim.Optimizer = _graph_optimizer(
                model, lr=config.train.lr, device=self.device
            )
        else:
            if config.train.optimizer == "adamw8bit":
                from ..optim.eightbit import reset_8bit_steps

                #: A second run in one process must not inherit the first one's count.
                reset_8bit_steps()
            optimizer = build_optimizer(model, config, total)
        engine = type(optimizer).__name__

        max_passes = model.loop_passes
        start = 0
        checkpoint_path = out / FILENAME
        #: A fresh start over a finished run's journal silently replaces its weights; a
        #: benchmark that pointed at a live run directory destroyed 5 hours of training
        #: this way. Only an explicit `resume` continues, and anything else is refused
        #: while the directory holds a checkpoint.
        journal_path = out / "run.jsonl"
        if not self.resume and journal_path.exists() and not checkpoint_path.exists():
            raise LoudError(
                f"{journal_path} already holds steps but there is no checkpoint",
                "a crashed run before its first save cannot be resumed; move the run "
                "directory aside or start a new one",
            )
        if not self.resume and checkpoint_path.exists():
            raise LoudError(
                f"{checkpoint_path} already exists and this is a fresh run",
                "pass --resume to continue it, or point train.out at a new directory",
            )
        if self.resume and self.init_from is not None:
            raise LoudError(
                "--init-from and --resume are exclusive",
                "resume continues the checkpoint's weights; a warm start is a fresh run",
            )
        if self.resume:
            checkpoint = load(checkpoint_path)
            #: The path is not an identity: a rebuild in place changes every window that
            #: `default_rng([seed, step])` picks, with no other signal. Compare the stream.
            stamp = corpus_stamp(config.data.train)
            if checkpoint.corpus is not None and checkpoint.corpus != stamp:
                raise LoudError(
                    "resume would read a different token stream",
                    f"the checkpoint holds {checkpoint.corpus}, the file is now {stamp}",
                )
            changes = _changed_config(checkpoint.config, config)
            if changes:
                raise LoudError(
                    "resume would mix two configs:\n  " + "\n  ".join(changes),
                    "resume with the config that wrote the checkpoint, or start a "
                    "new run in another directory",
                )
            model.load_state_dict(checkpoint.model)
            if self.reset_optimizer:
                #: Escape hatch for a checkpoint whose moment order cannot be trusted:
                #: AdamW's second moment re-converges within about 1000 steps.
                print("checkpoint: moments reset on request")
                moved = 0
                skip_load = True
            else:
                skip_load = False
                moved = realign_optimizer(checkpoint, model, optimizer)
            if moved:
                print(f"checkpoint: realigned {moved} optimizer slots by parameter name")
            if not skip_load:
                optimizer.load_state_dict(checkpoint.optimizer)
            if config.train.cuda_graph:
                #: `load_state_dict` restores a float rate from a checkpoint written by
                #: the eager path, and capturable AdamW divides by a device tensor; the
                #: graph arm rebuilds that tensor here instead of refusing the resume.
                rate = torch.tensor(float(optimizer.param_groups[0]["lr"]), device=self.device)
                for group in optimizer.param_groups:
                    group["lr"] = rate
            start = checkpoint.step
            if start > 0:
                # A crash can journal a step after its checkpoint; the resumed run
                # writes that step again. Drop what this run is about to repeat.
                truncate_journal(out / "run.jsonl", start)
                journal = Journal.open(out / "run.jsonl")

        if config.train.torch_compile:
            # The chunked loss is the whole forward and backward, so compiling it is
            # compiling the step. dynamic=False: batch and window never change.
            model.loss = torch.compile(model.loss, dynamic=False)  # type: ignore[method-assign]

        counters = Counters()
        if config.model.slot_bits:
            counters.enable(
                "slot_read",
                counter="slot_read",
                why="a forward with slots must read one per position",
            )
            if config.model.slot_corpus_write:
                counters.enable(
                    "slot_write",
                    counter="slot_written",
                    why="arm C refreshes a slice of the table from every batch",
                )
        #: Enabled on every path: the guard is the only thing that keeps one bad batch
        #: from poisoning the moments, and a silent guard is no better than none.
        counters.enable(
            "nan_guard",
            counter="nan_check",
            why="the finite-loss check must run on every step; nan_guard itself only "
            "fires on a bad batch",
        )
        bound = None
        if config.model.loop_spectral:
            from .spectral import SpectrumBound

            bound = SpectrumBound(
                model.blocks[model.loop_start : model.loop_end],
                target=config.model.loop_spectral,
            )
        if config.train.max_file_mb:
            from ..model.bits import buckets_of, file_size_mb

            weight_bits = {"ternary_native": 2, "int4_native": 4}.get(config.model.weight_qat, 16)
            size = file_size_mb(
                buckets_of(model),
                weight_bits=weight_bits,
                factor_bits=config.model.factor_bits,
            )
            if size > config.train.max_file_mb:
                raise LoudError(
                    f"the quantised file is {size:.1f} MB, "
                    f"budget {config.train.max_file_mb:.1f} MB",
                    "lower ffn_tsct_rank, put the embeddings at a lower width, or raise the "
                    "budget; a design that misses the budget is wrong before training starts",
                )
        if config.model.hbit_bits:
            counters.enable(
                "hbit",
                counter="hbit_act",
                why="the rotated INT4 activation path must run in every block",
            )
        if config.model.weight_qat in ("ternary_native", "int4_native"):
            counters.enable(
                config.model.weight_qat,
                counter="ternary_ste_bwd",
                why="the quantised read must train through its straight-through estimator",
            )
        if config.train.grad_checkpoint:
            counters.enable(
                "grad_checkpoint",
                counter="ckpt_blocks",
                why="each block is recomputed in the backward",
            )
        if config.model.sleep_chunks > 1:
            counters.enable(
                "sleep",
                counter="sleep_fwd",
                why="every chunk of the window must run the stack and carry the state",
            )
        if engine == "AdamW8Bit":
            # The torch 8-bit engine reports its own step; `optim_steps` is every
            # optimizer's count and cannot prove this one ran. bitsandbytes owns its
            # step and is journaled through `optimizer_engine` instead.
            counters.enable(
                "adamw8bit",
                counter="eightbit_steps",
                why="the moments are quantised every step instead of kept in fp32",
            )
        if self.device.type == "cuda" and fused.available():
            counters.enable(
                "fused",
                counter=fused.kernel_counter() or "fused_norm_bwd",
                why="the Triton path is on; zero would mean the kernel never ran",
            )
        steering: HallucinationSteering | None = None
        if config.antihalluc.hallucination_steering:
            calibration = config.antihalluc.calibration
            if calibration is None:
                raise LoudError(
                    "hallucination_steering is on but calibration is missing",
                    "config validation should have refused this; fix the config loader",
                )
            steering = HallucinationSteering.from_npz(
                calibration,
                strength=config.antihalluc.steering_strength,
                counters=counters,
            )
            steering.attach(model, layer=config.antihalluc.steering_layer)
            counters.enable(
                "hallucination_steering",
                counter=HallucinationSteering.COUNTER,
                why="the hook must fire on every forward it steers",
            )
        #: Identity of the token stream, taken once, journalled and checkpointed. A rebuild in
        #: place keeps the path and changes every window, so a path is not an identity.
        corpus = corpus_stamp(config.data.train)
        journal.write(
            "start",
            tokens=config.train.tokens,
            corpus=corpus,
            batch=config.train.batch,
            seq_len=config.model.seq_len,
            pack_docs=config.train.pack_docs,
            steps=total,
            start_step=start,
            device=str(self.device),
            optimizer=config.train.optimizer,
            optimizer_engine=engine,
            grad_checkpoint=config.train.grad_checkpoint,
            torch_compile=config.train.torch_compile,
            cuda_graph=config.train.cuda_graph,
            init_from=None if initial is None else str(initial),
        )

        graph = None
        if config.train.cuda_graph:
            graph = GraphStep(
                model,
                optimizer,
                batch=config.train.batch,
                seq_len=config.model.seq_len * config.train.pack_docs,
                clip=config.train.grad_clip,
                device=self.device,
                counters=counters,
            )

        sft = config.data.kind == "sft"
        train_bin: TokenBin | SFTBin
        heldout_bin: TokenBin | SFTBin
        if sft:
            train_bin = SFTBin.from_tokenizer(
                config.data.train, config.data.tokenizer, config.data.dtype
            )
            heldout_bin = SFTBin.from_tokenizer(
                config.data.heldout, config.data.tokenizer, config.data.dtype
            )
            counters.enable(
                "sft_mask",
                counter="sft_tokens",
                why="the loss covers assistant turns only",
            )
        else:
            train_bin = TokenBin(config.data.train, config.data.dtype)
            heldout_bin = TokenBin(config.data.heldout, config.data.dtype)
        for step in range(start, total):
            if config.model.loop_depth_sampling:
                #: Every step sees a different budget, so no single pass count is special
                #: and the model can be stopped early at inference.
                model.loop_passes = int(
                    torch.randint(
                        min(config.model.loop_depth_min, max_passes), max_passes + 1, (1,)
                    )
                )
            model.set_loop_progress(step / total)
            fraction = lr_at(
                step,
                total,
                1.0,
                schedule=config.train.schedule,
                warmup=config.train.warmup,
                min_ratio=config.train.min_lr_ratio,
                warmup_start=config.train.warmup_start,
            )
            lr = config.train.lr * fraction
            if graph is None:
                # The graph holds the lr tensor's address; `set_lr` writes it there
                # and rebinding the group would leave the captured step behind.
                for group in optimizer.param_groups:
                    group["lr"] = group.get("peak_lr", config.train.lr) * fraction
                lr = optimizer.param_groups[0]["lr"]
            began = time.perf_counter()
            xs: list[torch.Tensor] = []
            ys: list[torch.Tensor] = []
            masks: list[torch.Tensor] = []
            for micro in range(config.train.accum):
                window = step * config.train.accum + micro
                #: One packed window holds `pack_docs` documents laid end to end; the
                #: model cuts it at `seq_len`, so the loader reads the wider span.
                span = config.model.seq_len * config.train.pack_docs
                if isinstance(train_bin, SFTBin):
                    mx, my, mm = train_bin.batch_masked(
                        window, config.train.batch, span, config.train.seed
                    )
                    masks.append(mm)
                else:
                    mx, my = train_bin.batch(window, config.train.batch, span, config.train.seed)
                xs.append(mx)
                ys.append(my)
            x = xs[0] if config.train.accum == 1 else torch.stack(xs)
            y = ys[0] if config.train.accum == 1 else torch.stack(ys)
            mask = (
                None if not masks else (masks[0] if config.train.accum == 1 else torch.stack(masks))
            )
            slot_before = counters.snapshot() if config.model.slot_bits else {}
            cascade_before = counters.counts.get("cascade_stopped", 0)
            cascade_passes_before = counters.counts.get("cascade_passes", 0)
            cascade_easy_before = counters.counts.get("cascade_windows_easy", 0)
            if graph is not None:
                result = graph.step(x, y, lr=lr)
            else:
                result = train_step(
                    model,
                    optimizer,
                    x.to(self.device),
                    y.to(self.device),
                    clip=config.train.grad_clip,
                    mask=None if mask is None else mask.to(self.device),
                    counters=counters,
                )
            if bound is not None:
                bound.step()
            if config.model.slot_corpus_write:
                #: The write is outside the optimizer: a buffer is filled, no parameter
                #: or moment is read or written. Arm C needs it before the gate check.
                assert model.slots is not None
                model.slots.write(x.to(self.device), model.embed, counters=counters)
            counters.check()
            slot_after = counters.snapshot() if config.model.slot_bits else {}
            slot_hit = slot_after.get("slot_hit", 0) - slot_before.get("slot_hit", 0)
            slot_read = slot_after.get("slot_read", 0) - slot_before.get("slot_read", 0)
            slot_copy = slot_after.get("slot_copy", 0) - slot_before.get("slot_copy", 0)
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
                loop_pass_loss=model.last_pass_losses or None,
                slot_read=slot_read or None,
                slot_hit=slot_hit or None,
                slot_copy=slot_copy or None,
                cascade_stopped=(
                    counters.counts.get("cascade_stopped", 0) - cascade_before
                    if config.model.loop_depth_cascade
                    else None
                ),
                cascade_passes=(
                    counters.counts.get("cascade_passes", 0) - cascade_passes_before
                    if config.model.cascade_entropy_threshold
                    else None
                ),
                cascade_easy=(
                    counters.counts.get("cascade_windows_easy", 0) - cascade_easy_before
                    if config.model.cascade_entropy_threshold
                    else None
                ),
                cascade_entropy=(
                    round(model.last_cascade_entropy, 4)
                    if config.model.cascade_entropy_threshold
                    and model.last_cascade_entropy is not None
                    else None
                ),
                loop_passes=(model.loop_passes if config.model.loop_depth_sampling else None),
                merge_rate=(
                    round(model.last_merge_rate, 4) if config.model.token_merge_ratio else None
                ),
            )
            done = step + 1
            if done % config.train.eval_every == 0 or done == total:
                if config.model.loop_depth_sampling:
                    #: Eval reports the full budget, not the last step's sampled depth.
                    model.loop_passes = max_passes
                loss = heldout_loss(
                    model,
                    heldout_bin,
                    batches=config.train.eval_batches,
                    batch=config.train.batch,
                    seq_len=config.model.seq_len,
                    seed=config.train.seed,
                    device=self.device,
                )
                if bool(alpha_clamped(model)):
                    journal.write("alpha_clamped", step=done)
                    reset_alpha_clamped(model)

                memory = None
                if config.model.memory_ffn_rows:
                    #: Cumulative over the run: the collapse question is about what the
                    #: trained model has been selecting, not one eval batch.
                    from ..model.memory_ffn import MemoryFFN, usage_stats

                    tables = [
                        block.mlp.usage
                        for block in model.blocks
                        if isinstance(block, Block) and isinstance(block.mlp, MemoryFFN)
                    ]
                    pooled = sum(tables[1:], tables[0])
                    memory = usage_stats(pooled)
                journal.write(
                    "eval",
                    step=step,
                    loss=round(loss, 6),
                    bpb=round(bpb(loss, self.heldout_bytes), 6),
                    memory=memory,
                )
            if (
                config.model.loop_lipschitz
                and done % config.model.loop_lipschitz_every == 0
                and config.model.loop_no_skip
            ):
                from ..model.loops import calibrate_lipschitz

                measured = calibrate_lipschitz(model, config.model.loop_lipschitz, self.device)
                journal.write("lipschitz", step=done, measured=round(measured, 4))
            if done % config.train.ckpt_every == 0 or done == total:
                save(
                    checkpoint_path,
                    model=model,
                    optimizer=optimizer,
                    step=done,
                    config=config,
                    corpus=corpus,
                )
        journal.write("end", step=total)

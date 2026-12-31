"""The loop: deterministic batches → step → journal → periodic eval and checkpoint.

Every number the run will be judged by lands in `run.jsonl` as one JSON object per
line: `step` events carry learning rate, seconds per step and tokens per second
every step, plus loss and gradient norm at eval boundaries only (the step's
scalars stay on device between boundaries; see the loop); `eval` events carry
held-out loss and BPB. A resumed run appends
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

import os
import time
from pathlib import Path
from typing import Any

import torch
from dormouse_core.errors import LoudError
from dormouse_core.journal import Journal

from ..config import Config
from ..data.bin import TokenBin
from ..data.replay import ReplayMix
from ..data.sft import SFTBin
from ..eval.bpb import bpb, heldout_bytes_per_token, heldout_loss
from ..model import lowbit_mm, quant
from ..model.block import Block
from ..model.clamp import alpha_clamped, reset_alpha_clamped
from ..model.model import DormouseModel
from ..optim import ADAMW_BETAS, WEIGHT_DECAY, build_optimizer
from .checkpoint import FILENAME, corpus_stamp, load, rng_state, save, warm_start
from .code_identity import code_identity
from .ema import WeightAverage
from .gate import BaseGate
from .gradclip import PerParamClip
from .graph import GraphStep
from .resume import preflight, restore
from .schedule import bits_at, lr_at, parse_bits_schedule
from .step import train_step
from .wiring import wire

__all__ = ["Trainer"]

#: Records between journal flushes on the trainer-lifetime handle (ENGINE-PRO
#: R5): a kill loses at most this many buffered records, and the checkpoint
#: cadence already bounds re-training to far more than that.
JOURNAL_FLUSH_EVERY = 50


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
        config_path: str | Path | None = None,
        allow_code_drift: bool = False,
        allow_row_cap_drift: bool = False,
    ) -> None:
        """Bind one config; `steps` overrides the budget, `resume` continues `ckpt.pt`.

        `init_from` warm-starts the weights from another checkpoint without its
        optimizer state or step count, which is what pretrain → SFT is.
        """
        self.config = config
        #: Resume the weights but rebuild AdamW's moments; see `--reset-optimizer`.
        self.reset_optimizer = reset_optimizer
        #: A SIGTERM becomes a checkpointed stop instead of a hard kill; the handler only
        #: records the request, and the loop above is what saves.
        from .stopflag import Flag as _StopFlag
        from .stopflag import armed as _arm_stop

        self.stop = _StopFlag()
        _arm_stop(self.stop)
        #: Claim the card before any allocation. A second run on one card measured a
        #: twenty percent loss on the first, and prompt-level instruction did not stop
        #: it, so the check lives here.
        from .gpulock import claim as _claim

        #: `device=None` means "pick one", which is CUDA on this box, so the claim must
        #: be decided after the default rather than on the raw argument.
        resolved = str(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if resolved.startswith("cuda"):
            _claim(config.train.out)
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
        #: The file the parsed config came from; None when a test or caller built one.
        self.config_path = config_path
        #: Explicit escapes for a checkpoint written by a different tree or a table whose
        #: row median moved; both are refusals by default and named in the journal.
        self.allow_code_drift = allow_code_drift
        self.allow_row_cap_drift = allow_row_cap_drift
        #: Filled by `build()`; `run` is the caller that also steps them.
        self.model: DormouseModel | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.clip: PerParamClip | None = None
        self.average: WeightAverage | None = None
        self.initial: Path | None = None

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

    def build(
        self, total: int
    ) -> tuple[
        DormouseModel, torch.optim.Optimizer, PerParamClip | None, WeightAverage | None, str
    ]:
        """Build the model, optimizer, gradient cap and weight average for this run.

        `run` calls this once; a test can call it without stepping the trainer, which is
        how the activation test reads the objects that will actually train rather than
        the config that asked for them.
        """
        config = self.config
        #: The arithmetic is a process global the model reads at every projection; set it
        #: before the first forward so the captured step records the branch that runs.
        lowbit_mm.set_mode(config.model.lowbit_mode)
        lowbit_mm.set_backward(config.model.lowbit_backward)
        lowbit_mm.set_stats(lowbit_mm.enabled())
        #: The annealed width is a process global like the arithmetic mode: a second run in
        #: one process must not inherit the first one's step width.
        quant.set_width(2)
        torch.manual_seed(config.train.seed)
        model = DormouseModel(
            config.model,
            grad_checkpoint=config.train.grad_checkpoint,
        ).to(self.device)
        if config.train.shadow_dtype == "bf16":
            #: The master weight itself is bf16, not a bf16 copy of an fp32 master: the
            #: memory bill is what the run is buying, and the 8-bit optimizer's
            #: stochastic rounding is what keeps a 1e-5 step above the ulp.
            if self.device.type != "cuda":
                raise LoudError(
                    "train.shadow_dtype='bf16' needs a CUDA device",
                    "the CPU path runs fp32; a bf16 shadow there is slower and untested",
                )
            model = model.to(torch.bfloat16)
        #: The store's cells are fixed addresses a captured replay writes; size them for
        #: one window before any optimizer state or checkpoint touches the model. A packed
        #: window is `pack_docs` documents on the store's batch axis, one seq_len each.
        model.prepare_keystore(config.train.batch * config.train.pack_docs, config.model.seq_len)
        initial = Path(self.init_from) if self.init_from is not None else config.train.init_from
        if initial is not None:
            warm_start(model, load(initial, allow_code_drift=self.allow_code_drift).model)
        if config.train.grad_checkpoint:
            #: A checkpointed block rebuilds its forward graph in the backward. A cached
            #: ternary code is a tensor the first forward built and the recompute would
            #: reuse, so the two graphs save different tensors and torch's checkpoint
            #: refuses the frame (83 vs 74 on the 100M stack). The cache is for scan
            #: slices and a captured step, neither of which is this path.
            from ..model.quant import set_code_cache

            set_code_cache(False)
        #: Freeze before the optimizer exists: a frozen parameter must not own state.
        from .freeze import apply as _freeze

        self.trainable_params, self.frozen_params = _freeze(model, config.train.trainable)
        optimizer: torch.optim.Optimizer
        body_only_graph = config.train.cuda_graph and config.train.optimizer == "adamw8bit"
        if config.train.cuda_graph and not body_only_graph:
            optimizer = _graph_optimizer(model, lr=config.train.lr, device=self.device)
        else:
            if config.train.optimizer == "adamw8bit":
                from ..optim.eightbit import reset_8bit_steps

                #: A second run in one process must not inherit the first one's count.
                reset_8bit_steps()
            optimizer = build_optimizer(model, config, total)
        named_params = list(model.named_parameters())
        clip = (
            PerParamClip(
                [parameter for _, parameter in named_params],
                multiple=config.train.param_clip,
                decay=config.train.param_clip_decay,
                names=[name for name, _ in named_params],
            )
            if config.train.param_clip > 0.0
            else None
        )
        average = (
            WeightAverage(
                model,
                decay=config.train.weight_average,
                start=config.train.weight_average_start,
            )
            if config.train.weight_average > 0.0
            else None
        )
        self.model = model
        self.optimizer = optimizer
        self.clip = clip
        self.average = average
        self.initial = initial
        return model, optimizer, clip, average, type(optimizer).__name__

    def run(self) -> None:
        """Train until the budget, evaluating and checkpointing on the config's cadence."""
        config = self.config
        total = self.step_budget()
        if total <= 0:
            raise LoudError(
                f"the budget is {total} steps",
                "raise train.tokens above one step's token count, or pass --steps",
            )
        schedule = (
            parse_bits_schedule(config.model.weight_bits_schedule)
            if config.model.weight_bits_schedule
            else ()
        )
        if schedule and bits_at(schedule, total - 1, total) != 2:
            #: The ternary tail rounds to zero steps at this budget. A schedule that never
            #: reaches ternary is a failure, not a configuration: refuse before step 0.
            raise LoudError(
                f"weight_bits_schedule {config.model.weight_bits_schedule!r} never reaches "
                f"ternary in {total} steps",
                "the ternary tail rounds to zero steps: lengthen the run, or move the last "
                "boundary earlier",
            )
        out = config.train.out
        out.mkdir(parents=True, exist_ok=True)
        journal = Journal.open(out / "run.jsonl")
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        if config.train.cuda_graph and config.data.kind == "sft":
            raise LoudError(
                "cuda_graph and data.kind=sft are not captured together",
                "the assistant mask is a per-batch tensor; capture records one mask. "
                "Train SFT without cuda_graph.",
            )
        if config.train.cuda_graph and config.train.optimizer not in ("adamw", "adamw8bit"):
            raise LoudError(
                f"cuda_graph needs optimizer=adamw or adamw8bit, got {config.train.optimizer!r}",
                "Muon's Newton-Schulz is not the captured step; the 8-bit engine captures "
                "the forward and backward and steps eagerly outside the graph",
            )
        if config.train.cuda_graph and config.train.accum != 1:
            raise LoudError(
                f"cuda_graph captures one micro-batch, got accum={config.train.accum}",
                "run the graph arm with accum=1 or train without cuda_graph",
            )
        model, optimizer, clip, average, engine = self.build(total)
        initial = self.initial
        if model.selfcost is not None:
            #: The file anchor is known before the first step: the quantised artifact is a
            #: function of the built modules, not of the weights. The memory anchor needs
            #: one real step, so it is set below.
            from ..model.bits import buckets_of, file_size_mb, weight_bits_for

            weight_bits = weight_bits_for(config.model.weight_qat)
            model.selfcost.set_cost(
                file_mb=file_size_mb(
                    buckets_of(model),
                    weight_bits=weight_bits,
                    factor_bits=config.model.factor_bits,
                ),
                reference=True,
            )

        max_passes = model.loop_passes
        start = 0
        checkpoint_path = out / FILENAME
        preflight(out, resume=self.resume, init_from=self.init_from)
        if self.resume:
            start, journal = restore(
                checkpoint_path,
                out / "run.jsonl",
                model=model,
                optimizer=optimizer,
                average=average,
                clip=clip,
                config=config,
                journal=journal,
                device=self.device,
                reset_optimizer=self.reset_optimizer,
                allow_code_drift=self.allow_code_drift,
                allow_row_cap_drift=self.allow_row_cap_drift,
            )

        #: One journal handle for the run's lifetime: buffered writes, flushed
        #: every JOURNAL_FLUSH_EVERY records, before each checkpoint (in the
        #: loop), and by the close in the finally below on every exit path.
        journal.begin(flush_every=JOURNAL_FLUSH_EVERY)
        try:
            #: The base held-out gate is armed before the first step, so its baseline is the
            #: pretrained model's own number, not one measured after the run already moved.
            #: Every measurement is journaled; a trip raises and stops the run where it stands.
            gate: BaseGate | None = None
            if config.train.gate_every > 0:
                if config.data.base_heldout is None:
                    raise LoudError(
                        "train.gate_every > 0 but data.base_heldout is missing",
                        "config validation should have refused this; point data.base_heldout "
                        "at the base run's held-out bin",
                    )
                gate = BaseGate(
                    model,
                    TokenBin(config.data.base_heldout, config.data.dtype),
                    batches=config.train.eval_batches,
                    batch=config.train.batch,
                    seq_len=config.model.seq_len,
                    seed=config.train.seed,
                    device=self.device,
                )
                gate.start(journal, step=start)

            if config.train.torch_compile:
                # The chunked loss is the whole forward and backward, so compiling it is
                # compiling the step. dynamic=False: batch and window never change.
                model.loss = torch.compile(model.loss, dynamic=False)  # type: ignore[method-assign]

            bound = None
            if config.model.loop_spectral:
                from .spectral import SpectrumBound

                bound = SpectrumBound(
                    model.blocks[model.loop_start : model.loop_end],
                    target=config.model.loop_spectral,
                )
            if config.train.max_file_mb:
                from ..model.bits import buckets_of, file_size_mb, weight_bits_for

                weight_bits = weight_bits_for(config.model.weight_qat)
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
            counters = wire(config, model, engine=engine, clip=clip, device=self.device)
            ternary_weights = config.model.weight_qat == "ternary_native"
            if config.train.grad_checkpoint or not ternary_weights:
                #: The counter must follow the mechanism, not the other way round. The wiring
                #: enables `code_cache` for every run, but the cache is off under
                #: `grad_checkpoint` (above) and a non-ternary model builds no ternary codes at
                #: all. Leaving the counter enabled then fails the run's own report check with
                #: "enabled but never reported" - a mechanism the trainer disabled while the
                #: journal still claimed to watch it.
                counters.enabled.discard("code_cache")
                counters.required.pop("code_cache", None)
            if bound is not None:
                #: The bound returned a count and nothing read it: a configured mechanism with
                #: no report is indistinguishable from an inert one. `checked` is the proof it
                #: ran every step; `scaled` is how far outside the target the weights were.
                counters.enable(
                    "loop_spectral",
                    counter="spectral_checked",
                    why="every looped matrix is projected inside the bound after every step",
                )
            #: Identity of the token stream, taken once, journalled and checkpointed. A rebuild in
            #: place keeps the path and changes every window, so a path is not an identity.
            corpus = corpus_stamp(config.data.train)
            #: The code that is running, before any step: a checkpoint whose tree hash is not
            #: in a commit cannot be reproduced from the repository, and this run's tree was a
            #: hand-assembled hybrid.
            identity = code_identity(config, config_path=self.config_path, device=str(self.device))
            journal.write(
                "start",
                git_head=identity["git"]["head"],
                git_dirty=[row["path"] for row in identity["git"]["dirty_tracked"]],
                config_sha=identity["config"]["sha256"] or identity["config"]["canonical_sha256"],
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
                lowbit_mode=config.model.lowbit_mode,
                activation_store=config.model.activation_store,
                param_clip=config.train.param_clip,
                weight_average=config.train.weight_average,
                grad_checkpoint=config.train.grad_checkpoint,
                torch_compile=config.train.torch_compile,
                cuda_graph=config.train.cuda_graph,
                init_from=None if initial is None else str(initial),
                allow_code_drift=self.allow_code_drift,
                weight_bits_schedule=config.model.weight_bits_schedule or None,
                #: From the built model, not the config dict: a field the builder ignored
                #: reads as zero here instead of pretending the run had the mechanism.
                step_jepa_weight=(
                    config.model.step_jepa_weight if model.step_jepa is not None else None
                ),
                step_jepa_var_weight=(
                    config.model.step_jepa_var_weight if model.step_jepa is not None else None
                ),
                step_jepa_cov_weight=(
                    config.model.step_jepa_cov_weight if model.step_jepa is not None else None
                ),
                step_jepa_contrast_weight=(
                    config.model.step_jepa_contrast_weight if model.step_jepa is not None else None
                ),
                mtp_tokens=model.mtp_tokens,
                mtp_mode=model.mtp.mode if model.mtp_tokens else None,
                mtp_weights=list(model.mtp.normalized) if model.mtp_tokens else None,
            )
            journal.write("code_identity", **identity)
            self.code = {
                "tree_sha256": identity["tree"]["sha256"],
                "head": identity["git"]["head"],
                "dirty": bool(identity["git"]["dirty_tracked"]),
            }

            graph = None
            if config.train.cuda_graph:
                #: The graph's private pool cannot reuse the allocator's cached segments; the
                #: build's fp32-to-bf16 conversion leaves a large reserved-but-unallocated
                #: block (2.95 GiB at the 731M arm) that is otherwise dead weight at capture.
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                graph = GraphStep(
                    model,
                    optimizer,
                    batch=config.train.batch,
                    seq_len=config.model.seq_len * config.train.pack_docs,
                    clip=config.train.grad_clip,
                    device=self.device,
                    counters=counters,
                    param_clip=clip,
                    body_only=config.train.optimizer == "adamw8bit",
                )

            sft = config.data.kind == "sft"
            train_bin: TokenBin | SFTBin | ReplayMix
            heldout_bin: TokenBin | SFTBin
            if sft:
                train_bin = SFTBin.from_tokenizer(
                    config.data.train, config.data.tokenizer, config.data.dtype
                )
                heldout_bin = SFTBin.from_tokenizer(
                    config.data.heldout, config.data.tokenizer, config.data.dtype
                )
                if config.data.replay_fraction > 0.0:
                    if config.data.replay is None:
                        raise LoudError(
                            "data.replay_fraction > 0 but data.replay is missing",
                            "config validation should have refused this; point data.replay at "
                            "the pretraining token stream",
                        )
                    train_bin = ReplayMix(
                        train_bin,
                        TokenBin(config.data.replay, config.data.dtype),
                        config.data.replay_fraction,
                        counters=counters,
                    )
                counters.enable(
                    "sft_mask",
                    counter="sft_tokens",
                    why="the loss is the mean over scored targets: assistant turns, plus the "
                    "replay rows when the mix is on",
                )
            else:
                train_bin = TokenBin(config.data.train, config.data.dtype)
                heldout_bin = TokenBin(config.data.heldout, config.data.dtype)
            #: An SFT loss is per supervised token, so its BPB must divide by the bytes of
            #: those tokens; the stream's bytes per token is a denominator from another stream.
            eval_bytes = self.heldout_bytes
            if isinstance(heldout_bin, SFTBin):
                eval_bytes = heldout_bin.eval_bytes_per_token(
                    batches=config.train.eval_batches,
                    batch=config.train.batch,
                    seq_len=config.model.seq_len,
                )
            lowbit_total: dict[str, int] = {}
            tokens_seen = 0
            #: Last eval boundary's clip window snapshot, reused by the end row.
            clip_window: dict[str, Any] | None = None
            #: Eager-path per-step bad-step tensors, summed on device and read
            #: once at the next eval boundary. The graph path never appends: its
            #: result tensors alias the static buffers the next replay overwrites,
            #: and its bad total comes from `GraphStep.boundary_values` instead.
            pending_bad: list[torch.Tensor] = []
            for step in range(start, total):
                #: Checked before the step's work, not at an eval boundary: a stop that waits
                #: for an eval is a stop whose tool times out, and an operator who then kills
                #: the process loses the run. `stop_at.py` waits fifteen minutes for it.
                if self.stop.set:
                    journal.flush()
                    saved = save(
                        checkpoint_path,
                        model=model,
                        optimizer=optimizer,
                        step=step,
                        config=config,
                        corpus=corpus,
                        code=getattr(self, "code", None),
                        average=(
                            average.state() if average is not None and average.updates else None
                        ),
                        clip=(clip.state() if clip is not None else None),
                        rng=rng_state(),
                    )
                    journal.write("stop", step=step, signal=self.stop.name(), saved=bool(saved))
                    return
                if config.model.loop_depth_sampling:
                    #: Every step sees a different budget, so no single pass count is special
                    #: and the model can be stopped early at inference.
                    model.loop_passes = int(
                        torch.randint(
                            min(config.model.loop_depth_min, max_passes), max_passes + 1, (1,)
                        )
                    )
                model.set_loop_progress(step / total)
                step_width: int | None = None
                if schedule:
                    step_width = bits_at(schedule, step, total)
                    if step_width != quant.current_width():
                        quant.set_width(step_width)
                        if step_width == 2:
                            #: The tail re-reads the shadow with the ternary alphabet; refit the
                            #: scale that alphabet multiplies, from the shadow the wider phase
                            #: left, so the first ternary step is not judged against a stale one.
                            quant.refresh_scales(model)
                    key = f"weight_bits_{step_width}"
                    if key not in counters.enabled:
                        counters.enable(
                            key,
                            why=f"the schedule read {step_width}-bit weights at some step",
                        )
                    counters.count(key)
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
                #: One packed window holds `pack_docs` documents laid end to end; the model
                #: cuts it at `seq_len`, so the loader reads the wider span.
                span = config.model.seq_len * config.train.pack_docs
                #: Ask the kernel for the NEXT step's windows before touching this one. The
                #: read is the same data either way; only its arrival time changes, so this
                #: cannot alter the objective and needs no parity gate.
                if not isinstance(train_bin, SFTBin) and hasattr(train_bin, "prefetch"):
                    nxt = (step + 1) * config.train.accum
                    train_bin.prefetch(nxt, config.train.batch, span, config.train.seed)
                xs: list[torch.Tensor] = []
                ys: list[torch.Tensor] = []
                masks: list[torch.Tensor] = []
                for micro in range(config.train.accum):
                    window = step * config.train.accum + micro
                    if isinstance(train_bin, (SFTBin, ReplayMix)):
                        mx, my, mm = train_bin.batch_masked(
                            window, config.train.batch, span, config.train.seed
                        )
                        masks.append(mm)
                    else:
                        mx, my = train_bin.batch(
                            window, config.train.batch, span, config.train.seed
                        )
                    xs.append(mx)
                    ys.append(my)
                x = xs[0] if config.train.accum == 1 else torch.stack(xs)
                y = ys[0] if config.train.accum == 1 else torch.stack(ys)
                mask = (
                    None
                    if not masks
                    else (masks[0] if config.train.accum == 1 else torch.stack(masks))
                )
                slot_before = counters.snapshot() if config.model.slot_bits else {}
                cascade_before = counters.counts.get("cascade_stopped", 0)
                cascade_passes_before = counters.counts.get("cascade_passes", 0)
                cascade_easy_before = counters.counts.get("cascade_windows_easy", 0)
                if model.keystore is not None:
                    #: One measurement per step, over every token the forward read.
                    model.keystore.reset_gate_stats()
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
                        param_clip=clip,
                    )
                #: FlipOpt reports its own step: the code flips are not visible in loss or
                #: gradient norm, and a frozen model looks exactly like a converging one.
                flip_step = optimizer.take_stats() if hasattr(optimizer, "take_stats") else None
                step_lowbit: dict[str, int] = {}
                if graph is None:
                    #: The eager step reports its own forward calls; the graph reports the
                    #: capture body's counts once per replay, inside `GraphStep.step`.
                    for key, value in lowbit_mm.take_stats().items():
                        if key == "on":
                            continue
                        step_lowbit[key] = value
                        lowbit_total[key] = lowbit_total.get(key, 0) + value
                        counters.count(f"lowbit_{key}", value)
                else:
                    step_lowbit = dict(graph.lowbit_per_replay)
                    lowbit_total = dict(graph.lowbit_totals)
                if average is not None:
                    updated = average.update(model, progress=(step + 1) / total)
                    if updated:
                        if "weight_average" not in counters.enabled:
                            counters.enable(
                                "weight_average",
                                counter="weight_avg_updates",
                                why="the exponential average must take every step after its start",
                            )
                        counters.count("weight_avg_updates")
                if bound is not None:
                    counters.count("spectral_checked", len(bound.modules) + len(bound.factors))
                    counters.count("spectral_scaled", bound.step())
                if config.model.slot_corpus_write:
                    #: The write is outside the optimizer: a buffer is filled, no parameter
                    #: or moment is read or written. Arm C needs it before the gate check.
                    assert model.slots is not None
                    model.slots.write(x.to(self.device), model.embed, counters=counters)
                #: No `counters.check()` here any more: it runs at eval
                #: boundaries with the loss read (below), so a missing-counter
                #: error surfaces at the next boundary instead of mid-interval.
                slot_after = counters.snapshot() if config.model.slot_bits else {}
                slot_hit = slot_after.get("slot_hit", 0) - slot_before.get("slot_hit", 0)
                slot_read = slot_after.get("slot_read", 0) - slot_before.get("slot_read", 0)
                slot_copy = slot_after.get("slot_copy", 0) - slot_before.get("slot_copy", 0)
                step_s = time.perf_counter() - began
                if (
                    model.selfcost is not None
                    and not model.selfcost.mem_anchored
                    and self.device.type == "cuda"
                ):
                    #: The first completed step is the reference peak: it includes the
                    #: largest activation, the logits transient and the backward graph.
                    model.selfcost.set_cost(
                        mem_mb=torch.cuda.max_memory_allocated(self.device) / 2**20,
                        reference=True,
                    )
                tokens_seen += result.tokens
                done = step + 1
                is_boundary = done % config.train.eval_every == 0 or done == total
                #: THE boundary read: the step's loss/norm reach the host only
                #: here, once per `eval_every` steps (one stacked D2H copy),
                #: together with the interval's bad-step total for `nan_guard`
                #: and the `counters.check()` that used to run every step.
                boundary_loss: float | None = None
                boundary_norm: float | None = None
                if graph is not None:
                    if is_boundary:
                        boundary_loss, boundary_norm, nan_delta = graph.boundary_values()
                        if nan_delta:
                            counters.count("nan_guard", nan_delta)
                else:
                    pending_bad.append(result.bad_steps)
                    if is_boundary:
                        bad_total = torch.stack(pending_bad).sum()
                        values = torch.stack(
                            [result.loss.double(), result.grad_norm.double(), bad_total.double()]
                        ).tolist()
                        boundary_loss, boundary_norm = float(values[0]), float(values[1])
                        nan_delta = round(float(values[2]))
                        if nan_delta:
                            counters.count("nan_guard", nan_delta)
                        pending_bad.clear()
                if is_boundary:
                    counters.check()
                store_stats = model.keystore.gate_stats() if model.keystore is not None else None
                store_grad = (
                    float(model.keystore.last_gate_grad)
                    if model.keystore is not None and model.keystore.last_gate_grad is not None
                    else None
                )
                selfcost = None
                if model.selfcost is not None:
                    selfcost = model.selfcost.summary()
                    #: `loss` is the objective the optimiser saw; the task term is what BPB
                    #: measures, and the penalty is the price the gates were charged.
                    selfcost["penalty"] = round(model.selfcost.last_penalty, 6)
                    #: The objective decomposition needs the loss on the host, so
                    #: it is reported at boundaries only, like the step loss.
                    selfcost["task_loss"] = (
                        round(boundary_loss - model.selfcost.last_penalty, 6)
                        if boundary_loss is not None
                        else None
                    )
                    selfcost["objective"] = (
                        round(boundary_loss, 6) if boundary_loss is not None else None
                    )
                journal.write(
                    "step",
                    step=step,
                    loss=round(boundary_loss, 6) if boundary_loss is not None else None,
                    grad_norm=round(boundary_norm, 6) if boundary_norm is not None else None,
                    lr=lr,
                    weight_bits=step_width,
                    step_s=round(step_s, 4),
                    tok_s=round(result.tokens / step_s, 1),
                    tokens=result.tokens,
                    lowbit_calls=step_lowbit.get("calls", 0) or None,
                    lowbit_quantise=sum(
                        value for key, value in step_lowbit.items() if key.startswith("quantise_")
                    )
                    or None,
                    loop_pass_loss=model.last_pass_losses or None,
                    mtp_losses=model.last_mtp_losses or None,
                    step_jepa_loss=(
                        round(model.last_step_jepa_loss, 6)
                        if model.last_step_jepa_loss is not None
                        else None
                    ),
                    step_jepa_pairs=model.last_step_jepa_pairs or None,
                    #: Raw (unweighted) JEPA decomposition of the last scored step:
                    #: `mse` is the prediction term, `var`/`cov` the anti-collapse pair.
                    step_jepa_mse=(
                        round(model.last_step_jepa_parts[0], 6)
                        if model.last_step_jepa_parts is not None
                        else None
                    ),
                    step_jepa_var=(
                        round(model.last_step_jepa_parts[1], 6)
                        if model.last_step_jepa_parts is not None
                        else None
                    ),
                    step_jepa_cov=(
                        round(model.last_step_jepa_parts[2], 6)
                        if model.last_step_jepa_parts is not None
                        else None
                    ),
                    step_jepa_nce=(
                        round(model.last_step_jepa_parts[3], 6)
                        if model.last_step_jepa_parts is not None
                        else None
                    ),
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
                    flip_flips=(flip_step["flips"] if flip_step is not None else None),
                    flip_reversals=(flip_step["reversals"] if flip_step is not None else None),
                    selfcost=selfcost,
                    keystore=store_stats,
                    keystore_gate_grad=store_grad,
                )
                if gate is not None and done % config.train.gate_every == 0:
                    #: The gate and the eval must score the same function. A depth-sampled
                    #: step left `loop_passes` at its random draw, and the base loss at one
                    #: pass is not the base loss at the full budget.
                    sampled_passes = model.loop_passes
                    if config.model.loop_depth_sampling:
                        model.loop_passes = max_passes
                    gate.check(done, journal)
                    model.loop_passes = sampled_passes
                if done % config.train.eval_every == 0 or done == total:
                    #: The captured graph's private pool is no longer needed once the
                    #: last training step is written. Eval on a shared card can then use
                    #: the memory the graph held; keeping it alive made a 4-block,
                    #: 7-pass eval fail with 256 MiB short while the pool sat idle.
                    if graph is not None and done == total:
                        #: Deleting the graph returns its private pool to the caching
                        #: allocator; eval reuses it. `empty_cache` would also return the
                        #: self-modification loop's claimed budget to the other jobs on
                        #: the card, so it is deliberately not called here.
                        del graph
                        graph = None
                    if config.model.loop_depth_sampling:
                        #: Eval reports the full budget, not the last step's sampled depth.
                        model.loop_passes = max_passes
                    if model.keystore is not None:
                        model.keystore.reset_gate_stats()
                    loss = heldout_loss(
                        model,
                        heldout_bin,
                        batches=config.train.eval_batches,
                        batch=config.train.batch,
                        seq_len=config.model.seq_len,
                        seed=config.train.seed,
                        device=self.device,
                    )
                    eval_store = model.keystore.gate_stats() if model.keystore is not None else None
                    #: The average is the checkpoint the save writes, so eval scores the same
                    #: weights: the live weights are put back immediately after.
                    average_bpb = None
                    if average is not None and average.updates:
                        live = {
                            name: value.detach().clone()
                            for name, value in model.state_dict().items()
                        }
                        average.copy_to(model)
                        average_loss = heldout_loss(
                            model,
                            heldout_bin,
                            batches=config.train.eval_batches,
                            batch=config.train.batch,
                            seq_len=config.model.seq_len,
                            seed=config.train.seed,
                            device=self.device,
                        )
                        model.load_state_dict(live)
                        average_bpb = round(bpb(average_loss, eval_bytes), 6)
                    if bool(alpha_clamped(model)):
                        journal.write("alpha_clamped", step=done)
                        reset_alpha_clamped(model)

                    memory = None
                    mlp_gate = None
                    if config.model.memory_ffn_rows:
                        #: Cumulative over the run: the collapse question is about what the
                        #: trained model has been selecting, not one eval batch.
                        from ..model.hybrid_ffn import HybridFFN, gate_stats
                        from ..model.memory_ffn import MemoryFFN, usage_stats

                        tables: list[torch.Tensor] = []
                        gates: list[HybridFFN] = []
                        for block in model.blocks:
                            if not isinstance(block, Block):
                                continue
                            if isinstance(block.mlp, MemoryFFN):
                                tables.append(block.mlp.usage)
                            elif isinstance(block.mlp, HybridFFN):
                                tables.append(block.mlp.memory.usage)
                                gates.append(block.mlp)
                        pooled = sum(tables[1:], tables[0])
                        memory = usage_stats(pooled)
                        if gates:
                            hist = sum((gate.gate_hist for gate in gates[1:]), gates[0].gate_hist)
                            count = sum(gate.gate_count for gate in gates)
                            mlp_gate = gate_stats(hist, count)
                    #: The projection share of the step. The numerator is the low-bit calls'
                    #: own forward FLOPs; a checkpointed segment runs its forward twice (the
                    #: replay is the second), so the raw count is halved before dividing by
                    #: the body's six FLOPs per parameter per token per pass.
                    body = sum(
                        parameter.numel()
                        for name, parameter in model.named_parameters()
                        if name.startswith("blocks")
                    )
                    replay = 2.0 if config.train.grad_checkpoint else 1.0
                    gemm_share = (
                        lowbit_total.get("flops", 0)
                        / replay
                        / (6.0 * body * tokens_seen * config.model.loop_factor)
                        if tokens_seen and body
                        else 0.0
                    )
                    flip_stats = optimizer.stats() if hasattr(optimizer, "stats") else None
                    if model.selfcost is not None:
                        #: Re-read the measured anchors at the eval boundary. File cannot move
                        #: without a structural delete; memory is the run's peak so far.
                        from ..model.bits import buckets_of, file_size_mb, weight_bits_for

                        weight_bits = weight_bits_for(config.model.weight_qat)
                        model.selfcost.set_cost(
                            mem_mb=(
                                torch.cuda.max_memory_allocated(self.device) / 2**20
                                if self.device.type == "cuda"
                                else None
                            ),
                            file_mb=file_size_mb(
                                buckets_of(model),
                                weight_bits=weight_bits,
                                factor_bits=config.model.factor_bits,
                            ),
                        )
                    #: Boundary-only read+zero of the clip window accumulators: the
                    #: one sync the reporting costs, beside `int(clip.scaled)` below.
                    clip_window = clip.snapshot_window() if clip is not None else None
                    journal.write(
                        "eval",
                        step=step,
                        loss=round(loss, 6),
                        bpb=round(bpb(loss, eval_bytes), 6),
                        bpb_avg=average_bpb,
                        flip_total=(flip_stats["flips"] if flip_stats is not None else None),
                        flip_reversals_total=(
                            flip_stats["reversals"] if flip_stats is not None else None
                        ),
                        flip_ever_frac=(
                            round(flip_stats["ever"] / flip_stats["numel"], 6)
                            if flip_stats is not None and flip_stats["numel"]
                            else None
                        ),
                        flip_scale=(flip_stats["scales"] if flip_stats is not None else None),
                        weight_avg_updates=(average.updates if average is not None else None),
                        lowbit_gemm_share=round(gemm_share, 4),
                        lowbit_calls=lowbit_total.get("calls", 0),
                        lowbit_quantise=sum(
                            value
                            for key, value in lowbit_total.items()
                            if key.startswith("quantise_")
                        ),
                        param_clip_scaled=(int(clip.scaled) if clip is not None else None),
                        param_clip_worst=(float(clip.worst) if clip is not None else None),
                        param_clip_window_steps=(
                            clip_window["steps"] if clip_window is not None else None
                        ),
                        param_clip_frac=(
                            round(float(clip_window["frac"]), 4)
                            if clip_window is not None
                            else None
                        ),
                        param_clip_top8=(clip_window["top8"] if clip_window is not None else None),
                        param_clip_groups=(
                            clip_window["groups"] if clip_window is not None else None
                        ),
                        state_absmax=round(model.state_absmax, 4),
                        activation_store=config.model.activation_store,
                        fp4_act_store=counters.counts.get("fp4_act_store", 0),
                        counters=counters.snapshot(),
                        selfcost=(model.selfcost.summary() if model.selfcost is not None else None),
                        peak_gib=(
                            round(torch.cuda.max_memory_allocated(self.device) / 2**30, 3)
                            if self.device.type == "cuda"
                            else None
                        ),
                        memory=memory,
                        gate=mlp_gate,
                        keystore=eval_store,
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
                    #: The journal reaches the checkpoint's step before the
                    #: checkpoint does, so a resume never replays a step the
                    #: journal cannot account for.
                    journal.flush()
                    save(
                        checkpoint_path,
                        model=model,
                        optimizer=optimizer,
                        step=done,
                        config=config,
                        corpus=corpus,
                        code=getattr(self, "code", None),
                        average=(
                            average.state() if average is not None and average.updates else None
                        ),
                        clip=(clip.state() if clip is not None else None),
                        rng=rng_state(),
                        #: One file is all a resume needs; a pass curve at intermediate steps
                        #: needs the artifact, not the final weights. Env-gated so an ordinary
                        #: run pays no disk for copies nobody measured. The save writes it
                        #: under its own lock, so a copy can never hold another save's step.
                        copy_to=(
                            out / f"ckpt_step{done}.pt"
                            if os.environ.get("DORMOUSE_CKPT_COPY", "")
                            else None
                        ),
                    )
            body = sum(
                parameter.numel()
                for name, parameter in model.named_parameters()
                if name.startswith("blocks")
            )
            replay = 2.0 if config.train.grad_checkpoint else 1.0
            #: One line per run for the arithmetic: the share the low-bit projections
            #: actually reached, and how many quantiser kernels paid for it. A run can
            #: never silently use the wrong branch without this line disagreeing.
            journal.write(
                "lowbit",
                mode=config.model.lowbit_mode,
                gemm_share=round(
                    lowbit_total.get("flops", 0)
                    / replay
                    / (6.0 * body * tokens_seen * config.model.loop_factor)
                    if tokens_seen and body
                    else 0.0,
                    4,
                ),
                calls=lowbit_total.get("calls", 0),
                quantiser_kernels=sum(
                    value for key, value in lowbit_total.items() if key.startswith("quantise_")
                ),
                tokens=tokens_seen,
            )
            flip_end = optimizer.stats() if hasattr(optimizer, "stats") else None
            journal.write(
                "end",
                step=total,
                flip_total=(flip_end["flips"] if flip_end is not None else None),
                flip_reversals_total=(flip_end["reversals"] if flip_end is not None else None),
                flip_ever_frac=(
                    round(flip_end["ever"] / flip_end["numel"], 6)
                    if flip_end is not None and flip_end["numel"]
                    else None
                ),
                lowbit_gemm_share=round(
                    lowbit_total.get("flops", 0)
                    / replay
                    / (6.0 * body * tokens_seen * config.model.loop_factor)
                    if tokens_seen and body
                    else 0.0,
                    4,
                ),
                lowbit_calls=lowbit_total.get("calls", 0),
                lowbit_quantise=sum(
                    value for key, value in lowbit_total.items() if key.startswith("quantise_")
                ),
                param_clip_scaled=(int(clip.scaled) if clip is not None else None),
                param_clip_window_steps=(clip_window["steps"] if clip_window is not None else None),
                param_clip_frac=(
                    round(float(clip_window["frac"]), 4) if clip_window is not None else None
                ),
                param_clip_top8=(clip_window["top8"] if clip_window is not None else None),
                param_clip_groups=(clip_window["groups"] if clip_window is not None else None),
                peak_gib=(
                    round(torch.cuda.max_memory_allocated(self.device) / 2**30, 3)
                    if self.device.type == "cuda"
                    else None
                ),
            )
        finally:
            journal.close()

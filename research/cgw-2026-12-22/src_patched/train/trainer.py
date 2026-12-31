"""The loop: deterministic batches -> step -> journal -> periodic eval and checkpoint.

The journal is the run record: every judged number lands in `run.jsonl`. Resume
means the same batches, because `TokenBin` derives a window from `(seed, step)`
alone. Counters prove each enabled mechanism reported instead of training inert.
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
from ..model.clamp import alpha_clamped, reset_alpha_clamped
from ..model.model import DormouseModel
from ..optim import ADAMW_BETAS, WEIGHT_DECAY, build_optimizer
from .checkpoint import FILENAME, corpus_stamp, load, rng_state, save, warm_start
from .code_identity import code_identity
from .dist import GradSync, Topology, probe_topology, refuse_graph_distributed, resolve_topology
from .ema import WeightAverage
from .gate import BaseGate
from .gradclip import PerParamClip
from .graph import GraphStep
from .resume import preflight, restore
from .schedule import bits_at, lr_at, parse_bits_schedule
from .step import train_step
from .wiring import wire

__all__ = ["Trainer"]

#: Records buffered between journal flushes on the run-lifetime handle.
#: A kill loses at most this many unflushed records; the checkpoint
#: cadence bounds re-training to the same window. See ENGINE-PRO R5.
JOURNAL_FLUSH_EVERY = 50


def _journal_call(journal: Journal, name: str, **kwargs: Any) -> None:
    #: The buffered-handle API (`begin`/`flush`/`close`) landed with the
    #: Phase 1 core journal; an older core writes per record, which needs
    #: no flush and tolerates a missing close, so absence is a no-op.
    method = getattr(journal, name, None)
    if callable(method):
        method(**kwargs)


def _graph_optimizer(
    model: DormouseModel, *, lr: float, device: torch.device
) -> torch.optim.Optimizer:
    """The captured step's AdamW: eager betas and decay, tensor lr, capturable."""
    # capturable keeps the step counter in a tensor (`.item()` would synchronise
    # during capture); a tensor lr keeps the schedule live inside the capture.
    return torch.optim.AdamW(
        model.parameters(),
        lr=torch.tensor(lr, device=device),
        betas=ADAMW_BETAS,
        weight_decay=WEIGHT_DECAY,
        capturable=True,
    )


class _RankJournal(Journal):
    """Rank>0's no-op journal: rank0 owns the canonical `run.jsonl`.

    Same write/begin/flush/close surface, so no write site branches on rank.
    """

    def write(self, kind: str, **fields: Any) -> dict[str, Any]:
        return {}

    def begin(self, *, flush_every: int = 50) -> Journal:
        return self

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass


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

        `init_from` warm-starts the weights without optimizer state or step count.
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
        #: be decided after the default rather than on the raw argument. An empty
        #: string is the same "pick one" the CLI parser normalizes to None.
        if device == "":
            device = None
        topology = resolve_topology()
        if topology.world_size > 1:
            #: torchrun's LOCAL_RANK owns the card on a multi-rank launch; an
            #: explicit conflicting device would silently put two ranks on one.
            requested = "" if device is None else str(device)
            if requested not in ("", "cuda", f"cuda:{topology.local_rank}"):
                raise LoudError(
                    f"device {requested} conflicts with LOCAL_RANK={topology.local_rank}",
                    "let the launch pick the device, or pass cuda:<LOCAL_RANK>",
                )
            #: Probe before the claim: it resolves the per-card key and pins the
            #: CUDA device (set_device) for this rank.
            topology = probe_topology(topology)
            device = str(topology.device)
        resolved = str(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if resolved.startswith("cuda"):
            _claim(
                config.train.out,
                #: World=1 keeps the base claim file every existing run and
                #: preflight read; a multi-rank launch claims one file per card.
                device_key=topology.device_key if topology.world_size > 1 else None,
            )
        #: The held-out split's own bytes per token, not the training stream's: they
        #: differ by 3.3% on the 100M mix, which is 3.3% on every reported BPB.
        self.heldout_bytes = heldout_bytes_per_token(
            config.data.heldout, config.train.bytes_per_token
        )
        self.device = torch.device(resolved)
        #: The launch shape the step path reads: world=1 is a plain singleton.
        self.topology = (
            topology if topology.world_size > 1 else Topology(1, 0, 0, self.device, "none")
        )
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
        #: The flat grad sync of a multi-rank launch; None at world=1.
        self.grad_sync: GradSync | None = None
        self.initial: Path | None = None
        #: The journal of the running loop, so `run` can close its lifetime
        #: handle on every exit path (normal end, stop, exception).
        self._journal: Journal | None = None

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
        """Build the model, optimizer, gradient cap and weight average for this run."""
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
        initial = Path(self.init_from) if self.init_from is not None else config.train.init_from
        if initial is not None:
            warm_start(model, load(initial, allow_code_drift=self.allow_code_drift).model)
            model.checkpoint_id = str(initial)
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
        clip = (
            PerParamClip(
                model.parameters(),
                multiple=config.train.param_clip,
                decay=config.train.param_clip_decay,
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
        #: One flat fp32 buffer for every trainable grad (ternary scales included)
        #: and the rank-uniform MIN flag; world=1 keeps the old path untouched.
        self.grad_sync = (
            GradSync(
                list(model.parameters()),
                enabled=True,
                world=self.topology.world_size,
                device=self.device,
            )
            if self.topology.world_size > 1
            else None
        )
        self.model = model
        self.optimizer = optimizer
        self.clip = clip
        self.average = average
        self.initial = initial
        return model, optimizer, clip, average, type(optimizer).__name__

    def run(self) -> None:
        """Train until the budget; the journal handle closes on every exit path."""
        try:
            self._run_loop()
        finally:
            if self._journal is not None:
                _journal_call(self._journal, "close")

    def _run_loop(self) -> None:
        """The training loop body; `run` owns the journal's lifetime around it."""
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
        rank0 = self.topology.rank == 0
        #: Rank0 owns the canonical journal (WAVE2-DDP B6); rank>0 writes through
        #: a no-op shim so the write sites below stay rank-blind.
        journal = Journal.open(out / "run.jsonl") if rank0 else _RankJournal(path=out / "run.jsonl")
        self._journal = journal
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
        #: Manual grad sync sits between replay and optimizer; a replay runs kernels
        #: only, so the collective could never fire (WAVE2-DDP B4).
        refuse_graph_distributed(self.topology.world_size, cuda_graph=config.train.cuda_graph)
        model, optimizer, clip, average, engine = self.build(total)
        initial = self.initial
        start = 0
        checkpoint_path = out / FILENAME
        preflight(out, resume=self.resume, init_from=self.init_from)
        if self.resume:
            start, loaded = restore(
                checkpoint_path,
                #: rank>0 never writes the canonical journal: truncate_journal appends
                #: its resume marker and restore reopens the file. A path that never
                #: exists makes both no-ops (checkpoint.py checks existence first).
                out / "run.jsonl" if rank0 else out / f".rank{self.topology.rank}.jsonl",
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
            if rank0:
                journal = loaded
            self._journal = journal
        #: One buffered handle for the whole run, opened only after a resume
        #: has settled which journal object is live (restore may reopen it).
        #: Flushes happen every JOURNAL_FLUSH_EVERY records, before each
        #: checkpoint save below, and at the close in `run`.
        _journal_call(journal, "begin", flush_every=JOURNAL_FLUSH_EVERY)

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
        cgw_mode = (os.environ.get("CGW_MODE") or "none").strip().lower()
        cgw_weights = None
        cgw_H = None
        self.cgw_info: dict[str, Any] = {"mode": cgw_mode}
        if cgw_mode != "none":
            if cgw_mode not in ("variance", "excess"):
                raise LoudError(
                    f"unknown CGW_MODE={cgw_mode!r}",
                    "use 'variance' (w ~ 1/(eps+H)) or 'excess' (w ~ relu(CE-H))",
                )
            import numpy as _np

            hpath = os.environ.get("CGW_H", "")
            if not hpath or not Path(hpath).exists():
                raise LoudError(
                    f"CGW_MODE={cgw_mode} needs CGW_H pointing at H_train.bin, got {hpath!r}",
                    "build H_train.bin (float32 [steps*span]) with tools/cgw_train_ppm",
                )
            span_h = config.model.seq_len * config.train.pack_docs
            arr = _np.fromfile(hpath, dtype=_np.float32)
            need = int(total) * span_h
            if arr.size < need:
                raise LoudError(
                    f"CGW_H holds {arr.size} floats, need {need} for {total} steps x {span_h}",
                    "rebuild H for the full budget",
                )
            H = _np.array(arr[:need].reshape(int(total), span_h), dtype=_np.float64)
            shuffled = bool(os.environ.get("CGW_SHUFFLE", ""))
            if shuffled:
                rng = _np.random.default_rng(int(os.environ.get("CGW_SHUFFLE_SEED", "12345")))
                perm = rng.permutation(span_h)
                H = H[:, perm]
            self.cgw_info.update(
                {
                    "H_path": hpath,
                    "shuffle": shuffled,
                    "shuffle_seed": int(os.environ.get("CGW_SHUFFLE_SEED", "12345")),
                    "positions": need,
                    "H_mean": float(H.mean()),
                    "H_min": float(H.min()),
                    "H_max": float(H.max()),
                    "H_p50": float(_np.percentile(H, 50)),
                    "H_p99": float(_np.percentile(H, 99)),
                }
            )
            if cgw_mode == "variance":
                eps = float(os.environ.get("CGW_EPS", "1.0"))
                W = 1.0 / (eps + H)
                W = W / W.mean(axis=1, keepdims=True)
                cgw_weights = torch.from_numpy(W.astype(_np.float32))
                self.cgw_info.update(
                    {
                        "eps": eps,
                        "w_mean": float(W.mean()),
                        "w_min": float(W.min()),
                        "w_max": float(W.max()),
                        "row_mean_max_abs_err": float(_np.abs(W.mean(axis=1) - 1.0).max()),
                        "zero_weight_frac": float((W == 0.0).mean()),
                    }
                )
                del W
            else:
                cgw_H = torch.from_numpy(H.astype(_np.float32))
            del H, arr
            counters.enable(
                "cgw",
                counter="cgw_steps",
                why=f"each training step must apply CGW {cgw_mode} weights",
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
            world_size=self.topology.world_size,
            rank=self.topology.rank,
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
            weight_bits_schedule=config.model.weight_bits_schedule or None,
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
                distributed=self.topology.world_size > 1,
                cgw_mode=cgw_mode,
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
        #: Eager-path bad-step tensors awaiting the next boundary read. The
        #: graph path never appends: its result tensors alias the captured
        #: step's static buffers, which the next replay overwrites.
        pending_bad: list[torch.Tensor] = []
        body = sum(
            parameter.numel()
            for name, parameter in model.named_parameters()
            if name.startswith("blocks")
        )
        replay = 2.0 if config.train.grad_checkpoint else 1.0

        def gemm_share(seen: int) -> float:
            """Projection share: low-bit forward FLOPs over the body's 6 per param-token-pass."""
            return (
                round(
                    lowbit_total.get("flops", 0)
                    / replay
                    / (6.0 * body * seen * config.model.loop_factor),
                    4,
                )
                if seen and body
                else 0.0
            )

        def quantised(stats: dict[str, int]) -> int:
            return sum(value for key, value in stats.items() if key.startswith("quantise_"))

        def score() -> float:
            return heldout_loss(
                model,
                heldout_bin,
                batches=config.train.eval_batches,
                batch=config.train.batch,
                seq_len=config.model.seq_len,
                seed=config.train.seed,
                device=self.device,
            )

        def save_now(at: int, *, copy: bool = False) -> Path | None:
            """The one checkpoint write: rank0 only, journal already flushed."""
            if not rank0:
                return None
            return save(
                checkpoint_path,
                model=model,
                optimizer=optimizer,
                step=at,
                config=config,
                corpus=corpus,
                code=getattr(self, "code", None),
                average=(average.state() if average is not None and average.updates else None),
                clip=(clip.state() if clip is not None else None),
                rng=rng_state(),
                #: Env-gated pass-curve copy, written under the save's own lock.
                copy_to=(
                    out / f"ckpt_step{at}.pt"
                    if copy and os.environ.get("DORMOUSE_CKPT_COPY", "")
                    else None
                ),
            )

        for step in range(start, total):
            #: Checked before the step's work, not at an eval boundary: a stop that waits
            #: for an eval is a stop whose tool times out, and an operator who then kills
            #: the process loses the run. `stop_at.py` waits fifteen minutes for it.
            if self.stop.set:
                _journal_call(journal, "flush")
                saved = save_now(step)
                journal.write("stop", step=step, signal=self.stop.name(), saved=saved is not None)
                return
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
                    mx, my = train_bin.batch(window, config.train.batch, span, config.train.seed)
                xs.append(mx)
                ys.append(my)
            x = xs[0] if config.train.accum == 1 else torch.stack(xs)
            y = ys[0] if config.train.accum == 1 else torch.stack(ys)
            mask = (
                None if not masks else (masks[0] if config.train.accum == 1 else torch.stack(masks))
            )
            cgw_t = None
            if cgw_mode == "variance":
                assert cgw_weights is not None
                cgw_t = cgw_weights[step]
            elif cgw_mode == "excess":
                assert cgw_H is not None
                cgw_t = cgw_H[step]
            if graph is not None:
                result = graph.step(x, y, lr=lr, cgw=cgw_t)
            else:
                eager_mask = None if mask is None else mask.to(self.device)
                eager_fixed_mass = None
                eager_h = None
                if cgw_mode == "variance":
                    assert cgw_t is not None
                    eager_mask = cgw_t.reshape(x.shape[0], span).to(self.device)
                    eager_fixed_mass = float(span)
                elif cgw_mode == "excess":
                    assert cgw_t is not None
                    eager_h = cgw_t.to(self.device)
                result = train_step(
                    model,
                    optimizer,
                    x.to(self.device),
                    y.to(self.device),
                    clip=config.train.grad_clip,
                    mask=eager_mask,
                    counters=counters,
                    param_clip=clip,
                    dist=self.grad_sync,
                    fixed_mass=eager_fixed_mass,
                    cgw_h=eager_h,
                )
            if cgw_mode != "none":
                counters.count("cgw_steps")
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
            #: No `counters.check()` per step: it runs at eval boundaries
            #: with the loss read below, so a mechanism that never reports
            #: surfaces at the next boundary instead of mid-interval.
            step_s = time.perf_counter() - began
            tokens_seen += result.tokens
            done = step + 1
            is_boundary = done % config.train.eval_every == 0 or done == total
            #: The one boundary read of this interval: step loss/norm reach
            #: the host only here (one stacked copy), together with the
            #: interval's bad-step total and the deferred counters check.
            #: Off-boundary step records carry null loss/norm by design.
            boundary_loss: float | None = None
            boundary_norm: float | None = None
            nan_delta = 0
            if graph is None and isinstance(result.loss, torch.Tensor):
                bad_steps = getattr(result, "bad_steps", None)
                if isinstance(bad_steps, torch.Tensor):
                    pending_bad.append(bad_steps)
            if is_boundary:
                if graph is not None:
                    read_values = getattr(graph, "boundary_values", None)
                    if callable(read_values):
                        boundary_loss, boundary_norm, nan_delta = read_values()
                elif isinstance(result.loss, torch.Tensor):
                    bad_total = (
                        torch.stack(pending_bad).sum()
                        if pending_bad
                        else torch.zeros((), device=result.loss.device)
                    )
                    values = torch.stack(
                        [result.loss.double(), result.grad_norm.double(), bad_total.double()]
                    ).tolist()
                    boundary_loss, boundary_norm = values[0], values[1]
                    nan_delta = round(values[2])
                    pending_bad.clear()
                if nan_delta:
                    counters.count("nan_guard", nan_delta)
            if is_boundary:
                counters.check()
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
                lowbit_quantise=quantised(step_lowbit) or None,
            )
            if gate is not None and done % config.train.gate_every == 0:
                gate.check(done, journal)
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
                loss = score()
                #: The average is the checkpoint the save writes, so eval scores the same
                #: weights: the live weights are put back immediately after.
                average_bpb = None
                if average is not None and average.updates:
                    live = {
                        name: value.detach().clone() for name, value in model.state_dict().items()
                    }
                    average.copy_to(model)
                    average_loss = score()
                    model.load_state_dict(live)
                    average_bpb = round(bpb(average_loss, eval_bytes), 6)
                if bool(alpha_clamped(model)):
                    journal.write("alpha_clamped", step=done)
                    reset_alpha_clamped(model)

                #: AttnRes telemetry: the one host read of the device-side gate
                #: accumulators and per-pass CEs, taken at this eval boundary
                #: only (never per step), like the boundary loss read above.
                attnres_gamma_mean: float | None = None
                attnres_gamma_absmax: float | None = None
                attnres_pass_ce: list[float] | None = None
                if config.model.attnres:
                    if model._gamma_sum is not None and model._gamma_elems:
                        attnres_gamma_mean = round(float(model._gamma_sum) / model._gamma_elems, 6)
                        attnres_gamma_absmax = (
                            round(float(model._gamma_absmax), 6)
                            if model._gamma_absmax is not None
                            else None
                        )
                    if model._pass_ce:
                        attnres_pass_ce = [round(float(value), 6) for value in model._pass_ce]
                journal.write(
                    "eval",
                    step=step,
                    loss=round(loss, 6),
                    bpb=round(bpb(loss, eval_bytes), 6),
                    bpb_avg=average_bpb,
                    weight_avg_updates=(average.updates if average is not None else None),
                    lowbit_gemm_share=gemm_share(tokens_seen),
                    lowbit_calls=lowbit_total.get("calls", 0),
                    lowbit_quantise=quantised(lowbit_total),
                    param_clip_scaled=(int(clip.scaled) if clip is not None else None),
                    param_clip_worst=(float(clip.worst) if clip is not None else None),
                    state_absmax=round(model.state_absmax, 4),
                    attnres_gamma_mean=attnres_gamma_mean,
                    attnres_gamma_absmax=attnres_gamma_absmax,
                    attnres_pass_ce=attnres_pass_ce,
                    activation_store=config.model.activation_store,
                    fp4_act_store=counters.counts.get("fp4_act_store", 0),
                    counters=counters.snapshot(),
                    peak_gib=(
                        round(torch.cuda.max_memory_allocated(self.device) / 2**30, 3)
                        if self.device.type == "cuda"
                        else None
                    ),
                )
            if done % config.train.ckpt_every == 0 or done == total:
                #: The journal reaches this step before the checkpoint does,
                #: so a resume never replays a step the journal lacks.
                _journal_call(journal, "flush")
                if not os.environ.get("CGW_SKIP_CKPT", ""):
                    save_now(done, copy=True)
        #: One line per run for the arithmetic: the share the low-bit projections
        #: actually reached, and how many quantiser kernels paid for it. A run can
        #: never silently use the wrong branch without this line disagreeing.
        journal.write(
            "lowbit",
            mode=config.model.lowbit_mode,
            gemm_share=gemm_share(tokens_seen),
            calls=lowbit_total.get("calls", 0),
            quantiser_kernels=quantised(lowbit_total),
            tokens=tokens_seen,
        )
        journal.write(
            "end",
            step=total,
            lowbit_gemm_share=gemm_share(tokens_seen),
            lowbit_calls=lowbit_total.get("calls", 0),
            lowbit_quantise=quantised(lowbit_total),
            param_clip_scaled=(int(clip.scaled) if clip is not None else None),
            peak_gib=(
                round(torch.cuda.max_memory_allocated(self.device) / 2**30, 3)
                if self.device.type == "cuda"
                else None
            ),
        )

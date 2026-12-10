"""Grow and prune blocks during training: the structural half of "pick your own size".

Two operators, both established:

* GROW (Net2Net depth). On a held-out plateau, build a fresh block of the source
  block's kind, load the source's weights, add 1e-5 noise to every shadow, then zero the
  two residual-write scales (`attn.proj`/`attn.o_proj`, `mlp.down`). The inserted block
  is an exact identity at insert, so the loss is continuous; the write scales learn
  first, which is what breaks the symmetry. The source is the block with the largest
  parameter-gradient norm weighted by its usage gate.
* PRUNE (measured disuse). Each gated block multiplies its residual delta by a scalar
  gate in [0, 1]. A gate below `--prune-threshold` for `--prune-patience` steps, on a
  block older than `--min-event-gap`, is zeroed, probed, and the block is deleted.
  Zeroing is exact because the gate scales the delta; deletion changes no function.

A structural change invalidates Adam's moments, the graph and the loop geometry, so
events are spaced by at least `--min-event-gap` steps (default 1000). The checkpoint
records the exact kind list and gate state; a resume rebuilds that shape and refuses a
checkpoint whose weights do not match it byte for byte.

This is an experimental runner, not the production `Trainer`: it trades the captured
graph and weight average for the ability to change `model.blocks` between steps.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from dormouse_core.errors import LoudError
from dormouse_core.journal import Journal
from torch import nn

from dormouse_train.config import Config, expand_pattern
from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.eval.bpb import bpb, heldout_bytes_per_token, heldout_loss
from dormouse_train.model import lowbit_mm, quant
from dormouse_train.model.bits import buckets_of, file_size_mb
from dormouse_train.model.block import Block
from dormouse_train.model.model import DormouseModel
from dormouse_train.optim.adana import decay_groups
from dormouse_train.optim.muon import ADAMW_BETAS, WEIGHT_DECAY
from dormouse_train.train.checkpoint import corpus_stamp, truncate_journal
from dormouse_train.train.schedule import lr_at

__all__ = ["main"]

VERSION = 1
CKPT = "ckpt.pt"
NOISE = 1e-5
#: The write scales are zeroed, not scaled: Net2Net depth is exact identity at insert.
WRITE_ALPHA = 0.0

#: Resume-critical config keys: a resume may not move the run under its journal.
_KEYS = (
    ("model", "d_model"),
    ("model", "d_ffn"),
    ("model", "vocab"),
    ("model", "seq_len"),
    ("model", "weight_qat"),
    ("model", "ffn_tsct_rank"),
    ("model", "embed_rank"),
    ("model", "lowbit_mode"),
    ("data", "train"),
    ("data", "heldout"),
    ("data", "dtype"),
    ("train", "seed"),
    ("train", "batch"),
    ("train", "lr"),
    ("train", "schedule"),
    ("train", "warmup"),
    ("train", "grad_clip"),
)


def _plain(value: Any) -> Any:
    """Tensors, primitives and containers only, so `weights_only=True` can read it."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


class _GatedBlock(nn.Module):
    """A block whose residual delta is multiplied by one learned usage scalar."""

    def __init__(self, inner: Block, gate: float = 0.9999, born: int = 0) -> None:
        """Hold the block and its gate; the gate starts at the value the caller names."""
        super().__init__()
        self.inner = inner
        self.gate = nn.Parameter(torch.tensor(float(gate)))
        self.born_step = born
        self.low_steps = 0

    def forward(
        self,
        x: torch.Tensor,
        counters: Any = None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`x + g · (block(x) - x)`; at g=0 the block is identity, at g=1 the block."""
        out = self.inner(x, counters, positions)
        return x + self.gate.clamp(0.0, 1.0) * (out - x)

    def usage(self) -> float:
        """The gate actually in force, for the journal and the prune rule."""
        return float(self.gate.detach().clamp(0.0, 1.0))


def _gates(model: nn.Module) -> list[_GatedBlock]:
    """Every gated block, in stack order; empty for the fixed arm."""
    return [block for block in model.blocks if isinstance(block, _GatedBlock)]


def _write_modules(block: Block) -> list[nn.Module]:
    """The two projections that write the residual stream, whatever their storage."""
    found: list[nn.Module] = []
    for name, module in block.named_modules():
        if name in ("attn.proj", "attn.o_proj", "mlp.down"):
            found.append(module)
    return found


def _zero_writes(block: Block) -> None:
    """Make the block's residual delta exactly zero: Net2Net's identity at insert."""
    with torch.no_grad():
        for module in _write_modules(block):
            if hasattr(module, "scale"):
                module.scale.zero_()  # type: ignore[operator]
            elif hasattr(module, "scale_v"):
                module.scale_v.zero_()  # type: ignore[operator]
            elif hasattr(module, "weight") and isinstance(module.weight, torch.Tensor):
                module.weight.mul_(WRITE_ALPHA)


def _noise(block: Block, rng: torch.Generator) -> None:
    """Add tiny noise to the shadows so the copy does not start bit-identical."""
    with torch.no_grad():
        for parameter in block.parameters():
            if parameter.requires_grad:
                parameter.add_(
                    torch.randn(parameter.shape, generator=rng, device=parameter.device),
                    alpha=NOISE,
                )


def _make_optimizer(model: nn.Module, lr: float, gate_lr: float) -> torch.optim.Optimizer:
    """AdamW with the recipe's decay split and a separate, faster group for gates."""
    gate_ids = {id(block.gate) for block in _gates(model)}
    decay, no_decay = decay_groups(model)
    decay = [p for p in decay if id(p) not in gate_ids]
    no_decay = [p for p in no_decay if id(p) not in gate_ids]
    groups: list[dict[str, Any]] = [
        {"params": decay, "weight_decay": WEIGHT_DECAY, "lr": lr},
        {"params": no_decay, "weight_decay": 0.0, "lr": lr},
    ]
    if gate_ids:
        gates = [block.gate for block in _gates(model)]
        groups.append({"params": gates, "weight_decay": 0.0, "lr": gate_lr})
    return torch.optim.AdamW(groups, lr=lr, betas=ADAMW_BETAS)


def _states_by_id(optimizer: torch.optim.Optimizer) -> dict[int, dict[str, Any]]:
    """Adam state keyed by parameter identity, so an insert or delete cannot misplace it."""
    return {
        id(parameter): {key: value for key, value in state.items()}
        for group in optimizer.param_groups
        for parameter in group["params"]
        if (state := optimizer.state.get(parameter)) is not None
    }


def _rebuild_optimizer(
    model: nn.Module, old: torch.optim.Optimizer, lr: float, gate_lr: float
) -> torch.optim.Optimizer:
    """New optimizer after a shape change; surviving parameters keep their moments."""
    saved = _states_by_id(old)
    new = _make_optimizer(model, lr, gate_lr)
    live = {id(parameter) for parameter in model.parameters()}
    for parameter in model.parameters():
        state = saved.get(id(parameter))
        if state is not None and id(parameter) in live:
            new.state[parameter] = state
    return new


class _Runner:
    """One arm: build, step, evaluate, maybe restructure, checkpoint, resume."""

    def __init__(self, config: Config, args: argparse.Namespace) -> None:
        """Resolve the arm's starting shape and the structural policy."""
        self.config = config
        self.args = args
        self.device = torch.device(args.device)
        self.total = args.steps
        self.arm = args.arm
        self.gated = args.arm != "g0"
        self.grow_arm = args.arm in ("g1", "g2")
        self.prune_arm = args.arm == "g2"
        self.max_blocks = args.max_blocks
        self.gate_penalty = args.gate_penalty if args.arm == "g2" else 0.0
        self.data = TokenBin(config.data.train, config.data.dtype)
        self.heldout = TokenBin(config.data.heldout, config.data.dtype)
        self.heldout_bytes = heldout_bytes_per_token(
            config.data.heldout, config.train.bytes_per_token
        )
        self.out = Path(args.out or config.train.out)
        self.journal: Journal | None = None
        self.model: DormouseModel | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.step = 0
        self.tokens = 0
        self.nats = 0.0
        self.evals = 0
        self.best_bpb = float("inf")
        self.since_best = 0
        self.last_event = -(10**9)
        self.history: list[dict[str, Any]] = []
        self.signals: list[float] = []
        self.rng = torch.Generator(device="cpu").manual_seed(config.train.seed + 1)
        self.step_seconds = 0.0
        self.start_bpb: float | None = None
        self.corpus: dict[str, Any] | None = None

    # ------------------------------------------------------------------ build

    def _kinds(self) -> list[str]:
        """The starting stack: the production pattern, or its first block for G1/G2."""
        if self.arm == "g0":
            pattern = expand_pattern(self.config.model.attn_pattern, self.config.model.layers)
            return list(pattern)
        pattern = expand_pattern(self.config.model.attn_pattern, self.config.model.layers)
        return [pattern[0]]

    def _build(self, kinds: list[str], gated: bool) -> DormouseModel:
        """Build exactly `kinds`; the config is replaced, never mutated."""
        torch.manual_seed(self.config.train.seed)
        model_cfg = dataclasses.replace(
            self.config.model,
            layers=len(kinds),
            attn_pattern=tuple(kinds),
            loop_passes=1,
            loop_streams=1,
            delta_experts=0,
            loop_depth_sampling=False,
            adaptive_loop=False,
        )
        model = DormouseModel(model_cfg, grad_checkpoint=self.config.train.grad_checkpoint)
        if gated:
            model.blocks = nn.ModuleList(
                [_GatedBlock(block, born=0) for block in model.blocks]  # type: ignore[arg-type]
            )
        model.to(self.device)
        return model

    def _build_from_checkpoint(self, payload: dict[str, Any]) -> None:
        """Rebuild the checkpoint's exact shape and load it strictly."""
        structure = payload.get("structure")
        if not isinstance(structure, dict):
            raise LoudError("checkpoint has no structure record", "resume needs the block kinds")
        kinds = structure.get("kinds")
        gated = bool(structure.get("gated"))
        if not isinstance(kinds, list) or not kinds:
            raise LoudError(
                f"checkpoint structure kinds={kinds!r}", "a stack has at least one block"
            )
        self.model = self._build([str(kind) for kind in kinds], gated)
        self.gated = gated
        try:
            self.model.load_state_dict(payload["model"])
        except RuntimeError as exc:
            raise LoudError(
                f"checkpoint shape does not match its structure record: {exc}",
                "refusing to resume into a different stack; the structure is part of the run",
            ) from exc
        self.optimizer = _make_optimizer(self.model, self.config.train.lr, self.args.gate_lr)
        by_name = dict(self.model.named_parameters())
        for name, state in payload["optim"].items():
            parameter = by_name.get(name)
            if parameter is None:
                raise LoudError(
                    f"checkpoint optimizer state names {name!r}, absent from the rebuilt stack",
                    "the structure record and the weights disagree; do not resume",
                )
            self.optimizer.state[parameter] = {
                key: value.to(parameter.device) if torch.is_tensor(value) else value
                for key, value in state.items()
            }
        self.step = int(payload["step"])
        book = payload["state"]
        self.tokens = int(book["tokens"])
        self.nats = float(book["nats"])
        self.evals = int(book["evals"])
        self.best_bpb = float(book["best_bpb"])
        self.since_best = int(book["since_best"])
        self.last_event = int(book["last_event"])
        self.history = list(book["history"])
        self.start_bpb = book.get("start_bpb")
        if "grow_rng" in payload:
            self.rng.set_state(payload["grow_rng"])
        for block, low, born in zip(
            _gates(self.model), structure["low_steps"], structure["born_steps"], strict=True
        ):
            block.low_steps = int(low)
            block.born_step = int(born)
        torch.set_rng_state(payload["rng"])

    # ------------------------------------------------------------- checkpoints

    def _save(self) -> Path:
        """One atomic file: shape, weights, moments by name, gate history."""
        assert self.model is not None and self.optimizer is not None
        path = self.out / CKPT
        path.parent.mkdir(parents=True, exist_ok=True)
        names = {id(parameter): name for name, parameter in self.model.named_parameters()}
        optim: dict[str, dict[str, Any]] = {}
        for group in self.optimizer.param_groups:
            for parameter in group["params"]:
                state = self.optimizer.state.get(parameter)
                if state is not None:
                    optim[names[id(parameter)]] = {
                        key: value.detach().cpu() if torch.is_tensor(value) else value
                        for key, value in state.items()
                    }
        payload = {
            "version": VERSION,
            "step": self.step,
            "grow_rng": self.rng.get_state(),
            "config": _plain(dataclasses.asdict(self.config)),
            "structure": {
                "kinds": [(block.inner.is_gqa and "gqa") or "kda" for block in _gates(self.model)]
                if self.gated
                else [(block.is_gqa and "gqa") or "kda" for block in self.model.blocks],
                "gated": self.gated,
                "arm": self.arm,
                "low_steps": [block.low_steps for block in _gates(self.model)],
                "born_steps": [block.born_step for block in _gates(self.model)],
            },
            "model": self.model.state_dict(),
            "optim": optim,
            "state": {
                "tokens": self.tokens,
                "nats": self.nats,
                "evals": self.evals,
                "best_bpb": self.best_bpb,
                "since_best": self.since_best,
                "last_event": self.last_event,
                "history": self.history,
                "start_bpb": self.start_bpb,
            },
            "corpus": self.corpus,
            "rng": torch.get_rng_state(),
        }
        handle, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        os.close(handle)
        temporary = Path(name)
        try:
            torch.save(payload, temporary)
            (self.out / "ckpt.step").write_text(str(self.step), encoding="utf-8")
            os.replace(temporary, path)
            (self.out / "structure.jsonl").write_text(
                "".join(json.dumps(item, sort_keys=True) + "\n" for item in self.history),
                encoding="utf-8",
            )
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        return path

    def _checkpoint(self, event: str) -> None:
        """Save the resume point; the event name is for the operator, not the journal."""
        self._save()
        print(f"checkpoint at step {self.step} ({event})")

    def _load(self) -> None:
        """Read the checkpoint and restore the exact run, refusing a different shape."""
        path = self.out / CKPT
        if not path.exists():
            raise LoudError(f"no checkpoint at {path}", "train first, or drop --resume")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("version") != VERSION:
            raise LoudError(
                f"checkpoint version {payload.get('version')!r}, this runner reads {VERSION}",
                "use the runner that wrote it",
            )
        stamp = corpus_stamp(self.config.data.train)
        if payload.get("corpus") != stamp:
            raise LoudError(
                "resume would read a different token stream",
                f"checkpoint {payload.get('corpus')}, current {stamp}",
            )
        saved = payload.get("config", {})
        now = dataclasses.asdict(self.config)
        changed = []
        for section, key in _KEYS:
            old = saved.get(section, {}).get(key)
            new = now[section][key]
            if isinstance(new, Path):
                old, new = None if old is None else str(old), str(new)
            if old != new:
                changed.append(f"{section}.{key}: checkpoint={old!r}, config={new!r}")
        if changed:
            raise LoudError(
                "resume would mix two configs:\n  " + "\n  ".join(changed),
                "use the config that wrote it",
            )
        if payload["structure"].get("arm") != self.arm:
            raise LoudError(
                f"checkpoint is arm {payload['structure'].get('arm')!r}, this is {self.arm!r}",
                "resume the arm that wrote the checkpoint",
            )
        self._build_from_checkpoint(payload)
        self.journal = Journal.open(self.out / "run.jsonl")
        #: Journal steps are completed-step numbers, so the checkpoint's own event is
        #: kept and only a crash's later lines are dropped.
        truncate_journal(self.out / "run.jsonl", self.step + 1)
        self.journal = Journal.open(self.out / "run.jsonl")
        print(f"resumed {self.arm} at step {self.step}: {len(self.model.blocks)} blocks")

    # ------------------------------------------------------------------ losses

    def _probe(self) -> float:
        """Mean held-out loss on one fixed window, for before/after continuity."""
        assert self.model is not None
        x, y = self.heldout.eval_batch(0, self.config.train.batch, self.config.model.seq_len)
        was = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                return float(self.model.loss(x.to(self.device), y.to(self.device)))
        finally:
            self.model.train(was)

    def _evaluate(self) -> float:
        """Held-out BPB over the configured number of disjoint windows."""
        assert self.model is not None
        loss = heldout_loss(
            self.model,
            self.heldout,
            batches=self.config.train.eval_batches,
            batch=self.config.train.batch,
            seq_len=self.config.model.seq_len,
            seed=self.config.train.seed,
            device=self.device,
        )
        return bpb(loss, self.heldout_bytes)

    def _params(self) -> int:
        assert self.model is not None
        return sum(parameter.numel() for parameter in self.model.parameters())

    def _file_mb(self) -> float:
        assert self.model is not None
        return file_size_mb(buckets_of(self.model), weight_bits=2, factor_bits=2)

    def _gate_values(self) -> list[float]:
        return [block.usage() for block in _gates(self.model)] if self.model is not None else []

    # ------------------------------------------------------------- structural ops

    def _grow(self, step: int) -> None:
        """Duplicate the highest-signal block as an exact identity, then save the shape."""
        assert self.model is not None
        source = 0
        if self.signals:
            weighted = [
                signal * (block.usage() if isinstance(block, _GatedBlock) else 1.0)
                for signal, block in zip(self.signals, self.model.blocks, strict=True)
            ]
            source = max(range(len(weighted)), key=weighted.__getitem__)
        source_block = self.model.blocks[source]
        inner = source_block.inner if isinstance(source_block, _GatedBlock) else source_block
        assert isinstance(inner, Block)
        before = self._probe()
        kind = "gqa" if inner.is_gqa else "kda"
        new_inner = Block(self.model.config, kind)
        new_inner.load_state_dict(inner.state_dict())
        _noise(new_inner, self.rng)
        _zero_writes(new_inner)
        new_inner.to(self.device)
        if self.gated:
            new_block: nn.Module = _GatedBlock(new_inner, gate=0.9999, born=step).to(self.device)
        else:
            new_block = new_inner
        self.model.blocks.insert(source + 1, new_block)
        self.optimizer = _rebuild_optimizer(
            self.model, self.optimizer, self.config.train.lr, self.args.gate_lr
        )
        after = self._probe()
        self._record(step, "grow", source, before, after)
        self._checkpoint("grow")

    def _prune(self, step: int, index: int) -> None:
        """Zero the gate, probe the identity, delete the block, probe again."""
        assert self.model is not None
        before = self._probe()
        block = self.model.blocks[index]
        assert isinstance(block, _GatedBlock)
        with torch.no_grad():
            block.gate.zero_()
        identity = self._probe()
        del self.model.blocks[index]
        self.optimizer = _rebuild_optimizer(
            self.model, self.optimizer, self.config.train.lr, self.args.gate_lr
        )
        after = self._probe()
        self._record(step, "prune", index, before, after, identity=identity)
        self._checkpoint("prune")

    def _record(
        self,
        step: int,
        kind: str,
        index: int,
        before: float,
        after: float,
        identity: float | None = None,
    ) -> None:
        """Journal one event with its continuity evidence and the new shape's bill."""
        assert self.model is not None and self.journal is not None
        event = {
            "kind": kind,
            "step": step,
            "index": index,
            "blocks": len(self.model.blocks),
            "params": self._params(),
            "file_mb": round(self._file_mb(), 3),
            "before": before,
            "after": after,
            "delta": after - before,
            "gates": [round(value, 5) for value in self._gate_values()],
        }
        if identity is not None:
            event["at_zero_gate"] = identity
            event["close_delta"] = identity - before
            event["delete_delta"] = after - identity
        self.history.append(event)
        print(
            f"{kind} at step {step}: blocks={event['blocks']} params={event['params']:,} "
            f"loss {before:.6f}->{after:.6f} (d={event['delta']:+.2e})"
            + (f" zeroed={identity:.6f}" if identity is not None else "")
        )
        self.last_event = step
        if kind == "grow":
            for block in _gates(self.model):
                if block.born_step == step:
                    block.low_steps = 0

    # ------------------------------------------------------------------- the loop

    def _train_step(self, x: torch.Tensor, y: torch.Tensor, measure: bool) -> tuple[float, float]:
        """One AdamW step with the optional gate cost; return (loss, grad norm)."""
        assert self.model is not None and self.optimizer is not None
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        quant.prepare(self.model)
        lowbit_mm.prepare(self.model)
        device_type = self.device.type
        with quant.deferred_scale():
            with torch.autocast(
                device_type=device_type, dtype=torch.bfloat16, enabled=device_type == "cuda"
            ):
                loss = self.model.loss(x, y)
                total = loss + self.gate_penalty * sum(
                    block.gate.clamp(0.0, 1.0) for block in _gates(self.model)
                )
            total.backward()
            quant.scale_grads(self.model)
        grads = [
            parameter.grad for parameter in self.model.parameters() if parameter.grad is not None
        ]
        finite = bool(torch.isfinite(loss).all())
        if finite and grads:
            finite = bool(torch.stack([torch.isfinite(grad).all() for grad in grads]).all())
        if not finite:
            self.optimizer.zero_grad(set_to_none=False)
            return float("nan"), 0.0
        if measure:
            self.signals = []
            for block in self.model.blocks:
                parts = [
                    parameter.grad for parameter in block.parameters() if parameter.grad is not None
                ]
                squared = sum(float(part.detach().float().pow(2).sum()) for part in parts)
                self.signals.append(math.sqrt(squared))
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.train.grad_clip)
        self.optimizer.step()
        with torch.no_grad():
            for block in _gates(self.model):
                block.gate.clamp_(0.0, 1.0)
                if block.usage() < self.args.prune_threshold:
                    block.low_steps += 1
                else:
                    block.low_steps = 0
        return float(loss.detach()), float(norm)

    def run(self) -> dict[str, Any]:
        """Walk to `--steps`, restructuring at eval boundaries, then report."""
        config = self.config
        self.out.mkdir(parents=True, exist_ok=True)
        if self.args.resume:
            self._load()
            start = self.step
            self.journal = Journal.open(self.out / "run.jsonl")
        else:
            if (self.out / CKPT).exists():
                raise LoudError(
                    f"{self.out / CKPT} exists and this is a fresh run",
                    "pass --resume, or point --out at a new directory",
                )
            self.model = self._build(self._kinds(), self.gated)
            self.optimizer = _make_optimizer(self.model, config.train.lr, self.args.gate_lr)
            self.journal = Journal.open(self.out / "run.jsonl")
            start = 0
        assert self.model is not None and self.optimizer is not None and self.journal is not None
        self.corpus = corpus_stamp(config.data.train)
        if start == 0:
            self.journal.write(
                "start",
                arm=self.arm,
                steps=self.total,
                kinds=[(block.inner.is_gqa and "gqa") or "kda" for block in _gates(self.model)]
                if self.gated
                else [(block.is_gqa and "gqa") or "kda" for block in self.model.blocks],
                blocks=len(self.model.blocks),
                params=self._params(),
                gated=self.gated,
                gate_penalty=self.gate_penalty,
                seed=config.train.seed,
                corpus=self.corpus,
                device=str(self.device),
            )
            self._checkpoint("start")
        if self.total < self.step:
            raise LoudError(
                f"--steps {self.total} is behind the resumed step {self.step}",
                "pass the absolute horizon",
            )
        for step in range(self.step, self.total):
            began = time.perf_counter()
            x, y = self.data.batch(
                step, config.train.batch, config.model.seq_len, config.train.seed
            )
            fraction = lr_at(
                step,
                self.total,
                1.0,
                schedule=config.train.schedule,
                warmup=config.train.warmup,
                min_ratio=0.0,
            )
            for group in self.optimizer.param_groups:
                group["lr"] = (
                    self.args.gate_lr * fraction
                    if group["params"]
                    and id(group["params"][0]) in {id(b.gate) for b in _gates(self.model)}
                    else config.train.lr * fraction
                )
            done = step + 1
            measure = done % config.train.eval_every == 0
            loss, norm = self._train_step(x.to(self.device), y.to(self.device), measure)
            self.step = done
            self.tokens += int(x.numel())
            self.nats += loss * int(x.numel())
            self.step_seconds += time.perf_counter() - began
            self.journal.write(
                "step",
                step=done,
                loss=round(loss, 6),
                grad_norm=round(norm, 4),
                lr=round(config.train.lr * fraction, 8),
                tok_s=round(int(x.numel()) / max(time.perf_counter() - began, 1e-9), 1),
                blocks=len(self.model.blocks),
                params=self._params(),
                gates=[round(value, 5) for value in self._gate_values()] or None,
            )
            if done % config.train.eval_every == 0:
                value = self._evaluate()
                if self.start_bpb is None:
                    self.start_bpb = value
                improved = value < self.best_bpb - self.args.grow_min_delta
                self.best_bpb = min(self.best_bpb, value)
                self.since_best = 0 if improved else self.since_best + 1
                self.evals += 1
                self.journal.write(
                    "eval",
                    step=done,
                    bpb=round(value, 6),
                    best=round(self.best_bpb, 6),
                    since_best=self.since_best,
                    blocks=len(self.model.blocks),
                    params=self._params(),
                    gates=[round(usage, 5) for usage in self._gate_values()] or None,
                )
                if self.grow_arm:
                    self._maybe_grow(done)
                self._maybe_prune(done)
                self._checkpoint("eval")
                if self.args.pause_at is not None and done >= self.args.pause_at:
                    break
        if self.args.pause_at is not None and self.step < self.total:
            print(f"paused at step {self.step}")
            return {"arm": self.arm, "paused": self.step}
        final = self._evaluate()
        result = {
            "arm": self.arm,
            "steps": self.step,
            "blocks": len(self.model.blocks),
            "params": self._params(),
            "file_mb": round(self._file_mb(), 3),
            "bpb": round(final, 6),
            "train_bpb": round(
                self.nats / max(self.tokens, 1) / math.log(2) / self.heldout_bytes, 6
            ),
            "tokens": self.tokens,
            "tok_s": round(self.tokens / max(self.step_seconds, 1e-9), 1),
            "gates": [round(value, 5) for value in self._gate_values()],
            "history": self.history,
        }
        self.journal.write("end", **result)
        self._checkpoint("end")
        (self.out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result

    def _maybe_grow(self, step: int) -> None:
        """Grow when the held-out best has stalled and the spacing rule allows it."""
        if step >= self.total:
            return
        if len(self.model.blocks) >= self.max_blocks:  # type: ignore[union-attr]
            return
        if step - self.last_event < self.args.min_event_gap:
            return
        forced = self.args.force_grow_every and step % self.args.force_grow_every == 0
        if not forced and self.since_best < self.args.grow_patience:
            return
        self._grow(step)

    def _maybe_prune(self, step: int) -> None:
        """Prune a block whose measured use stayed below the threshold, oldest first."""
        if not self.prune_arm or self.model is None or step >= self.total:
            return
        if step - self.last_event < self.args.min_event_gap:
            return
        candidates = [
            index
            for index, block in enumerate(self.model.blocks)
            if isinstance(block, _GatedBlock)
            and step - block.born_step >= self.args.min_event_gap
            and block.low_steps >= self.args.prune_patience
        ]
        if not candidates:
            return
        index = min(candidates, key=lambda i: self.model.blocks[i].usage())  # type: ignore[union-attr]
        if len(self.model.blocks) <= 1:
            return
        self._prune(step, index)


def _parser() -> argparse.ArgumentParser:
    """CLI: arm and structural policy; the config owns everything else."""
    parser = argparse.ArgumentParser(prog="selfgrow")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--arm", choices=("g0", "g1", "g2"), required=True)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pause-at", type=int, default=None, help="test hook: stop, no end event")
    parser.add_argument("--max-blocks", type=int, default=6)
    parser.add_argument("--grow-patience", type=int, default=3, help="evals without a new best")
    parser.add_argument(
        "--grow-min-delta",
        type=float,
        default=0.005,
        help="BPB improvement smaller than this is held-out noise, not a new best",
    )
    parser.add_argument(
        "--force-grow-every",
        type=int,
        default=0,
        help="diagnostic: grow on this cadence, ignoring the plateau test",
    )
    parser.add_argument("--min-event-gap", type=int, default=1000, help="steps between events")
    parser.add_argument("--prune-threshold", type=float, default=0.1)
    parser.add_argument("--prune-patience", type=int, default=750, help="steps below threshold")
    parser.add_argument("--gate-lr", type=float, default=0.005)
    parser.add_argument("--gate-penalty", type=float, default=1e-3)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one arm and print its result."""
    args = _parser().parse_args(argv)
    config = load_config(args.config)
    runner = _Runner(config, args)
    result = runner.run()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

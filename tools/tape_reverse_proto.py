"""Tape reversal proto: shared content-addressed tape vs the stock per-position tape.

Stock tape (`src/dormouse_train/model/tape.py`, applied in `model/loops.py:apply_tape`)
is per token position: `h.reshape(-1, d)` gets one independent 64-cell bank per
position, `move()` blends a +/-1 shift with content addressing, and the same weights
write then read. A position's tape therefore only ever holds that position's own
hidden state; cross-token retrieval is attention's job, with its learned
position offsets, which is what fails at lengths 32/64 in `runs/tape_visible`.

Content arm (this file only, no src edits): subclass `Tape` so `move()` is pure
content addressing, and wrap `apply_tape` with a shared tape per sequence:
  * write: position s writes cell s (sequential +1 shift by construction, using the
    existing erase/add projections) -- one cell per token, length-independent;
  * read: every position queries all written cells by cosine content
    (`key(query)` vs cells, KeyStore `read_all`-style over the bank), causally
    masked to cells <= query position, softmax/gather. No absolute position
    enters the read address, so a neighbour-token match learned at lengths
    4-16 is the same match at 32/64.
Read is scaled with the stock `Tape.visible(..., mode="unit")` (the T2 arm).

Scale note: the measured 3L/768 harness takes ~11 s/step on this CPU box
(5000 steps ~ 15 h), so this proto runs the identical model code at 3L/128,
batch 32, lengths 4-16 train, same data/eval functions from `tools/depth_reason.py`.
`--scale full` runs the tape_visible T2 recipe exactly (3L/768 via
`depth_reason.build_model`, passes=2, unit read, lr 3e-4) on GPU; pass
`--batch 8 --steps 5000` to match `runs/tape_visible`.
Baseline arm keeps the stock tape and stock `apply_tape` untouched, cells=64
(the tape_visible T2 recipe). Content arm uses cells=160 because one shared
cell per token must hold a length-64 document (~140 tokens); this capacity
difference is a stated confound, not hidden.

    CUDA_VISIBLE_DEVICES="" .venv/bin/python tools/tape_reverse_proto.py \
        --arm content --task reverse --steps 1200
    CUDA_VISIBLE_DEVICES="" .venv/bin/python tools/tape_reverse_proto.py \
        --arm baseline --task copy --steps 1200
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path("/home/sehaxe/dormouse2/train")
for extra in (ROOT / "src", ROOT / "core/src", ROOT / "dormouse-kernels/src", ROOT / "tools"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import depth_reason  # noqa: E402
from dormouse_core.counters import Counters  # noqa: E402

from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig  # noqa: E402
from dormouse_train.config_validate import validate  # noqa: E402
from dormouse_train.model import loops  # noqa: E402
from dormouse_train.model.model import DormouseModel  # noqa: E402
from dormouse_train.model.tape import Tape, TapeState  # noqa: E402
from dormouse_train.optim.muon import build_optimizer  # noqa: E402
from dormouse_train.train.schedule import lr_at  # noqa: E402
from dormouse_train.train.step import train_step  # noqa: E402

READ_TEMP = 16.0


class ContentTape(Tape):
    """Tape whose addressing is content-only: `move` ignores the shift head."""

    def __init__(self, cells: int, width: int, *, hard: bool = False) -> None:
        super().__init__(cells, width, hard=hard)
        self.zero_read = False

    def move(self, state: TapeState, query: torch.Tensor) -> torch.Tensor:
        """Pure content addressing over the bank; the +/-1 shift is not used."""
        return self.content_address(state, query)

    def write_sequential(self, h: torch.Tensor) -> torch.Tensor:
        """One shared bank per row: position s writes cell s with erase/add.

        h is [batch, seq, width]; returns cells [batch, cells, width]. Cells past
        the sequence stay zero and are masked out of the read.
        """
        batch, seq, _width = h.shape
        add = torch.tanh(self.add(h))
        weights = torch.zeros(batch, seq, self.cells, device=h.device, dtype=h.dtype)
        pos = torch.arange(seq, device=h.device).clamp(max=self.cells - 1)
        weights.scatter_(2, pos[None, :, None].expand(batch, seq, 1), 1.0)
        # Bank starts at zero, so Tape.write's erase term (cell*(1-w*erase)) is 0
        # and each occupied cell is exactly tanh(add(h)) at its position.
        return torch.einsum("bsc,bsd->bcd", weights, add)

    def read_all(self, cells: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Causal content read: every query position softmaxes over written cells."""
        _batch, seq, _width = h.shape
        q = F.normalize(self.key(h), dim=-1)
        k = F.normalize(cells.float(), dim=-1)
        scores = torch.einsum("bsd,bcd->bsc", q.float(), k) * READ_TEMP
        cell_pos = torch.arange(cells.shape[1], device=h.device)[None, None, :]
        query_pos = torch.arange(seq, device=h.device)[None, :, None]
        readable = (cell_pos <= query_pos) & (cell_pos < seq)
        scores = scores.masked_fill(~readable, -1e9)
        weights = torch.softmax(scores, dim=-1)
        return torch.einsum("bsc,bcd->bsd", weights.to(cells.dtype), cells)


def apply_content_tape(model, h, counters, pass_index=0):
    """Shared-tape step replacing loops.apply_tape for the content arm only."""
    tape = model.tape
    if tape is None or not isinstance(tape, ContentTape):
        return h
    cells = tape.write_sequential(h)
    read = torch.zeros_like(h) if tape.zero_read else tape.read_all(cells, h)
    read = tape.visible(h, read, mode="unit", alpha=1.0)
    model.tape_state = TapeState(
        cells=cells,
        head=torch.zeros(cells.shape[0], cells.shape[1], device=h.device, dtype=h.dtype),
    )
    if counters is not None:
        counters.count("tape_write", int(h.shape[1]))
        counters.count("tape_read", int(h.shape[1]))
    return h + read.to(h.dtype)


def build_scaled(arm: str, cells: int, seed: int, scale: str = "small"):
    """Model builder. `full` delegates to depth_reason.build_model (the exact
    tape_visible 3L/768 recipe); `small` is the 3L/128 CPU version."""
    if scale == "full":
        model, config = depth_reason.build_model(2, cells, seed, True, 0.0, "unit", 0.0)
        if arm == "content":
            model.tape = ContentTape(cells, model.config.d_model)
        return model, config
    model_cfg = ModelConfig(
        layers=3,
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        d_ffn=512,
        vocab=257,
        seq_len=384,
        rope=True,
        loop_passes=2,
        loop_start_frac=0.0,
        loop_end_frac=1.0,
        loop_no_skip=False,
        loop_form="residual",
        loop_spectral=0.0,
        tape_cells=cells,
        tape_read_mode="unit",
        tape_read_alpha=0.0,
        loop_log_pass_loss=False,
        loop_loss_weight=0.0,
        activation_store="bf16",
    )
    train_cfg = TrainConfig(
        tokens=10**9,
        batch=32,
        lr=1e-3,
        warmup=0.03,
        schedule="wsd",
        seed=seed,
        out=ROOT / "runs/tape_reverse_proto",
        eval_batches=1,
        eval_every=500,
        ckpt_every=500,
        grad_clip=1.0,
        bytes_per_token=1.0,
        grad_checkpoint=False,
        cuda_graph=False,
        param_clip=0.0,
    )
    data = DataConfig(
        train=depth_reason.BYTES,
        heldout=depth_reason.BYTES,
        tokenizer=depth_reason.BYTES,
        dtype="uint16",
    )
    model = DormouseModel(model_cfg, grad_checkpoint=False)
    config = Config(model=model_cfg, data=data, train=train_cfg)
    validate(config)
    if arm == "content":
        model.tape = ContentTape(cells, model.config.d_model)
    return model, config


def counter_table(model, task: str, seed: int, lengths=(16, 32, 64)) -> dict:
    """tape_write/tape_read per forward at lengths 16/32/64 on fixed batches."""
    out = {}
    device = next(model.parameters()).device
    model.eval()
    for length in lengths:
        rng = random.Random(1000 + length)
        counters = Counters()
        forwards = 0
        seqs = []
        with torch.no_grad():
            for _ in range(4):
                docs = [
                    depth_reason.doc_ids(*depth_reason.draw(task, length, rng)) for _ in range(8)
                ]
                width = max(len(d) for d in docs)
                seqs.append(width)
                x = torch.zeros((8, width), dtype=torch.long)
                y = torch.zeros((8, width), dtype=torch.long)
                mask = torch.zeros((8, width), dtype=torch.float32)
                for row, doc in enumerate(docs):
                    toks = torch.tensor(doc, dtype=torch.long)
                    x[row, : len(doc) - 1] = toks[:-1]
                    y[row, : len(doc) - 1] = toks[1:]
                    mask[row, : len(doc) - 1] = 1.0
                model.loss(x.to(device), y.to(device), mask=mask.to(device), counters=counters)
                forwards += 1
        out[str(length)] = {
            "seq_len_mean": round(sum(seqs) / len(seqs), 1),
            "forwards": forwards,
            "tape_write_per_forward": counters.counts.get("tape_write", 0) / forwards,
            "tape_read_per_forward": counters.counts.get("tape_read", 0) / forwards,
            "counters": dict(counters.counts),
        }
    return out


@torch.no_grad()
def teacher_forced(model, task: str, seed: int, n: int, batch: int, lengths=(16, 32, 64)) -> dict:
    """Teacher-forced argmax accuracy at lengths 16/32/64, same draws as
    depth_reason.exact_match (seed + length). Primary metric: target tokens
    only (between the prompt newline and the trailing newline)."""
    model.eval()
    device = next(model.parameters()).device
    out = {}
    for length in lengths:
        rng = random.Random(seed + length)
        examples = [depth_reason.draw(task, length, rng) for _ in range(n)]
        t_correct = t_total = a_correct = a_total = 0
        for start in range(0, n, batch):
            chunk = examples[start : start + batch]
            docs = [depth_reason.doc_ids(p, t) for p, t in chunk]
            width = max(len(d) for d in docs)
            x = torch.zeros((len(chunk), width), dtype=torch.long)
            y = torch.zeros((len(chunk), width), dtype=torch.long)
            mask = torch.zeros((len(chunk), width), dtype=torch.float32)
            tmask = torch.zeros((len(chunk), width), dtype=torch.bool)
            for row, ((prompt, target), doc) in enumerate(zip(chunk, docs, strict=True)):
                toks = torch.tensor(doc, dtype=torch.long)
                x[row, : len(doc) - 1] = toks[:-1]
                y[row, : len(doc) - 1] = toks[1:]
                mask[row, : len(doc) - 1] = 1.0
                # doc = [EOS]+prompt+"\n"+target+"\n"+[EOS]; y index = doc index - 1
                y_start = 1 + len(prompt)  # first target token's y position
                tmask[row, y_start : y_start + len(target)] = True
                assert int(tmask[row].sum()) == len(target)
            logits = model(x.to(device))
            pred = logits.argmax(dim=-1).cpu()
            hit = (pred == y) & (mask.bool())
            t_correct += int((hit & tmask).sum())
            t_total += int(tmask.sum())
            a_correct += int(hit.sum())
            a_total += int(mask.sum())
        out[str(length)] = {
            "n_docs": n,
            "target_tokens": t_total,
            "target_correct": t_correct,
            "target_accuracy": round(t_correct / t_total, 5) if t_total else 0.0,
            "all_tokens": a_total,
            "all_accuracy": round(a_correct / a_total, 5) if a_total else 0.0,
        }
        print(f"teacher-forced {task} len={length}: {out[str(length)]}", flush=True)
    return out


def evaluate(model, task: str, seed: int, eval_n: int, batch: int, lengths=(16, 32, 64)) -> dict:
    model.eval()
    res = {}
    for length in lengths:
        t = time.time()
        res[str(length)] = depth_reason.exact_match(
            model, task, length, n=eval_n, batch=batch, seed=seed + length
        )
        res[str(length)]["seconds"] = round(time.time() - t, 1)
        print(f"eval {task} len={length}: {res[str(length)]}", flush=True)
    return res


def run(args) -> dict:
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    cells = args.cells if args.cells is not None else (160 if args.arm == "content" else 64)
    if args.train_high != depth_reason.TRAIN_HIGH:
        depth_reason.TRAIN_HIGH = args.train_high  # proto-process only; depth_reason.py untouched
        print(f"train lengths {depth_reason.TRAIN_LOW}-{depth_reason.TRAIN_HIGH}", flush=True)
    eval_lengths = tuple(int(v) for v in args.eval_lengths.split(","))
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model, config = build_scaled(args.arm, cells, args.seed, args.scale)
    model = model.to(device)
    print(f"device={device} scale={args.scale} cells={cells} lr={config.train.lr}", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.arm == "content":
        loops.apply_tape = apply_content_tape  # proto-process only; src untouched

    train_seconds = 0.0
    seen_supervised = seen_fed = 0
    if args.eval_ckpt:
        saved = torch.load(args.eval_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        print(f"loaded {args.eval_ckpt} step={saved.get('step')}", flush=True)
    else:
        optimizer = build_optimizer(model, config, total_steps=args.steps)
        rng = random.Random(args.seed * 1000 + depth_reason.TASKS.index(args.task))
        seen_supervised = seen_fed = 0
        started = time.time()
        curve = []
        for step in range(args.steps):
            rate = lr_at(
                step,
                args.steps,
                config.train.lr,
                schedule="wsd",
                warmup=0.03,
                stable=0.8,
                min_ratio=0.05,
            )
            for group in optimizer.param_groups:
                group["lr"] = rate
            x, y, mask = depth_reason.train_batch(args.task, args.batch, rng)
            seen_supervised += int(mask.sum())  # CPU tensors here; no GPU sync
            seen_fed += int(x.numel())
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            result = train_step(model, optimizer, x, y, clip=1.0, mask=mask, param_clip=None)
            if step % 100 == 0 or step == args.steps - 1:
                print(
                    f"{args.arm} {args.task} step {step} loss {result.loss:.4f} "
                    f"lr {rate:.2e} elapsed {time.time() - started:.0f}s",
                    flush=True,
                )
            if (step + 1) % 400 == 0 or step == args.steps - 1:
                curve.append({"step": step + 1, "loss": round(float(result.loss), 5)})
                torch.save(
                    {
                        "model": model.state_dict(),
                        "step": step + 1,
                        "arm": args.arm,
                        "task": args.task,
                        "cells": cells,
                        "curve": curve,
                    },
                    out / "ckpt.pt",
                )
        train_seconds = round(time.time() - started, 1)
        print(f"train seconds {train_seconds:.1f}", flush=True)

    metrics = {
        "arm": args.arm,
        "task": args.task,
        "cells": cells,
        "steps": args.steps,
        "batch": args.batch,
        "seed": args.seed,
        "threads": args.threads,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "lr": config.train.lr,
        "passes": model.config.loop_passes,
        "train_seconds": train_seconds,
        "parameters": sum(p.numel() for p in model.parameters()),
        "scale": args.scale,
        "train_lengths": [depth_reason.TRAIN_LOW, depth_reason.TRAIN_HIGH],
        "seen_tokens_supervised": seen_supervised,
        "seen_tokens_fed_padded": seen_fed,
        "exact": evaluate(model, args.task, args.seed, args.eval_n, args.eval_batch, eval_lengths),
        "teacher_forced": teacher_forced(model, args.task, args.seed, args.eval_n, 16, eval_lengths),
        "counters": counter_table(model, args.task, args.seed, eval_lengths),
    }
    if args.arm == "content" and isinstance(model.tape, ContentTape):
        model.tape.zero_read = True
        metrics["ablation_zero_read_exact"] = evaluate(
            model, args.task, args.seed, args.eval_n, args.eval_batch, eval_lengths
        )
        metrics["ablation_zero_read_tf"] = teacher_forced(
            model, args.task, args.seed, args.eval_n, 16, eval_lengths
        )
        model.tape.zero_read = False
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({"out": str(out), "exact": metrics["exact"]}), flush=True)
    return metrics


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=("baseline", "content"), required=True)
    p.add_argument("--task", choices=("copy", "reverse"), required=True)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--scale", choices=("small", "full"), default="small")
    p.add_argument("--cells", type=int, default=None)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--eval-n", type=int, default=200)
    p.add_argument("--eval-batch", type=int, default=16)
    p.add_argument("--out", default=None)
    p.add_argument("--eval-ckpt", default=None)
    p.add_argument("--train-high", type=int, default=16)
    p.add_argument("--eval-lengths", default="16,32,64")
    args = p.parse_args()
    args.out = args.out or str(ROOT / f"runs/tape_reverse_proto/{args.arm}_{args.task}")
    run(args)


if __name__ == "__main__":
    main()

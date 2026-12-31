"""In-model tape learning test on the production path.

Trains a tiny DormouseModel (content or shift tape, same cells) on synthetic
copy/reverse documents and measures greedy exact match at lengths 8/16/32.

Path used: the production step function ``dormouse_train.train.step.train_step``
(zero-grad -> ``DormouseModel.loss`` -> backward -> clip -> optimizer step)
driven directly in this script with in-memory synthetic batches. The CLI
trainer (`dorm train`) ingests token files, so it is not used; every module
that computes (`tape.py`, `loops.apply_tape`, `model.py`) is the production
one, unmodified. No proto Tape class.

Documents mirror ``tools/depth_reason.py``: [BOS=EOS] prompt \n target \n [EOS],
one byte per token, vocab 257. Loss mask covers the answer tokens plus the
terminating newline (`--mask answer`, default) or every token (`--mask all`,
the depth_reason protocol) when requested.

Ablation (--ablate, content only): ``Tape.read_all`` is monkeypatched in this
process to return zeros, exact match and teacher-forced accuracy are rerun,
then the original method is restored. Src is untouched.

    CUDA_VISIBLE_DEVICES="" .venv/bin/python tools/tape_inmodel.py \
        --mode content --task copy --steps 3000 --batch 32 --lr 3e-3 \
        --threads 8 --ablate --out runs/tape_inmodel/content_copy
"""

from __future__ import annotations

import argparse
import json
import math
import random
import string
import sys
import time
from pathlib import Path

import torch

ROOT = Path("/home/sehaxe/dormouse2/train")
for extra in (ROOT / "src", Path("/home/sehaxe/dormouse2/core/src")):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from dormouse_core.counters import Counters  # noqa: E402

from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig  # noqa: E402
from dormouse_train.config_validate import validate  # noqa: E402
from dormouse_train.model.model import DormouseModel  # noqa: E402
from dormouse_train.model.tape import Tape  # noqa: E402
from dormouse_train.optim.muon import build_optimizer  # noqa: E402
from dormouse_train.train.schedule import lr_at as prod_lr_at  # noqa: E402
from dormouse_train.train.step import train_step  # noqa: E402

EOS = 256
LETTERS = string.ascii_lowercase
NL = 10


def make_instance(task: str, length: int, rng: random.Random) -> tuple[str, str]:
    text = "".join(rng.choice(LETTERS) for _ in range(length))
    if task == "copy":
        return f"copy {text}", text
    return f"reverse {text}", text[::-1]


def doc_ids(prompt: str, target: str) -> list[int]:
    text = f"{prompt}\n{target}\n"
    return [EOS, *text.encode("utf-8"), EOS]


def batch_tensors(
    task: str, lengths: list[int], rng: random.Random, mask_mode: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Padded [batch, width] x/y/mask; width = max doc length - 1."""
    docs: list[list[int]] = []
    spans: list[tuple[int, int]] = []  # (first target y-index, past-last) per row
    for length in lengths:
        prompt, target = make_instance(task, length, rng)
        docs.append(doc_ids(prompt, target))
        y_start = 1 + len(prompt)  # y index of first target token
        spans.append((y_start, y_start + len(target) + 1))  # +1 = trailing newline
    width = max(len(d) for d in docs) - 1
    x = torch.zeros((len(docs), width), dtype=torch.long)
    y = torch.zeros((len(docs), width), dtype=torch.long)
    mask = torch.zeros((len(docs), width), dtype=torch.float32)
    for row, doc in enumerate(docs):
        toks = torch.tensor(doc, dtype=torch.long)
        x[row, : len(doc) - 1] = toks[:-1]
        y[row, : len(doc) - 1] = toks[1:]
        if mask_mode == "all":
            mask[row, : len(doc) - 1] = 1.0
        else:
            lo, hi = spans[row]
            mask[row, lo:hi] = 1.0
    return x, y, mask


def build_model(args: argparse.Namespace) -> tuple[DormouseModel, ModelConfig]:
    off = args.mode == "off"
    cfg = ModelConfig(
        vocab=257,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        head_dim=args.head_dim,
        d_ffn=args.d_ffn,
        layers=args.layers,
        seq_len=args.seq_len,
        rope=True,
        loop_passes=args.passes,
        loop_start_frac=0.0,
        loop_end_frac=1.0,
        loop_no_skip=args.loop_no_skip,
        loop_form="residual",
        loop_spectral=0.0,
        tape_cells=0 if off else args.cells,
        tape_read_mode=args.tape_read_mode,
        tape_read_alpha=0.0,
        tape_address_mode="shift" if off else args.mode,
        loop_log_pass_loss=False,
        loop_loss_weight=0.0,
        activation_store="bf16",
    )
    if not off:
        assert cfg.tape_cells >= cfg.seq_len, "content bank must hold the full window"
    torch.manual_seed(args.seed)
    return DormouseModel(cfg, grad_checkpoint=False), cfg


def prod_config(args: argparse.Namespace, model_cfg: ModelConfig) -> Config:
    """The depth_reason TrainConfig (wsd, lr from --lr) for build_optimizer."""
    train = TrainConfig(
        tokens=10**9,
        batch=args.batch,
        lr=args.lr,
        warmup=0.03,
        schedule="wsd",
        seed=args.seed,
        out=ROOT / "runs/tape_inmodel",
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
        train=Path("/mnt/e43497ab-0ff2-45b4-b45f-28de3339a53e/data-bytes-final/heldout.bin"),
        heldout=Path("/mnt/e43497ab-0ff2-45b4-b45f-28de3339a53e/data-bytes-final/heldout.bin"),
        tokenizer=Path("/mnt/e43497ab-0ff2-45b4-b45f-28de3339a53e/data-bytes-final/heldout.bin"),
        dtype="uint16",
    )
    config = Config(model=model_cfg, data=data, train=train)
    validate(config)
    return config


@torch.no_grad()
def generate(model: DormouseModel, prompts: list[str], max_new: int) -> list[str]:
    model.eval()
    device = next(model.parameters()).device
    ids = torch.tensor(
        [[EOS, *[b for b in p.encode("utf-8")]] for p in prompts], dtype=torch.long, device=device
    )
    out: list[list[int]] = [[] for _ in prompts]
    done = [False] * len(prompts)
    for _ in range(max_new):
        logits = model(ids)
        nxt = logits[:, -1].argmax(dim=-1)
        for row, token in enumerate(nxt.tolist()):
            if done[row]:
                continue
            if token == NL or token == EOS:
                done[row] = True
                continue
            out[row].append(token)
        if all(done):
            break
        ids = torch.cat((ids, nxt[:, None]), dim=1)
    return [bytes(t).decode("utf-8", "replace") for t in out]


@torch.no_grad()
def exact_match(
    model: DormouseModel, task: str, length: int, n: int, batch: int, seed: int
) -> dict:
    rng = random.Random(seed)
    examples = [make_instance(task, length, rng) for _ in range(n)]
    correct = 0
    for start in range(0, n, batch):
        chunk = examples[start : start + batch]
        decoded = generate(model, [p + "\n" for p, _ in chunk], length + 2)
        correct += sum(got == t for got, (_, t) in zip(decoded, chunk, strict=True))
    return {"n": n, "correct": correct, "accuracy": correct / n}


@torch.no_grad()
def teacher_forced(
    model: DormouseModel, task: str, length: int, n: int, batch: int, seed: int
) -> dict:
    model.eval()
    rng = random.Random(seed)
    examples = [make_instance(task, length, rng) for _ in range(n)]
    t_correct = t_total = 0
    for start in range(0, n, batch):
        chunk = examples[start : start + batch]
        docs = [doc_ids(p, t) for p, t in chunk]
        width = max(len(d) for d in docs) - 1
        x = torch.zeros((len(chunk), width), dtype=torch.long)
        y = torch.zeros((len(chunk), width), dtype=torch.long)
        for row, doc in enumerate(docs):
            toks = torch.tensor(doc, dtype=torch.long)
            x[row, : len(doc) - 1] = toks[:-1]
            y[row, : len(doc) - 1] = toks[1:]
        pred = model(x.to(next(model.parameters()).device)).argmax(dim=-1).cpu()
        for row, (prompt, target) in enumerate(chunk):
            lo = 1 + len(prompt)
            t_correct += int((pred[row, lo : lo + len(target)] == y[row, lo : lo + len(target)]).sum())
            t_total += len(target)
    return {
        "n_docs": n,
        "target_tokens": t_total,
        "target_correct": t_correct,
        "target_accuracy": round(t_correct / t_total, 5) if t_total else 0.0,
    }


def counter_probe(model: DormouseModel, task: str, lengths: tuple[int, ...]) -> dict:
    """One fresh-counter forward per length; expected reads = (passes-1) * width."""
    model.eval()
    out = {}
    passes = model.loop_passes
    for length in lengths:
        rng = random.Random(9100 + length)
        x, y, mask = batch_tensors(task, [length] * 4, rng, "answer")
        counters = Counters()
        device = next(model.parameters()).device
        with torch.no_grad():
            model.loss(
                x.to(device), y.to(device), mask=mask.to(device), counters=counters
            )
        width = int(x.shape[1])
        expected = (passes - 1) * width if model.tape_address_mode == "content" else 0
        got = int(counters.counts.get("tape_content_reads", 0))
        out[str(length)] = {
            "width": width,
            "tape_write": int(counters.counts.get("tape_write", 0)),
            "tape_read": int(counters.counts.get("tape_read", 0)),
            "tape_content_reads": got,
            "expected_content_reads": expected,
            "match": got == expected,
        }
    return out


def lr_at(step: int, total: int, peak: float) -> float:
    warmup = max(1, int(0.03 * total))
    if step < warmup:
        return peak * (step + 1) / warmup
    frac = (step - warmup) / max(1, total - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))


def run(args: argparse.Namespace) -> dict:
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda":
        assert torch.cuda.is_available(), "--device cuda but no CUDA device"
    model, model_cfg = build_model(args)
    model = model.to(device)
    print(
        f"mode={args.mode} task={args.task} params={sum(p.numel() for p in model.parameters())} "
        f"d={args.d_model} L={args.layers} passes={args.passes} no_skip={args.loop_no_skip} "
        f"cells={args.cells} read={args.tape_read_mode} lr={args.lr} batch={args.batch} "
        f"steps={args.steps} mask={args.mask} threads={args.threads} device={device} "
        f"optimizer={args.optimizer}",
        flush=True,
    )
    actual_steps = args.steps
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.optimizer == "prod":
        optimizer = build_optimizer(model, prod_config(args, model_cfg), total_steps=args.steps)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    counters = Counters()
    rng = random.Random(args.seed * 1000 + (0 if args.task == "copy" else 1))
    curve: list[dict] = []
    expected_reads = 0
    supervised = 0
    started = time.time()
    for step in range(args.steps):
        if args.optimizer == "prod":
            rate = prod_lr_at(
                step, args.steps, args.lr, schedule="wsd", warmup=0.03, stable=0.8, min_ratio=0.05
            )
        else:
            rate = lr_at(step, args.steps, args.lr)
        for group in optimizer.param_groups:
            group["lr"] = rate
        if args.same_length_batches:
            lengths = [rng.randint(args.train_low, args.train_high)] * args.batch
        else:
            lengths = [rng.randint(args.train_low, args.train_high) for _ in range(args.batch)]
        x, y, mask = batch_tensors(args.task, lengths, rng, args.mask)
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        width = int(x.shape[1])
        if args.mode == "content":
            expected_reads += (args.passes - 1) * width
        supervised += int(mask.sum())
        result = train_step(model, optimizer, x, y, clip=1.0, mask=mask, counters=counters)
        if step % 100 == 0 or step == args.steps - 1:
            line = {
                "step": step + 1,
                "loss": round(float(result.loss), 4),
                "grad_norm": round(float(result.grad_norm), 3),
            }
            print(f"step {step} loss {result.loss:.4f} elapsed {time.time() - started:.0f}s", flush=True)
            curve.append(line)
        if args.probe_every and (step + 1) % args.probe_every == 0 and step + 1 < args.steps:
            tf = teacher_forced(model, args.task, 32, n=48, batch=16, seed=777000 + step)
            curve.append({"step": step + 1, "tf32_probe": tf["target_accuracy"]})
            print(f"  probe step {step + 1} tf32(n=48) {tf['target_accuracy']:.3f}", flush=True)
            torch.save({"model": model.state_dict(), "args": vars(args), "step": step + 1}, out / "ckpt.pt")
            if args.stop_probe_tf and tf["target_accuracy"] >= args.stop_probe_tf:
                print(f"  early stop at step {step + 1}: tf32 >= {args.stop_probe_tf}", flush=True)
                actual_steps = step + 1
                break
    train_seconds = round(time.time() - started, 1)
    train_counters = {
        "tape_write": int(counters.counts.get("tape_write", 0)),
        "tape_read": int(counters.counts.get("tape_read", 0)),
        "tape_content_reads": int(counters.counts.get("tape_content_reads", 0)),
        "expected_content_reads": expected_reads,
        "content_reads_match": int(counters.counts.get("tape_content_reads", 0)) == expected_reads,
    }
    print(f"train seconds {train_seconds:.1f} counters {train_counters}", flush=True)

    eval_lengths = tuple(int(v) for v in args.eval_lengths.split(","))
    metrics: dict = {
        "mode": args.mode,
        "task": args.task,
        "steps": actual_steps,
        "planned_steps": args.steps,
        "batch": args.batch,
        "lr": args.lr,
        "seed": args.seed,
        "threads": args.threads,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "optimizer": args.optimizer,
        "mask": args.mask,
        "train_lengths": [args.train_low, args.train_high],
        "supervised_tokens": supervised,
        "parameters": sum(p.numel() for p in model.parameters()),
        "config": {
            "vocab": 257,
            "d_model": args.d_model,
            "n_heads": args.n_heads,
            "n_kv_heads": args.n_kv_heads,
            "head_dim": args.head_dim,
            "d_ffn": args.d_ffn,
            "layers": args.layers,
            "seq_len": args.seq_len,
            "loop_passes": args.passes,
            "loop_no_skip": args.loop_no_skip,
            "tape_cells": model_cfg.tape_cells,
            "tape_read_mode": args.tape_read_mode,
            "tape_address_mode": "shift" if args.mode == "off" else args.mode,
            "tape_mode_arg": args.mode,
        },
        "train_seconds": train_seconds,
        "curve": curve,
        "train_counters": train_counters,
        "counter_probe": counter_probe(model, args.task, eval_lengths),
        "exact": {},
        "teacher_forced": {},
    }
    for length in eval_lengths:
        t = time.time()
        metrics["exact"][str(length)] = exact_match(
            model, args.task, length, args.eval_n, args.eval_batch, seed=4242 + length
        )
        metrics["exact"][str(length)]["seconds"] = round(time.time() - t, 1)
        print(f"exact len={length}: {metrics['exact'][str(length)]}", flush=True)
        metrics["teacher_forced"][str(length)] = teacher_forced(
            model, args.task, length, args.eval_n, args.eval_batch, seed=4242 + length
        )
        print(f"tf len={length}: {metrics['teacher_forced'][str(length)]}", flush=True)

    if args.ablate and args.mode == "content":
        original = Tape.read_all

        def _zero_read(self_tape: Tape, cells: torch.Tensor, h: torch.Tensor, **kw: object) -> torch.Tensor:
            return torch.zeros_like(h)

        Tape.read_all = _zero_read  # type: ignore[assignment]
        try:
            metrics["ablation_zero_read"] = {"exact": {}, "teacher_forced": {}}
            for length in eval_lengths:
                metrics["ablation_zero_read"]["exact"][str(length)] = exact_match(
                    model, args.task, length, args.eval_n, args.eval_batch, seed=4242 + length
                )
                metrics["ablation_zero_read"]["teacher_forced"][str(length)] = teacher_forced(
                    model, args.task, length, args.eval_n, args.eval_batch, seed=4242 + length
                )
                print(f"ablated exact len={length}: {metrics['ablation_zero_read']['exact'][str(length)]}", flush=True)
        finally:
            Tape.read_all = original  # type: ignore[assignment]

    metrics["wall_seconds"] = round(time.time() - started, 1)
    torch.save({"model": model.state_dict(), "args": vars(args)}, out / "ckpt.pt")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({"out": str(out), "wall": metrics["wall_seconds"], "exact": metrics["exact"]}), flush=True)
    return metrics


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("content", "shift", "off"), required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--optimizer", choices=("adamw", "prod"), default="adamw")
    p.add_argument("--task", choices=("copy", "reverse"), required=True)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-kv-heads", type=int, default=2)
    p.add_argument("--head-dim", type=int, default=16)
    p.add_argument("--d-ffn", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--passes", type=int, default=4)
    p.add_argument("--loop-no-skip", action="store_true")
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--cells", type=int, default=128)
    p.add_argument("--tape-read-mode", default="unit", choices=("add", "unit", "learned", "clip"))
    p.add_argument("--mask", choices=("answer", "all"), default="answer")
    p.add_argument("--train-low", type=int, default=4)
    p.add_argument("--train-high", type=int, default=32)
    p.add_argument("--eval-n", type=int, default=200)
    p.add_argument("--eval-batch", type=int, default=16)
    p.add_argument("--eval-lengths", default="8,16,32")
    p.add_argument("--same-length-batches", action="store_true")
    p.add_argument("--probe-every", type=int, default=500)
    p.add_argument("--stop-probe-tf", type=float, default=0.0)
    p.add_argument("--ablate", action="store_true")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()

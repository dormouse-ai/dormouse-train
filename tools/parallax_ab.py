"""Paired A/B: dense GQA control against Parallax on the four deepest GQA layers.

    PYTHONPATH=src:../core/src:../dormouse-kernels/src \\
        ../app/.venv-cuda/bin/python tools/parallax_ab.py --tokens 1_000_000_000

Both arms share the init seed, the optimizer, the schedule and every data window;
only `model.attn_parallax` changes (0 vs 4). The optimizer is AdamW on purpose:
the Parallax paper's wins are measured under Muon, so an AdamW A/B is the honest
control and a FAIL here is a finding, not a bug.

Metrics: held-out BPB on the real heldout bin, steady step time, peak VRAM, and a
32k forward/backward smoke on the trained weights. The gate is
`dBPB = parallax - gqa <= -0.005`.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import time
from pathlib import Path

import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError

from dormouse_train.config import Config
from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.eval.bpb import bpb, heldout_loss
from dormouse_train.model.model import DormouseModel
from dormouse_train.optim import BETAS, WEIGHT_DECAY
from dormouse_train.train.schedule import lr_at
from dormouse_train.train.step import train_step

ARMS = ("gqa", "parallax")
GATE = -0.005


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the run's knobs."""
    parser = argparse.ArgumentParser(prog="parallax_ab")
    parser.add_argument(
        "--config", type=Path, default=Path("configs/archive/train_100m_v2_kda_gqa.toml")
    )
    parser.add_argument("--tokens", type=int, default=1_000_000_000)
    parser.add_argument("--steps", type=int, default=0, help="override tokens/(batch*seq)")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seq", type=int, default=8192)
    parser.add_argument("--parallax-layers", type=int, default=4)
    parser.add_argument("--eval-batches", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=0, help="mid-run BPB every N steps")
    parser.add_argument("--ckpt-every", type=int, default=2000)
    parser.add_argument("--seeds", default="7")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--smoke-seq", type=int, default=32768)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=Path("runs/parallax_ab"))
    return parser.parse_args(argv)


def build(config: Config, *, parallax: int, seq: int) -> DormouseModel:
    """The one arm: same config, `attn_parallax` is the only difference."""
    model = dataclasses.replace(config.model, attn_parallax=parallax, seq_len=seq)
    return DormouseModel(model, grad_checkpoint=True)


def train_arm(
    config: Config,
    *,
    arm: str,
    seed: int,
    steps: int,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, object]:
    """Train one arm from `seed`, checkpointing, and return its metrics."""
    parallax = args.parallax_layers if arm == "parallax" else 0
    directory = args.out / f"{arm}-s{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    log = (directory / "run.jsonl").open("a", encoding="utf-8")

    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats(device)
    model = build(config, parallax=parallax, seq=args.seq).to(device)
    lr = args.lr if args.lr is not None else config.train.lr_adamw
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=BETAS, weight_decay=WEIGHT_DECAY)
    tokens = TokenBin(config.data.train, config.data.dtype)
    times: list[float] = []
    loss = float("nan")
    began_arm = time.perf_counter()
    for step in range(steps):
        if step and step % 250 == 0:
            print(
                f"# {arm} seed={seed} step={step}/{steps} "
                f"loss={loss:.4f} elapsed={time.perf_counter() - began_arm:.0f}s",
                flush=True,
            )
        fraction = lr_at(
            step,
            steps,
            1.0,
            schedule=config.train.schedule,
            warmup=config.train.warmup,
            min_ratio=config.train.min_lr_ratio,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr * fraction
        model.set_loop_progress(step / steps)
        x, y = tokens.batch(step, args.batch, args.seq, seed)
        counters = Counters()
        began = time.perf_counter()
        result = train_step(
            model,
            optimizer,
            x.to(device),
            y.to(device),
            clip=config.train.grad_clip,
            counters=counters,
        )
        torch.cuda.synchronize(device)
        times.append(time.perf_counter() - began)
        loss = result.loss
        if step == 1:
            got = counters.snapshot().get("parallax_fwd", 0)
            want = args.batch * args.seq * args.parallax_layers if parallax else 0
            if got != want:
                raise LoudError(
                    f"{arm} arm reported parallax_fwd={got}, expected {want}",
                    "the switch did not reach the kernel; fix the wiring before trusting BPB",
                )
        if step and step % args.ckpt_every == 0:
            torch.save(
                {"model": model.state_dict(), "step": step, "arm": arm},
                directory / "ckpt.pt",
            )
        if args.eval_every and step and step % args.eval_every == 0:
            heldout = heldout_loss(
                model,
                TokenBin(config.data.heldout, config.data.dtype),
                batches=args.eval_batches,
                batch=args.batch,
                seq_len=args.seq,
                seed=seed,
                device=device,
            )
            row = {
                "kind": "eval",
                "arm": arm,
                "seed": seed,
                "step": step,
                "bpb": bpb(heldout, config.train.bytes_per_token),
            }
            log.write(json.dumps(row, sort_keys=True) + "\n")
            log.flush()
            print(f"# {arm} step={step} heldout BPB={row['bpb']:.4f}", flush=True)

    heldout = heldout_loss(
        model,
        TokenBin(config.data.heldout, config.data.dtype),
        batches=args.eval_batches,
        batch=args.batch,
        seq_len=args.seq,
        seed=seed,
        device=device,
    )
    steady = times[1:] if len(times) > 1 else times
    step_s = sum(steady) / len(steady)
    row: dict[str, object] = {
        "kind": "arm",
        "arm": arm,
        "seed": seed,
        "steps": steps,
        "tokens": steps * args.batch * args.seq,
        "parallax_layers": parallax,
        "lr": lr,
        "bpb": bpb(heldout, config.train.bytes_per_token),
        "loss": heldout,
        "train_loss": loss,
        "step_s": step_s,
        "tok_s": args.batch * args.seq / step_s,
        "vram_gib": torch.cuda.max_memory_allocated(device) / 2**30,
    }
    log.write(json.dumps(row, sort_keys=True) + "\n")
    log.close()
    print(json.dumps(row, sort_keys=True), flush=True)
    torch.save({"model": model.state_dict(), "step": steps, "arm": arm}, directory / "ckpt.pt")
    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return row


def smoke_32k(
    config: Config, checkpoint: Path, *, seq: int, seed: int, device: torch.device
) -> dict[str, object]:
    """One 32k-token forward+backward on the trained weights: does the arm hold at 32k?"""
    torch.cuda.reset_peak_memory_stats(device)
    model = build(config, parallax=config.model.attn_parallax, seq=seq).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0)
    tokens = TokenBin(config.data.heldout, config.data.dtype)
    x, y = tokens.batch(0, 1, seq, seed)
    began = time.perf_counter()
    try:
        result = train_step(
            model, optimizer, x.to(device), y.to(device), clip=config.train.grad_clip
        )
        torch.cuda.synchronize(device)
        status = "ok"
        loss = result.loss
    except torch.cuda.OutOfMemoryError:
        status = "oom"
        loss = float("nan")
    row = {
        "kind": "smoke32k",
        "seq": seq,
        "status": status,
        "loss": loss,
        "step_s": time.perf_counter() - began,
        "vram_gib": torch.cuda.max_memory_allocated(device) / 2**30,
    }
    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    print(json.dumps(row, sort_keys=True), flush=True)
    return row


def main(argv: list[str] | None = None) -> None:
    """Run every seed for both arms, then print the paired delta and the gate."""
    args = parse(argv)
    config = load_config(args.config)
    steps = args.steps or args.tokens // (args.batch * args.seq)
    if steps < 2:
        raise SystemExit(f"parallax_ab: {steps} steps is not a run")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("parallax_ab: no CUDA device")
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    print(
        f"# {config.model.layers}L d={config.model.d_model} "
        f"kda={config.model.attn_pattern.count('kda')} "
        f"gqa={config.model.attn_pattern.count('gqa')} "
        f"parallax={args.parallax_layers} batch={args.batch} seq={args.seq} "
        f"steps={steps} tokens={steps * args.batch * args.seq} "
        f"optim=adamw seeds={args.seeds} device={device}"
    )
    seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
    rows: list[dict[str, object]] = []
    for seed in seeds:
        for arm in ARMS:
            rows.append(
                train_arm(config, arm=arm, seed=seed, steps=steps, args=args, device=device)
            )
    print(f"{'seed':>5}{'gqa BPB':>10}{'parallax':>10}{'dBPB':>10}{'gqa s':>9}{'par s':>9}")
    deltas: list[float] = []
    for seed in seeds:
        pair = {row["arm"]: row for row in rows if row["seed"] == seed}
        delta = float(pair["parallax"]["bpb"]) - float(pair["gqa"]["bpb"])
        deltas.append(delta)
        print(
            f"{seed:>5}{float(pair['gqa']['bpb']):>10.4f}"
            f"{float(pair['parallax']['bpb']):>10.4f}{delta:>+10.4f}"
            f"{float(pair['gqa']['step_s']):>9.3f}{float(pair['parallax']['step_s']):>9.3f}"
        )
    mean = sum(deltas) / len(deltas)
    verdict = "PASS" if mean <= GATE else "FAIL"
    print(f"mean dBPB (parallax - gqa) = {mean:+.4f}; gate {GATE:+.3f} -> {verdict}")
    smoke = [
        smoke_32k(
            dataclasses.replace(
                config,
                model=dataclasses.replace(
                    config.model,
                    attn_parallax=args.parallax_layers if row["arm"] == "parallax" else 0,
                ),
            ),
            args.out / f"{row['arm']}-s{row['seed']}" / "ckpt.pt",
            seq=args.smoke_seq,
            seed=int(row["seed"]),
            device=device,
        )
        for row in rows
    ]
    summary = {
        "config": {
            "steps": steps,
            "tokens": steps * args.batch * args.seq,
            "batch": args.batch,
            "seq_len": args.seq,
            "parallax_layers": args.parallax_layers,
            "seeds": seeds,
            "gate": GATE,
        },
        "runs": rows,
        "smoke32k": smoke,
        "mean_delta": mean,
        "verdict": verdict,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

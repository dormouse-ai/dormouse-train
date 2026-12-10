"""Paired 200-step A/B: eager KDA chunk core against the FLA adapter.

    PYTHONPATH=src:../core/src:../dormouse-kernels/src \\
        ../app/.venv-cuda/bin/python tools/fla_ab.py --steps 200

The two arms share the init seed, the optimizer, the schedule and every batch
window; only `DORMOUSE_KDA_FLA` changes. The metric is held-out BPB on the real
heldout bin, not a training loss, and the timing drops step 0 so kernel build and
autotune do not land in the per-step number. `kda_fla` per step is printed as the
proof that the FLA arm ran the fused kernel and the eager arm did not.

This is the quality gate the docs asked for: the old refutation was +0.0986 dBPB
at b2 x s1024; the shipped 100M-v2 shape is b1 x s8192 with the loop.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import os
import time
from pathlib import Path

import torch
from dormouse_core.counters import Counters

from dormouse_train.config import Config
from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.eval.bpb import bpb, heldout_loss
from dormouse_train.model.model import DormouseModel
from dormouse_train.optim import BETAS, WEIGHT_DECAY
from dormouse_train.train.schedule import lr_at
from dormouse_train.train.step import train_step

#: The shipped held-out denominator from the data manifest.
BYTES_PER_TOKEN = 4.529084
ARMS = ("eager", "fla")
SEEDS = (7, 17, 27)


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the run's knobs."""
    parser = argparse.ArgumentParser(prog="fla_ab")
    parser.add_argument(
        "--config", type=Path, default=Path("configs/archive/train_100m_v2_kda_gqa.toml")
    )
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--eval-batches", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args(argv)


def one_arm(
    config: Config,
    *,
    arm: str,
    seed: int,
    steps: int,
    eval_batches: int,
    device: torch.device,
) -> dict[str, float]:
    """Train one arm from `seed` and return BPB, step time, tokens/s and FLA count."""
    os.environ["DORMOUSE_KDA_FLA"] = "1" if arm == "fla" else "0"
    torch.manual_seed(seed)
    model = DormouseModel(config.model, grad_checkpoint=True).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.train.lr, betas=BETAS, weight_decay=WEIGHT_DECAY
    )
    tokens = TokenBin(config.data.train, config.data.dtype)
    times: list[float] = []
    fla_per_step = 0
    loss = float("nan")
    began_arm = time.perf_counter()
    for step in range(steps):
        if step % 25 == 0:
            print(
                f"# {arm} seed={seed} step={step}/{steps} "
                f"elapsed={time.perf_counter() - began_arm:.0f}s",
                flush=True,
            )
        fraction = lr_at(
            step, steps, 1.0, schedule=config.train.schedule, warmup=config.train.warmup
        )
        for group in optimizer.param_groups:
            group["lr"] = config.train.lr * fraction
        model.set_loop_progress(step / steps)
        x, y = tokens.batch(step, config.train.batch, config.model.seq_len, seed)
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
            fla_per_step = counters.snapshot().get("kda_fla", 0)
    print(f"# {arm} seed={seed} train done, evaluating heldout", flush=True)
    heldout = heldout_loss(
        model,
        TokenBin(config.data.heldout, config.data.dtype),
        batches=eval_batches,
        batch=config.train.batch,
        seq_len=config.model.seq_len,
        seed=seed,
        device=device,
    )
    steady = times[1:] if len(times) > 1 else times
    step_s = sum(steady) / len(steady)
    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "seed": seed,
        "arm": arm,
        "bpb": bpb(heldout, BYTES_PER_TOKEN),
        "loss": heldout,
        "train_loss": loss,
        "step_s": step_s,
        "tok_s": config.train.batch * config.model.seq_len / step_s,
        "kda_fla": fla_per_step,
    }


def main(argv: list[str] | None = None) -> None:
    """Run every seed for both arms and print the paired deltas."""
    args = parse(argv)
    config = load_config(args.config)
    config = dataclasses.replace(
        config,
        model=dataclasses.replace(config.model, seq_len=8192, loop_passes=2),
        train=dataclasses.replace(config.train, batch=args.batch, tokens=10**12),
    )
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("fla_ab: no CUDA device")
    device = torch.device(args.device)
    print(
        f"# {config.model.layers}L d={config.model.d_model} "
        f"pattern={config.model.attn_pattern[:3]}... (kda={config.model.attn_pattern.count('kda')},"
        f" gqa={config.model.attn_pattern.count('gqa')}) "
        f"batch={config.train.batch} seq={config.model.seq_len} "
        f"loops={config.model.loop_passes} steps={args.steps} "
        f"eval_batches={args.eval_batches} device={device}"
    )
    rows: list[dict[str, float]] = []
    for seed in SEEDS:
        for arm in ARMS:
            row = one_arm(
                config,
                arm=arm,
                seed=seed,
                steps=args.steps,
                eval_batches=args.eval_batches,
                device=device,
            )
            rows.append(row)
            print(json.dumps(row, sort_keys=True), flush=True)
    print(
        f"{'seed':>5}{'eager BPB':>11}{'fla BPB':>10}{'dBPB':>10}{'eager t/s':>12}{'fla t/s':>10}"
    )
    deltas: list[float] = []
    for seed in SEEDS:
        pair = {row["arm"]: row for row in rows if row["seed"] == seed}
        delta = pair["fla"]["bpb"] - pair["eager"]["bpb"]
        deltas.append(delta)
        print(
            f"{seed:>5}{pair['eager']['bpb']:>11.4f}{pair['fla']['bpb']:>10.4f}"
            f"{delta:>+10.4f}{pair['eager']['tok_s']:>12.0f}{pair['fla']['tok_s']:>10.0f}"
        )
    mean = sum(deltas) / len(deltas)
    print(
        f"mean dBPB (fla - eager) = {mean:+.4f}; gate 0.01 -> {'FAIL' if mean > 0.01 else 'PASS'}"
    )
    for arm in ARMS:
        arm_rows = [row for row in rows if row["arm"] == arm]
        mean_step = sum(row["step_s"] for row in arm_rows) / len(arm_rows)
        mean_tok = sum(row["tok_s"] for row in arm_rows) / len(arm_rows)
        print(f"{arm}: mean step_s={mean_step:.4f} tok/s={mean_tok:.0f}")


if __name__ == "__main__":
    main()

"""ADana versus AdamW: 3 seeds x 2 optimizers at a fixed step budget, then the gate.

Every run uses the same config file, the same data windows, the same schedule and the
same batch; only `train.optimizer` changes. The number the gate reads is held-out BPB
after `--steps` optimizer steps, taken from the run's `eval` journal rows, not from a
training loss. The gate passes when ADana is no more than 0.01 BPB worse than AdamW,
mirroring `tools/bpb_gate.py`.

The per-step journal is kept too: train loss and its BPB (loss / ln 2 / bytes_per_token)
for every step, so the chart shows both arms over the whole run, not just the endpoint.
`--plot-only` redraws the PNG from the saved summary without training, which is how the
chart runs under the system interpreter that has matplotlib.

`state_bytes` is read from the checkpoint the trainer wrote: the optimizer moments are
part of the run, and that file is where the loop exposes them. The checkpoint is deleted
after the read, so six runs do not leave six GiB behind.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import shutil
import statistics
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from dormouse_train.config import Config

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "train_100m_gqa.toml"
DEFAULT_OUT = ROOT / "runs" / "adana_ab"
DEFAULT_PNG = ROOT / "docs" / "adana_vs_adamw.png"

#: The gate's ceiling: ADana may be at most this many BPB worse than AdamW.
MAX_DELTA = 0.01

#: Natural log of 2, so a nats-per-token loss becomes bits.
LN2 = math.log(2.0)

#: Held-out evals per run; 16 points is a curve and cheap at batch 1.
EVALS = 16

#: EMA decay for the per-step loss line; batch 1 is noisy and one seed is not a curve.
EMA = 0.02


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the config, the budget, the seeds and the two output paths."""
    parser = argparse.ArgumentParser(prog="adana-ab")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--steps", type=int, default=2048)
    parser.add_argument("--seeds", default="7,17,27")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument(
        "--omega",
        type=float,
        default=4.0,
        help="ADana weight-decay scale; 0.021 matches this recipe's AdamW decay",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--png", type=Path, default=DEFAULT_PNG)
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="keep runs that the saved summary already holds at this budget",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="redraw the PNG from the saved summary, no training",
    )
    return parser.parse_args(argv)


def journal(out: Path) -> list[dict[str, Any]]:
    """Read one run's JSONL journal."""
    return [json.loads(line) for line in (out / "run.jsonl").read_text().splitlines()]


def bpb_of(loss: float, bytes_per_token: float) -> float:
    """A nats-per-token loss as bits per byte, the same conversion the trainer uses."""
    return loss / LN2 / bytes_per_token


def optimizer_state_bytes(path: Path) -> int:
    """Bytes the optimizer's fp32 moments occupy, read from the saved checkpoint."""
    from dormouse_train.train.checkpoint import load

    #: Warn-only by design: drift from a stamped checkpoint prints and is accepted.
    state = load(path, allow_code_drift=True).optimizer
    total = 0
    for group in state.get("state", {}).values():
        for value in group.values():
            if hasattr(value, "numel"):
                total += int(value.numel()) * int(value.element_size())
    return total


def metrics(out: Path, rows: list[dict[str, Any]], *, bytes_per_token: float) -> dict[str, Any]:
    """Summarize one run: endpoint, cost, state bytes and the per-step series."""
    from dormouse_train.train.checkpoint import FILENAME

    evals = [row for row in rows if row["kind"] == "eval"]
    step_rows = [row for row in rows if row["kind"] == "step"]
    checkpoint = out / FILENAME
    try:
        state = optimizer_state_bytes(checkpoint)
    finally:
        checkpoint.unlink(missing_ok=True)
    return {
        "steps": [int(row["step"]) for row in step_rows],
        "loss": [float(row["loss"]) for row in step_rows],
        "bpb": [bpb_of(float(row["loss"]), bytes_per_token) for row in step_rows],
        "evals": [
            {"step": int(row["step"]), "loss": float(row["loss"]), "bpb": float(row["bpb"])}
            for row in evals
        ],
        "eval_bpb": float(evals[-1]["bpb"]),
        "eval_loss": float(evals[-1]["loss"]),
        "step_s": statistics.mean(float(row["step_s"]) for row in step_rows),
        "tok_s": statistics.mean(float(row["tok_s"]) for row in step_rows),
        "state_bytes": state,
    }


def run_one(config: Config, *, steps: int, device: str) -> dict[str, Any]:
    """Train `steps` steps and return the run's metrics."""
    import torch

    from dormouse_train.train.trainer import Trainer

    out = config.train.out
    shutil.rmtree(out, ignore_errors=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    Trainer(config, steps=steps, device=device).run()
    measured = metrics(out, journal(out), bytes_per_token=config.train.bytes_per_token)
    payload: dict[str, Any] = {**measured}
    if torch.cuda.is_available():
        payload["vram_gib"] = torch.cuda.max_memory_allocated() / 2**30
    else:
        payload["vram_gib"] = 0.0
    return payload


def variant_config(
    base: Config, *, tag: str, seed: int, steps: int, omega: float, out: Path
) -> Config:
    """One run's config: same file, one seed, one optimizer, no checkpoint pile."""
    from dormouse_train.config import Config

    train = dataclasses.replace(
        base.train,
        seed=seed,
        out=out / tag / f"s{seed}",
        eval_every=max(1, steps // EVALS),
        ckpt_every=steps,
        optimizer=tag,
        omega=omega,
    )
    return Config(model=base.model, data=base.data, train=train)


def mean_std(values: list[float]) -> tuple[float, float]:
    """Mean and sample standard deviation; zero spread for a single seed."""
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return float("nan"), float("nan")
    spread = statistics.stdev(finite) if len(finite) > 1 else 0.0
    return statistics.fmean(finite), spread


def per_step_mean_std(
    runs: list[dict[str, Any]],
) -> tuple[list[float], list[float], list[int]]:
    """Seed-wise EMA of the step loss, then mean and std at each step."""
    lines = []
    for run in runs:
        smoothed = []
        current = run["loss"][0]
        for value in run["loss"]:
            current = (1.0 - EMA) * current + EMA * value
            smoothed.append(current)
        lines.append(smoothed)
    length = min(len(line) for line in lines)
    means, spreads = [], []
    for index in range(length):
        column = [line[index] for line in lines]
        means.append(statistics.fmean(column))
        spreads.append(statistics.stdev(column) if len(column) > 1 else 0.0)
    return means, spreads, runs[0]["steps"]


def per_eval_mean_std(
    runs: list[dict[str, Any]], key: str
) -> tuple[list[float], list[float], list[int]]:
    """Mean and std of the held-out series across seeds, aligned by eval step."""
    length = min(len(run["evals"]) for run in runs)
    means, spreads, steps = [], [], []
    for index in range(length):
        column = [run["evals"][index][key] for run in runs]
        means.append(statistics.fmean(column))
        spreads.append(statistics.stdev(column) if len(column) > 1 else 0.0)
        steps.append(int(runs[0]["evals"][index]["step"]))
    return means, spreads, steps


def plot(summary: dict[str, Any], png: Path) -> None:
    """Draw loss and held-out BPB, mean +- std over seeds, final values labelled."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    colors = {"adamw": "#2563eb", "adana": "#e3645a"}
    labels = {"adamw": "AdamW", "adana": "ADana"}
    panels = [
        ("loss", "Train loss (nats/token, 50-step EMA)"),
        ("bpb", "Held-out BPB by step"),
    ]
    figure, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), dpi=150)
    for axis, (key, title) in zip(axes, panels, strict=True):
        for tag in ("adamw", "adana"):
            runs = [run for run in summary["runs"] if run["tag"] == tag]
            if not runs:
                continue
            if key == "loss":
                means, spreads, steps = per_step_mean_std(runs)
            else:
                means, spreads, steps = per_eval_mean_std(runs, key)
            x = np.asarray(steps, dtype=float)
            y = np.asarray(means, dtype=float)
            band = np.asarray(spreads, dtype=float)
            axis.plot(x, y, color=colors[tag], linewidth=1.8, label=labels[tag])
            axis.fill_between(x, y - band, y + band, color=colors[tag], alpha=0.14)
            axis.annotate(
                f"{labels[tag]} {y[-1]:.4f}±{band[-1]:.4f}",
                xy=(x[-1], y[-1]),
                xytext=(4, -14 if tag == "adamw" else 8),
                textcoords="offset points",
                color=colors[tag],
                fontsize=8.5,
                ha="left",
            )
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("step")
        axis.grid(True, alpha=0.25, linewidth=0.6)
        axis.legend(frameon=False, fontsize=9, loc="upper right")
    axes[1].set_ylabel("bits per byte")
    figure.suptitle(
        f"ADana (omega={summary['config'].get('omega', 4.0)}) vs AdamW — "
        f"{summary['config']['steps']} steps, "
        f"batch {summary['config']['batch']}, seeds {summary['config']['seeds']}",
        fontsize=11,
    )
    figure.tight_layout()
    png.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(png)
    plt.close(figure)


def draw(summary: dict[str, Any], png: Path, out: Path) -> None:
    """Draw the chart, or say which interpreter can: the trainer venv has no matplotlib."""
    try:
        plot(summary, png)
    except ImportError:
        print(
            "matplotlib is not in this interpreter; redraw with "
            f"python3 {Path(__file__).relative_to(ROOT)} --plot-only --out {out}"
        )
        return
    print(f"chart: {png}")


def main(argv: list[str] | None = None) -> int:
    """Run the sweep, print the table, draw the chart and return the gate's code."""
    args = parse_args(argv)
    summary_path = args.out / "summary.json"
    if args.plot_only:
        summary = json.loads(summary_path.read_text())
        draw(summary, args.png, args.out)
        return 0

    from dormouse_train.config import Config
    from dormouse_train.config_load import load_config

    seeds = [int(seed) for seed in args.seeds.split(",")]
    base = load_config(args.config)
    base = Config(
        model=base.model,
        data=base.data,
        train=dataclasses.replace(base.train, batch=args.batch),
    )
    previous: dict[str, Any] = (
        json.loads(summary_path.read_text()) if args.reuse and summary_path.exists() else {}
    )
    if previous and previous.get("config", {}).get("omega") != args.omega:
        print("saved summary has a different omega; retraining every arm")
        previous = {}
    saved = {f"{run['tag']}/s{run['seed']}": run for run in previous.get("runs", [])}

    summary: dict[str, Any] = {
        "config": {
            "steps": args.steps,
            "batch": args.batch,
            "seq_len": base.model.seq_len,
            "seeds": seeds,
            "omega": args.omega,
            "config": str(args.config),
            "bytes_per_token": base.train.bytes_per_token,
        },
        "runs": [],
    }
    print(
        f"steps={args.steps} batch={args.batch} seq_len={base.model.seq_len} "
        f"device={args.device} seeds={seeds} omega={args.omega}"
    )
    for tag in ("adamw", "adana"):
        for seed in seeds:
            config = variant_config(
                base, tag=tag, seed=seed, steps=args.steps, omega=args.omega, out=args.out
            )
            key = f"{tag}/s{seed}"
            reused = saved.get(key) if args.reuse else None
            try:
                measured = (
                    reused
                    if reused is not None
                    else run_one(config, steps=args.steps, device=args.device)
                )
            except Exception as error:  # one divergent run must not hide the table
                print(f"{tag:6s} s{seed:<3d} FAILED: {type(error).__name__}: {error}")
                measured = {"eval_bpb": float("nan"), "eval_loss": float("nan")}
            measured = {**measured, "tag": tag, "seed": seed}
            summary["runs"].append(measured)
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_path.write_text(json.dumps(summary, indent=1))
            state = measured.get("state_bytes", 0) / 2**20
            print(
                f"{tag:6s} s{seed:<3d} bpb={measured['eval_bpb']:.4f} "
                f"loss={measured['eval_loss']:.4f} step_s={measured.get('step_s', math.nan):.3f} "
                f"tok_s={measured.get('tok_s', math.nan):.0f} "
                f"vram={measured.get('vram_gib', math.nan):.2f}GiB state={state:.1f}MiB"
            )

    print()
    stats: dict[str, tuple[float, float]] = {}
    for tag in ("adamw", "adana"):
        values = [run["eval_bpb"] for run in summary["runs"] if run["tag"] == tag]
        stats[tag] = mean_std(values)
        print(
            f"{tag:6s} mean_bpb={stats[tag][0]:.4f} std={stats[tag][1]:.4f} "
            f"seeds={[round(value, 4) for value in values]}"
        )
    if args.steps < 200:
        print("perf-only run: the 0.01 BPB gate is not applied below 200 steps")
        draw(summary, args.png, args.out)
        return 0
    finite = all(math.isfinite(value) for pair in stats.values() for value in pair)
    delta = stats["adana"][0] - stats["adamw"][0] if finite else float("inf")
    passed = finite and delta <= MAX_DELTA
    summary["gate"] = {
        "max_delta": MAX_DELTA,
        "delta_bpb": delta,
        "passed": passed,
        "means": {tag: stats[tag][0] for tag in stats},
    }
    summary_path.write_text(json.dumps(summary, indent=1))
    shown = "diverged" if not finite else f"{delta:+.4f}"
    print(f"delta_bpb(adana-adamw)={shown} max={MAX_DELTA:+.4f}")
    print(
        f"gate: ADana {'beats' if delta < 0 else 'loses to'} AdamW by "
        f"{abs(delta):.4f} BPB -> {'PASS' if passed else 'FAIL'}"
    )
    draw(summary, args.png, args.out)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

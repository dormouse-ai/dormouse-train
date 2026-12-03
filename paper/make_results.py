"""Plot the live flagship loop2 run: training loss, held-out BPB, throughput.

Reads `runs/flagship_100m_loop2/run.jsonl`, which the trainer appends to every
step, so the figure is a measurement of the run and not a transcription.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 7,
        "axes.linewidth": 0.6,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)


#: Evals logged before commit f0ace90 divided by the TRAINING bytes per token
#: (4.529084) instead of the held-out split's (4.381842). Rescale those rows so the
#: plotted curve has one denominator; the break is documented in the caption.
DENOMINATOR_FIX_STEP = 10_399


def load(path: Path) -> tuple[list[int], list[float], list[tuple[int, float]], list[float]]:
    steps: list[int] = []
    losses: list[float] = []
    speeds: list[float] = []
    evals: list[tuple[int, float]] = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        step = row.get("step")
        if step is None:
            continue
        if row.get("loss") is not None and row.get("step_s") is not None:
            steps.append(int(step))
            losses.append(float(row["loss"]))
            speeds.append(float(row["tok_s"]))
        elif row.get("bpb") is not None:
            value = float(row["bpb"])
            if int(step) < DENOMINATOR_FIX_STEP:
                value *= 4.529084 / 4.381842
            evals.append((int(step), value))
        
    return steps, losses, evals, speeds


def smooth(values: list[float], window: int) -> list[float]:
    out: list[float] = []
    total = 0.0
    for index, value in enumerate(values):
        total += value
        if index >= window:
            total -= values[index - window]
        out.append(total / min(index + 1, window))
    return out


def main() -> None:
    journal = ROOT / "runs" / "flagship_100m_loop2" / "run.jsonl"
    steps, losses, evals, speeds = load(journal)
    if not steps:
        raise SystemExit(f"{journal} has no measured steps yet")

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(3.4, 2.6), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    top.plot(steps, losses, color="0.75", linewidth=0.4, label="training loss")
    top.plot(
        steps, smooth(losses, 200), color="#1f4e79", linewidth=0.9, label="loss, 200-step mean"
    )
    if evals:
        e_steps, e_values = zip(*evals, strict=True)
        top.plot(e_steps, e_values, "o", color="#b02418", markersize=2.4, label="held-out BPB")
        for x, y in evals[-1:]:
            top.annotate(
                f"BPB {y:.3f} @ {x // 1000}k",
                (x, y),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=6,
                color="#b02418",
            )
    top.set_ylabel("loss / BPB")
    top.legend(frameon=False, fontsize=6, loc="upper right")
    top.grid(alpha=0.25, linewidth=0.3)

    bottom.plot(steps, smooth(speeds, 200), color="#2e6b3a", linewidth=0.9)
    bottom.set_ylabel("tok/s")
    bottom.set_xlabel("optimizer step")
    bottom.grid(alpha=0.25, linewidth=0.3)

    fig.savefig(OUT / "fig_loss.png")
    print(f"fig_loss.png: {len(steps)} steps, last {steps[-1]}, loss {losses[-1]:.3f}")


if __name__ == "__main__":
    main()

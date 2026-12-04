"""Draw the learning curves this project actually measured.

The pretrain journal stores step, loss and a periodic held-out BPB; tokens are step x
batch x seq_len, so a curve is honest only when the run's geometry is passed in. SFT is
drawn on its own axis because its BPB is masked to assistant tokens and is not comparable
to pretrain BPB.

    python tools/plot_curves.py --out docs/mix_curves.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = (
    # label, journal, tokens per step, colour
    ("pilot mix (60% SYNTH)", "runs/flagship_100m_loop2/run.jsonl", 8192, "#1f77b4"),
    ("rebalanced mix", "runs/flagship_100m_v2mix/run.jsonl", 8192, "#d62728"),
)
SFT = ("SFT (assistant-masked)", "runs/sft_v2/run.jsonl", 2 * 4096, "#2ca02c")


def load(path: Path) -> tuple[list[float], list[float], list[float]]:
    steps, losses, bpbs = [], [], []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row.get("step_s") is not None:
            steps.append(float(row["step"]))
            losses.append(float(row["loss"]))
        elif row.get("bpb") is not None:
            bpbs.append(float(row["bpb"]))
    return steps, losses, bpbs  # noqa: RET504 - three parallel series, not a record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("docs/mix_curves.png"))
    args = parser.parse_args()

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), dpi=150)
    ax_loss, ax_bpb, ax_sft, ax_table = axes[0][0], axes[0][1], axes[1][0], axes[1][1]

    for label, journal, per_step, colour in RUNS:
        path = Path(journal)
        if not path.exists():
            continue
        steps, losses, bpbs = load(path)
        millions = [s * per_step / 1e6 for s in steps]
        if losses:
            #: raw steps are noisy at this batch size; the trend is what a reader needs
            window = max(1, len(losses) // 200)
            smooth = [
                sum(losses[max(0, i - window) : i + 1]) / len(losses[max(0, i - window) : i + 1])
                for i in range(len(losses))
            ]
            ax_loss.plot(millions, losses, lw=0.3, color=colour, alpha=0.25)
            ax_loss.plot(millions, smooth, lw=1.4, color=colour, label=label)
        if bpbs:
            #: evals share the same step scale, so re-derive their token position
            eval_rows = [
                json.loads(line)
                for line in path.read_text().splitlines()
                if json.loads(line).get("bpb") is not None
            ]
            ax_bpb.plot(
                [r["step"] * per_step / 1e6 for r in eval_rows],
                [r["bpb"] for r in eval_rows],
                "o-",
                ms=3,
                lw=1.2,
                color=colour,
                label=label,
            )

    sft_path = Path(SFT[1])
    if sft_path.exists():
        steps, losses, _bpbs = load(sft_path)
        window = max(1, len(losses) // 200)
        smooth = [
            sum(losses[max(0, i - window) : i + 1]) / len(losses[max(0, i - window) : i + 1])
            for i in range(len(losses))
        ]
        ax_sft.plot(
            [s * SFT[2] / 1e6 for s in steps], losses, lw=0.3, color=SFT[3], alpha=0.25
        )
        ax_sft.plot([s * SFT[2] / 1e6 for s in steps], smooth, lw=1.4, color=SFT[3], label=SFT[0])

    ax_loss.set(title="training loss", xlabel="tokens seen, M", ylabel="cross-entropy")
    ax_loss.set_ylim(0, 11)
    ax_loss.grid(alpha=0.3)
    ax_loss.legend(frameon=False, fontsize=8)

    ax_bpb.set(title="held-out BPB per corpus", xlabel="tokens seen, M", ylabel="BPB")
    ax_bpb.grid(alpha=0.3)
    ax_bpb.legend(frameon=False, fontsize=8)

    ax_sft.set(title="SFT loss (masked stream)", xlabel="tokens seen, M", ylabel="loss")
    ax_sft.grid(alpha=0.3)
    ax_sft.legend(frameon=False, fontsize=8)

    rows = [
        ("model", "106.5M, 18L x 576, 14 KDA + 4 GQA, loop2"),
        ("pilot mix", "SYNTH 60 / web 20 / rus 10 / code 7 / math 3"),
        ("rebalanced mix", "FineWeb-Edu 50 / DCLM 16 / code 12 / math 8"),
        ("", "Cosmopedia 5 / Wiki 2 / SYNTH 7"),
        ("SFT", "smoltalk2 40 / tulu 20 / saiga 20 / math 10 / code 10"),
        ("measured", "MMLU 17 %, ARC-Easy 40 % after the pilot"),
    ]
    ax_table.axis("off")
    for index, (key, value) in enumerate(rows):
        ax_table.text(0.0, 1.0 - index * 0.14, key, fontsize=9, weight="bold", va="top")
        ax_table.text(0.32, 1.0 - index * 0.14, value, fontsize=9, va="top")
    ax_table.set_title("what is drawn here", loc="left", fontsize=10)

    fig.suptitle("dormouse 106M: measured learning curves", fontsize=12, weight="bold")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

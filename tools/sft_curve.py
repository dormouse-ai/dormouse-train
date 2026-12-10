"""Join one run's journal into the post-training curve.

A run without the curve cannot be judged. Three numbers live in three journal events on
three denominators, so they are printed side by side at a fixed cadence instead of
reduced to one:

* `step` events carry the training loss. The mean over the last `--window` steps is the
  train curve; a single noisy step is not the number to read.
* `eval` events carry the held-out SFT loss and BPB on `data.heldout`. This is the
  overfitting signal: it turns up while train loss falls.
* `gate` events carry the base held-out loss on `data.base_heldout`. Base BPB is
  `loss / ln 2 / bytes_per_token` of that stream, read from the manifest beside it;
  the SFT stream's bytes per token is a denominator from another corpus.

The trainer journals the SFT eval at the zero-based loop index (`step=99` for the
100th step) and the gate at the completed count (`step=100`). The tool normalises both
to steps completed, so the 100th-step row joins them.

    python tools/sft_curve.py --config configs/sft_posttrain.toml
"""

from __future__ import annotations

import argparse
import json
import math
import tomllib
from pathlib import Path
from typing import Any

__all__ = ["LN2", "base_bytes_per_token", "curve", "load", "main", "table"]

#: Natural log of 2, so a nats-per-token loss becomes bits per token.
LN2 = math.log(2.0)


def load(
    journal: Path,
) -> tuple[
    list[tuple[int, float]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None
]:
    """Return `(train, evals, gates, gate_base)` with every step as a completed count."""
    train: list[tuple[int, float]] = []
    evals: list[dict[str, Any]] = []
    gates: list[dict[str, Any]] = []
    gate_base: dict[str, Any] | None = None
    for line in journal.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        kind = row.get("kind")
        if kind == "step" and row.get("loss") is not None:
            train.append((int(row["step"]) + 1, float(row["loss"])))
        elif kind == "eval":
            evals.append(
                {
                    "completed": int(row["step"]) + 1,
                    "loss": float(row["loss"]),
                    "bpb": row.get("bpb"),
                }
            )
        elif kind == "gate":
            gates.append({"completed": int(row["step"]), "loss": float(row["loss"])})
        elif kind == "gate_base":
            gate_base = {"completed": int(row["step"]), "loss": float(row["loss"])}
    return train, evals, gates, gate_base


def base_bytes_per_token(config: dict[str, Any]) -> float:
    """The base held-out split's own bytes per token, from the manifest beside it."""
    base = config.get("data", {}).get("base_heldout")
    if not base:
        raise SystemExit("data.base_heldout is missing; pass --base-bytes-per-token")
    manifest = Path(str(base) + ".json")
    if not manifest.exists():
        raise SystemExit(f"no manifest at {manifest}; pass --base-bytes-per-token")
    value = json.loads(manifest.read_text()).get("bytes_per_token")
    if not isinstance(value, (int, float)) or value <= 0:
        raise SystemExit(f"{manifest} has no usable bytes_per_token; pass --base-bytes-per-token")
    return float(value)


def curve(
    train: list[tuple[int, float]],
    evals: list[dict[str, Any]],
    gates: list[dict[str, Any]],
    gate_base: dict[str, Any] | None,
    *,
    base_bytes: float,
    every: int = 100,
    window: int | None = None,
) -> list[dict[str, Any]]:
    """One row per `every` completed steps: train mean, SFT loss, base BPB."""
    if every <= 0:
        raise SystemExit(f"--every must be > 0, got {every}")
    window = every if window is None else window
    if window <= 0:
        raise SystemExit(f"--window must be > 0, got {window}")
    measured = [row for row in ([gate_base] if gate_base else []) + gates]
    rows: list[dict[str, Any]] = []
    for event in evals:
        done = int(event["completed"])
        if done % every:
            continue
        losses = [loss for step, loss in train if done - window < step <= done]
        before = [row for row in measured if row["completed"] <= done]
        gate_step, gate_loss = (
            (int(before[-1]["completed"]), float(before[-1]["loss"])) if before else (None, None)
        )
        rows.append(
            {
                "step": done,
                "train": sum(losses) / len(losses) if losses else None,
                "sft_loss": event["loss"],
                "sft_bpb": event["bpb"],
                "gate_step": gate_step,
                "base_bpb": None if gate_loss is None else gate_loss / LN2 / base_bytes,
            }
        )
    return rows


def _number(value: float | None, digits: int = 4) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def table(rows: list[dict[str, Any]]) -> str:
    """Render the curve as a markdown table; a `*` marks a base measurement off-row."""
    lines = [
        "| step | train loss | SFT loss | SFT BPB | base BPB |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        base = _number(row["base_bpb"])
        if row["base_bpb"] is not None and row["gate_step"] != row["step"]:
            base += "*"
        lines.append(
            f"| {row['step']} | {_number(row['train'])} | {_number(row['sft_loss'])} "
            f"| {_number(row['sft_bpb'])} | {base} |"
        )
    stray = [row for row in rows if row["base_bpb"] is not None and row["gate_step"] != row["step"]]
    if stray:
        lines.append("")
        lines.append(
            "* base measured at another step: "
            + ", ".join(f"row {row['step']} -> gate {row['gate_step']}" for row in stray)
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--journal", type=Path, default=None)
    parser.add_argument("--every", type=int, default=100)
    parser.add_argument("--window", type=int, default=None)
    parser.add_argument("--base-bytes-per-token", type=float, default=None)
    args = parser.parse_args(argv)

    config = tomllib.loads(args.config.read_text())
    journal = args.journal or Path(config["train"]["out"]) / "run.jsonl"
    if not journal.exists():
        raise SystemExit(f"no journal at {journal}")
    base_bytes = args.base_bytes_per_token or base_bytes_per_token(config)
    train, evals, gates, gate_base = load(journal)
    if not evals:
        raise SystemExit(f"{journal} has no eval rows: nothing to report")
    rows = curve(
        train, evals, gates, gate_base, base_bytes=base_bytes, every=args.every, window=args.window
    )
    print(f"{journal}: {len(train)} step rows, {len(evals)} evals, {len(gates)} gates")
    print(table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

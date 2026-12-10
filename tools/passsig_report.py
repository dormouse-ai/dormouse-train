"""Summarize the per-pass-signal run: curve, movement, gates and the learned signal.

The artifacts are the ones the trainer and probes write: `runs/passsig/<arm>/run.jsonl`,
`<arm>_curve_<step>.json` from `tools/pass_curve.py`, and `<arm>_move_<step>.json` from
`tools/pass_state.py`. A missing file is printed as `-`, never guessed.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

ARMS = ("p0", "p1", "p2", "p3")


def _json(path: Path) -> dict[str, Any] | None:
    """Load one artifact, or report the gap."""
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _speed(run: Path) -> float | None:
    """Tokens per second from the steady-state step times in the journal."""
    if not run.exists():
        return None
    rows = [json.loads(line) for line in run.open()]
    seconds = [
        float(row["step_s"])
        for row in rows
        if row.get("kind") == "step" and row.get("step_s")
    ]
    if not seconds:
        return None
    return 2048.0 / statistics.mean(seconds[-200:])


def _value(row: dict[str, Any] | None, key: str) -> str:
    """A cell from a row, or an explicit gap."""
    if row is None or row.get(key) is None:
        return "-"
    return f"{row[key]:.4f}" if isinstance(row[key], float) else str(row[key])


def main() -> None:
    """Print the table and the three gate verdicts, then the learned per-pass numbers."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, default=Path("runs/passsig"))
    parser.add_argument("--steps", default="500,1500,3000")
    args = parser.parse_args()
    steps = [int(part) for part in args.steps.split(",") if part]
    last = steps[-1]

    print("| arm | step | BPB@1 | BPB@2 | BPB@4 | BPB@8 | BPB@16 | 2-8 | move2 | move3 | move4 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    verdicts: list[str] = []
    for arm in ARMS:
        for step in steps:
            curve = _json(args.dir / f"{arm}_curve_{step}.json")
            move = _json(args.dir / f"{arm}_move_{step}.json")
            points: dict[str, float] = {}
            if curve is not None:
                points = {key: value["bpb"] for key, value in curve["curve"].items()}
            rows = None if move is None else move["rows"]
            cells = [_value(rows[i] if rows and len(rows) > i else None, "move") for i in (1, 2, 3)]
            two_eight = (
                "-" if not {"2", "8"} <= points.keys() else f"{points['2'] - points['8']:.4f}"
            )
            def cell(key: str, points: dict[str, float] = points) -> str:
                """A curve point as four decimals, or an explicit gap."""
                return "-" if key not in points else f"{points[key]:.4f}"
            print(
                f"| {arm} | {step} | {cell('1')} | {cell('2')} | {cell('4')} | "
                f"{cell('8')} | {cell('16')} | {two_eight} | "
                f"{cells[0]} | {cells[1]} | {cells[2]} |"
            )
            if rows is not None and len(rows) > 3 and step == steps[-1]:
                move3 = float(rows[2]["move"] or 0.0)
                gate1 = move3 > 1e-3
                gate2 = points.get("8", 1e9) < points.get("2", 0.0)
                gate3 = points.get("2", 0.0) - points.get("8", 0.0) > 0.02
                verdicts.append(
                    f"{arm} step {step}: gate1 {'PASS' if gate1 else 'FAIL'} "
                    f"(move3={move3:.2e}) | gate2 {'PASS' if gate2 else 'FAIL'} "
                    f"(BPB8 {points.get('8', float('nan')):.4f} < BPB2 "
                    f"{points.get('2', float('nan')):.4f}) | gate3 "
                    f"{'PASS' if gate3 else 'FAIL'} "
                    f"(2-8={points.get('2', 0.0) - points.get('8', 0.0):.4f})"
                )
    print()
    print("tokens/s (steady state, last 200 steps):")
    for arm in ARMS:
        speed = _speed(args.dir / arm / "run.jsonl")
        print(f"  {arm}: {'-' if speed is None else f'{speed:.1f}'}")
    print()
    print("paired 2-vs-8 delta on the last checkpoint:")
    for arm in ARMS:
        delta = _json(args.dir / f"{arm}_delta_{last}.json")
        if delta is None:
            print(f"  {arm}: -")
            continue
        print(
            f"  {arm}: {delta['mean_delta_bpb']:.4f} +/- {delta['sem_bpb']:.4f} BPB "
            f"({delta['positive_windows']}/{delta['windows']} windows)"
        )
    print()
    print("\n".join(verdicts) if verdicts else "no movement probe for the last step")
    print()
    for arm in ARMS:
        move = _json(args.dir / f"{arm}_move_{last}.json")
        if move is None:
            continue
        print(f"{arm} signal: {json.dumps(move['signal'], sort_keys=True)}")


if __name__ == "__main__":
    main()

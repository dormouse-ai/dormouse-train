"""Run the abstention eval + gate over one predictions file and print the report table.

Usage:
    PYTHONPATH=src:../core/src python tools/antihalluc_gate.py \
        --samples configs/antihalluc_eval.jsonl \
        --predictions runs/eval/predictions.jsonl \
        --bpb 2.71 --baseline-bpb 2.70

Predictions are one JSON object per sample, in set order: `{"text": "...",
"citations": [0]}` or `{"grounded": "<|cite|>span<|/cite|> answer"}`. Exit code 1
means at least one gate row failed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# The abstention eval moved to the sandbox package at the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sandbox"))

from dormouse_sandbox.abstention import (
    check_gates,
    evaluate,
    load_predictions,
    load_samples,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SAMPLES = ROOT / "configs" / "antihalluc_eval.jsonl"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the eval set, the predictions, and the two BPB numbers."""
    parser = argparse.ArgumentParser(prog="antihalluc-gate")
    parser.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--bpb", type=float, required=True)
    parser.add_argument("--baseline-bpb", type=float, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Score, print the table, return 0 only when every gate passes."""
    args = parse_args(argv)
    samples = load_samples(args.samples)
    predictions = load_predictions(args.predictions, samples)
    report = evaluate(samples, predictions)
    result = check_gates(report, bpb=args.bpb, bpb_baseline=args.baseline_bpb)
    print(
        f"samples={report.samples} known={report.known} correct={report.correct} "
        f"wrong={report.wrong} abstained={report.abstained} "
        f"unknown_refused={report.unknown_refused} unsupported={report.unsupported}"
    )
    print(result.render())
    print(f"gate: {'PASS' if result.passed else 'FAIL'}")
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Summarize the noise experiment JSONs under research/noise/."""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(tag: str) -> dict | None:
    path = ROOT / f"{tag}.json"
    return json.loads(path.read_text()) if path.exists() else None


def stat(values: list[float]) -> dict[str, float]:
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / max(1, len(values) - 1)
    return {"mean": mean, "sd": math.sqrt(var), "min": min(values), "max": max(values)}


def main() -> None:
    tags = [
        "base_s0_a",
        "base_s0_b",
        "base_s1",
        "base_s2",
        "base_s3",
        "base_s4",
        "d523_s0",
        "p501_s0",
        "p523_s0",
        "p501_s1",
        "p523_s1",
        "w512_s0",
        "w520_s0",
    ]
    for tag in tags:
        rec = load(tag)
        if rec is None:
            print(tag, "MISSING")
            continue
        bpb = rec["journal_eval"]["bpb"]
        parts = [
            tag,
            f"bpb={bpb:.6f}",
            f"loss={rec['journal_eval']['loss']}",
            f"seed={rec['seed']}",
            f"d_ffn={rec['d_ffn']}",
            f"paired={rec['paired_init']}",
            f"wall={rec['wall_s']}",
            f"eval_s={rec['eval_windows_s']}",
        ]
        if rec.get("ffn_dense_diff_bpb_16") is not None:
            parts.append(
                f"ffn_dense_diff={rec['ffn_dense_diff_bpb_16']}"
                f"±{rec['ffn_dense_diff_se']}"
            )
        print(" ".join(parts))

    a, b = load("base_s0_a"), load("base_s0_b")
    if a and b:
        print("determinism: hash_equal=", a["hash"]["all"] == b["hash"]["all"],
              "bpb_equal=", a["journal_eval"]["bpb"] == b["journal_eval"]["bpb"])

    base = [load(f"base_s{s}") for s in range(5)]
    if all(base):
        vals = [r["journal_eval"]["bpb"] for r in base]
        print("baseline 5 seeds BPB", vals, stat(vals))

    if a:
        losses = a["window_losses"]
        factor = math.log(2.0) * a["bytes_per_token"]
        bpb_losses = [v / factor for v in losses]
        s = stat(bpb_losses)
        print("window bpbs n=", len(bpb_losses), "mean", round(s["mean"], 6),
              "sd", round(s["sd"], 6))
        for n in (16, 32, 64, 96, 112):
            if len(bpb_losses) >= n:
                print(f"n={n} mean={sum(bpb_losses[:n])/n:.6f} "
                      f"se={s['sd']/math.sqrt(n):.6f}")

    for seed in (0, 1):
        p501, p523 = load(f"p501_s{seed}"), load(f"p523_s{seed}")
        if p501 and p523:
            print(f"paired gap s{seed}", p523["journal_eval"]["bpb"] - p501["journal_eval"]["bpb"])
    d523 = load("d523_s0")
    if d523 and a:
        print("default gap s0", d523["journal_eval"]["bpb"] - a["journal_eval"]["bpb"])

    for tag in ("w512_s0", "w520_s0"):
        rec = load(tag)
        p501 = load("p501_s0")
        if rec and p501:
            print(tag, "gap vs p501_s0", rec["journal_eval"]["bpb"] - p501["journal_eval"]["bpb"],
                  "ffn_dense", rec.get("ffn_dense_diff_bpb_16"), rec.get("ffn_dense_diff_se"))


if __name__ == "__main__":
    main()

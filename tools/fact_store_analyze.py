"""Read the fact-store curves, interpolate N50, and write the summary.

The headline pair is the same recipe for both arms: warmup 10 for G and S, and the
warmup-20 pair as the robustness check. The random-init S run is the interface-cost
ablation; G-narrow is the most favourable G (train on exactly the 1k queried facts).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

RUNS = Path("runs/fact_store")


def curve(name: str) -> list[dict[str, Any]]:
    path = RUNS / name / "curve.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def n50(rows: list[dict[str, Any]]) -> float | None:
    """Linear interpolation of the first 50% crossing; None if it never crosses."""
    above = [row for row in rows if row["accuracy"] >= 0.5]
    if not above:
        return None
    first = min(above, key=lambda row: row["tokens"])
    below = [row for row in rows if row["tokens"] < first["tokens"]]
    if not below:
        return 0.0
    last = max(below, key=lambda row: row["tokens"])
    span = first["tokens"] - last["tokens"]
    share = (0.5 - last["accuracy"]) / (first["accuracy"] - last["accuracy"])
    return float(last["tokens"] + share * span)


def report(name: str) -> dict[str, Any]:
    rows = curve(name)
    final = rows[-1]
    return {
        "run": name,
        "n50": n50(rows),
        "first": rows[0],
        "final": final,
        "points": len(rows),
    }


def main() -> int:
    names = [
        "g450k_w10",
        "g400k_w20",
        "g4m",
        "s_copyinit",
        "s_copyinit_w20",
        "s200k",
        "g_narrow_fine",
        "g_noeval",
    ]
    out = {name: report(name) for name in names}
    g10 = out["g450k_w10"]["n50"]
    s10 = out["s_copyinit"]["n50"]
    g20 = out["g400k_w20"]["n50"]
    s20 = out["s_copyinit_w20"]["n50"]
    gn = out["g_narrow_fine"]["n50"]
    sr = out["s200k"]["n50"]
    summary = {
        "runs": out,
        "ratio_warmup10": g10 / s10 if g10 and s10 else None,
        "ratio_warmup20": g20 / s20 if g20 and s20 else None,
        "ratio_conservative": min(
            r for r in (g10 / s10 if g10 and s10 else None, g20 / s20 if g20 and s20 else None) if r
        ),
        "ratio_random_init_interface": g10 / sr if g10 and sr else None,
        "g_narrow_vs_s10": gn / s10 if gn and s10 else None,
        "g_narrow_vs_s20": gn / s20 if gn and s20 else None,
        "s_at_g10_over_10": next(row for row in curve("s_copyinit") if row["tokens"] >= g10 / 10),
        "s_at_g10_over_100": next(row for row in curve("s_copyinit") if row["tokens"] >= g10 / 100),
    }
    (RUNS / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

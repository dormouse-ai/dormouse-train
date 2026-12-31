"""Summarise rd_results.jsonl into markdown rows with bits/param accounting."""
from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path("/tmp/opencode/rd_results.jsonl")
N_TERN = 602098176
N_INT4 = 43051264
N_EMBED = 4358784
N_TOT = 659547023
N_OTHER = N_TOT - N_TERN - N_INT4 - N_EMBED
FIXED = (N_INT4 * 4.5 + N_EMBED * 4.0 + N_OTHER * 16.0) / N_TOT  # 0.5637
TERN_SHARE = N_TERN / N_TOT  # 0.9129
BASE_EMU = 3.213188


def nominal_bits(name: str, row: dict) -> float:
    if row.get("bits_nominal") is not None:
        return float(row["bits_nominal"])
    if row.get("name", "").startswith("baseline"):
        return 2.0
    kind = row["name"].split("/")[2]
    if kind == "int4_absmax":
        return 4.0
    if kind in ("ternary_absmean", "ternary_opt"):
        return 1.5
    if kind in ("int2_absmax", "int2_level4"):
        return 2.0
    if kind == "binary_absmean":
        return 1.0
    raise ValueError(row["name"])


def scale_overhead(row: dict) -> float:
    name = row["name"]
    if name.startswith("baseline"):
        return 0.0  # nominal 2-bit pack assumed in baseline policy
    if "/vq/" in name:
        return 16.0 * 199 / N_TERN + float(row.get("bits_nominal", 0) or 0) * 0  # per-matrix scale + codebook ~0
    g = name.rsplit("g", 1)[-1].split("/")[0]
    if g == "32":
        return 16.0 / 32.0
    if g == "-1":
        return 0.0103
    if g == "0":
        return 0.000005
    return 0.0


def main() -> None:
    rows = [json.loads(l) for l in RESULTS.read_text().splitlines() if l.strip()]
    print(f"{'method':58s} {'nom_b':>6s} {'+sc':>6s} {'model_bpp':>9s} {'BPB':>8s} {'dBPB':>8s}")
    for r in rows:
        nb = nominal_bits(r["name"], r)
        bw = nb + scale_overhead(r)
        mb = FIXED + TERN_SHARE * bw
        print(
            f"{r['name']:58s} {nb:6.3f} {bw:6.3f} {mb:9.3f} {r['bpb']:8.4f} {r['delta_emu']:+8.4f}"
        )


if __name__ == "__main__":
    main()

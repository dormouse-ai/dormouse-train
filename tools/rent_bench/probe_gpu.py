#!/usr/bin/env python3
"""Probe the rental GPU: SM count is the tell.

A full H100 SXM has 144 SMs, PCIe 114. A MIG slice exposes proportionally
fewer (a 1/7 slice of SXM reads ~20). A time-sliced (vGPU) full chip reads
the full count while compute throughput is shared. So read
``multi_processor_count`` first; the verdict at the end is the whole point.

Usage: python3 probe_gpu.py [--out probe_results.json]
Self-contained: torch + stdlib only. Never allocates device memory beyond
a byte for the sanity check, so it is safe to run next to another job.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

import torch


def sm_verdict(sm_count: int) -> str:
    if sm_count >= 100:
        return "FULL_CHIP_TIME_SLICED (SM>=100: essentially a whole H100, compute time-shared)"
    if sm_count <= 30:
        return "MIG_SLICE (SM<=30: SMs partitioned proportionally to the VRAM slice)"
    return "PARTIAL (30<SM<100: neither a full chip nor a small MIG slice; check vendor docs)"


def nvidia_smi_clocks(index: int) -> dict:
    """Clock rates nvidia-smi exposes; torch does not. {} when unavailable."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                f"--id={index}",
                "--query-gpu=clocks.sm,clocks.mem,clocks.max.sm,clocks.max.memory,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
        sm, mem, max_sm, max_mem, watts = [float(x) for x in out.split(",")]
        return {
            "sm_clock_mhz": sm,
            "mem_clock_mhz": mem,
            "max_sm_clock_mhz": max_sm,
            "max_mem_clock_mhz": max_mem,
            "power_draw_w_large": watts,
        }
    except Exception as exc:  # nvidia-smi absent, no permission, parse failure
        return {"clocks_unavailable": f"{type(exc).__name__}: {exc}"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, default=0, help="CUDA device index (default 0)")
    parser.add_argument("--out", default="probe_results.json", help="JSON results path")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("error: CUDA not available on this machine", file=sys.stderr)
        return 1

    props = torch.cuda.get_device_properties(args.index)
    free_bytes, _total = torch.cuda.mem_get_info(args.index)
    sm_count = int(props.multi_processor_count)
    l2 = getattr(props, "L2_cache_size", None)

    result = {
        "device_name": props.name,
        "index": args.index,
        "uuid": str(props.uuid) if getattr(props, "uuid", None) else None,
        "sm_count": sm_count,
        "compute_capability": f"{props.major}.{props.minor}",
        "total_vram_bytes": int(props.total_memory),
        "total_vram_gib": round(props.total_memory / 2**30, 2),
        "free_vram_bytes": int(free_bytes),
        "free_vram_gib": round(free_bytes / 2**30, 2),
        # torch exposes this on recent versions; absent means "not exposed here".
        "l2_cache_bytes": int(l2) if l2 else None,
        "l2_cache_mib": round(l2 / 2**20, 1) if l2 else None,
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        **nvidia_smi_clocks(args.index),
        "verdict": sm_verdict(sm_count),
    }

    print(f"device:        {result['device_name']}")
    print(f"SM count:      {sm_count}  (compute capability {result['compute_capability']})")
    print(
        f"VRAM:          {result['total_vram_gib']:.2f} GiB total, "
        f"{result['free_vram_gib']:.2f} GiB free"
    )
    print(f"L2 cache:      {result['l2_cache_mib']} MiB (None = not exposed by this torch build)")
    if "sm_clock_mhz" in result:
        print(
            f"clocks:        SM {result['sm_clock_mhz']:.0f}/{result['max_sm_clock_mhz']:.0f} MHz, "
            f"mem {result['mem_clock_mhz']:.0f}/{result['max_mem_clock_mhz']:.0f} MHz, "
            f"draw {result['power_draw_w_large']:.0f} W"
        )
    else:
        print(f"clocks:        {result['clocks_unavailable']}")
    print(f"verdict:       {result['verdict']}")

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

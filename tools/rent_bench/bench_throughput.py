#!/usr/bin/env python3
"""Self-contained GPU throughput bench: memory bandwidth + GEMM TFLOP/s.

Runs on a bare rental VM with only torch installed; imports nothing from
the dormouse repositories. PyTorch CUDA-event timing throughout.

  (a) bandwidth: triad ``c = a + b*1.5`` and copy ``dst.copy_(src)`` on fp32
      tensors sized from free VRAM. Triad moves 3 reads/writes per element
      (read a, read b, write c); copy moves 2 (read src, write dst).
  (b) GEMM: bf16 matmul at 8192^3, then fp8 (e4m3) via ``torch._scaled_mm``
      when the device supports it (H100 yes, sm_90+), plain matmul as
      fallback. TFLOP/s = 2*N^3 / seconds.

Usage:
  python3 bench_throughput.py                 # full: 8192^3 GEMM, ~1-2 min
  python3 bench_throughput.py --tiny          # smoke: 512^3, few iters, seconds
  python3 bench_throughput.py --out bench_results.json

Reference expectations, H100 SXM (dense): bf16 GEMM ~700-990 TFLOP/s peak
(achieved typically 60-80%), fp8 ~1400-1980 peak, HBM3 bandwidth ~3.35 TB/s.
A MIG 1/7 slice scales the compute and bandwidth numbers down roughly
proportionally; a time-shared full chip shows full peak when the machine
is otherwise idle, and less when a co-tenant is running.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import torch

# --- timing helper ---------------------------------------------------------


def bench_cuda(fn, warmup: int, iters: int) -> float:
    """Median wall seconds per call over `iters` CUDA-event-timed calls."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) / 1000.0)
    samples.sort()
    return samples[len(samples) // 2]


# --- (a) memory bandwidth --------------------------------------------------


def bandwidth(device: torch.device, warmup: int, iters: int, tiny: bool = False) -> dict:
    free_bytes, _ = torch.cuda.mem_get_info(device)
    # Three triad operands must fit comfortably; cap each tensor at 1 GiB fp32
    # (16 MiB in --tiny mode, so a smoke run barely touches a busy shared GPU).
    elems = min(int(free_bytes * 0.25) // 4, 2**22 if tiny else 2**28)
    if elems < 1_000_000:
        return {"status": f"skipped: only {free_bytes / 2**6:.0f} MiB free VRAM"}
    a = torch.randn(elems, device=device, dtype=torch.float32)
    b = torch.randn(elems, device=device, dtype=torch.float32)
    c = torch.empty_like(a)

    # add_ chain keeps one read-a/read-b/write-c stream per element
    triad_s = bench_cuda(lambda: c.add_(a).add_(b), warmup, iters)
    copy_s = bench_cuda(lambda: c.copy_(a), warmup, iters)
    bytes_per_elem = 4  # fp32
    result = {
        "tensor_elems": elems,
        "tensor_gib_each": round(elems * bytes_per_elem / 2**30, 3),
        # triad: read a + read b + write c = 3 streams
        "triad_gb_s": round(3 * elems * bytes_per_elem / triad_s / 1e9, 1),
        "triad_s_per_iter": triad_s,
        # copy: read src + write dst = 2 streams
        "copy_gb_s": round(2 * elems * bytes_per_elem / copy_s / 1e9, 1),
        "copy_s_per_iter": copy_s,
    }
    torch.cuda.empty_cache()
    return result


# --- (b) GEMM --------------------------------------------------------------


def gemm_bf16(device: torch.device, n: int, warmup: int, iters: int) -> dict:
    a = torch.randn(n, n, device=device, dtype=torch.bfloat16)
    b = torch.randn(n, n, device=device, dtype=torch.bfloat16)
    per_s = bench_cuda(lambda: a @ b, warmup, iters)
    tflops = 2 * n**3 / per_s / 1e12
    torch.cuda.empty_cache()
    return {"n": n, "s_per_iter": per_s, "tflops": tflops}


def gemm_fp8(device: torch.device, n: int, warmup: int, iters: int) -> dict:
    """fp8 e4m3 GEMM. _scaled_mm wants mat2 column-major: b.t().contiguous().t()"""
    if not hasattr(torch, "float8_e4m3fn"):
        return {"status": "skipped: torch has no float8_e4m3fn"}
    cap = torch.cuda.get_device_capability(device)
    if cap < (9, 0):
        return {"status": f"skipped: fp8 GEMM needs sm_90+, device is sm_{cap[0]}{cap[1]}"}
    a8 = torch.randn(n, n, device=device, dtype=torch.float32).to(torch.float8_e4m3fn)
    b8 = torch.randn(n, n, device=device, dtype=torch.float32).to(torch.float8_e4m3fn)
    b_col = b8.t().contiguous().t()  # column-major view of the same matrix
    scale = torch.tensor(1.0, device=device)

    def run_scaled() -> None:
        torch._scaled_mm(a8, b_col, scale_a=scale, scale_b=scale, out_dtype=torch.bfloat16)

    try:
        per_s = bench_cuda(run_scaled, warmup, iters)
        return {"n": n, "path": "torch._scaled_mm", "s_per_iter": per_s,
                "tflops": 2 * n**3 / per_s / 1e12}
    except Exception as scaled_err:  # fall through to plain matmul
        try:
            per_s = bench_cuda(lambda: a8 @ b8, warmup, iters)
            return {"n": n, "path": "plain float8 matmul", "s_per_iter": per_s,
                    "tflops": 2 * n**3 / per_s / 1e12,
                    "scaled_mm_error": f"{type(scaled_err).__name__}: {scaled_err}"}
        except Exception as plain_err:
            return {"status": f"unsupported: scaled_mm={scaled_err!r} plain={plain_err!r}"}


# --- main ------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiny", action="store_true",
                        help="smoke sizes: 512^3 GEMM, 3-5 iters (for a busy/shared local GPU)")
    parser.add_argument("--size", type=int, default=None,
                        help="GEMM N (default 8192, 512 with --tiny)")
    parser.add_argument("--out", default="bench_results.json", help="JSON results path")
    parser.add_argument("--index", type=int, default=0, help="CUDA device index")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("error: CUDA not available on this machine", file=sys.stderr)
        return 1

    device = torch.device("cuda", args.index)
    n = args.size or (512 if args.tiny else 8192)
    warmup, iters = (2, 5) if args.tiny else (5, 20)
    bw_warmup, bw_iters = (2, 5) if args.tiny else (3, 10)

    t0 = time.perf_counter()
    bw = bandwidth(device, bw_warmup, bw_iters, tiny=args.tiny)
    bf16 = gemm_bf16(device, n, warmup, iters)
    fp8 = gemm_fp8(device, n, warmup, iters)
    elapsed = time.perf_counter() - t0

    props = torch.cuda.get_device_properties(args.index)
    result = {
        "device_name": props.name,
        "sm_count": int(props.multi_processor_count),
        "compute_capability": f"{props.major}.{props.minor}",
        "torch_version": torch.__version__,
        "tiny": args.tiny,
        "bandwidth": bw,
        "gemm_bf16": bf16,
        "gemm_fp8_e4m3": fp8,
        "elapsed_s": round(elapsed, 1),
    }

    print(f"device: {props.name}  SM={props.multi_processor_count}"
          f"  cc={props.major}.{props.minor}")
    if "triad_gb_s" in bw:
        print(f"bandwidth:     triad {bw['triad_gb_s']:,.0f} GB/s   "
              f"copy {bw['copy_gb_s']:,.0f} GB/s"
              f"   (fp32 tensors {bw['tensor_gib_each']} GiB each)")
    else:
        print(f"bandwidth:     {bw['status']}")
    print(f"GEMM bf16 {n}^3: {bf16['tflops']:,.1f} TFLOP/s"
          f"  ({bf16['s_per_iter'] * 1000:.2f} ms/iter)")
    if "tflops" in fp8:
        print(f"GEMM fp8  {n}^3: {fp8['tflops']:,.1f} TFLOP/s  via {fp8['path']}"
              f"  ({fp8['s_per_iter'] * 1000:.2f} ms/iter)")
    else:
        print(f"GEMM fp8:      {fp8['status']}")
    print(f"elapsed:       {elapsed:.1f} s")

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

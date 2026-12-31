#!/usr/bin/env python3
"""H1 probe from research/RESEARCH50-fp4dx-graph.md: 117-GEMM harness.

Splits library-node causation (H1: cuBLASLt FP4 node in a long captured
sequence, dx operand set) from pool/checkpoint causation (H2/H3).

Protocol (RESEARCH50 H1 probe, verbatim intent): op-level harness, no
checkpoint, no model. Capture a graph containing N sequential dx GEMMs
with distinct fresh A packs (`fp4_bwd.quantise_rows`) and B from
`weight_pack`; sweep N=1,8,32,117 and B-source (`weight_pack.t()` vs
forward-style `_packed().t()`), output fresh vs preallocated.

Real dx GEMM (model/lowbit_mm.py:514-520):
    gp, gs = fp4_bwd.quantise_rows(g, module, "dx")     # A pack, fresh alloc
    dx = torch._scaled_mm(gp, dx_pack.t(), scale_a=gs, scale_b=dx_scale,
                          out_dtype=grad.dtype)
    dx = fp4_bwd.unscale(dx, module, "dx"); fp4_bwd.step(module, "dx")

Harness choices, stated so the verdict can be audited:
- module=None in quantise_rows: stateless pack (state=ones, rowmax=zeros
  per call). This removes lazy per-module state seeding (H4 territory)
  and isolates library-vs-pool, which is the H1 question. unscale/step
  are no-ops for module=None and are omitted.
- B is built OUTSIDE capture (static) in primary arms, matching the
  eager production path where dx_pack is warmup-cached. One extra arm
  (--bbuild inside) rebuilds B inside the captured body, matching
  prepare()'s force-rebuild at the top of the captured step
  (lowbit_mm.py:436-437).
- Forward-style B: weight_codes(t.t().contiguous(), "fp4").t() -- the
  _packed().t() construction (arithmetic nibble build, pack down last
  dim, then .t()) applied to the transposed weight so the operand is
  [C/2, K] like weight_pack's. Verified empirically: both B sources
  give bit-identical GEMM output on this harness (maxdiff 0), so any
  wp/fw divergence with static B would itself be a finding.
- Shapes: M=8192 (>=3584 threshold, K4/K7). Primary "down" shape is the
  down-projection dx transient geometry: contract C=768, out K=3072
  (dx out [M,3072] bf16 = 48 MiB at M=8192, the largest transient).
  One extra arm uses "up" geometry C=3072, K=768 (largest A pack).
- Each arm runs in a subprocess: a segfault at cuGraphLaunch (K1) must
  not take the remaining arms with it. Parent records exit code
  (-11 = SIGSEGV, shell 139), wall time, and the worker's ARM_RESULT.
- Worker runs the body eager first (reference + warmup), captures,
  replays 3x, and compares the captured static_out against the eager
  last output (exact equality expected: same kernels replayed).
  A clean exit with wrong values is reported as such, not as pass.

Usage:
  .venv/bin/python tools/fp4dx_h1_probe.py [--gpu 0] [--timeout 300]
  .venv/bin/python tools/fp4dx_h1_probe.py --worker --n 117 --bsrc wp \
      --out fresh --shape down --bbuild static   # one arm (debug)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

SHAPES = {"down": (768, 3072), "up": (3072, 768)}  # (contract C, out K)
M_DEFAULT = 8192


def arm_list() -> list[dict]:
    arms = []
    for n in (1, 8, 32, 117):
        for bsrc in ("wp", "fw"):
            arms.append({"n": n, "bsrc": bsrc, "out": "fresh", "shape": "down", "bbuild": "static"})
    arms.append({"n": 117, "bsrc": "wp", "out": "prealloc", "shape": "down", "bbuild": "static"})
    arms.append({"n": 117, "bsrc": "wp", "out": "fresh", "shape": "up", "bbuild": "static"})
    arms.append({"n": 117, "bsrc": "wp", "out": "fresh", "shape": "down", "bbuild": "inside"})
    return arms


def worker(a: argparse.Namespace) -> int:
    import torch

    from dormouse_train.model import fp4_bwd
    from dormouse_train.model.lowbit_mm import weight_codes

    torch.manual_seed(0)
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    C, K = SHAPES[a.shape]
    M = a.m
    result: dict = {
        "arm": {"n": a.n, "bsrc": a.bsrc, "out": a.out, "shape": a.shape, "bbuild": a.bbuild, "m": M},
        "device": torch.cuda.get_device_name(dev),
        "sm": f"{torch.cuda.get_device_capability(dev)[0]}.{torch.cuda.get_device_capability(dev)[1]}",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }

    def emit(code: int) -> int:
        print("ARM_RESULT " + json.dumps(result), flush=True)
        return code

    try:
        gbuf = torch.randn(M, C, device=dev, dtype=torch.bfloat16)
        t = torch.randint(-1, 2, (C, K), device=dev, dtype=torch.int8)
        total_b = ((K + 127) // 128) * (C // 64) * 512
        sb = torch.full((total_b,), 0.05, dtype=torch.float8_e4m3fn, device=dev)
        static_out = torch.empty(M, K, device=dev, dtype=torch.bfloat16)
        outbuf = torch.empty(M, K, device=dev, dtype=torch.bfloat16) if a.out == "prealloc" else None

        def build_b() -> torch.Tensor:
            if a.bsrc == "wp":
                return fp4_bwd.weight_pack(t).t()
            return weight_codes(t.t().contiguous(), "fp4").t()

        B_static = None if a.bbuild == "inside" else build_b()

        def body() -> torch.Tensor:
            B = build_b() if a.bbuild == "inside" else B_static
            last = None
            for _ in range(a.n):
                gp, gs = fp4_bwd.quantise_rows(gbuf, None, "dx")
                if outbuf is not None:
                    last = torch._scaled_mm(
                        gp, B, scale_a=gs, scale_b=sb, out_dtype=torch.bfloat16, out=outbuf
                    )
                else:
                    last = torch._scaled_mm(
                        gp, B, scale_a=gs, scale_b=sb, out_dtype=torch.bfloat16
                    )
            static_out.copy_(last)
            return last

        # Eager reference (doubles as first warmup).
        ref = body().detach().clone()
        result["eager_finite"] = bool(torch.isfinite(ref.float()).all().item())
        result["eager_maxabs"] = float(ref.float().abs().max().item())

        # Standard CUDA-graph warmup on a side stream, then capture.
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                body()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            body()
        result["captured"] = True
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        result["replayed"] = True
        result["maxdiff_vs_eager"] = float((static_out.float() - ref.float()).abs().max().item())
        result["replay_finite"] = bool(torch.isfinite(static_out.float()).all().item())
        return emit(0)
    except Exception as e:  # noqa: BLE001 - probe must report, not hide
        import traceback

        result["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
        return emit(3)


def parent(a: argparse.Namespace) -> int:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    rows = []
    for arm in arm_list():
        cmd = [
            sys.executable, os.path.abspath(__file__), "--worker",
            "--n", str(arm["n"]), "--bsrc", arm["bsrc"], "--out", arm["out"],
            "--shape", arm["shape"], "--bbuild", arm["bbuild"], "--m", str(a.m),
        ]
        t0 = time.time()
        try:
            p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=a.timeout)
            rc, out = p.returncode, p.stdout
        except subprocess.TimeoutExpired:
            rc, out = "timeout", ""
        wall = time.time() - t0
        info: dict = {}
        for line in out.splitlines():
            if line.startswith("ARM_RESULT "):
                info = json.loads(line[len("ARM_RESULT "):])
        rows.append({"arm": arm, "rc": rc, "wall_s": round(wall, 1), **info})
        tag = arm["bsrc"] + "/" + arm["out"] + "/" + arm["shape"] + "/" + arm["bbuild"]
        md = info.get("maxdiff_vs_eager", "-")
        print(f"N={arm['n']:>3} {tag:<22} rc={rc} wall={wall:6.1f}s maxdiff={md} "
              f"{info.get('error', '')}", flush=True)

    def crashed(r: dict) -> bool:
        return r["rc"] != 0

    fresh = [r for r in rows if r["arm"]["out"] == "fresh"
             and r["arm"]["bbuild"] == "static" and r["arm"]["shape"] == "down"]
    wp117 = next(r for r in fresh if r["arm"]["n"] == 117 and r["arm"]["bsrc"] == "wp")
    fw117 = next(r for r in fresh if r["arm"]["n"] == 117 and r["arm"]["bsrc"] == "fw")
    inside = next(r for r in rows if r["arm"]["bbuild"] == "inside")
    print("\nVERDICT INPUTS")
    print(f"  N=117 wp/static/fresh/down crashed: {crashed(wp117)} (rc={wp117['rc']})")
    print(f"  N=117 fw/static/fresh/down crashed: {crashed(fw117)} (rc={fw117['rc']})")
    print(f"  N=117 wp/inside-build     crashed: {crashed(inside)} (rc={inside['rc']})")
    if crashed(wp117) and not crashed(fw117):
        verdict = ("H1 confirmed: crash only with weight_pack B at N=117 => "
                   "cuBLASLt FP4 node / dx operand-set causation (library). Next fix: F5.")
    elif crashed(wp117) and crashed(fw117):
        verdict = ("Sequence/pool (H2/H3): crash with both B sources at N=117 => "
                   "long captured sequence / allocation-pool causation, not the "
                   "dx B builder. Next fix: F2 (allocator shaping), then F3.")
    elif crashed(inside) and not crashed(wp117):
        verdict = ("Builder-in-capture: static-B arms clean, B-rebuilt-inside crashes "
                   "=> prepare() force-rebuild path (H4-adjacent). Next fix: "
                   "stop rebuilding dx packs inside capture (F2-family/F4 split).")
    elif not any(crashed(r) for r in rows):
        verdict = ("No crash in any arm => checkpoint context required (H2): "
                   "op-level sequence alone does not reproduce. Next: H2 Probe B.")
    else:
        verdict = "Mixed/other pattern: see table above; classify by smallest crashing N and arm."
    print(f"VERDICT: {verdict}")
    print("ROWS_JSON " + json.dumps(rows))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--m", type=int, default=M_DEFAULT)
    ap.add_argument("--n", type=int, default=117)
    ap.add_argument("--bsrc", choices=("wp", "fw"), default="wp")
    ap.add_argument("--out", choices=("fresh", "prealloc"), default="fresh")
    ap.add_argument("--shape", choices=tuple(SHAPES), default="down")
    ap.add_argument("--bbuild", choices=("static", "inside"), default="static")
    ap.add_argument("--timeout", type=int, default=300)
    a = ap.parse_args()
    return worker(a) if a.worker else parent(a)


if __name__ == "__main__":
    raise SystemExit(main())

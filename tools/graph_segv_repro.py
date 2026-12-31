#!/usr/bin/env python3
"""Pure-torch reproduction hunt for the cuGraphLaunch SIGSEGV on second-graph replay.

Standalone: stdlib + torch only, no dormouse imports.

Context: a CUDA graph replay segfault inside libcuda cuGraphLaunch was seen when a
SECOND graph is captured in the same process and replayed. This script rebuilds the
pattern in pure torch: a dense transformer stack (default 12 layers, d_model 768,
seq 2048, forward + backward + AdamW) captured TWICE per cycle into two separate
CUDAGraph objects, then replayed in a chosen order. A cycle survives if no crash.
The goal is either 20/20 surviving cycles for some knob configuration (workaround)
or a minimal pure-torch crash (environment/driver bug).

Usage:
  python graph_segv_repro.py --smoke              # tiny shapes, 2 cycles: API check
  python graph_segv_repro.py --matrix             # run the variant matrix in subprocesses
  python graph_segv_repro.py --run --pool shared --order g1x50 --cycles 20

Knobs (matrix axes):
  --pool shared|separate|none       memory pool of the two captures
  --cleanup none|gc                gc.collect()+synchronize()+empty_cache between captures
  --capture-error-mode auto|global|thread_local
  --keep-graph 0|1                CUDAGraph(keep_graph=...), 1 defers instantiate to replay
  --expandable 0|1                PYTORCH_CUDA_ALLOC_CONF=expandable_segments:{True,False}
  --order alternate|g1x50         replay order: g1,g2,g1,g2,... vs g1 x50 then g2 then g1
  --interleave 0|1                replay g1 4x BEFORE capturing g2

A crash is a negative return code from the child process (SIGSEGV -> -11). The
matrix driver runs every variant in its own subprocess so one crash does not stop
the rest. GPU use: the driver only runs when some GPU shows < 2 GiB in use by other
processes; it polls for up to --gpu-wait-s (default 900 s) and never kills anything.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import signal
import subprocess
import sys
import time
import traceback

MIB = 1 << 20
GPU_FREE_LIMIT_MIB = 2048


# --------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--matrix", action="store_true", help="run the variant matrix in subprocesses")
    mode.add_argument("--run", action="store_true", help="run one variant in this process")
    p.add_argument("--smoke", action="store_true", help="tiny shapes and 2 cycles to check the API")

    p.add_argument("--pool", choices=["shared", "separate", "none"], default="separate")
    p.add_argument("--cleanup", choices=["none", "gc"], default="none")
    p.add_argument("--capture-error-mode", choices=["auto", "global", "thread_local"], default="auto")
    p.add_argument("--keep-graph", type=int, choices=[0, 1], default=0)
    p.add_argument("--expandable", type=int, choices=[0, 1], default=0)
    p.add_argument("--order", choices=["alternate", "g1x50"], default="alternate")
    p.add_argument("--interleave", type=int, choices=[0, 1], default=0)

    p.add_argument("--cycles", type=int, default=20)
    p.add_argument("--replays", type=int, default=8, help="g1/g2 replay pairs per cycle (alternate order)")
    p.add_argument("--g1x50-count", type=int, default=50)

    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--d-model", type=int, default=768)
    p.add_argument("--heads", type=int, default=12)
    p.add_argument("--seq", type=int, default=2048)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--vocab", type=int, default=8192)
    p.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")

    p.add_argument("--gpu", type=int, default=None, help="physical GPU index; default: first with <2 GiB in use")
    p.add_argument("--gpu-wait-s", type=int, default=900)
    p.add_argument("--timeout-s", type=int, default=900, help="per-variant subprocess timeout")
    p.add_argument("--json-out", default=None, help="matrix mode: write results JSON here")
    return p


def variant_config(args: argparse.Namespace) -> dict:
    keys = [
        "pool", "cleanup", "capture_error_mode", "keep_graph", "expandable", "order",
        "interleave", "cycles", "replays", "g1x50_count", "layers", "d_model", "heads",
        "seq", "batch", "vocab", "dtype",
    ]
    return {k: getattr(args, k) for k in keys}


# ------------------------------------------------------------------- GPU health


def nvidia_smi_used() -> list[tuple[int, int]]:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    rows = []
    for line in out.stdout.strip().splitlines():
        idx, used = (s.strip() for s in line.split(","))
        rows.append((int(idx), int(used)))
    return rows


def pick_gpu(preferred: int | None, wait_s: int, limit_mib: int = GPU_FREE_LIMIT_MIB) -> int | None:
    """Return a GPU index with < limit_mib in use, polling up to wait_s. Never kills anything."""
    deadline = time.time() + wait_s
    while True:
        try:
            rows = nvidia_smi_used()
        except Exception as exc:  # nvidia-smi missing: let CUDA decide
            print(f"[gpu] nvidia-smi unavailable ({exc}); not verifying", flush=True)
            return preferred
        print(f"[gpu] memory used MiB: {rows}", flush=True)
        if preferred is not None:
            used = dict(rows).get(preferred)
            if used is None or used < limit_mib:
                return preferred
        else:
            free = [i for i, used in rows if used < limit_mib]
            if free:
                return free[0]
        if time.time() >= deadline:
            print(f"[gpu] no GPU below {limit_mib} MiB within {wait_s}s -> NOT RUN", flush=True)
            return None
        time.sleep(15)


# ----------------------------------------------------------------- the variant


def run_variant(args: argparse.Namespace) -> int:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.set_num_threads(2)
    result: dict = {"status": "unknown", "config": variant_config(args)}

    if not torch.cuda.is_available():
        result.update(status="not-run", reason="CUDA is not available")
        print("RESULT " + json.dumps(result), flush=True)
        return 0

    device = torch.device("cuda")
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    result.update(
        gpu=torch.cuda.get_device_name(0),
        capability=list(torch.cuda.get_device_capability(0)),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
    )
    print("INFO " + json.dumps(result), flush=True)

    torch.manual_seed(0)
    D, H, S, B, V = args.d_model, args.heads, args.seq, args.batch, args.vocab
    head_dim = D // H
    assert D % H == 0

    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln1 = nn.LayerNorm(D)
            self.qkv = nn.Linear(D, 3 * D)
            self.proj = nn.Linear(D, D)
            self.ln2 = nn.LayerNorm(D)
            self.fc1 = nn.Linear(D, 4 * D)
            self.fc2 = nn.Linear(4 * D, D)

        def forward(self, x):
            b, s, d = x.shape
            h = self.ln1(x)
            q, k, v = (
                self.qkv(h)
                .view(b, s, 3, H, head_dim)
                .permute(2, 0, 3, 1, 4)
                .unbind(0)
            )
            a = F.scaled_dot_product_attention(q, k, v)
            a = a.transpose(1, 2).reshape(b, s, d)
            x = x + self.proj(a)
            x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
            return x

    class Stack(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList(Block() for _ in range(args.layers))
            self.norm = nn.LayerNorm(D)
            self.head = nn.Linear(D, V)

        def forward(self, x):
            for blk in self.blocks:
                x = blk(x)
            return self.head(self.norm(x))

    model = Stack().to(device=device, dtype=dtype)
    # capturable=True is required by torch>=2.15 to capture AdamW's step at all.
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, capturable=True)
    x = torch.randn(B, S, D, device=device, dtype=dtype)
    y = torch.randint(0, V, (B, S), device=device)

    def step():
        opt.zero_grad(set_to_none=False)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, V), y.view(-1))
        loss.backward()
        opt.step()
        return loss

    # Warmup off-graph on a side stream (the documented capture recipe).
    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(warm)
    torch.cuda.synchronize()
    print(f"[warmup] done, reserved={torch.cuda.memory_reserved() // MIB} MiB", flush=True)

    mode = None if args.capture_error_mode == "auto" else args.capture_error_mode

    def capture(pool):
        try:
            g = torch.cuda.CUDAGraph(keep_graph=True) if args.keep_graph else torch.cuda.CUDAGraph()
        except TypeError:  # older torch: keep_graph is not a constructor arg
            g = torch.cuda.CUDAGraph()
        kwargs = {"pool": pool}
        if mode is not None:
            kwargs["capture_error_mode"] = mode
        with torch.cuda.graph(g, **kwargs):
            step()
        return g

    def cleanup():
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    for cycle in range(1, args.cycles + 1):
        if args.cleanup == "gc":
            cleanup()
        base = torch.cuda.memory_reserved()

        if args.pool == "shared":
            p1 = p2 = torch.cuda.graph_pool_handle()
        elif args.pool == "separate":
            p1, p2 = torch.cuda.graph_pool_handle(), torch.cuda.graph_pool_handle()
        else:
            p1 = p2 = None

        g1 = capture(p1)
        g1_mib = (torch.cuda.memory_reserved() - base) // MIB

        if args.interleave:
            for _ in range(4):
                g1.replay()
            torch.cuda.synchronize()

        if args.cleanup == "gc":
            cleanup()
        mid = torch.cuda.memory_reserved()
        g2 = capture(p2)
        g2_mib = (torch.cuda.memory_reserved() - mid) // MIB

        if args.order == "alternate":
            for _ in range(args.replays):
                g1.replay()
                g2.replay()
            g1.replay()
        else:
            for _ in range(args.g1x50_count):
                g1.replay()
            g2.replay()
            g1.replay()
        torch.cuda.synchronize()

        print(
            f"CYCLE {cycle}/{args.cycles} ok reserved={torch.cuda.memory_reserved() // MIB} MiB "
            f"(g1 pool +{g1_mib}, g2 pool +{g2_mib})",
            flush=True,
        )
        del g1, g2
        gc.collect()
        torch.cuda.empty_cache()

    result.update(status="survived", cycles=args.cycles, reserved_mib=torch.cuda.memory_reserved() // MIB)
    print("RESULT " + json.dumps(result), flush=True)
    return 0


# ------------------------------------------------------------------ matrix mode


def matrix_variants() -> list[tuple[str, dict]]:
    return [
        ("base: separate pools", {}),
        ("a: shared pool", {"pool": "shared"}),
        ("a: pool=None", {"pool": "none"}),
        ("b: gc+synchronize+empty_cache", {"cleanup": "gc"}),
        ("c: capture_error_mode=global", {"capture_error_mode": "global"}),
        ("c: capture_error_mode=thread_local", {"capture_error_mode": "thread_local"}),
        ("d: keep_graph=1 + gc/del", {"keep_graph": 1, "cleanup": "gc"}),
        ("e: expandable_segments", {"expandable": 1}),
        ("f: order g1x50", {"order": "g1x50"}),
        ("g: interleave g1 replays", {"interleave": 1}),
    ]


def run_matrix(args: argparse.Namespace) -> int:
    if args.smoke:
        args.layers, args.d_model, args.heads, args.seq, args.vocab = 2, 128, 4, 256, 256
        args.cycles, args.replays, args.g1x50_count = 2, 2, 4

    gpu = args.gpu
    if gpu is None and os.environ.get("CUDA_VISIBLE_DEVICES"):
        try:
            gpu = int(os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0])
        except ValueError:
            gpu = None
    if gpu is None:
        gpu = pick_gpu(None, args.gpu_wait_s)
    if gpu is None:
        print("GPU NOT RUN: no card with <2 GiB in use; nothing was killed", flush=True)
        return 0
    print(f"[gpu] using physical GPU {gpu}", flush=True)

    results = []
    for name, overrides in matrix_variants():
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["OMP_NUM_THREADS"] = env["MKL_NUM_THREADS"] = "2"
        env["PYTORCH_CUDA_ALLOC_CONF"] = (
            "expandable_segments:True" if overrides.get("expandable") else "expandable_segments:False"
        )
        cmd = [sys.executable, os.path.abspath(__file__), "--run"]
        cfg = variant_config(args)
        cfg.update(overrides)
        for key, val in cfg.items():
            flag = "--" + key.replace("_", "-")
            if isinstance(val, int) and key not in ("keep_graph", "expandable", "interleave"):
                cmd += [flag, str(val)]
            elif isinstance(val, int):
                cmd += [flag, str(val)]
            else:
                cmd += [flag, str(val)]
        t0 = time.time()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=args.timeout_s)
            rc, out, err = proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as exc:
            rc = None
            out = (exc.stdout or b"").decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err = f"timeout after {args.timeout_s}s"
        wall = time.time() - t0
        if rc is not None and rc < 0:
            status = "CRASH " + signal.Signals(-rc).name
        elif rc is None:
            status = "TIMEOUT"
        else:
            parsed = None
            for line in out.splitlines():
                if line.startswith("RESULT "):
                    parsed = json.loads(line[len("RESULT "):])
            if parsed and parsed.get("status") == "survived":
                status = "SURVIVED"
            elif parsed and parsed.get("status") == "not-run":
                status = "NOT RUN"
            elif parsed:
                status = "ERROR: " + str(parsed.get("error", parsed.get("status")))[:160]
            else:
                status = f"EXIT {rc} (no RESULT line)"
        cycles = None
        for line in out.splitlines():
            if line.startswith("CYCLE "):
                cycles = line.split()[1]
        row = {
            "variant": name,
            "overrides": overrides,
            "status": status,
            "last_cycle": cycles,
            "wall_s": round(wall, 1),
            "returncode": rc,
        }
        results.append(row)
        print(f"{name:40s} {status:45s} last={cycles or '-':8s} {wall:5.1f}s", flush=True)
        if status.startswith("EXIT") or status.startswith("ERROR"):
            tail = (err.strip() or out.strip()).splitlines()[-8:]
            for line in tail:
                print("    " + line, flush=True)

    print("\n| variant | overrides | status | last cycle | wall |", flush=True)
    print("|---|---|---|---|---|", flush=True)
    for row in results:
        print(
            f"| {row['variant']} | {json.dumps(row['overrides'])} | {row['status']} | "
            f"{row['last_cycle'] or '-'} | {row['wall_s']}s |",
            flush=True,
        )
    crashed = [r for r in results if r["status"].startswith("CRASH")]
    survived = [r for r in results if r["status"] == "SURVIVED"]
    print(f"\nsummary: {len(survived)} survived, {len(crashed)} crashed, {len(results)} total", flush=True)
    if args.json_out:
        with open(args.json_out, "w") as fh:
            json.dump(results, fh, indent=2)
        print(f"json written to {args.json_out}", flush=True)
    return 0


# ------------------------------------------------------------------------ main


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.smoke and args.run:
        args.layers, args.d_model, args.heads, args.seq, args.vocab = 2, 128, 4, 256, 256
        args.cycles, args.replays, args.g1x50_count = 2, 2, 4
    if args.matrix:
        return run_matrix(args)
    try:
        return run_variant(args)
    except Exception as exc:
        traceback.print_exc()
        print("RESULT " + json.dumps({"status": "error", "error": f"{type(exc).__name__}: {exc}"}), flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())

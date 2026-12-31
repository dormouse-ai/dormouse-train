"""GPU bench for the nvfp4 forward/backward path (run after the 650M pretrain frees the card).

One-liners (from wt-v3, CPU/GPU):
  (a) micro GEMMs (fp4 vs bf16) + pack timings:
      uv run --no-sync python research/bench_fp4_bwd.py micro
  (b) 650M short step parity/time, all lowbit_backward arms:
      uv run --no-sync python research/bench_fp4_bwd.py steps \\
        --config /home/sehaxe/dormouse2/train/configs/pretrain_v3_650m.toml \\
        --steps 50 --arms off,dw,dx,both --step-code-cache 0 \\
        --out /tmp/opencode/fp4_steps.jsonl
  (c) DORMOUSE_STEP_CODE_CACHE=0 vs 1 A/B:
      uv run --no-sync python research/bench_fp4_bwd.py steps \\
        --config /home/sehaxe/dormouse2/train/configs/pretrain_v3_650m.toml \\
        --steps 50 --arms off,dw --step-code-cache 0,1 \\
        --out /tmp/opencode/fp4_cache.jsonl
  (d) GPU lifetime soak for dx/both under cuda_graph (bypasses the temporary
      refusal in train/graph.py without editing it; run 100 replays; add
      compute-sanitizer around the command for the kernel-fault check):
      uv run --no-sync python research/bench_fp4_bwd.py steps \\
        --config /home/sehaxe/dormouse2/train/configs/pretrain_v3_650m.toml \\
        --steps 100 --arms dx,both --graph-mode always --step-code-cache 0 \\
        --bypass-graph-refusal --out /tmp/opencode/fp4_dx_graph.jsonl

Output is JSONL. Expected fields:
  micro: kind, M, K, N, fp4_ms, bf16_ms, speedup, fp4_tflops, bf16_tflops,
         quant_x_ms, weight_pack_ms, quant_rows_ms, quant_transposed_x_ms
  steps: kind, arm, step_code_cache, graph, graph_fallback, bypass_graph_refusal,
         steps, tokens_per_step, median_ms, mean_ms, p90_ms, tokens_per_s,
         loss_first, loss_last, loss_mean, median_ms_ratio_vs_off,
         loss_mean_delta_vs_off, loss_last_delta_vs_off, peak_alloc_gib,
         peak_reserved_gib, lowbit_per_replay, lowbit_stats_per_step

Notes: steps uses synthetic random token batches with the same seed for every arm
(loss parity is numeric, not corpus BPB); output goes only to stdout/--out, never to
the 650M run directory. dx/both fall back to eager when the current cuda_graph
refusal is still armed (graph=false, graph_fallback=lowbit_backward_refused).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

DEFAULT_650M = "/home/sehaxe/dormouse2/train/configs/pretrain_v3_650m.toml"
DEFAULT_MICRO_MS = "8192,1024,64"
DEFAULT_MICRO_SHAPES = "1280x5120,5120x1280,1280x1280,1280x2560"


def _require_cuda() -> Any:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("bench_fp4_bwd needs a CUDA card; no GPU here")
    return torch


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def _p90(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(0.9 * (len(ordered) - 1)))]


def _event_time_ms(fn: Any, warmup: int, reps: int) -> dict[str, float]:
    torch = _require_cuda()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    for index in range(reps):
        starts[index].record()
        fn()
        ends[index].record()
    torch.cuda.synchronize()
    times = [start.elapsed_time(end) for start, end in zip(starts, ends, strict=True)]
    return {"median": _median(times), "mean": sum(times) / len(times), "min": min(times)}


def _parse_shapes(text: str) -> list[tuple[int, int]]:
    shapes = []
    for part in text.split(","):
        k, n = part.lower().split("x")
        shapes.append((int(k), int(n)))
    return shapes


def _micro_one(torch: Any, m: int, k: int, n: int, warmup: int, reps: int) -> dict[str, Any]:
    from dormouse_train.model import fp4_bwd, lowbit_mm

    device = torch.device("cuda")
    torch.manual_seed(1234 + m + k + n)
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    codes, blocked = lowbit_mm.quantise(x, "fp4")
    t = torch.randint(0, 3, (n, k), dtype=torch.int8, device=device) - 1
    packed = lowbit_mm.weight_codes(t, "fp4")
    scalar = torch.tensor(1.0, dtype=torch.float32, device=device)
    weight_scale = lowbit_mm._tiled_weight_scale(scalar, scalar, n, k)
    w_bf16 = t.to(torch.bfloat16)
    g = torch.randn((m, n), dtype=torch.bfloat16, device=device)

    def fp4_mm() -> Any:
        return torch._scaled_mm(
            codes, packed.t(), scale_a=blocked, scale_b=weight_scale, out_dtype=torch.bfloat16
        )

    def bf16_mm() -> Any:
        return torch.mm(x, w_bf16.t())

    fp4 = _event_time_ms(fp4_mm, warmup, reps)
    bf16 = _event_time_ms(bf16_mm, warmup, reps)
    flops = 2.0 * m * n * k
    pack = {
        "quant_x_ms": _event_time_ms(
            lambda: lowbit_mm.quantise(x, "fp4"), max(1, warmup // 2), max(3, reps // 2)
        )["median"],
        "weight_pack_ms": _event_time_ms(
            lambda: fp4_bwd.weight_pack(t), max(1, warmup // 2), max(3, reps // 2)
        )["median"],
        "quant_rows_ms": _event_time_ms(
            lambda: fp4_bwd.quantise_rows(g), max(1, warmup // 2), max(3, reps // 2)
        )["median"],
        "quant_transposed_x_ms": _event_time_ms(
            lambda: fp4_bwd.quantise_transposed(x), max(1, warmup // 2), max(3, reps // 2)
        )["median"],
    }
    return {
        "kind": "micro",
        "M": m,
        "K": k,
        "N": n,
        "fp4_ms": round(fp4["median"], 4),
        "bf16_ms": round(bf16["median"], 4),
        "speedup": round(bf16["median"] / fp4["median"], 3) if fp4["median"] else 0.0,
        "fp4_tflops": round(flops / (fp4["median"] * 1e-3) / 1e12, 1),
        "bf16_tflops": round(flops / (bf16["median"] * 1e-3) / 1e12, 1),
        **{key: round(value, 4) for key, value in pack.items()},
    }


def cmd_micro(args: argparse.Namespace) -> int:
    torch = _require_cuda()
    rows = []
    for m in [int(v) for v in args.ms.split(",")]:
        for k, n in _parse_shapes(args.shapes):
            try:
                row = _micro_one(torch, m, k, n, args.warmup, args.reps)
            except Exception as exc:  # keep other shapes when one shape is refused
                row = {"kind": "micro", "M": m, "K": k, "N": n, "error": str(exc)}
            rows.append(row)
            print(json.dumps(row, sort_keys=True), flush=True)
    if args.out:
        args.out.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    return 0


def _build_arm(args: argparse.Namespace) -> dict[str, Any]:
    torch = _require_cuda()
    from dormouse_core.errors import LoudError

    from dormouse_train.config_load import load_config
    from dormouse_train.model import lowbit_mm, quant
    from dormouse_train.model.model import DormouseModel
    from dormouse_train.optim import ADAMW_BETAS, WEIGHT_DECAY, build_optimizer
    from dormouse_train.train.gradclip import PerParamClip
    from dormouse_train.train.graph import GraphStep
    from dormouse_train.train.step import train_step

    device = torch.device("cuda")
    config = load_config(args.config)
    config = dataclasses.replace(
        config, model=dataclasses.replace(config.model, lowbit_backward=args.arm)
    )
    lowbit_mm.set_mode(config.model.lowbit_mode)
    lowbit_mm.set_backward(args.arm)
    lowbit_mm.set_stats(lowbit_mm.enabled())
    quant.set_width(2)
    torch.manual_seed(config.train.seed)
    torch.cuda.reset_peak_memory_stats(device)
    model = DormouseModel(
        config.model,
        grad_checkpoint=config.train.grad_checkpoint,
        init_seed=config.train.seed,
        paired_init=getattr(config.train, "paired_init", False),
    ).to(device)
    if config.train.shadow_dtype == "bf16":
        model = model.to(torch.bfloat16)
    if config.train.grad_checkpoint:
        quant.set_code_cache(False)
    use_graph = config.train.cuda_graph and args.graph_mode != "eager"
    if args.graph_mode == "always":
        use_graph = True
    body_only = config.train.optimizer == "adamw8bit"
    total_steps = args.steps + 8
    if use_graph and not body_only:
        optimizer: torch.optim.Optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=torch.tensor(config.train.lr, device=device),
            betas=ADAMW_BETAS,
            weight_decay=WEIGHT_DECAY,
            capturable=True,
        )
    else:
        from dormouse_train.optim.eightbit import reset_8bit_steps

        reset_8bit_steps()
        optimizer = build_optimizer(model, config, total_steps)
    clip = (
        PerParamClip(
            model.parameters(),
            multiple=config.train.param_clip,
            decay=config.train.param_clip_decay,
        )
        if config.train.param_clip > 0.0
        else None
    )
    graph: Any = None
    fallback = None
    if use_graph:
        try:
            if args.bypass_graph_refusal:
                from dormouse_train.train import graph as graph_mod

                real_refuse = graph_mod._refuse

                def patched_refuse(model: Any, *, distributed: bool = False) -> None:
                    cfg = model.config
                    if cfg.lowbit_backward in ("dx", "both"):
                        model.config = dataclasses.replace(cfg, lowbit_backward="dw")
                        try:
                            real_refuse(model, distributed=distributed)
                        finally:
                            model.config = cfg
                    else:
                        real_refuse(model, distributed=distributed)

                graph_mod._refuse = patched_refuse
            torch.cuda.empty_cache()
            graph = GraphStep(
                model,
                optimizer,
                batch=config.train.batch,
                seq_len=config.model.seq_len * config.train.pack_docs,
                clip=config.train.grad_clip,
                device=device,
                param_clip=clip,
                body_only=body_only,
            )
            torch.cuda.empty_cache()
        except LoudError as exc:
            if "lowbit_backward" not in str(exc):
                raise
            fallback = "lowbit_backward_refused"
            use_graph = False
    batch, seq = config.train.batch, config.model.seq_len * config.train.pack_docs
    generator = torch.Generator().manual_seed(config.train.seed + 1000)
    batches = []
    for _ in range(args.steps + 4):
        x = torch.randint(0, config.model.vocab, (batch, seq), generator=generator)
        y = torch.randint(0, config.model.vocab, (batch, seq), generator=generator)
        batches.append((x.to(device), y.to(device)))
    warmup = 3
    lr = config.train.lr
    for index in range(warmup):
        x, y = batches[index]
        if graph is not None:
            graph.step(x, y, lr=lr)
        else:
            train_step(model, optimizer, x, y, clip=config.train.grad_clip, param_clip=clip)
    torch.cuda.synchronize(device)
    lowbit_mm.set_stats(lowbit_mm.enabled())
    times: list[float] = []
    losses: list[float] = []
    for index in range(warmup, warmup + args.steps):
        x, y = batches[index]
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        if graph is not None:
            result = graph.step(x, y, lr=lr)
        else:
            result = train_step(
                model, optimizer, x, y, clip=config.train.grad_clip, param_clip=clip
            )
        torch.cuda.synchronize(device)
        times.append((time.perf_counter() - start) * 1000.0)
        losses.append(float(result.loss.detach().float().cpu()))
    stats = lowbit_mm.take_stats()
    per_step = {
        key: (value / args.steps if key != "flops" else value // args.steps)
        for key, value in stats.items()
        if key not in ("on",)
    }
    per_replay = dict(graph.lowbit_per_replay) if graph is not None else {}
    tokens_per_step = batch * seq
    mean_ms = sum(times) / len(times)
    return {
        "kind": "steps",
        "arm": args.arm,
        "step_code_cache": quant.step_code_cache_enabled(),
        "graph": graph is not None,
        "graph_fallback": fallback,
        "bypass_graph_refusal": bool(args.bypass_graph_refusal),
        "steps": args.steps,
        "tokens_per_step": tokens_per_step,
        "median_ms": round(_median(times), 3),
        "mean_ms": round(mean_ms, 3),
        "p90_ms": round(_p90(times), 3),
        "tokens_per_s": round(tokens_per_step / (mean_ms * 1e-3), 1),
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "loss_mean": round(sum(losses) / len(losses), 6),
        "losses": losses,
        "peak_alloc_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 3),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved(device) / 2**30, 3),
        "lowbit_per_replay": per_replay,
        "lowbit_stats_per_step": per_step,
    }


def cmd_steps_child(args: argparse.Namespace) -> int:
    result = _build_arm(args)
    print("BENCH_RESULT " + json.dumps(result, sort_keys=True), flush=True)
    return 0


def cmd_steps(args: argparse.Namespace) -> int:
    arms = [item.strip() for item in args.arms.split(",") if item.strip()]
    cache_values = [item.strip() for item in args.step_code_cache.split(",") if item.strip()]
    rows: list[dict[str, Any]] = []
    for cache_value in cache_values:
        for arm in arms:
            env = dict(os.environ)
            env["DORMOUSE_STEP_CODE_CACHE"] = cache_value
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "steps-child",
                "--config",
                args.config,
                "--arm",
                arm,
                "--steps",
                str(args.steps),
                "--graph-mode",
                args.graph_mode,
            ]
            if args.bypass_graph_refusal:
                command.append("--bypass-graph-refusal")
            done = subprocess.run(
                command, env=env, capture_output=True, text=True, timeout=args.child_timeout
            )
            marker = [line for line in done.stdout.splitlines() if line.startswith("BENCH_RESULT ")]
            if done.returncode != 0 or not marker:
                sys.stderr.write(done.stdout[-2000:] + done.stderr[-4000:])
                raise SystemExit(f"arm {arm} cache {cache_value} failed ({done.returncode})")
            rows.append(json.loads(marker[-1][len("BENCH_RESULT ") :]))
    baseline = {(row["step_code_cache"], row["graph"]): row for row in rows if row["arm"] == "off"}
    for row in rows:
        base = baseline.get((row["step_code_cache"], row["graph"]))
        if base is not None and row is not base:
            row["median_ms_ratio_vs_off"] = round(row["median_ms"] / base["median_ms"], 3)
            row["loss_mean_delta_vs_off"] = round(row["loss_mean"] - base["loss_mean"], 6)
            row["loss_last_delta_vs_off"] = round(row["loss_last"] - base["loss_last"], 6)
    lines = [json.dumps(row, sort_keys=True) for row in rows]
    for line in lines:
        print(line, flush=True)
    if args.out:
        args.out.write_text("\n".join(lines) + "\n")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    micro = sub.add_parser("micro")
    micro.add_argument("--ms", default=DEFAULT_MICRO_MS)
    micro.add_argument("--shapes", default=DEFAULT_MICRO_SHAPES)
    micro.add_argument("--warmup", type=int, default=5)
    micro.add_argument("--reps", type=int, default=20)
    micro.add_argument("--out", type=Path, default=None)
    micro.set_defaults(func=cmd_micro)

    steps = sub.add_parser("steps")
    steps.add_argument("--config", default=DEFAULT_650M)
    steps.add_argument("--steps", type=int, default=50)
    steps.add_argument("--arms", default="off,dw,dx,both")
    steps.add_argument("--step-code-cache", default="0")
    steps.add_argument("--graph-mode", choices=("auto", "eager", "always"), default="auto")
    steps.add_argument("--bypass-graph-refusal", action="store_true")
    steps.add_argument("--child-timeout", type=float, default=3600.0)
    steps.add_argument("--out", type=Path, default=None)
    steps.set_defaults(func=cmd_steps)

    child = sub.add_parser("steps-child", help=argparse.SUPPRESS)
    child.add_argument("--config", default=DEFAULT_650M)
    child.add_argument("--arm", required=True)
    child.add_argument("--steps", type=int, default=50)
    child.add_argument("--graph-mode", choices=("auto", "eager", "always"), default="auto")
    child.add_argument("--bypass-graph-refusal", action="store_true")
    child.set_defaults(func=cmd_steps_child)
    return parser


def main() -> int:
    args = _parser().parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

"""Section and kernel profile for one 650M dense training step.

GPU-only; run after the live 650M pretrain has freed the card. Reads the config (default
`train/configs/pretrain_v3_650m.toml`) and writes only under --out (default
`wt-v3/runs/profile_650m`, gitignored); it never opens the live run directory.

The eager runner mirrors `GraphStep._body` + the eager AdamW8Bit step, the production
path for `cuda_graph=true, optimizer=adamw8bit`: zero_grad -> code prepare -> forward
(model.loss, autocast bf16) -> backward (checkpoint recompute included) -> scale_grads ->
param_clip -> finite check -> scrub -> clip_grad_norm -> optimizer.step. Per-module CUDA
events split the forward (attn KDA/GQA, FFN, norms, embed, head); the rest of forward is
reported as forward_other (AttnRes mixes, residuals, chunked CE). `--graph` captures the
real GraphStep and reports its replay total separately (sections are unavailable inside a
replayed CUDA graph).

Usage (from wt-v3):
  .venv/bin/python research/speed/profile_650m.py --steps 5 --device cuda
  .venv/bin/python research/speed/profile_650m.py --steps 5 --device cuda --graph
  DORMOUSE_STEP_CODE_CACHE=0 .venv/bin/python research/speed/profile_650m.py --steps 5 --device cuda
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

DEFAULT_CONFIG = "/home/sehaxe/dormouse2/train/configs/pretrain_v3_650m.toml"
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "runs" / "profile_650m"


def _median(values: list[float]) -> float:
    return float(statistics.median(values)) if values else 0.0


def _event_us(event: Any, *names: str) -> float:
    for name in names:
        value = getattr(event, name, None)
        if value is not None:
            return float(value)
    return 0.0


class _ModuleTimer:
    """CUDA-event timing of selected module forwards, bucketed by step phase."""

    def __init__(self, model: torch.nn.Module) -> None:
        from dormouse_train.model.kda import KDA

        self.phase = "idle"
        self.records: list[tuple[str, str, torch.cuda.Event, torch.cuda.Event]] = []
        self._starts: dict[int, list[torch.cuda.Event]] = defaultdict(list)
        self.handles: list[Any] = []

        def add(bucket: str, module: torch.nn.Module) -> None:
            def pre(mod: torch.nn.Module, _inputs: Any) -> None:
                event = torch.cuda.Event(enable_timing=True)
                event.record()
                self._starts[id(mod)].append(event)

            def post(mod: torch.nn.Module, _inputs: Any, _output: Any) -> None:
                event = torch.cuda.Event(enable_timing=True)
                event.record()
                starts = self._starts[id(mod)]
                if not starts:  # pragma: no cover - defensive
                    return
                self.records.append((self.phase, bucket, starts.pop(), event))

            self.handles.append(module.register_forward_pre_hook(pre))
            self.handles.append(module.register_forward_hook(post))

        for block in model.blocks:  # type: ignore[attr-defined]
            add("attn_kda" if isinstance(block.attn, KDA) else "attn_gqa", block.attn)
            add("ffn", block.mlp)
            add("norms", block.norm1)
            add("norms", block.norm2)
        add("embed", model.embed)  # type: ignore[attr-defined]
        add("head", model.head)  # type: ignore[attr-defined]
        add("norms", model.norm)  # type: ignore[attr-defined]

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def totals_ms(self, steps: int) -> dict[str, dict[str, float]]:
        sums: dict[str, float] = defaultdict(float)
        counts: dict[str, int] = defaultdict(int)
        for phase, bucket, start, end in self.records:
            key = f"{phase}/{bucket}"
            sums[key] += start.elapsed_time(end)
            counts[key] += 1
        steps = max(steps, 1)
        return {
            key: {
                "ms_per_step": round(sums[key] / steps, 3),
                "calls_per_step": round(counts[key] / steps, 2),
            }
            for key in sorted(sums)
        }


def _mark(marks: list[tuple[str, torch.cuda.Event]], name: str) -> None:
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    marks.append((name, event))


def _phase_intervals(marks: list[tuple[str, torch.cuda.Event]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for (_, before), (name, after) in itertools.pairwise(marks):
        out[name] = before.elapsed_time(after)
    if len(marks) >= 2:
        out["total"] = marks[0][1].elapsed_time(marks[-1][1])
    return out


def _run_step(
    model: Any,
    optimizer: torch.optim.Optimizer,
    clip: Any,
    config: Any,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    marks: list[tuple[str, torch.cuda.Event]] | None = None,
    timer: _ModuleTimer | None = None,
) -> tuple[list[tuple[str, torch.cuda.Event]], int]:
    """One step in the order of GraphStep._body + eager AdamW8Bit; returns (marks, built)."""
    from dormouse_train.model import lowbit_mm, quant

    marks = [] if marks is None else marks
    if timer is not None:
        timer.phase = "idle"
    _mark(marks, "start")
    optimizer.zero_grad(set_to_none=not bool(config.train.cuda_graph))
    _mark(marks, "zero_grad")
    built = quant.prepare(model) + lowbit_mm.prepare(model)
    _mark(marks, "prepare")
    with quant.deferred_scale():
        with torch.autocast(
            device_type=x.device.type,
            dtype=torch.bfloat16,
            enabled=x.device.type == "cuda",
        ):
            if timer is not None:
                timer.phase = "forward"
            loss = model.loss(x, y)
            if timer is not None:
                timer.phase = "idle"
            _mark(marks, "forward")
        if timer is not None:
            timer.phase = "backward"
        loss.backward()  # type: ignore[no-untyped-call]
        if timer is not None:
            timer.phase = "idle"
        _mark(marks, "backward")
        quant.scale_grads(model)
        _mark(marks, "scale_grads")
    if clip is not None:
        clip()
    _mark(marks, "param_clip")
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    from dormouse_train.train.step import _clip_grads_, _grads_finite, _scrub

    grad_ok = (
        _grads_finite(grads) if grads else torch.ones((), dtype=torch.bool, device=loss.device)
    )
    finite_bool = torch.isfinite(loss) & grad_ok
    finite = finite_bool.to(loss.dtype)
    _mark(marks, "finite")
    _scrub(grads, finite)
    _mark(marks, "scrub")
    _clip_grads_(grads, config.train.grad_clip, finite)
    _mark(marks, "clip_norm")
    optimizer.step()
    _mark(marks, "optimizer")
    return marks, int(built)


def _build(config: Any, device: torch.device) -> tuple[Any, torch.optim.Optimizer, Any]:
    from dormouse_train.model import lowbit_mm, quant
    from dormouse_train.model.model import DormouseModel
    from dormouse_train.optim import build_optimizer
    from dormouse_train.optim.eightbit import reset_8bit_steps
    from dormouse_train.train.gradclip import PerParamClip

    lowbit_mm.set_mode(config.model.lowbit_mode)
    lowbit_mm.set_backward(config.model.lowbit_backward)
    lowbit_mm.set_stats(lowbit_mm.enabled())
    quant.set_width(2)
    torch.manual_seed(config.train.seed)
    model = DormouseModel(
        config.model,
        grad_checkpoint=config.train.grad_checkpoint,
        init_seed=config.train.seed,
        paired_init=config.train.paired_init,
    ).to(device)
    if config.train.shadow_dtype == "bf16":
        model = model.to(torch.bfloat16)
    if config.train.grad_checkpoint:
        quant.set_code_cache(False)
    reset_8bit_steps()
    optimizer = build_optimizer(model, config, 64)
    clip = (
        PerParamClip(
            model.parameters(),
            multiple=config.train.param_clip,
            decay=config.train.param_clip_decay,
        )
        if config.train.param_clip > 0.0
        else None
    )
    return model, optimizer, clip


def _top_ops(prof: Any, steps: int, topk: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for event in prof.key_averages():
        cuda_us = _event_us(event, "self_device_time_total", "self_cuda_time_total")
        cpu_us = _event_us(event, "self_cpu_time_total")
        if cuda_us <= 0.0:
            continue
        rows.append(
            {
                "op": str(event.key),
                "calls": int(getattr(event, "count", 0)),
                "self_cuda_ms_per_step": round(cuda_us / 1000.0 / max(steps, 1), 4),
                "self_cpu_ms_per_step": round(cpu_us / 1000.0 / max(steps, 1), 4),
                "_us": cuda_us,
            }
        )
    rows.sort(key=lambda row: row["_us"], reverse=True)
    out = [{key: value for key, value in row.items() if key != "_us"} for row in rows[:topk]]
    return out


def _graph_bench(
    model: Any,
    optimizer: torch.optim.Optimizer,
    clip: Any,
    config: Any,
    device: torch.device,
    batches_cpu: list[tuple[torch.Tensor, torch.Tensor]],
    steps: int,
) -> dict[str, Any]:
    from dormouse_train.train.graph import GraphStep

    try:
        torch.cuda.empty_cache()
        graph = GraphStep(
            model,
            optimizer,
            batch=config.train.batch,
            seq_len=config.model.seq_len * config.train.pack_docs,
            clip=config.train.grad_clip,
            device=device,
            param_clip=clip,
            body_only=config.train.optimizer == "adamw8bit",
        )
        lr = config.train.lr
        for index in range(2):
            x, y = batches_cpu[index % len(batches_cpu)]
            graph.step(x, y, lr=lr)
        torch.cuda.synchronize(device)
        times: list[float] = []
        for index in range(steps):
            x, y = batches_cpu[index % len(batches_cpu)]
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            graph.step(x, y, lr=lr)
            end.record()
            torch.cuda.synchronize(device)
            times.append(start.elapsed_time(end))
        return {
            "median_ms": round(_median(times), 3),
            "mean_ms": round(sum(times) / len(times), 3),
            "min_ms": round(min(times), 3),
            "samples_ms": [round(value, 3) for value in times],
            "replays": int(graph.replays()),
        }
    except Exception as exc:  # capture refusal is a result, not a crash
        return {"error": f"{type(exc).__name__}: {exc}"}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--steps", type=int, default=5, help="measured eager steps")
    parser.add_argument("--warmup", type=int, default=3, help="untimed warmup steps")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--topk", type=int, default=30)
    parser.add_argument("--prof-steps", type=int, default=1, help="steps inside torch.profiler")
    parser.add_argument("--trace", action="store_true", help="also export chrome trace (large)")
    parser.add_argument("--graph", action="store_true", help="also capture/time GraphStep replay")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.steps < 1 or args.warmup < 0 or args.prof_steps < 1:
        raise SystemExit("steps/prof-steps must be >= 1 and warmup >= 0")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SystemExit("profile_650m needs --device cuda and a CUDA card; not run here")

    from dormouse_train.config_load import load_config
    from dormouse_train.model import lowbit_mm, quant

    # KDA.run reads bool(_alpha_floor_hit) on the host when not capturing (one sync per
    # KDA layer per pass); production replay runs kernels only. Mirror the capture branch
    # for the eager section timer; --graph still times the real GraphStep replay.
    torch.cuda.is_current_stream_capturing = lambda *_a, **_k: True  # type: ignore[assignment]

    config = load_config(args.config)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    properties = torch.cuda.get_device_properties(device)
    print(
        f"device: {properties.name} {properties.total_memory / 2**30:.1f} GiB | "
        f"torch {torch.__version__} | config {args.config}",
        flush=True,
    )
    print(
        f"flags: grad_checkpoint={config.train.grad_checkpoint} "
        f"cuda_graph={config.train.cuda_graph} optimizer={config.train.optimizer} "
        f"lowbit={config.model.lowbit_mode}/{config.model.lowbit_backward} "
        f"activation_store={config.model.activation_store} "
        f"torch_compile={config.train.torch_compile} param_clip={config.train.param_clip} "
        f"step_code_cache={quant.step_code_cache_enabled()}",
        flush=True,
    )

    torch.cuda.reset_peak_memory_stats(device)
    model, optimizer, clip = _build(config, device)
    batch = config.train.batch
    seq = config.model.seq_len * config.train.pack_docs
    generator = torch.Generator().manual_seed(config.train.seed + 1000)
    batches_cpu = [
        (
            torch.randint(0, config.model.vocab, (batch, seq), generator=generator),
            torch.randint(0, config.model.vocab, (batch, seq), generator=generator),
        )
        for _ in range(args.warmup + args.steps + args.prof_steps + 3)
    ]
    batches_gpu = [(x.to(device), y.to(device)) for x, y in batches_cpu]
    model.train()

    for index in range(args.warmup):
        x, y = batches_gpu[index % len(batches_gpu)]
        _run_step(model, optimizer, clip, config, x, y)
    torch.cuda.synchronize(device)
    static_gib = torch.cuda.memory_allocated(device) / 2**30
    lowbit_mm.set_stats(lowbit_mm.enabled())

    timer = _ModuleTimer(model)
    phase_rows: dict[str, list[float]] = defaultdict(list)
    built_slots: list[int] = []
    begin = time.perf_counter()
    step_marks: list[list[tuple[str, torch.cuda.Event]]] = []
    for index in range(args.steps):
        x, y = batches_gpu[index % len(batches_gpu)]
        marks, built = _run_step(model, optimizer, clip, config, x, y, timer=timer)
        step_marks.append(marks)
        built_slots.append(built)
    torch.cuda.synchronize(device)
    # CUDA events may only be queried after completion: compute intervals AFTER the sync.
    for marks in step_marks:
        for name, value in _phase_intervals(marks).items():
            phase_rows[name].append(value)
    wall_ms = (time.perf_counter() - begin) * 1000.0 / args.steps
    timer.close()

    phases = {
        name: {
            "mean_ms": round(sum(values) / len(values), 3),
            "median_ms": round(_median(values), 3),
        }
        for name, values in phase_rows.items()
    }
    for name in (
        "zero_grad",
        "prepare",
        "forward",
        "backward",
        "scale_grads",
        "param_clip",
        "finite",
        "scrub",
        "clip_norm",
        "optimizer",
        "total",
    ):
        phases.setdefault(name, {"mean_ms": 0.0, "median_ms": 0.0})
    modules = timer.totals_ms(args.steps)
    stats = lowbit_mm.take_stats()
    per_step = {key: round(value / args.steps, 3) for key, value in stats.items() if key != "on"}
    per_step["code_slots_prepared"] = round(sum(built_slots) / len(built_slots), 2)
    peak = {
        "static_after_warmup_gib": round(static_gib, 3),
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 3),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved(device) / 2**30, 3),
    }

    print("\n=== phases (CUDA events, ms/step) ===", flush=True)
    for name in (
        "zero_grad",
        "prepare",
        "forward",
        "backward",
        "scale_grads",
        "param_clip",
        "finite",
        "scrub",
        "clip_norm",
        "optimizer",
        "total",
    ):
        row = phases[name]
        total_ms = phases["total"]["median_ms"]
        share = 100.0 * row["median_ms"] / total_ms if total_ms else 0.0
        print(
            f"  {name:12s} median={row['median_ms']:8.3f}  mean={row['mean_ms']:8.3f}  "
            f"share={share:5.1f}%"
        )
    print(f"  wall_ms/step (async, includes host gaps): {wall_ms:.3f}", flush=True)
    print(
        "\n=== module forward buckets (ms/step, recompute during backward included) ===", flush=True
    )
    for key, value in modules.items():
        print(
            f"  {key:24s} ms={value['ms_per_step']:8.3f}  calls/step={value['calls_per_step']:.1f}"
        )
    fwd_buckets = sum(v["ms_per_step"] for k, v in modules.items() if k.startswith("forward/"))
    other_ms = phases["forward"]["median_ms"] - fwd_buckets
    print(f"  forward_other (AttnRes/residual/CE/etc) ~= {other_ms:.3f}")
    print(f"\nlowbit per step: {json.dumps(per_step, sort_keys=True)}")
    print(f"memory GiB: {json.dumps(peak, sort_keys=True)}", flush=True)

    top_ops: list[dict[str, Any]] = []
    trace_path: str | None = None
    prof_error: str | None = None
    try:
        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=activities) as prof:
            for index in range(args.prof_steps):
                x, y = batches_gpu[index % len(batches_gpu)]
                _run_step(model, optimizer, clip, config, x, y)
            torch.cuda.synchronize(device)
        top_ops = _top_ops(prof, args.prof_steps, args.topk)
        try:
            table = prof.key_averages().table(sort_by="self_device_time_total", row_limit=args.topk)
        except Exception:
            table = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=args.topk)
        (out / "top_ops.txt").write_text(table, encoding="utf-8")
        if args.trace:
            trace_path = str(out / "trace.json")
            prof.export_chrome_trace(trace_path)
        print("\n=== top ops by self CUDA time (torch.profiler, ms/step) ===", flush=True)
        print(f"  {'rank':>4s} {'op':52s} {'calls':>8s} {'self_cuda_ms':>12s} {'self_cpu_ms':>12s}")
        for rank, row in enumerate(top_ops, start=1):
            print(
                f"  {rank:4d} {row['op'][:52]:52s} {row['calls']:8d} "
                f"{row['self_cuda_ms_per_step']:12.3f} {row['self_cpu_ms_per_step']:12.3f}"
            )
    except Exception as exc:  # profiler failure must not hide the phase table
        prof_error = f"{type(exc).__name__}: {exc}"
        print(f"profiler failed: {prof_error}", flush=True)

    graph_result: dict[str, Any] | None = None
    if args.graph:
        graph_result = _graph_bench(model, optimizer, clip, config, device, batches_cpu, args.steps)
        print(f"\n=== GraphStep replay ===\n{json.dumps(graph_result, sort_keys=True)}", flush=True)

    summary: dict[str, Any] = {
        "kind": "profile_650m",
        "config": str(args.config),
        "device": str(device),
        "gpu": properties.name,
        "torch": torch.__version__,
        "flags": {
            "grad_checkpoint": config.train.grad_checkpoint,
            "cuda_graph": config.train.cuda_graph,
            "optimizer": config.train.optimizer,
            "lowbit_mode": config.model.lowbit_mode,
            "lowbit_backward": config.model.lowbit_backward,
            "activation_store": config.model.activation_store,
            "torch_compile": config.train.torch_compile,
            "param_clip": config.train.param_clip,
            "weight_average": config.train.weight_average,
            "step_code_cache": quant.step_code_cache_enabled(),
            "DORMOUSE_STEP_CODE_CACHE": os.environ.get("DORMOUSE_STEP_CODE_CACHE"),
            "DORMOUSE_KDA_FLA": os.environ.get("DORMOUSE_KDA_FLA"),
            "tokens_per_step": batch * seq,
        },
        "steps": args.steps,
        "warmup": args.warmup,
        "phases_ms": phases,
        "wall_ms_per_step": round(wall_ms, 3),
        "modules_ms": modules,
        "forward_other_ms": round(other_ms, 3),
        "lowbit_per_step": per_step,
        "memory": peak,
        "top_ops": top_ops,
        "profiler_steps": args.prof_steps,
        "profiler_error": prof_error,
        "trace": trace_path,
        "graph": graph_result,
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"\nwrote {out / 'summary.json'} (top ops table: {out / 'top_ops.txt'})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

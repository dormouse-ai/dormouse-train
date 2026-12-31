#!/usr/bin/env python3
"""Kernel priority profile: 650M MoE-latent train eager/graph, decode graph, Muon.

Each mode builds the model from scratch in its own process (the graph capture after
eager profiling trips the stale-AccumulateGrad stream check). Run under the shared
cuda card lock:

    flock /tmp/opencode/gpu_opt.lock bash -c '
      PY=.venv/bin/python; S=research/speed/profile_kernel_priority.py
      O=research/speed/runs/kernel_priority
      $PY $S --mode eager --out $O/eager.json
      $PY $S --mode graph --out $O/graph.json
      $PY $S --mode decode --out $O/decode.json
      $PY $S --mode muon --out $O/muon.json
    '
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import statistics
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import profile_650m as p650  # noqa: E402

DEFAULT_CONFIG = str(ROOT / "configs" / "650m_moe_latent_gqa.toml")
DEFAULT_OUT = ROOT / "research" / "speed" / "runs" / "kernel_priority"


def _us(event: Any, *names: str) -> float:
    for name in names:
        value = getattr(event, name, None)
        if value is not None:
            return float(value)
    return 0.0


def _dtype_name(event: Any) -> str:
    dt = getattr(event, "device_type", None)
    return str(dt).split(".")[-1] if dt is not None else ""


def _row(event: Any, steps: int, total_ms: float, *, with_shapes: bool = True) -> dict[str, Any]:
    dev_us = _us(event, "self_device_time_total", "self_cuda_time_total")
    cpu_us = float(getattr(event, "self_cpu_time_total", 0.0) or 0.0)
    dev_total_us = _us(event, "device_time_total", "cuda_time_total")
    cpu_total_us = float(getattr(event, "cpu_time_total", 0.0) or 0.0)
    row: dict[str, Any] = {
        "key": str(event.key),
        "count": int(getattr(event, "count", 0)),
        "calls_per_step": round(int(getattr(event, "count", 0)) / max(steps, 1), 2),
        "self_device_ms": round(dev_us / 1000.0 / max(steps, 1), 4),
        "device_total_ms": round(dev_total_us / 1000.0 / max(steps, 1), 4),
        "self_cpu_ms": round(cpu_us / 1000.0 / max(steps, 1), 4),
        "cpu_total_ms": round(cpu_total_us / 1000.0 / max(steps, 1), 4),
        "share_pct": round(100.0 * (dev_us / 1000.0 / max(steps, 1)) / total_ms, 2)
        if total_ms
        else 0.0,
        "device_type": _dtype_name(event),
    }
    if with_shapes:
        shapes = getattr(event, "input_shapes", None)
        if shapes:
            row["input_shapes"] = [
                [int(d) if isinstance(d, int) else str(d) for d in shape][:6] for shape in shapes[:8]
            ]
    return row


def _profile_rows(
    prof: Any, steps: int, total_ms: float, topk: int = 160
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    rows = [_row(e, steps, total_ms) for e in prof.key_averages()]
    rows = [r for r in rows if r["self_device_ms"] > 0 or r["self_cpu_ms"] > 0]
    rows.sort(key=lambda r: (r["self_device_ms"], r["self_cpu_ms"]), reverse=True)
    shape_rows: list[dict[str, Any]] = []
    try:
        grouped = prof.key_averages(group_by_input_shape=True)
    except Exception:
        grouped = []
    for e in grouped:
        r = _row(e, steps, total_ms)
        if r["self_device_ms"] <= 0 and r["self_cpu_ms"] <= 0:
            continue
        r["key"] = r["key"][:160]
        shape_rows.append(r)
    shape_rows.sort(key=lambda r: (r["self_device_ms"], r["self_cpu_ms"]), reverse=True)
    sums: dict[str, float] = defaultdict(float)
    for r in rows:
        sums["all_self_device_ms"] += r["self_device_ms"]
        sums["all_self_cpu_ms"] += r["self_cpu_ms"]
        if r["self_cpu_ms"] > 0:
            sums["cpu_rows_self_device_ms"] += r["self_device_ms"]
        else:
            sums["dev_only_rows_self_device_ms"] += r["self_device_ms"]
    meta = {
        "sums": {k: round(v, 3) for k, v in sums.items()},
        "n_rows": len(rows),
    }
    return rows[:topk], shape_rows[:topk], meta


def _cuda_props(device: torch.device) -> dict[str, Any]:
    p = torch.cuda.get_device_properties(device)
    return {
        "name": p.name,
        "total_gib": round(p.total_memory / 2**30, 2),
        "torch": torch.__version__,
    }


def _write(out: Path, payload: dict[str, Any]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(f"wrote {out}", flush=True)


def _flags(config: Any) -> dict[str, Any]:
    from dormouse_train.model import quant

    return {
        "config": str(config.train.out),
        "grad_checkpoint": bool(config.train.grad_checkpoint),
        "cuda_graph": bool(config.train.cuda_graph),
        "optimizer": str(config.train.optimizer),
        "shadow_dtype": str(config.train.shadow_dtype),
        "lr": float(config.train.lr),
        "lr_muon": float(getattr(config.train, "lr_muon", 0.0)),
        "lr_adamw": float(getattr(config.train, "lr_adamw", 0.0)),
        "lowbit_mode": str(config.model.lowbit_mode),
        "lowbit_backward": str(config.model.lowbit_backward),
        "activation_store": str(config.model.activation_store),
        "param_clip": float(config.train.param_clip),
        "paired_init": bool(config.train.paired_init),
        "step_code_cache": bool(quant.step_code_cache_enabled()),
        "batch": int(config.train.batch),
        "seq_len": int(config.model.seq_len),
        "pack_docs": int(config.train.pack_docs),
        "tokens_per_step": int(config.train.batch * config.model.seq_len * config.train.pack_docs),
    }


def _model_dtype_setup(config: Any, model: torch.nn.Module, device: torch.device) -> torch.nn.Module:
    if config.train.shadow_dtype == "bf16":
        model = model.to(torch.bfloat16)
    return model


def mode_eager(args: argparse.Namespace, config: Any, device: torch.device) -> dict[str, Any]:
    from dormouse_train.config_load import load_config
    from dormouse_train.model import lowbit_mm, quant

    # Match the capture branch: KDA host flag reads would otherwise sync per layer.
    torch.cuda.is_current_stream_capturing = lambda *_a, **_k: True  # type: ignore[assignment]
    torch.manual_seed(config.train.seed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model, optimizer, clip = p650._build(config, device)
    batch = config.train.batch
    seq = config.model.seq_len * config.train.pack_docs
    gen = torch.Generator().manual_seed(config.train.seed + 1000)
    batches_cpu = [
        (
            torch.randint(0, config.model.vocab, (batch, seq), generator=gen),
            torch.randint(0, config.model.vocab, (batch, seq), generator=gen),
        )
        for _ in range(args.warmup + args.steps + args.prof_steps + 3)
    ]
    batches_gpu = [(x.to(device), y.to(device)) for x, y in batches_cpu]
    model.train()
    for i in range(args.warmup):
        x, y = batches_gpu[i % len(batches_gpu)]
        p650._run_step(model, optimizer, clip, config, x, y)
    torch.cuda.synchronize(device)
    lowbit_mm.set_stats(lowbit_mm.enabled())

    timer = p650._ModuleTimer(model)
    phase_rows: dict[str, list[float]] = defaultdict(list)
    marks_list: list[list[tuple[str, torch.cuda.Event]]] = []
    built_slots: list[int] = []
    begin = time.perf_counter()
    for i in range(args.steps):
        x, y = batches_gpu[i % len(batches_gpu)]
        marks, built = p650._run_step(model, optimizer, clip, config, x, y, timer=timer)
        marks_list.append(marks)
        built_slots.append(built)
    torch.cuda.synchronize(device)
    wall_ms = (time.perf_counter() - begin) * 1000.0 / args.steps
    for marks in marks_list:
        for name, value in p650._phase_intervals(marks).items():
            phase_rows[name].append(value)
    timer.close()
    phases = {
        name: {
            "mean_ms": round(sum(v) / len(v), 3),
            "median_ms": round(p650._median(v), 3),
        }
        for name, v in phase_rows.items()
    }
    total_ms = phases.get("total", {}).get("median_ms", 0.0)
    modules = timer.totals_ms(args.steps)
    stats = lowbit_mm.take_stats()
    per_step = {k: round(v / args.steps, 3) for k, v in stats.items() if k != "on"}
    fwd_buckets = sum(v["ms_per_step"] for k, v in modules.items() if k.startswith("forward/"))
    other_ms = phases.get("forward", {}).get("median_ms", 0.0) - fwd_buckets

    prof_rows: list[dict[str, Any]] = []
    shape_rows: list[dict[str, Any]] = []
    prof_meta: dict[str, Any] = {}
    table = ""
    try:
        acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=acts, record_shapes=True) as prof:
            for _ in range(args.prof_steps):
                x, y = batches_gpu[0]
                p650._run_step(model, optimizer, clip, config, x, y)
            torch.cuda.synchronize(device)
        prof_rows, shape_rows, prof_meta = _profile_rows(
            prof, args.prof_steps, total_ms, topk=args.topk
        )
        try:
            table = prof.key_averages().table(
                sort_by="self_device_time_total", row_limit=args.topk
            )
        except Exception:
            table = prof.key_averages().table(
                sort_by="self_cuda_time_total", row_limit=args.topk
            )
    except Exception as exc:
        prof_meta = {"error": f"{type(exc).__name__}: {exc}"}

    return {
        "kind": "kernel_priority_eager",
        "gpu": _cuda_props(device),
        "flags": _flags(config),
        "steps": args.steps,
        "warmup": args.warmup,
        "phases_ms": phases,
        "wall_ms_per_step": round(wall_ms, 3),
        "modules_ms": modules,
        "forward_other_ms": round(other_ms, 3),
        "lowbit_per_step": per_step,
        "memory_gib": {
            "static_after_warmup": round(torch.cuda.memory_allocated(device) / 2**30, 3),
            "peak_allocated": round(torch.cuda.max_memory_allocated(device) / 2**30, 3),
            "peak_reserved": round(torch.cuda.max_memory_reserved(device) / 2**30, 3),
        },
        "profiler": prof_meta,
        "top_ops": prof_rows,
        "shape_ops": shape_rows,
        "top_ops_table": table,
    }


def mode_graph(args: argparse.Namespace, config: Any, device: torch.device) -> dict[str, Any]:
    from dormouse_train.train.graph import GraphStep

    torch.manual_seed(config.train.seed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model, optimizer, clip = p650._build(config, device)
    batch = config.train.batch
    seq = config.model.seq_len * config.train.pack_docs
    gen = torch.Generator().manual_seed(config.train.seed + 1000)
    n = args.warmup + args.steps + args.prof_steps + 4
    batches_cpu = [
        (
            torch.randint(0, config.model.vocab, (batch, seq), generator=gen),
            torch.randint(0, config.model.vocab, (batch, seq), generator=gen),
        )
        for _ in range(n)
    ]
    graph = GraphStep(
        model,
        optimizer,
        batch=batch,
        seq_len=seq,
        clip=config.train.grad_clip,
        device=device,
        param_clip=clip,
        body_only=config.train.optimizer == "adamw8bit",
    )
    lr = float(config.train.lr)
    for i in range(2):
        graph.step(batches_cpu[i % n][0], batches_cpu[i % n][1], lr=lr)
    torch.cuda.synchronize(device)

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(args.steps)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(args.steps)]
    begin = time.perf_counter()
    for i in range(args.steps):
        x, y = batches_cpu[i % n]
        starts[i].record()
        graph.step(x, y, lr=lr)
        ends[i].record()
    torch.cuda.synchronize(device)
    wall_ms = (time.perf_counter() - begin) * 1000.0 / args.steps
    times = [s.elapsed_time(e) for s, e in zip(starts, ends, strict=True)]
    median_ms = p650._median(times)
    sorted_t = sorted(times)
    p95 = sorted_t[min(len(sorted_t) - 1, int(0.95 * len(sorted_t)))]
    mem_after_capture = round(torch.cuda.memory_allocated(device) / 2**30, 3)

    prof_rows: list[dict[str, Any]] = []
    shape_rows: list[dict[str, Any]] = []
    prof_meta: dict[str, Any] = {}
    table = ""
    try:
        acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=acts) as prof:
            for i in range(args.prof_steps):
                x, y = batches_cpu[(args.steps + i) % n]
                graph.step(x, y, lr=lr)
            torch.cuda.synchronize(device)
        prof_rows, shape_rows, prof_meta = _profile_rows(
            prof, args.prof_steps, median_ms, topk=args.topk
        )
        try:
            table = prof.key_averages().table(
                sort_by="self_device_time_total", row_limit=args.topk
            )
        except Exception:
            table = prof.key_averages().table(
                sort_by="self_cuda_time_total", row_limit=args.topk
            )
    except Exception as exc:
        prof_meta = {"error": f"{type(exc).__name__}: {exc}"}

    return {
        "kind": "kernel_priority_graph",
        "gpu": _cuda_props(device),
        "flags": _flags(config),
        "steps": args.steps,
        "warmup": 2,
        "graph_ms": {
            "median": round(median_ms, 3),
            "mean": round(sum(times) / len(times), 3),
            "min": round(min(times), 3),
            "p95": round(p95, 3),
            "samples": [round(t, 3) for t in times],
            "wall_ms_per_step": round(wall_ms, 3),
        },
        "tokens_per_s": round(1000.0 * batch * seq / median_ms, 1) if median_ms else 0.0,
        "replays": int(graph.replays()) if hasattr(graph, "replays") else None,
        "memory_gib": {
            "after_capture": mem_after_capture,
            "peak_allocated": round(torch.cuda.max_memory_allocated(device) / 2**30, 3),
            "peak_reserved": round(torch.cuda.max_memory_reserved(device) / 2**30, 3),
        },
        "profiler": prof_meta,
        "top_ops": prof_rows,
        "shape_ops": shape_rows,
        "top_ops_table": table,
    }


def _build_decode_model(config: Any, device: torch.device) -> Any:
    from dormouse_train.model import lowbit_mm, quant
    from dormouse_train.model.model import DormouseModel

    lowbit_mm.set_mode(config.model.lowbit_mode)
    lowbit_mm.set_backward(config.model.lowbit_backward)
    lowbit_mm.set_stats(False)
    quant.set_width(2)
    quant.set_code_cache(True)
    torch.manual_seed(config.train.seed)
    model = DormouseModel(
        config.model,
        grad_checkpoint=False,
        init_seed=config.train.seed,
        paired_init=config.train.paired_init,
    ).to(device)
    model = _model_dtype_setup(config, model, device)
    model.eval()
    quant.prepare(model)
    lowbit_mm.prepare(model)
    return model


def mode_decode(args: argparse.Namespace, config: Any, device: torch.device) -> dict[str, Any]:
    from dormouse_train.model.decode import DecodeSession

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = _build_decode_model(config, device)
    max_seq = 2048
    # Chunk-aligned prompt: prefill tiles one window and the decode steps stay inside
    # the 2048-position KV pool, which is read in full (mask keys <= pos) every step.
    prompt_len = 1984
    gen = torch.Generator().manual_seed(123)
    ids = torch.randint(0, config.model.vocab, (1, prompt_len), generator=gen).to(device)

    # Eager chain profile (one warmed step, shapes recorded for source attribution).
    eager: dict[str, Any] = {}
    try:
        session = DecodeSession(model, max_seq=max_seq, batch=1)
        session.prefill(ids)
        torch.cuda.synchronize(device)
        for _ in range(2):
            session.step()
        torch.cuda.synchronize(device)
        ev = []
        for _ in range(args.steps):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            session.step()
            e.record()
            ev.append((s, e))
        torch.cuda.synchronize(device)
        eager_times = [s.elapsed_time(e) for s, e in ev]
        del session
        session2 = DecodeSession(model, max_seq=max_seq, batch=1)
        session2.prefill(ids)
        session2.step()
        torch.cuda.synchronize(device)
        acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=acts, record_shapes=True) as prof:
            session2.step()
            torch.cuda.synchronize(device)
        rows, shapes, meta = _profile_rows(
            prof, 1, p650._median(eager_times), topk=args.topk
        )
        eager = {
            "step_ms": {
                "median": round(p650._median(eager_times), 3),
                "mean": round(sum(eager_times) / len(eager_times), 3),
                "min": round(min(eager_times), 3),
            },
            "profiler": meta,
            "top_ops": rows,
            "shape_ops": shapes,
        }
        del session2
        torch.cuda.empty_cache()
    except Exception as exc:
        eager = {"error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-2000:]}

    # Graph capture + replay timing.
    graph_error: str | None = None
    times: list[float] = []
    wall_ms = 0.0
    rows: list[dict[str, Any]] = []
    shapes: list[dict[str, Any]] = []
    meta: dict[str, Any] = {}
    table = ""
    try:
        session = DecodeSession(model, max_seq=max_seq, batch=1)
        session.capture()
        session.prefill(ids)
        torch.cuda.synchronize(device)
        for _ in range(2):
            session.step()
        torch.cuda.synchronize(device)
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(args.steps)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(args.steps)]
        begin = time.perf_counter()
        for i in range(args.steps):
            starts[i].record()
            session.step()
            ends[i].record()
        torch.cuda.synchronize(device)
        wall_ms = (time.perf_counter() - begin) * 1000.0 / args.steps
        times = [s.elapsed_time(e) for s, e in zip(starts, ends, strict=True)]
        acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=acts) as prof:
            for _ in range(args.prof_steps):
                session.step()
            torch.cuda.synchronize(device)
        rows, shapes, meta = _profile_rows(
            prof, args.prof_steps, p650._median(times), topk=args.topk
        )
        try:
            table = prof.key_averages().table(
                sort_by="self_device_time_total", row_limit=args.topk
            )
        except Exception:
            table = prof.key_averages().table(
                sort_by="self_cuda_time_total", row_limit=args.topk
            )
    except Exception as exc:
        graph_error = f"{type(exc).__name__}: {exc}"
        meta = {"error": graph_error, "trace": traceback.format_exc()[-2000:]}
    median_ms = p650._median(times)
    sorted_t = sorted(times)
    p95 = sorted_t[min(len(sorted_t) - 1, int(0.95 * len(sorted_t)))] if sorted_t else 0.0

    return {
        "kind": "kernel_priority_decode",
        "gpu": _cuda_props(device),
        "flags": _flags(config),
        "decode": {
            "batch": 1,
            "max_seq": max_seq,
            "prefill_len": prompt_len,
            "kv_mode": "bf16",
            "steps": args.steps,
        },
        "graph_ms": {
            "median": round(median_ms, 3),
            "mean": round(sum(times) / max(len(times), 1), 3),
            "min": round(min(times), 3) if times else 0.0,
            "p95": round(p95, 3),
            "samples": [round(t, 3) for t in times],
            "wall_ms_per_step": round(wall_ms, 3),
        },
        "graph_error": graph_error,
        "eager": eager,
        "memory_gib": {
            "peak_allocated": round(torch.cuda.max_memory_allocated(device) / 2**30, 3),
            "peak_reserved": round(torch.cuda.max_memory_reserved(device) / 2**30, 3),
        },
        "profiler": meta,
        "top_ops": rows,
        "shape_ops": shapes,
        "top_ops_table": table,
    }


def _time_fn(fn: Any, reps: int = 3, warmup: int = 1) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        out = fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
        del out
    return float(statistics.median(ts))


def mode_muon(args: argparse.Namespace, config: Any, device: torch.device) -> dict[str, Any]:
    from dormouse_train.model import lowbit_mm, quant
    from dormouse_train.model.model import DormouseModel
    from dormouse_train.optim import build_optimizer
    from dormouse_train.optim.muon import (
        COLROW_EPS,
        NS_COEFFS,
        NS_STEPS,
        _arm,
        colrow,
        polar,
        spectral_bound,
    )
    from dormouse_train.train.gradclip import PerParamClip

    train = dataclasses.replace(
        config.train,
        optimizer="muon",
        shadow_dtype="fp32",
        cuda_graph=False,
        grad_checkpoint=False,
        lr_muon=args.lr_muon,
        lr_adamw=args.lr_adamw,
    )
    config = dataclasses.replace(config, train=train)
    lowbit_mm.set_mode(config.model.lowbit_mode)
    lowbit_mm.set_backward(config.model.lowbit_backward)
    lowbit_mm.set_stats(lowbit_mm.enabled())
    quant.set_width(2)
    torch.manual_seed(config.train.seed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = DormouseModel(
        config.model,
        grad_checkpoint=False,
        init_seed=config.train.seed,
        paired_init=config.train.paired_init,
    ).to(device)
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
    shape_counts: dict[tuple[int, ...], int] = defaultdict(int)
    muon_tensors = 0
    muon_elems = 0
    adamw_tensors = 0
    adamw_elems = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        shape_counts[tuple(p.shape)] += 1
        if _arm(name, p) == "muon":
            muon_tensors += 1
            muon_elems += p.numel()
        else:
            adamw_tensors += 1
            adamw_elems += p.numel()
        p.grad = torch.randn_like(p) * 1e-3
    torch.cuda.synchronize(device)

    # Warmup one optimizer step (allocates state), then time full steps.
    optimizer.step()
    torch.cuda.synchronize(device)
    peak_after_warmup = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
    state_bytes = sum(
        v.numel() * v.element_size()
        for st in optimizer.state.values()
        for v in st.values()
        if isinstance(v, torch.Tensor)
    )
    times = []
    for _ in range(args.steps):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        optimizer.step()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    step_ms = p650._median(times)

    prof_rows: list[dict[str, Any]] = []
    shape_rows: list[dict[str, Any]] = []
    prof_meta: dict[str, Any] = {}
    try:
        acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=acts, record_shapes=True) as prof:
            optimizer.step()
            torch.cuda.synchronize(device)
        prof_rows, shape_rows, prof_meta = _profile_rows(prof, 1, step_ms, topk=args.topk)
    except Exception as exc:
        prof_meta = {"error": f"{type(exc).__name__}: {exc}"}

    # Isolated part timings on the real shapes (one tensor per unique shape, median of 3).
    parts: list[dict[str, Any]] = []
    for shape, count in sorted(shape_counts.items(), key=lambda kv: (-int(torch.tensor(kv[0]).prod()), kv[0])):
        if len(shape) not in (2, 3):
            continue
        x = torch.randn(shape, device=device, dtype=torch.float32)
        g = torch.randn(shape, device=device, dtype=torch.float32)
        buf = torch.zeros_like(x)
        lr = args.lr_muon
        decay = 0.1
        mu = 0.95
        n = shape[-1]

        def _mom() -> None:
            buf.mul_(mu).add_(g, alpha=1.0 - mu)

        def _decay_add() -> None:
            x.mul_(1.0 - lr * decay)
            x.add_(g, alpha=-lr * n**0.5)

        def _sb() -> Any:
            return spectral_bound(x)

        def _polar() -> Any:
            return polar(x, steps=NS_STEPS)

        bound = spectral_bound(x).clamp_min(1e-7).unsqueeze(-1).unsqueeze(-1)
        norm_work = x / bound
        if norm_work.shape[-2] > norm_work.shape[-1]:
            norm_work = norm_work.transpose(-2, -1).contiguous()
        norm_prep_ms = _time_fn(
            lambda: x / spectral_bound(x).clamp_min(1e-7).unsqueeze(-1).unsqueeze(-1)
        )

        def _ns_only() -> Any:
            work = norm_work
            a, b, c = NS_COEFFS
            for _ in range(NS_STEPS):
                gram = work @ work.transpose(-2, -1)
                work = a * work + (c * (gram @ gram) + b * gram) @ work
            return work

        def _colrow() -> Any:
            return colrow(buf.clone(), eps=COLROW_EPS)

        t_sb = _time_fn(_sb)
        t_polar = _time_fn(_polar)
        t_ns = _time_fn(_ns_only)
        t_colrow = _time_fn(_colrow)
        t_mom = _time_fn(_mom)
        t_decay_add = _time_fn(_decay_add)
        parts.append(
            {
                "shape": list(shape),
                "count": count,
                "elems": int(torch.tensor(shape).prod()) * count,
                "spectral_bound_ms_each": round(t_sb, 4),
                "polar_ms_each": round(t_polar, 4),
                "norm_prep_ms_each": round(norm_prep_ms, 4),
                "ns5_ms_each": round(t_ns, 4),
                "colrow_ms_each": round(t_colrow, 4),
                "momentum_ms_each": round(t_mom, 4),
                "decay_add_ms_each": round(t_decay_add, 4),
                "polar_total_ms": round(t_polar * count, 2),
                "norm_prep_total_ms": round(norm_prep_ms * count, 2),
                "ns5_total_ms": round(t_ns * count, 2),
                "spectral_bound_total_ms": round(t_sb * count, 2),
                "colrow_total_ms": round(t_colrow * count, 2),
                "momentum_total_ms": round(t_mom * count, 2),
                "decay_add_total_ms": round(t_decay_add * count, 2),
            }
        )
        del x, g, buf
        torch.cuda.empty_cache()

    totals = {
        key: round(sum(p[key] for p in parts), 2)
        for key in (
            "polar_total_ms",
            "norm_prep_total_ms",
            "ns5_total_ms",
            "spectral_bound_total_ms",
            "colrow_total_ms",
            "momentum_total_ms",
            "decay_add_total_ms",
        )
    }
    return {
        "kind": "kernel_priority_muon",
        "gpu": _cuda_props(device),
        "config": {
            "optimizer": "muon",
            "shadow_dtype": "fp32",
            "lr_muon": args.lr_muon,
            "lr_adamw": args.lr_adamw,
            "ns_steps": NS_STEPS,
            "ns_coeffs": list(NS_COEFFS),
            "momentum": 0.95,
            "weight_decay": 0.1,
        },
        "tensors": {
            "muon_tensors": muon_tensors,
            "muon_elems": muon_elems,
            "adamw_tensors": adamw_tensors,
            "adamw_elems": adamw_elems,
            "by_shape": [
                {"shape": list(s), "count": c} for s, c in sorted(shape_counts.items(), key=lambda kv: -int(torch.tensor(kv[0]).prod()))
            ],
        },
        "optimizer_step_ms": {
            "median": round(step_ms, 2),
            "mean": round(sum(times) / len(times), 2),
            "min": round(min(times), 2),
            "samples": [round(t, 2) for t in times],
        },
        "memory_gib": {
            "peak_after_warmup": peak_after_warmup,
            "peak_allocated": round(torch.cuda.max_memory_allocated(device) / 2**30, 3),
            "peak_reserved": round(torch.cuda.max_memory_reserved(device) / 2**30, 3),
            "state_bytes": int(state_bytes),
            "state_gib": round(state_bytes / 2**30, 3),
        },
        "isolated_parts": parts,
        "isolated_totals_ms": totals,
        "profiler": prof_meta,
        "top_ops": prof_rows,
        "shape_ops": shape_rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["eager", "graph", "decode", "muon"], required=True)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--prof-steps", type=int, default=1)
    ap.add_argument("--topk", type=int, default=160)
    ap.add_argument("--lr-muon", type=float, default=2.5e-4)
    ap.add_argument("--lr-adamw", type=float, default=2e-5)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT / "summary.json")
    args = ap.parse_args()
    from dormouse_train.config_load import load_config

    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise SystemExit("needs CUDA")
    config = load_config(args.config)
    print(
        f"mode={args.mode} gpu={torch.cuda.get_device_name(0)} torch={torch.__version__} "
        f"config={args.config} out={args.out}",
        flush=True,
    )
    try:
        if args.mode == "eager":
            payload = mode_eager(args, config, device)
        elif args.mode == "graph":
            payload = mode_graph(args, config, device)
        elif args.mode == "decode":
            payload = mode_decode(args, config, device)
        else:
            payload = mode_muon(args, config, device)
        _write(args.out, payload)
        if args.mode == "eager":
            table_path = args.out.with_name(args.out.stem + "_top_ops.txt")
            table_path.write_text(payload.get("top_ops_table", ""), encoding="utf-8")
        elif args.mode == "graph":
            (args.out.with_name(args.out.stem + "_top_ops.txt")).write_text(
                payload.get("top_ops_table", ""), encoding="utf-8"
            )
            print("graph:", json.dumps({k: v for k, v in payload["graph_ms"].items() if k != "samples"}))
        elif args.mode == "decode":
            (args.out.with_name(args.out.stem + "_top_ops.txt")).write_text(
                payload.get("top_ops_table", ""), encoding="utf-8"
            )
            print("decode graph:", json.dumps({k: v for k, v in payload["graph_ms"].items() if k != "samples"}))
            if "step_ms" in payload.get("eager", {}):
                print("decode eager:", json.dumps(payload["eager"]["step_ms"]))
        else:
            print("muon:", json.dumps(payload["optimizer_step_ms"]))
            print("muon totals:", json.dumps(payload["isolated_totals_ms"]))
    except Exception as exc:
        payload = {
            "kind": f"kernel_priority_{args.mode}",
            "error": f"{type(exc).__name__}: {exc}",
            "trace": traceback.format_exc(),
        }
        _write(args.out, payload)
        traceback.print_exc()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

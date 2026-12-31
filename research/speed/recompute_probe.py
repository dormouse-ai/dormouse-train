"""Measure 650M training-step memory with grad_checkpoint on/off at several windows.

GPU-only probe for the recompute-off question. It builds the real 650M stack from
the config, mirrors `profile_650m._run_step` (eager body: zero_grad -> code prepare ->
forward -> backward -> scale_grads -> clip/scrub -> optimizer), and runs 1-2 steps per
window. Every (grad_checkpoint, window) pair runs in a fresh child process so an OOM
is recorded cleanly and the card is released between measurements.

Parent (under `flock /tmp/opencode/gpu_opt.lock`):
  .venv/bin/python research/speed/recompute_probe.py
  .venv/bin/python research/speed/recompute_probe.py --seq-lens 2048,4096,8192

Writes `research/speed/recompute_probe.json` and prints a table. It does not edit the
model, config, or run directories.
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

DEFAULT_CONFIG = "/home/sehaxe/dormouse2/train/configs/pretrain_v3_650m.toml"
HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "recompute_probe.json"
RESULT_MARK = "RECOMPUTE_PROBE_RESULT "
GIB = float(2**30)


def _gib(value: float) -> float:
    return round(float(value) / GIB, 3)


def _oom_message(exc: BaseException) -> str:
    text = " ".join(str(exc).split())
    return text[:700]


def _run_child(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    from dormouse_train.config_load import load_config
    from dormouse_train.model import quant

    if not torch.cuda.is_available():
        raise SystemExit("recompute_probe needs a CUDA card")
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)

    config = load_config(args.config)
    base_seq = config.model.seq_len
    window = int(args.seq_len)
    if window >= base_seq and window % base_seq == 0:
        model_seq = base_seq
        pack_docs = window // base_seq
    else:
        model_seq = window
        pack_docs = 1
    config = dataclasses.replace(
        config,
        model=dataclasses.replace(config.model, seq_len=model_seq),
        train=dataclasses.replace(
            config.train,
            grad_checkpoint=bool(args.grad_checkpoint),
            pack_docs=pack_docs,
        ),
    )

    report: dict[str, Any] = {
        "kind": "recompute_probe",
        "config": str(args.config),
        "gpu": props.name,
        "gpu_total_gib": round(props.total_memory / GIB, 3),
        "torch": torch.__version__,
        "seq_len": window,
        "model_seq_len": model_seq,
        "pack_docs": pack_docs,
        "tokens": int(config.train.batch) * window,
        "grad_checkpoint": bool(config.train.grad_checkpoint),
        "steps_requested": int(args.steps),
        "warmup": int(args.warmup),
        "status": "ok",
        "stage": "init",
        "memory": {},
        "timing_ms": {},
    }

    # Mirror production body-only graph: no full quant code cache (GraphStep sets
    # set_code_cache(False) for body_only=True). profile_650m does this only when
    # grad_checkpoint is on; do it unconditionally so the two arms are comparable.
    quant.set_code_cache(False)
    # KDA host clamp read: skip while timing; production replay is kernel-only.
    torch.cuda.is_current_stream_capturing = lambda *_a, **_k: True  # type: ignore[assignment]

    def snapshot() -> dict[str, float]:
        free, total = torch.cuda.mem_get_info(device)
        return {
            "allocated_gib": _gib(torch.cuda.memory_allocated(device)),
            "reserved_gib": _gib(torch.cuda.memory_reserved(device)),
            "peak_allocated_gib": _gib(torch.cuda.max_memory_allocated(device)),
            "peak_reserved_gib": _gib(torch.cuda.max_memory_reserved(device)),
            "free_gib": _gib(free),
        }

    model = optimizer = clip = None
    try:
        from profile_650m import _build, _phase_intervals, _run_step

        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        report["stage"] = "build"
        model, optimizer, clip = _build(config, device)
        if args.skip_checkpoint or args.skip_mlp_layers:
            # Diagnostic only: bypass selected per-block checkpoint boundaries to
            # attribute memory/FLOPs to read_segment / attn_write / mlp_write.
            import dormouse_train.model.model as model_module

            skip = {name.strip() for name in args.skip_checkpoint.split(",") if name.strip()}
            skip_mlp_layers = int(args.skip_mlp_layers)
            report["skip_checkpoint"] = sorted(skip)
            if skip_mlp_layers:
                report["skip_mlp_layers"] = skip_mlp_layers
            block_index = {id(block): index for index, block in enumerate(model.blocks)}
            original_checkpoint = model_module.checkpoint

            def selective_checkpoint(fn: Any, *fargs: Any, **fkwargs: Any) -> Any:
                name = getattr(fn, "__name__", "")
                if name in skip:
                    return fn(*fargs)
                if name == "mlp_write" and skip_mlp_layers:
                    owner = getattr(fn, "__self__", None)
                    if block_index.get(id(owner), 10**9) < skip_mlp_layers:
                        return fn(*fargs)
                return original_checkpoint(fn, *fargs, **fkwargs)

            model_module.checkpoint = selective_checkpoint  # type: ignore[assignment]
        torch.cuda.synchronize(device)
        report["build_s"] = round(time.perf_counter() - t0, 3)
        report["memory"]["after_build"] = snapshot()

        batch = int(config.train.batch)
        generator = torch.Generator().manual_seed(config.train.seed + 1000)
        batches_cpu = [
            (
                torch.randint(0, config.model.vocab, (batch, window), generator=generator),
                torch.randint(0, config.model.vocab, (batch, window), generator=generator),
            )
            for _ in range(max(1, int(args.warmup) + int(args.steps)) + 1)
        ]
        batches_gpu = [(x.to(device), y.to(device)) for x, y in batches_cpu]
        model.train()

        # Warmup fills optimizer state and step code caches; its peak is recorded too.
        for index in range(int(args.warmup)):
            report["stage"] = f"warmup[{index}]"
            _run_step(model, optimizer, clip, config, *batches_gpu[index % len(batches_gpu)])
            torch.cuda.synchronize(device)
        torch.cuda.synchronize(device)
        report["memory"]["after_warmup"] = snapshot()

        # Measure steps with the peak reset so warmup does not blur the steady peak.
        torch.cuda.reset_peak_memory_stats(device)
        phases: dict[str, list[float]] = {}
        step_times_ms: list[float] = []
        for index in range(int(args.steps)):
            report["stage"] = f"step[{index}]"
            start = time.perf_counter()
            marks, _built = _run_step(
                model, optimizer, clip, config, *batches_gpu[(int(args.warmup) + index) % len(batches_gpu)]
            )
            torch.cuda.synchronize(device)
            step_times_ms.append((time.perf_counter() - start) * 1000.0)
            for name, value in _phase_intervals(marks).items():
                phases.setdefault(name, []).append(float(value))
        report["stage"] = "done"
        report["memory"]["steady_peak"] = snapshot()
        report["timing_ms"] = {
            "step_wall_ms": [round(v, 3) for v in step_times_ms],
            "phases_median_ms": {
                key: round(sorted(vals)[len(vals) // 2], 3) for key, vals in phases.items()
            },
        }
    except torch.cuda.OutOfMemoryError as exc:
        report["status"] = "oom"
        report["oom_message"] = _oom_message(exc)
        try:
            report["memory"]["at_oom"] = snapshot()
        except Exception as inner:  # pragma: no cover - defensive
            report["memory"]["at_oom"] = {"error": str(inner)}
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            report["status"] = "oom"
            report["oom_message"] = _oom_message(exc)
            try:
                report["memory"]["at_oom"] = snapshot()
            except Exception as inner:  # pragma: no cover - defensive
                report["memory"]["at_oom"] = {"error": str(inner)}
        else:
            report["status"] = "error"
            report["error"] = f"{type(exc).__name__}: {_oom_message(exc)}"
    except Exception as exc:
        report["status"] = "error"
        report["error"] = f"{type(exc).__name__}: {_oom_message(exc)}"
    finally:
        # Drop references before the process exits so the allocator can release.
        model = optimizer = clip = None
    return report


def _parse_seq_lens(text: str) -> list[int]:
    values = [int(token) for token in text.replace(" ", "").split(",") if token]
    if not values or any(v <= 0 for v in values):
        raise SystemExit("--seq-lens must be a comma-separated list of positive integers")
    return values


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--seq-lens", default="8192,4096,2048")
    parser.add_argument("--steps", type=int, default=1, help="measured steps per arm")
    parser.add_argument("--warmup", type=int, default=1, help="untimed warmup steps per arm")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--no-baseline", action="store_true", help="skip checkpoint=True 8192")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--seq-len", type=int, default=8192, help=argparse.SUPPRESS)
    parser.add_argument("--grad-checkpoint", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--skip-checkpoint", default="", help=argparse.SUPPRESS)
    parser.add_argument("--skip-mlp-layers", type=int, default=0, help=argparse.SUPPRESS)
    return parser


def _child_cmd(args: argparse.Namespace, seq_len: int, ckpt: bool) -> list[str]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--child",
        "--config",
        str(args.config),
        "--seq-len",
        str(seq_len),
        "--steps",
        str(args.steps),
        "--warmup",
        str(args.warmup),
    ]
    if ckpt:
        cmd.append("--grad-checkpoint")
    return cmd


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.child:
        report = _run_child(args)
        print(RESULT_MARK + json.dumps(report, sort_keys=True), flush=True)
        return 0

    if args.steps < 1 or args.warmup < 0:
        raise SystemExit("--steps must be >= 1 and --warmup >= 0")

    seq_lens = _parse_seq_lens(args.seq_lens)
    # Smallest window first: linear memory slope before risking a large OOM.
    arms: list[tuple[int, bool]] = [(seq, False) for seq in sorted(seq_lens)]
    if not args.no_baseline and 8192 in seq_lens:
        arms.append((8192, True))

    runs: list[dict[str, Any]] = []
    print(f"recompute_probe: {len(arms)} arms (grad_checkpoint=False + baseline)", flush=True)
    for seq_len, ckpt in arms:
        cmd = _child_cmd(args, seq_len, ckpt)
        label = f"seq={seq_len} ckpt={ckpt}"
        print(f"[arm] {label}: starting", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        elapsed = time.perf_counter() - t0
        report: dict[str, Any] | None = None
        for line in proc.stdout.splitlines():
            if line.startswith(RESULT_MARK):
                report = json.loads(line[len(RESULT_MARK) :])
        if report is None:
            report = {
                "kind": "recompute_probe",
                "seq_len": seq_len,
                "grad_checkpoint": ckpt,
                "status": "child_error",
                "returncode": proc.returncode,
                "stdout_tail": proc.stdout[-1000:],
                "stderr_tail": proc.stderr[-2000:],
            }
        report["elapsed_s"] = round(elapsed, 2)
        runs.append(report)
        _print_run(report)

    payload = {
        "kind": "recompute_probe",
        "config": str(args.config),
        "warmup": int(args.warmup),
        "measured_steps": int(args.steps),
        "runs": runs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nwrote {args.out}", flush=True)
    return 0


def _print_run(report: dict[str, Any]) -> None:
    label = f"seq={report.get('seq_len')} ckpt={report.get('grad_checkpoint')}"
    status = report.get("status")
    mem = report.get("memory", {})
    steady = mem.get("steady_peak", {})
    at_oom = mem.get("at_oom", {})
    print(f"[arm] {label}: status={status} elapsed={report.get('elapsed_s')}s", flush=True)
    if status == "ok":
        print(
            f"        static(after_warmup)={mem.get('after_warmup', {}).get('allocated_gib')} GiB "
            f"peak_alloc={steady.get('peak_allocated_gib')} GiB "
            f"peak_reserved={steady.get('peak_reserved_gib')} GiB "
            f"after_build={mem.get('after_build', {}).get('allocated_gib')} GiB",
            flush=True,
        )
        timing = report.get("timing_ms", {})
        print(f"        step_wall_ms={timing.get('step_wall_ms')} phases={timing.get('phases_median_ms')}", flush=True)
    else:
        print(
            f"        stage={report.get('stage')} oom={report.get('oom_message') or report.get('error')}",
            flush=True,
        )
        if at_oom:
            print(f"        at_oom={at_oom}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""SWAP-gate bench evidence builder: same production run on old oracle vs wt-v3.

Fills the 4 bench rows of research/COMPARE-HARNESS.md (tok/s, step ms, peak
VRAM, BPB@fixed-steps) by running the REAL Trainer on both sides with the
same config file (configs/train138m.toml, 191M production shape, seed in the
config), reusing the tools/phase1_bench.py protocol:

  - pinned device; refuse to measure when foreign processes hold >2 GiB on
    it (FOREIGN_LIMIT_MIB=2048, same nvidia-smi census). The orchestrator
    polls for a free window up to --poll-seconds (default 900) and NEVER
    kills anyone; if the window never opens it writes NOT_RUN evidence plus
    the exact queued commands instead of numbers.
  - per side: load_config -> dataclasses.replace(train.out=...) ->
    Trainer(config, steps=warmup+measure, device).run(), graph path per the
    config (cuda_graph=true). No src edits on either side: the child runs
    with PYTHONPATH=<side>/src:<core>/src:<kernels>/src under the main train
    venv python (read-only imports, PYTHONDONTWRITEBYTECODE=1).
  - Device pinning: --device cuda:N names the PHYSICAL card for the census;
    the child is spawned with CUDA_VISIBLE_DEVICES=N and logical cuda:0.
    Both trainers capture CUDA graphs on the current device while placing
    tensors on the requested one (no set_device on either side), so a bare
    cuda:1 captures an empty graph and dies in Triton; visible-device
    pinning is the phase1-style fix that needs no src edit.
  - warmup steps are discarded; the measured window is the next >=200 step
    journal rows. tok_s / step_ms are MEDIANS over that window (the harness
    contract's run-rate over the same window is recorded beside them).
  - peak_gib := torch.cuda.max_memory_allocated(device)/2**30 read in the
    child after Trainer.run() (cross-checked against the journal end/eval
    peak_gib, which is the same call rounded by the trainer).
  - bpb := the trainer's own held-out eval event (kind="eval", field bpb =
    loss/ln2/bytes_per_token from eval/bpb.py) at the final step of the run
    (trainer evals when done%eval_every==0 OR done==total; production
    eval_every=200 gives an eval at step 200 and the final one at
    warmup+measure). All eval events are recorded in the side summary.
    If no usable eval event exists the side is NOT_RUN -- never fabricated.

Writes per-side logs (<out>/old.log, <out>/new.log, child stdout+stderr),
per-side summaries (<out>/old.json, new.json), journals (<out>/<side>/
run.jsonl) and the harness evidence file
    {"old": {"tok_s","step_ms","peak_gib","bpb","evidence":[...]},
     "new": {...}, "_meta": {...}}
where a side that did not complete is {"status":"NOT_RUN","reason":...}
(the harness load_bench_json/build_bench_rows then marks its rows NOT_RUN).
The Trainer writes one checkpoint at the final step; it is sized, recorded
and deleted after parsing (disk cap: at most one checkpoint per side at a
time, none kept). Validation at the end calls the harness's own
load_bench_json + build_bench_rows and prints the per-metric verdicts.

Examples (from the train repo root):
    .venv/bin/python tools/swap_bench.py --print-queued
    .venv/bin/python tools/swap_bench.py                 # both sides
    .venv/bin/python tools/swap_bench.py --side old      # one side
    .venv/bin/python tools/swap_bench.py --device cuda:1 --poll-seconds 900
"""

from __future__ import annotations

import argparse
import dataclasses
import io
import json
import math
import os
import statistics
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

FOREIGN_LIMIT_MIB = 2048  # phase1_bench.py parity
DEFAULT_OLD_ROOT = Path("/tmp/compare-old-f9c22f5")
DEFAULT_OLD_REF = "f9c22f5"
DEFAULT_NEW_ROOT = Path("/home/sehaxe/dormouse2/wt-v3")
DEFAULT_CORE_SRC = Path("/home/sehaxe/dormouse2/core/src")
DEFAULT_KERNELS_SRC = Path("/home/sehaxe/dormouse2/dormouse-kernels/src")
DEFAULT_PYTHON = Path("/home/sehaxe/dormouse2/train/.venv/bin/python")
CONFIG_REL = "configs/train138m.toml"
TRAIN_REPO = Path(__file__).resolve().parent.parent

_ORCH_LOG: Path | None = None


def log(msg: str) -> None:
    print(msg, flush=True)
    if _ORCH_LOG is not None:
        with _ORCH_LOG.open("a") as fh:
            fh.write(msg + "\n")


def device_index(device: str) -> int:
    if ":" in device:
        return int(device.rsplit(":", 1)[-1])
    return int(device.removeprefix("cuda")) if device.startswith("cuda") and device[4:].isdigit() else 0


def foreign_mib(device: str) -> int | None:
    """MiB other processes hold on the pinned GPU (phase1_bench census)."""
    index = device_index(device)
    try:
        uuid_out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            capture_output=True, text=True, check=True, timeout=60).stdout
        target = None
        for line in uuid_out.splitlines():
            idx, _, gpu_uuid = line.partition(",")
            if int(idx.strip()) == index:
                target = gpu_uuid.strip()
        if target is None:
            return None
        apps = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,used_memory",
             "--format=csv,noheader"],
            capture_output=True, text=True, check=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    total = 0
    for line in apps.splitlines():
        if not line.strip():
            continue
        gpu_uuid, _, mib = line.partition(",")
        if gpu_uuid.strip() == target:
            total += int(mib.strip().removesuffix(" MiB"))
    return total


def wait_for_free(device: str, poll_seconds: float, interval: float = 30.0) -> int | None:
    """Poll until foreign MiB < limit or the budget expires. Never kills."""
    deadline = time.monotonic() + poll_seconds
    while True:
        foreign = foreign_mib(device)
        stamp = datetime.now(timezone.utc).isoformat()
        if foreign is not None and foreign < FOREIGN_LIMIT_MIB:
            log(f"[swap_bench] {stamp} {device} free: foreign={foreign} MiB "
                f"(limit {FOREIGN_LIMIT_MIB})")
            return foreign
        log(f"[swap_bench] {stamp} {device} NOT free: foreign={foreign} MiB; "
            f"polling every {interval:.0f}s")
        if time.monotonic() + interval > deadline:
            return None
        time.sleep(interval)


def git_text(repo: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(repo), *args],
                             capture_output=True, text=True, timeout=120, check=False)
    except OSError:
        return None
    return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else None


def ensure_old_snapshot(old_root: Path, old_ref: str) -> Path:
    """Reuse /tmp/compare-old-<ref>; re-export via git archive if absent."""
    if (old_root / "src" / "dormouse_train").is_dir():
        return old_root
    old_root.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(["git", "-C", str(TRAIN_REPO), "archive", old_ref],
                          capture_output=True, timeout=300, check=False)
    if proc.returncode != 0:
        raise SystemExit(f"git archive {old_ref} failed: "
                         f"{proc.stderr.decode(errors='ignore')[:400]}")
    with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as tf:
        try:
            tf.extractall(old_root, filter="data")
        except TypeError:
            tf.extractall(old_root)
    return old_root


def side_env(side_root: Path, core_src: Path, kernels_src: Path, cpu_threads: int,
             physical_device: str) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(side_root / "src"), str(core_src), str(kernels_src)])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = str(cpu_threads)
    env["MKL_NUM_THREADS"] = str(cpu_threads)
    # Logical cuda:0 == physical card: graph capture uses the current device.
    env["CUDA_VISIBLE_DEVICES"] = str(device_index(physical_device))
    return env


def queued_commands(args) -> list[str]:
    py = str(args.python)
    base = (f"{py} {Path(__file__).resolve()} --device {args.device} "
            f"--warmup {args.warmup} --measure {args.measure} "
            f"--old-root {args.old_root} --new-root {args.new_root} "
            f"--core-src {args.core_src} --kernels-src {args.kernels_src} "
            f"--poll-seconds {args.poll_seconds:.0f}")
    cmds = []
    for side in ("old", "new"):
        cmds.append(f"# QUEUED {side}:")
        cmds.append(base + f" --side {side}")
    cmds.append("# QUEUED both (sequential, same pinned device):")
    cmds.append(base)
    return cmds


# ---------------------------------------------------------------- child ----

def run_child(argv: list[str] | None = None) -> int:
    """Per-side measurement process. Imports dormouse_train from PYTHONPATH."""
    ap = argparse.ArgumentParser(prog="swap_bench --child")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--side", required=True, choices=["old", "new"])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0",
                    help="logical device inside CUDA_VISIBLE_DEVICES")
    ap.add_argument("--physical-device", default=None,
                    help="physical card for the foreign census (default: --device)")
    ap.add_argument("--steps-total", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--result-json", type=Path, required=True)
    ap.add_argument("--cpu-threads", type=int, default=4)
    a = ap.parse_args(argv)

    physical = a.physical_device or a.device
    result: dict = {"side": a.side, "device": a.device, "physical_device": physical,
                    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                    "config": str(a.config), "steps_total": a.steps_total,
                    "status": "NOT_RUN", "reason": None}
    wall0 = time.monotonic()
    try:
        foreign = foreign_mib(physical)
        result["foreign_mib_at_start"] = foreign
        print(f"SWAP_FOREIGN_MIB={foreign} device={a.device} physical={physical} "
              f"visible={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
        if foreign is None or foreign >= FOREIGN_LIMIT_MIB:
            result["reason"] = (f"NOT MEASURED: foreign={foreign} MiB on {physical} "
                                f"(limit {FOREIGN_LIMIT_MIB})")
            print(result["reason"], flush=True)
            return 2

        import torch
        torch.set_num_threads(max(1, min(a.cpu_threads, 4)))
        import dormouse_train
        result["dormouse_train_file"] = dormouse_train.__file__
        result["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            idx = device_index(a.device)
            result["cuda_device_name"] = torch.cuda.get_device_name(idx)

        from dormouse_train.config_load import load_config
        from dormouse_train.train.trainer import Trainer

        config = load_config(a.config)
        result["config_summary"] = {
            "layers": config.model.layers, "d_model": config.model.d_model,
            "seed": config.train.seed, "batch": config.train.batch,
            "pack_docs": config.train.pack_docs, "seq_len": config.model.seq_len,
            "eval_every": config.train.eval_every, "eval_batches": config.train.eval_batches,
            "cuda_graph": config.train.cuda_graph,
            "bytes_per_token_cfg": config.train.bytes_per_token,
        }
        config = dataclasses.replace(
            config, train=dataclasses.replace(config.train, out=a.out))
        print(f"SWAP_START side={a.side} steps={a.steps_total} device={a.device} "
              f"config={a.config} train_file={dormouse_train.__file__}", flush=True)
        Trainer(config, steps=a.steps_total, device=a.device).run()
        if torch.cuda.is_available():
            peak = torch.cuda.max_memory_allocated(device_index(a.device)) / 2**30
            result["peak_gib_child"] = peak
            print(f"SWAP_PEAK_GIB={peak:.6f}", flush=True)
        result["status"] = "OK"
    except Exception as exc:  # recorded, not hidden: orchestrator marks NOT_RUN
        result["reason"] = f"{type(exc).__name__}: {exc}"
        import traceback
        traceback.print_exc()
    result["trainer_wall_s"] = round(time.monotonic() - wall0, 3)
    a.result_json.parent.mkdir(parents=True, exist_ok=True)
    a.result_json.write_text(json.dumps(result, indent=1) + "\n")
    print(f"SWAP_CHILD_DONE status={result['status']} wall_s={result['trainer_wall_s']}",
          flush=True)
    return 0 if result["status"] == "OK" else 1


# ------------------------------------------------------------ orchestrator ---

def parse_journal(out_dir: Path) -> dict:
    journal = out_dir / "run.jsonl"
    info: dict = {"journal": str(journal), "exists": journal.is_file()}
    if not journal.is_file():
        return info
    rows = []
    for line in journal.read_text(errors="ignore").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    steps = [r for r in rows if r.get("kind") == "step"]
    evals = [r for r in rows if r.get("kind") == "eval"]
    ends = [r for r in rows if r.get("kind") == "end"]
    info["step_row_count"] = len(steps)
    info["eval_events"] = [{"step": r.get("step"), "loss": r.get("loss"),
                            "bpb": r.get("bpb"), "peak_gib": r.get("peak_gib")}
                           for r in evals]
    peaks = [r["peak_gib"] for r in evals + ends
             if isinstance(r.get("peak_gib"), (int, float))]
    info["peak_gib_journal"] = max(peaks) if peaks else None
    info["start_event"] = next((r for r in rows if r.get("kind") == "start"), None)
    info["_step_rows"] = steps  # stripped before serialization
    return info


def finite_pos(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0


def finite_nonneg(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0


def run_side(args, side: str, side_root: Path) -> dict:
    out_dir = Path(args.out_dir) / side
    side_log = Path(args.out_dir) / f"{side}.log"
    side_json_path = Path(args.out_dir) / f"{side}.json"
    total = args.warmup + args.measure
    env = side_env(side_root, args.core_src, args.kernels_src, args.cpu_threads,
                   args.device)
    child_result = Path(args.out_dir) / f"{side}-child.json"
    cmd = [str(args.python), str(Path(__file__).resolve()), "--child",
           "--side", side, "--config", str(side_root / CONFIG_REL),
           "--device", "cuda:0", "--physical-device", args.device,
           "--steps-total", str(total),
           "--out", str(out_dir), "--result-json", str(child_result),
           "--cpu-threads", str(args.cpu_threads)]
    log(f"[swap_bench] side={side} root={side_root} cmd={cmd!r}")
    summary: dict = {
        "side": side, "root": str(side_root), "device": args.device,
        "child_device": "cuda:0",
        "cuda_visible_devices": env["CUDA_VISIBLE_DEVICES"],
        "status": "NOT_RUN", "reason": None,
        "config": str(side_root / CONFIG_REL),
        "warmup": args.warmup, "measure": args.measure, "steps_total": total,
        "python": str(args.python), "PYTHONPATH": env["PYTHONPATH"],
        "cwd": str(side_root), "cpu_threads": args.cpu_threads,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    if side == "new":
        summary["git_head"] = git_text(side_root, "rev-parse", "HEAD")
        dirty = git_text(side_root, "status", "--short")
        summary["git_dirty_short"] = dirty.splitlines()[:20] if dirty else []
    else:
        summary["oracle_ref"] = args.old_ref
        summary["oracle_resolved"] = git_text(TRAIN_REPO, "rev-parse", f"{args.old_ref}^{{commit}}")

    wall0 = time.monotonic()
    if child_result.exists():
        child_result.unlink()
    with side_log.open("w") as logfh:
        proc = subprocess.run(cmd, cwd=str(side_root), env=env,
                              stdout=logfh, stderr=subprocess.STDOUT,
                              timeout=args.child_timeout, check=False)
    summary["child_exit"] = proc.returncode
    summary["orchestrator_wall_s"] = round(time.monotonic() - wall0, 3)
    summary["log"] = str(side_log)
    if child_result.is_file():
        summary["child"] = json.loads(child_result.read_text())

    journal = parse_journal(out_dir)
    step_rows = journal.pop("_step_rows", [])
    summary["journal"] = journal
    measured = step_rows[args.warmup:args.warmup + args.measure]
    summary["measured"] = {
        "step_rows_total": len(step_rows), "measured_rows": len(measured),
        "first_step_index": measured[0].get("step") if measured else None,
        "last_step_index": measured[-1].get("step") if measured else None,
    }
    reasons: list[str] = []
    if proc.returncode != 0:
        reasons.append(f"child exit {proc.returncode} (see {side_log})")
    child = summary.get("child") or {}
    train_file = child.get("dormouse_train_file", "")
    if not train_file.startswith(str(side_root / "src")):
        reasons.append(f"wrong dormouse_train imported: {train_file!r} "
                       f"(expected under {side_root / 'src'})")
    if len(measured) < args.measure:
        reasons.append(f"only {len(measured)} measured step rows (< {args.measure})")
    if measured:
        tok_vals = [float(r["tok_s"]) for r in measured if finite_pos(r.get("tok_s"))]
        ms_vals = [float(r["step_s"]) * 1000.0 for r in measured if finite_pos(r.get("step_s"))]
        tok_total = sum(int(r.get("tokens", 0)) for r in measured)
        sec_total = sum(float(r.get("step_s", 0.0)) for r in measured)
        summary["measured"]["tok_s_median"] = statistics.median(tok_vals) if tok_vals else None
        summary["measured"]["step_ms_median"] = statistics.median(ms_vals) if ms_vals else None
        summary["measured"]["tok_s_run_rate"] = tok_total / sec_total if sec_total > 0 else None
        summary["measured"]["step_ms_mean"] = 1000.0 * sec_total / len(measured) if measured else None
        summary["measured"]["tokens_total"] = tok_total

    ev_ok = [e for e in journal.get("eval_events", []) if finite_nonneg(e.get("bpb"))]
    bpb_event = ev_ok[-1] if ev_ok else None
    summary["bpb_event"] = bpb_event
    summary["bpb_fixed_steps"] = (bpb_event["step"] + 1) if bpb_event and isinstance(
        bpb_event.get("step"), int) else None
    peak = child.get("peak_gib_child")
    if not finite_nonneg(peak):
        peak = journal.get("peak_gib_journal")
    summary["peak_gib_source"] = ("child torch.cuda.max_memory_allocated"
                                  if finite_nonneg(child.get("peak_gib_child"))
                                  else "journal peak_gib")
    summary["peak_gib"] = peak
    if bpb_event is None:
        reasons.append("no eval event with finite bpb in journal (BPB not obtainable)")
    if not finite_nonneg(peak):
        reasons.append("no peak VRAM obtainable (child torch peak and journal peak both absent)")
    m = summary["measured"]
    if not (finite_pos(m.get("tok_s_median")) and finite_pos(m.get("step_ms_median"))):
        reasons.append("median tok_s/step_ms not positive-finite")

    # one checkpoint per side at most: size it, record it, delete it (disk cap)
    ckpts = sorted(out_dir.glob("*.pt")) if out_dir.is_dir() else []
    summary["checkpoints_deleted"] = [{"path": str(p), "bytes": p.stat().st_size}
                                      for p in ckpts]
    for p in ckpts:
        p.unlink()

    if not reasons:
        summary["status"] = "OK"
        summary["tok_s"] = m["tok_s_median"]
        summary["step_ms"] = m["step_ms_median"]
        summary["bpb"] = bpb_event["bpb"]
    else:
        summary["reason"] = "; ".join(reasons)
    summary["finished_at"] = datetime.now(timezone.utc).isoformat()
    side_json_path.write_text(json.dumps(summary, indent=1) + "\n")
    log(f"[swap_bench] side={side} status={summary['status']} "
        f"tok_s={summary.get('tok_s')} step_ms={summary.get('step_ms')} "
        f"peak_gib={summary.get('peak_gib')} bpb={summary.get('bpb')} "
        f"wall={summary['orchestrator_wall_s']}s reason={summary.get('reason')}")
    return summary


def compose_and_validate(args) -> dict:
    """Write evidence json from per-side summaries; validate via the harness."""
    evidence: dict = {}
    meta_sides = {}
    for side in ("old", "new"):
        path = Path(args.out_dir) / f"{side}.json"
        if not path.is_file():
            evidence[side] = {"status": "NOT_RUN",
                              "reason": "side not run yet (see queued commands in _meta)"}
            continue
        s = json.loads(path.read_text())
        meta_sides[side] = {k: s.get(k) for k in
                            ("status", "device", "orchestrator_wall_s", "measured",
                             "bpb_event", "bpb_fixed_steps", "peak_gib_source")}
        if s.get("status") == "OK":
            ev_paths = [str(path), s["journal"]["journal"], s["log"]]
            if all(Path(p).exists() for p in ev_paths):
                evidence[side] = {"tok_s": s["tok_s"], "step_ms": s["step_ms"],
                                  "peak_gib": s["peak_gib"], "bpb": s["bpb"],
                                  "evidence": ev_paths}
            else:
                evidence[side] = {"status": "NOT_RUN",
                                  "reason": f"evidence path missing: {ev_paths}"}
        else:
            evidence[side] = {"status": "NOT_RUN", "reason": s.get("reason") or "incomplete"}
    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "device": args.device,
        "definitions": {
            "tok_s": "median of journal step tok_s over measured window (warmup excluded)",
            "step_ms": "median of journal step_s*1000 over measured window",
            "peak_gib": "torch.cuda.max_memory_allocated(logical cuda:0)/2**30 in child "
                        "(CUDA_VISIBLE_DEVICES pins logical 0 to the physical --device)",
            "bpb": "trainer kind=eval event bpb (loss/ln2/bytes_per_token) at final step",
        },
        "warmup": args.warmup, "measure": args.measure,
        "config": CONFIG_REL, "sides": meta_sides,
        "queued_commands": queued_commands(args),
        "note": "unknown top-level keys are ignored by compare_engines.load_bench_json",
    }
    out = {"old": evidence["old"], "new": evidence["new"], "_meta": meta}
    ev_path = Path(args.evidence)
    ev_path.parent.mkdir(parents=True, exist_ok=True)
    ev_path.write_text(json.dumps(out, indent=1) + "\n")
    log(f"[swap_bench] wrote {ev_path}")

    # Validate through the harness's own load path (same code the CLI uses).
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "compare_engines", TRAIN_REPO / "tools" / "compare_engines.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        data, err = mod.load_bench_json(ev_path)
        rows = mod.build_bench_rows(data, err, ev_path)
        verdicts = [{"metric": r["metric"], "old_status": r["old_status"],
                     "new_status": r["new_status"], "verdict": r["verdict"],
                     "old_value": r["old_value"], "new_value": r["new_value"],
                     "detail": r.get("detail")} for r in rows]
        for v in verdicts:
            log(f"[swap_bench] VALIDATE {v['metric']}: old={v['old_value']} "
                f"new={v['new_value']} verdict={v['verdict']} detail={v['detail']}")
        out["_meta"]["validation"] = {"load_error": err, "rows": verdicts}
        ev_path.write_text(json.dumps(out, indent=1) + "\n")
        return out
    except Exception as exc:
        log(f"[swap_bench] VALIDATE FAILED to run harness loader: {type(exc).__name__}: {exc}")
        out["_meta"]["validation"] = {"error": f"{type(exc).__name__}: {exc}"}
        ev_path.write_text(json.dumps(out, indent=1) + "\n")
        return out


def main(argv: list[str] | None = None) -> int:
    effective = list(sys.argv[1:]) if argv is None else list(argv)
    if "--child" in effective:
        return run_child(effective)
    ap = argparse.ArgumentParser(prog="swap_bench", description=__doc__)
    ap.add_argument("--side", choices=["old", "new", "both"], default="both")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--measure", type=int, default=200)
    ap.add_argument("--old-root", type=Path, default=DEFAULT_OLD_ROOT)
    ap.add_argument("--old-ref", default=DEFAULT_OLD_REF)
    ap.add_argument("--new-root", type=Path, default=DEFAULT_NEW_ROOT)
    ap.add_argument("--core-src", type=Path, default=DEFAULT_CORE_SRC)
    ap.add_argument("--kernels-src", type=Path, default=DEFAULT_KERNELS_SRC)
    ap.add_argument("--python", type=Path,
                    default=DEFAULT_PYTHON if DEFAULT_PYTHON.exists() else Path(sys.executable))
    ap.add_argument("--out-dir", type=Path,
                    default=TRAIN_REPO / "runs" / "compare" / "swap-bench")
    ap.add_argument("--evidence", type=Path,
                    default=TRAIN_REPO / "runs" / "compare" / "swap-bench-evidence.json")
    ap.add_argument("--poll-seconds", type=float, default=900.0)
    ap.add_argument("--cpu-threads", type=int, default=4)
    ap.add_argument("--child-timeout", type=float, default=3600.0)
    ap.add_argument("--print-queued", action="store_true",
                    help="print the exact queued commands and exit (no GPU touched)")
    args = ap.parse_args(argv)
    args.cpu_threads = max(1, min(args.cpu_threads, 4))
    # Children run with cwd=<side root>: every path must be absolute first.
    for attr in ("out_dir", "evidence", "old_root", "new_root", "core_src", "kernels_src"):
        setattr(args, attr, getattr(args, attr).resolve())

    if args.print_queued:
        print("\n".join(queued_commands(args)))
        return 0

    global _ORCH_LOG
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    _ORCH_LOG = Path(args.out_dir) / "orchestrator.log"
    _ORCH_LOG.write_text("")

    print("\n".join(queued_commands(args)))
    if foreign_mib(args.device) is None:
        log("[swap_bench] cannot census GPU via nvidia-smi; treating as NOT free")
    if wait_for_free(args.device, args.poll_seconds) is None:
        log(f"[swap_bench] GPU never freed within {args.poll_seconds:.0f}s; "
            "writing NOT_RUN evidence with queued commands")
        for side in ("old", "new"):
            p = Path(args.out_dir) / f"{side}.json"
            if not p.is_file():
                p.write_text(json.dumps({
                    "side": side, "status": "NOT_RUN",
                    "reason": (f"GPU {args.device} never verified free "
                               f"(<{FOREIGN_LIMIT_MIB} MiB foreign) within "
                               f"{args.poll_seconds:.0f}s poll; never killed any process"),
                    "device": args.device,
                    "queued_commands": queued_commands(args)}, indent=1) + "\n")
        compose_and_validate(args)
        return 2

    ensure_old_snapshot(Path(args.old_root), args.old_ref)
    sides = [("old", Path(args.old_root)), ("new", Path(args.new_root))]
    todo = [s for s in sides if args.side == "both" or args.side == s[0]]
    for side, root in todo:
        if not (root / "src" / "dormouse_train").is_dir():
            log(f"[swap_bench] side={side} root invalid ({root}); marking NOT_RUN")
            (Path(args.out_dir) / f"{side}.json").write_text(json.dumps({
                "side": side, "root": str(root), "status": "NOT_RUN",
                "reason": f"root has no src/dormouse_train: {root}"}, indent=1) + "\n")
            continue
        # re-check the pinned card immediately before each side (phase1 parity)
        if wait_for_free(args.device, args.poll_seconds) is None:
            log(f"[swap_bench] side={side} NOT_RUN: GPU not free before run")
            (Path(args.out_dir) / f"{side}.json").write_text(json.dumps({
                "side": side, "root": str(root), "status": "NOT_RUN",
                "reason": f"GPU {args.device} not verified free before side run",
                "queued_commands": queued_commands(args)}, indent=1) + "\n")
            continue
        run_side(args, side, root)

    result = compose_and_validate(args)
    ok = all(isinstance(result.get(s), dict) and "evidence" in result[s]
             for s in ("old", "new"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

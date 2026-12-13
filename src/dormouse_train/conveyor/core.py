"""Conveyor driver (V3 M10): 10-stage chain, manifests, markers, resume.

Fresh write from ECOSYSTEM.md sec.3 + NO-SHELL.md sec.0/9 Phase-0 semantics, NOT a copy of
dirty-tree tools/_orchestrate.py. Debugger fixes (NOSHELL-P0-DEBUGGER-A/B.md) built in:
F1 spawn OSError -> rc127 failed marker, chain continues (never aborts).
F2 markers atomic (tmp+os.replace), disk-derived state, stages.tsv best-effort derived;
   resume also requires a sha-valid manifest (markers authoritative).
F3 child env always = os.environ updated by stage env (never absent).
F4 timeout: terminate -> kill_after grace -> kill, rc124; signals 128+n.
F5 GPU-free reading: strict int parse, None/garbage = not usable (wait).
F6 deadline = min(stage, wall-left); at wall pending -> stopped, exit 1 iff any earlier
   stage failed (pure pre-start stop exits 0). No >=1s clamp past wall (F6 honours it).
Stdlib only. Children are argv lists via sys.executable -m; never a shell.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dormouse_train.conveyor.manifest import MARKERS as _MARKERS
from dormouse_train.conveyor.manifest import (
    SCHEMA_VERSION,
    _finite_nonnegative,
    canonical_sha,
    deadline_epoch,
    done_manifest_errors,
    file_sha256,
    load_config,
    mix_sha256,
    parse_gpu_free_mib,
    stage_state,
    validate_manifest,
)
from dormouse_train.conveyor.manifest import atomic_write as _atomic_write
from dormouse_train.conveyor.manifest import entry as _entry
from dormouse_train.conveyor.manifest import iso as _iso
from dormouse_train.conveyor.manifest import merge_journals as _merge_journals
from dormouse_train.conveyor.manifest import producer_identity as _producer_identity
from dormouse_train.conveyor.manifest import sweep_stale_tmps as _sweep_stale_tmps
from dormouse_train.conveyor.manifest import validate_run as _validate_run

__all__ = [
    "STAGES",
    "STAGE_NAMES",
    "RunResult",
    "StageSpec",
    "deadline_epoch",
    "load_config",
    "merge_journals",
    "parse_gpu_free_mib",
    "plan_text",
    "run_conveyor",
    "stage_state",
    "validate_run",
    "worker_argv",
    "worker_main",
]

EXIT_OK = 0
EXIT_ANY_FAILED = 1
TIMEOUT_RC = 124
SPAWN_FAIL_RC = 127


@dataclass(frozen=True)
class StageSpec:
    name: str
    resource: str = "cpu"  # cpu | gpu1 (ECOSYSTEM sec.3.3 resource classes)
    timeout_s: float = 600.0


# ECOSYSTEM sec.3.2 order; eval-gates->eval, serve/publish->publish here.
STAGES: tuple[StageSpec, ...] = (
    StageSpec("ingest"),
    StageSpec("dedup"),
    StageSpec("tokenize"),
    StageSpec("pretrain", "gpu1"),
    StageSpec("anneal", "gpu1"),
    StageSpec("sft", "gpu1"),
    StageSpec("rlvr", "gpu1"),
    StageSpec("eval"),
    StageSpec("export"),
    StageSpec("publish"),
)
STAGE_NAMES = tuple(s.name for s in STAGES)


@dataclass
class RunResult:
    states: dict[str, str]
    exit_code: int
    stopped: bool = False


def validate_run(run_dir: Path, config: Mapping[str, Any]) -> list[str]:
    return _validate_run(run_dir, config, STAGE_NAMES)


def merge_journals(run_dir: Path, stage_names: Sequence[str] = STAGE_NAMES) -> Path:
    return _merge_journals(run_dir, stage_names)


def _write_marker(
    run_dir: Path, stage: str, kind: str, *, rc: Any, wall: float, reason: str = ""
) -> None:
    markers = run_dir / "markers"
    markers.mkdir(parents=True, exist_ok=True)
    ended = time.time()
    body = f"stage {stage}\nstate {kind}\nended {_iso(ended)}\nrc={rc} wall={round(wall)}s\n"
    body += f"reason: {reason}\n" if reason else ""
    _atomic_write(markers / f"{stage}.{kind}", body)
    for other in _MARKERS:
        if other != kind:
            (markers / f"{stage}.{other}").unlink(missing_ok=True)
    try:  # stages.tsv is derived/best-effort (F2); marker above is truth
        tsv = run_dir / "stages.tsv"
        if not tsv.exists():
            tsv.write_text("stage\tstate\trc\twall_s\tended\n", encoding="utf-8")
        with tsv.open("a", encoding="utf-8") as fh:
            fh.write(f"{stage}\t{kind}\t{rc}\t{round(wall)}\t{_iso(ended)}\n")
    except OSError:
        pass


def plan_text(config: Mapping[str, Any], stages: Sequence[StageSpec] = STAGES) -> str:
    lines = [f"conveyor plan seed={config.get('seed', 0)} stages={len(stages)}"]
    for spec in stages:
        lines.append(
            f"  {spec.name} resource={spec.resource} timeout={spec.timeout_s}s "
            f"argv={shlex.join(worker_argv(spec.name, Path('<stage-dir>'), 0, ''))}"
        )
    lines.append("failure policy: write .failed, CONTINUE, final exit 1 iff any failed")
    lines.append("resume: .done stages with sha-valid manifests are skipped")
    lines.append("deadline: pending stages are marked .stopped")
    return "\n".join(lines) + "\n"


def worker_argv(
    stage: str,
    stage_dir: Path,
    seed: int,
    input_sha: str,
    *,
    fail: bool = False,
    sleep_s: float = 0.0,
) -> list[str]:
    argv = [
        sys.executable,
        "-m",
        "dormouse_train.conveyor",
        "worker",
        stage,
        "--out",
        str(stage_dir),
        "--seed",
        str(seed),
        "--input-sha",
        input_sha,
    ]
    if fail:
        argv.append("--fail")
    if sleep_s > 0:
        argv += ["--sleep", str(sleep_s)]
    return argv


def _run_logged(
    argv: Sequence[str],
    *,
    timeout: float,
    log_path: Path,
    kill_after: float,
    env_extra: Mapping[str, str] | None,
) -> int:
    if isinstance(argv, (str, bytes)) or not argv or not all(isinstance(a, str) for a in argv):
        raise TypeError("argv must be a non-empty sequence of strings, never a shell string")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **{str(k): str(v) for k, v in (env_extra or {}).items()}}  # F3
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"command: {shlex.join(list(argv))}\n")
        log.flush()
        try:
            proc = subprocess.Popen(list(argv), stdout=log, stderr=subprocess.STDOUT, env=env)
        except OSError as exc:  # F1: spawn failure is a failed stage, not an abort
            log.write(f"spawn failed: {exc}\n")
            return SPAWN_FAIL_RC
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:  # F4 escalation
            proc.terminate()
            try:
                proc.wait(timeout=kill_after)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            return TIMEOUT_RC
        return 128 - rc if rc < 0 else rc


def _gates_for(stage: str, rc: int, evidence: str) -> list[dict[str, Any]]:
    if rc != 0:
        return [
            {"name": "stage-exit", "result": "fail", "threshold": "rc==0", "evidence": evidence}
        ]
    text = {
        "rlvr": (
            "rlvr-entry",
            "stub dry-run; real gate pass@8-pass@1>=10pts AND pass@1>=20% (ECOSYSTEM sec.3.2 #7)",
        ),
        "eval": (
            "promotion",
            "stub dry-run; real rule BPB delta<=+0.01 AND compositional "
            "+>=1.0pt AND no domain regresses >2.0pts (TRAIN-UNDERSTANDING sec.3)",
        ),
    }.get(stage, ("stage-exit", "rc==0"))
    return [{"name": text[0], "result": "pass", "threshold": text[1], "evidence": evidence}]


def _stub_worker(
    stage: str,
    stage_dir: Path,
    seed: int,
    input_sha: str,
    counters: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    stage_dir.mkdir(parents=True, exist_ok=True)
    counts = dict(counters or {"rows": 2, "tokens": 0})
    out = stage_dir / f"{stage}.out"
    out.write_text(f"stage={stage} seed={seed} input_sha256={input_sha}\n", encoding="utf-8")
    rows = [{"kind": "stage", "step": i, "counters": counts} for i in (0, 1)]
    journal = stage_dir / "journal.jsonl"
    journal.write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8"
    )
    return counts


def run_conveyor(
    config: Mapping[str, Any],
    out_dir: str | Path,
    *,
    stages: Sequence[StageSpec] = STAGES,
    fail_stages: Sequence[str] = (),
    stub: bool = False,
    deadline: float | None = None,
    poll_fn: Callable[[StageSpec], bool] | None = None,
    poll_seconds: float = 0.05,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
    kill_after: float = 30.0,
    sleep_stage: tuple[str, float] | None = None,
) -> RunResult:
    """Run the linear chain. See module docstring for F1-F6 semantics."""
    # F1: out is absolute-resolved at startup so a relative --out validates and
    # resumes identically regardless of later cwd changes.
    run_dir = Path(out_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "markers").mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    _sweep_stale_tmps(run_dir)  # WAVE1B M10 #3: clear stale atomic_write tmps
    seed = int(config.get("seed", 0))
    timeouts = config.get("stage_timeouts") or {}
    # WAVE1B M10 #2: validate configured durations once, before any stage.
    stage_timeouts = {
        spec.name: _finite_nonnegative(
            timeouts.get(spec.name, spec.timeout_s), f"stage_timeouts.{spec.name}"
        )
        for spec in stages
    }
    inputs = [Path(p) for p in config.get("inputs") or []]
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(f"config input missing: {path}")
    if deadline is not None:
        deadline = _finite_nonnegative(deadline, "deadline")
    if deadline is None and config.get("deadline_seconds") is not None:
        deadline = clock() + _finite_nonnegative(config["deadline_seconds"], "deadline_seconds")
    config_sha = canonical_sha(dict(config))
    producer = _producer_identity(config_sha)
    data_sha = mix_sha256(inputs)
    fail_set = frozenset(fail_stages)
    states: dict[str, str] = {}
    stopped = False
    any_failed = False

    def mark_stopped(stage: str, reason: str) -> None:
        _write_marker(run_dir, stage, "stopped", rc="-", wall=0.0, reason=reason)
        states[stage] = "stopped"

    def effective_timeout(spec: StageSpec, now: float) -> float | None:
        stage_t = stage_timeouts[spec.name]
        if deadline is None:
            return stage_t
        return max(0.0, min(stage_t, deadline - now))  # F6: honours the wall

    prev_outputs: list[Path] = []
    prev_manifest_shas: list[str] = []
    for idx, spec in enumerate(stages):
        stage_dir = run_dir / spec.name
        manifest = stage_dir / "manifest.json"
        if stopped:
            if stage_state(run_dir, spec.name) == "pending":
                mark_stopped(spec.name, "deadline reached; earlier stage stopped at the wall")
            else:
                states[spec.name] = stage_state(run_dir, spec.name)
            continue
        resumable = stage_state(run_dir, spec.name) == "done" and manifest.is_file()
        if resumable:
            allow = idx == 0 and not config.get("inputs")
            valid = not validate_manifest(
                manifest, run_dir, config_sha=config_sha, tree_sha=producer["tree_sha256"]
            )
            resumable = valid and not done_manifest_errors(manifest, allow_empty_inputs=allow)
        if resumable:
            states[spec.name] = "done"  # resume skip: sha-valid manifest still on disk
            prev_outputs.append(stage_dir / f"{spec.name}.out")
            prev_manifest_shas.append(file_sha256(manifest))
            continue
        if deadline is not None and clock() >= deadline:
            stopped = True
            mark_stopped(spec.name, "deadline reached before this stage")
            continue
        if spec.resource != "cpu" and not stub and poll_fn is not None:
            while not poll_fn(spec):
                if deadline is not None and clock() >= deadline:
                    stopped = True
                    break
                sleep(poll_seconds)
            if stopped:
                mark_stopped(spec.name, "deadline reached while waiting for GPU window")
                continue
        stage_inputs = [*inputs, *prev_outputs]
        input_sha = mix_sha256(stage_inputs)
        eff = effective_timeout(spec, clock())
        if eff is not None and eff <= 0:
            stopped = True
            mark_stopped(spec.name, "deadline reached before this stage")
            continue
        log_rel = f"logs/{spec.name}.log"
        log_path = run_dir / log_rel
        t0 = clock()
        counters: dict[str, Any] = {}
        if stub:
            counters = _stub_worker(spec.name, stage_dir, seed, input_sha)
            rc = 1 if spec.name in fail_set else 0
        else:
            sleep_for = sleep_stage[1] if sleep_stage and sleep_stage[0] == spec.name else 0.0
            argv = worker_argv(
                spec.name, stage_dir, seed, input_sha, fail=spec.name in fail_set, sleep_s=sleep_for
            )
            rc = _run_logged(
                argv,
                timeout=eff if eff is not None else 600.0,
                log_path=log_path,
                kill_after=kill_after,
                env_extra=None,
            )
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
            for line in reversed(log_text.splitlines()):
                try:
                    parsed = json.loads(line)
                except ValueError:
                    continue
                if isinstance(parsed, dict) and isinstance(parsed.get("counters"), dict):
                    counters = parsed["counters"]
                    break
        wall = clock() - t0
        out_file = stage_dir / f"{spec.name}.out"
        journal = stage_dir / "journal.jsonl"
        outputs = [_entry(run_dir, p) for p in (out_file, journal) if p.is_file()]
        evidence = outputs[0]["path"] if outputs else log_rel
        # WAVE1B M10 #4: rc0 without expected output is a failed commit, not done
        # (prev_outputs would point at a missing file, aborting the next mix_sha256).
        no_output = rc == 0 and not out_file.is_file()
        kind = "done" if rc == 0 and not no_output else "failed"
        any_failed = any_failed or kind == "failed"
        fail_reason = ""
        if kind != "done":
            fail_reason = (
                f"worker exited 0 but produced no output {spec.name}.out; log {log_rel}"
                if no_output
                else f"exit {rc}; log {log_rel}"
            )
        doc = {
            "schema_version": SCHEMA_VERSION,
            "stage": spec.name,
            "producer": producer,
            "inputs": [_entry(run_dir, p) for p in stage_inputs],
            "data": {
                "mix_manifest_sha256": data_sha,
                "tokens": 0,
                "tokenizer_sha256": "",
                "vocab": 0,
                "bytes_per_token": 0.0,
                "bytes_per_token_from": f"{spec.name}/manifest.json",
            },
            "seed": seed,
            "counters": counters,
            "topology": {"device_class": spec.resource, "world": 1, "caps": {}},
            "parent_manifests": list(prev_manifest_shas),
            "gates": _gates_for(spec.name, 1 if no_output else rc, evidence),
            "outputs": outputs,
            "created_at": _iso(clock()),
        }
        try:
            _atomic_write(manifest, json.dumps(doc, indent=2, sort_keys=True) + "\n")
            _write_marker(run_dir, spec.name, kind, rc=rc, wall=wall, reason=fail_reason)
        except OSError as exc:
            # WAVE1B M10 #5: commit fsync failure fails this stage only; failed marker is
            # best-effort in its own try, chain continues. Disk markers win on resume (a
            # replace committed before a dir-fsync error still counts there).
            kind = "failed"
            any_failed = True
            with suppress(OSError):
                _write_marker(
                    run_dir,
                    spec.name,
                    "failed",
                    rc=rc,
                    wall=wall,
                    reason=f"commit failed: {exc}; log {log_rel}",
                )
        states[spec.name] = kind
        if kind == "done":
            prev_outputs.append(out_file)
            prev_manifest_shas.append(file_sha256(manifest))
    with suppress(OSError, ValueError):  # merge derived; markers authoritative (F2)
        merge_journals(run_dir, [s.name for s in stages])
    exit_code = EXIT_ANY_FAILED if any_failed else EXIT_OK
    return RunResult(states=states, exit_code=exit_code, stopped=stopped)


def worker_main(argv: Sequence[str] | None = None) -> int:
    """Stub stage worker: `worker <stage> --out DIR --seed N --input-sha S [--fail] [--sleep S]`."""
    import argparse

    parser = argparse.ArgumentParser(prog="conveyor worker")
    parser.add_argument("stage")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--input-sha", default="")
    parser.add_argument("--fail", action="store_true")
    parser.add_argument("--sleep", type=float, default=0.0)
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.stage not in STAGE_NAMES:
        parser.error(f"unknown stage {args.stage!r}")
    if args.sleep > 0:
        time.sleep(args.sleep)
    counters = _stub_worker(args.stage, Path(args.out), args.seed, args.input_sha)
    print(json.dumps({"counters": counters}, sort_keys=True))
    return 3 if args.fail else 0

"""Shared primitives for NO-SHELL tools (research/NO-SHELL.md sec. 0).

Ported from night_supervisor2.sh (markers/<stage>.done|.failed|.stopped,
continue-on-failure :22-23/:439-448, resume-skip :377-381, deadline-stopped
:384-390/:464-469, min(stage, wall) timeout clamp>=1 :409-413, GPU wait
:351-368, rc124 :440) and night_supervisor.sh (.skipped :186-194, HH:MM
next-occurrence :110-114, ckpt-stable :264-313). Children are argv lists.
"""

from __future__ import annotations

import fcntl
import json
import os
import shlex
import subprocess
import time
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

MarkerKind = Literal["done", "failed", "stopped", "skipped"]
DEFAULT_KILL_AFTER_S = 30.0  # terminate grace before kill; sup2 `timeout -k 30` (:425,428)
TIMEOUT_RC = 124  # timeout(1) code, night_supervisor2.sh:440
_MARKER_KINDS: tuple[MarkerKind, ...] = ("done", "failed", "stopped", "skipped")


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def merged_env(
    extra: Mapping[str, str] | None = None, *, root: Path | None = None
) -> dict[str, str]:
    """os.environ + derived PYTHONPATH (src:../core/src:../dormouse-kernels/src) + extra."""
    env = dict(os.environ)
    base = repo_root() if root is None else root
    parts = ("src", "../core/src", "../dormouse-kernels/src")
    derived = os.pathsep.join(str(base / part) for part in parts)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{derived}{os.pathsep}{existing}" if existing else derived
    if extra is not None:
        env.update({str(k): str(v) for k, v in extra.items()})
    return env


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch).astimezone().isoformat(timespec="seconds")


def deadline_epoch(spec: str | int | float, *, now: float | None = None) -> float:
    """Epoch for 'now'/epoch/HH:MM (next occurrence)/ISO; HH:MM rule night_supervisor.sh:110-114."""
    current = time.time() if now is None else float(now)
    if isinstance(spec, (int, float)):
        return float(spec)
    text = str(spec).strip()
    if text == "now":
        return float(current)
    if text.isdigit():
        return float(text)  # night_supervisor2.sh:81-85
    parts = text.split(":")
    if len(parts) == 2 and all(p.isdigit() for p in parts):
        hour, minute = int(parts[0]), int(parts[1])
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            raise ValueError(f"bad deadline spec: {spec!r} (want HH:MM, ISO, epoch or 'now')")
        base = datetime.fromtimestamp(current).astimezone()
        cand = base.replace(hour=hour, minute=minute, second=0, microsecond=0).timestamp()
        return cand + 86400 if cand <= current else cand
    try:
        parsed = datetime.fromisoformat(f"{text[:-1]}+00:00" if text.endswith("Z") else text)
    except ValueError:
        raise ValueError(f"bad deadline spec: {spec!r} (want HH:MM, ISO, epoch or 'now')") from None
    return (parsed if parsed.tzinfo is not None else parsed.astimezone()).timestamp()


def deadline_cut(
    stage_timeout: float | None, deadline: float | None, *, now: float | None = None
) -> float | None:
    """min(stage_timeout, seconds to deadline), never negative (NO-SHELL.md sec. 0)."""
    if deadline is None:
        return stage_timeout
    remain = float(deadline) - (time.time() if now is None else float(now))
    return max(0.0, remain if stage_timeout is None else min(float(stage_timeout), remain))


def effective_timeout(
    stage_timeout: float | None, deadline: float | None, *, now: float | None = None
) -> float | None:
    """deadline_cut clamped to >= 1 s when a deadline binds (night_supervisor2.sh:409-413)."""
    eff = deadline_cut(stage_timeout, deadline, now=now)
    return max(1.0, eff) if deadline is not None and eff is not None else eff


def parse_gpu_free_mib(text: str, index: int = 0) -> int | None:
    """Strict int parse: '8192 MiB'/'N/A'/'8192.9'/negative -> None (F5)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not 0 <= index < len(lines):
        return None
    try:
        value = int(lines[index])
    except ValueError:
        return None
    return value if value >= 0 else None


def gpu_free_mib(index: int | None = None) -> int | None:
    """Free MiB of GPU `index` (default first); same query as night_supervisor2.sh:342-348."""
    argv = ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, check=False, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    return parse_gpu_free_mib(proc.stdout, 0 if index is None else index)


def card_probe(claim_path: str | Path) -> tuple[bool, str]:
    """(free, holder): LOCK_EX|LOCK_NB dropped at once (night_supervisor2.sh:318-340)."""
    try:
        fd = os.open(claim_path, os.O_CREAT | os.O_RDWR, 0o644)
    except OSError as exc:
        return False, f"cannot open {claim_path}: {exc}"
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            holder = os.pread(fd, 4096, 0).decode("utf-8", "replace").strip()
            return False, holder or "held (mid-write)"
        fcntl.flock(fd, fcntl.LOCK_UN)
        return True, ""
    finally:
        os.close(fd)


def wait_gpu_free(
    threshold_mib: int,
    *,
    deadline: float | None = None,
    poll_seconds: float = 60.0,
    index: int | None = None,
    claim_path: str | Path | None = None,
    free_fn: Callable[[int | None], int | None] | None = None,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] | None = None,
) -> bool:
    """Poll claim-free + free>=threshold; False iff deadline hits (:351-368).

    None (missing/unparseable free) is NOT usable (F5; sup2 treated empty
    as usable at :361, deliberately not ported). Same clock domain needed.
    """
    probe_free = gpu_free_mib if free_fn is None else free_fn
    while True:
        if deadline is not None and clock() >= deadline:
            return False
        free = probe_free(index)
        claim_free, holder = (True, "") if claim_path is None else card_probe(claim_path)
        if claim_free and free is not None and free >= threshold_mib:
            return True
        if log is not None:
            log(
                f"waiting for GPU: free={free if free is not None else '?'}MiB "
                f"(need >={threshold_mib}MiB), claim_free={claim_free} {holder}".rstrip()
            )
        sleep(poll_seconds)


def http_ok(url: str, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return 200 <= int(response.status) < 400
    except Exception:  # any transport/HTTP failure is "not ok"
        return False


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except PermissionError:  # process exists, not ours to signal
        return True
    except OSError:  # includes ProcessLookupError
        return False
    return True


def wait_pid_dead(
    pid: int,
    *,
    poll_seconds: float = 5.0,
    deadline: float | None = None,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Poll until pid is gone; False iff the deadline (same domain as clock) arrives first."""
    while True:
        if not pid_alive(pid):
            return True
        if deadline is not None and clock() >= deadline:
            return False
        sleep(poll_seconds)


def wait_ckpt_step_stable(
    path: str | Path,
    quiet_s: float = 60.0,
    *,
    poll_seconds: float = 5.0,
    deadline: float | None = None,
    pid: int | None = None,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """True when value:mtime_ns unchanged for quiet_s and pid dead if given
    (night_supervisor.sh:275-295); pid dead with no sidecar -> False (:297-304)."""
    target = Path(path)
    last_sig: str | None = None
    last_change = clock()
    while True:
        now = clock()
        if deadline is not None and now >= deadline:
            return False
        if target.exists():
            try:
                sig = f"{target.read_text().strip()}:{target.stat().st_mtime_ns}"
            except OSError:
                sig = None
            if sig is not None:
                if sig != last_sig:
                    last_sig, last_change = sig, now
                if now - last_change >= quiet_s and (pid is None or not pid_alive(pid)):
                    return True
        elif pid is not None and not pid_alive(pid):
            return False
        sleep(poll_seconds)


def run_logged(
    argv: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    timeout: float | None = None,
    log: str | Path | None = None,
    cwd: str | Path | None = None,
    kill_after: float = DEFAULT_KILL_AFTER_S,
) -> int:
    """Run argv list (never a shell string), append output to log; rc, 124 timeout, 127 spawn-fail.

    Timeout: terminate + kill_after grace + kill; signal deaths 128+signum. Spawn
    OSError returns 127 like sup2 bash -c (:428) so chains mark failed and continue.
    Env precedence: os.environ < merged_env derived PYTHONPATH < explicit env
    verbatim (explicit PYTHONPATH replaces derived). Default env=None applies
    merged_env() (F3; sup2 had no PYTHONPATH derivation - intentional, not silent).
    """
    if isinstance(argv, (str, bytes)) or not argv or not all(isinstance(p, str) for p in argv):
        raise TypeError("argv must be a non-empty sequence of strings, never a shell string")
    cmd = list(argv)
    handle = None
    if log is not None:
        log_path = Path(log)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handle = log_path.open("a", encoding="utf-8")
        handle.write(f"\n=== start {_iso(time.time())} ===\ncommand: {shlex.join(cmd)}\n")
        handle.flush()
    try:
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=handle,
                stderr=subprocess.STDOUT if handle is not None else None,
                env=merged_env(env),
                cwd=None if cwd is None else str(cwd),
            )
        except OSError as exc:
            if handle is not None:
                handle.write(f"spawn failed: {exc}\n")
                handle.flush()
            return 127  # sup2 bash -c missing-command rc (:428), chain marks failed
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=kill_after)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            return TIMEOUT_RC
        return 128 - rc if rc < 0 else rc
    finally:
        if handle is not None:
            handle.close()


def marker_path(root: str | Path, stage_id: str, kind: MarkerKind) -> Path:
    return Path(root) / "markers" / f"{stage_id}.{kind}"


def stage_state(root: str | Path, stage_id: str) -> str:
    """Marker kind present, else pending (night_supervisor2.sh:200-206 +.skipped)."""
    for kind in _MARKER_KINDS:
        if marker_path(root, stage_id, kind).is_file():
            return kind
    return "pending"


def write_marker(
    root: str | Path,
    stage_id: str,
    kind: MarkerKind,
    *,
    started: float,
    ended: float,
    rc: int | str,
    wall: float,
    reason: str = "",
) -> Path:
    """Atomic <stage>.<kind> via tmp+os.replace after unlinking others (:208-219).

    TSV append runs after the marker commits and is best-effort (failure
    swallowed; marker is source of truth). Resume-skips write no TSV row (F2).
    """
    path = marker_path(root, stage_id, kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    for other in _MARKER_KINDS:
        if other != kind:
            marker_path(root, stage_id, other).unlink(missing_ok=True)
    body = f"started {_iso(started)}\nended {_iso(ended)}\n"
    body += f"rc={rc} wall={round(wall)}s log=logs/{stage_id}.log\n"
    if reason:
        body += f"reason: {reason}\n"
    tmp = path.parent / (path.name + ".tmp")
    tmp.write_text(body, encoding="utf-8")
    os.replace(tmp, path)
    try:
        tsv = Path(root) / "stages.tsv"
        if not tsv.exists():
            tsv.write_text("stage\tstate\tstarted\tended\trc\twall_s\tlog\n", encoding="utf-8")
        row = (
            f"{stage_id}\t{kind}\t{_iso(started)}\t{_iso(ended)}\t{rc}\t{round(wall)}"
            f"\tlogs/{stage_id}.log\n"
        )
        with tsv.open("a", encoding="utf-8") as fh:
            fh.write(row)
    except OSError:
        pass  # marker committed above is the source of truth; TSV is best-effort
    return path


def _journal_rows(path: str | Path) -> list[dict[str, Any]]:
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    rows: list[dict[str, Any]] = []
    for line in lines:
        if line.strip():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def journal_peak(path: str | Path) -> float | None:
    peaks = [
        float(r["peak_gib"])
        for r in _journal_rows(path)
        if r.get("kind") == "eval" and isinstance(r.get("peak_gib"), (int, float))
    ]
    return max(peaks) if peaks else None


def journal_summary(path: str | Path, label: str = "") -> str:
    """One-line eval summary (night_supervisor2.sh:221-243); never raises."""
    name = label or str(path)
    rows = _journal_rows(path)
    evals = [r for r in rows if r.get("kind") == "eval" and r.get("bpb") is not None]
    if not evals:
        detail = (
            f"no journal at {path} (stage never reached eval, or not run yet)"
            if not rows
            else f"journal {path} has no eval rows yet"
        )
        return f"- {name}: {detail}"
    last = max(evals, key=lambda r: float(r.get("step", -1)))
    done_step = int(float(last.get("step", 0))) + 1
    note = "BPB@800" if done_step >= 800 else f"partial, last eval at step {done_step}"
    return (
        f"- {name}: {note} bpb={float(last['bpb']):.4f} (journal step {last['step']}) "
        f"peak_gib={(journal_peak(path) or 0.0):.3f} eval_rows={len(evals)}"
    )


@dataclass(frozen=True)
class Stage:
    id: str
    argv: tuple[str, ...]
    timeout: float | None = 1800.0
    needs_gpu: bool = False
    env: Mapping[str, str] | None = None
    journal: str | Path | None = None
    title: str = ""

    def __post_init__(self) -> None:
        if not self.id or "/" in self.id or self.id in (".", ".."):
            raise ValueError(f"bad stage id: {self.id!r}")
        bad_argv = not self.argv or isinstance(self.argv, (str, bytes))
        bad_argv = bad_argv or not all(isinstance(x, str) for x in self.argv)
        if bad_argv:
            raise TypeError(f"stage {self.id}: argv must be a non-empty sequence of strings")
        object.__setattr__(self, "argv", tuple(self.argv))
        if self.env is not None:
            object.__setattr__(self, "env", dict(self.env))


@dataclass
class StageResult:
    id: str
    state: str
    rc: int | str | None = None
    wall: float = 0.0
    reason: str = ""
    peak_gib: float | None = None
    summary: str = ""
    log: Path | None = None


@dataclass
class ChainResult:
    results: list[StageResult] = field(default_factory=list)
    exit_code: int = 0
    stopped: bool = False
    planned: bool = False

    @property
    def states(self) -> dict[str, str]:
        return {r.id: r.state for r in self.results}


def format_plan(stages: Sequence[Stage], root: str | Path, deadline: float | None = None) -> str:
    """Dry-run text: stage graph, argv, timeouts, markers (nothing started)."""
    head = "plan (nothing is started)\n"
    head += f"  root:     {root}\n  deadline: {_iso(deadline) if deadline is not None else '-'}\n"
    lines = [head]
    for stage in stages:
        eff = effective_timeout(stage.timeout, deadline)
        lines.append(f"{stage.id}{'  ' + stage.title if stage.title else ''}")
        lines.append(f"    run:      {shlex.join(stage.argv)}")
        lines.append(f"    timeout:  {eff}s (stage timeout {stage.timeout}s)")
        lines.append(f"    gpu wait: {stage.needs_gpu}")
        lines.append(f"    marker:   markers/{stage.id}.done|.failed|.stopped")
        if stage.journal is not None:
            lines.append(f"    journal:  {stage.journal}")
        lines.append("")
    lines.append("failure policy: record rc/wall, write .failed marker, CONTINUE")
    lines.append("resume: stages with a .done marker are skipped")
    lines.append("deadline: no new stage starts; remaining stages are marked .stopped")
    return "\n".join(lines) + "\n"


def _stub_should_fail(stage_id: str, fail_ids: frozenset[str]) -> bool:
    prefix = stage_id.split("-", 1)[0]
    return bool({stage_id, prefix, prefix.lstrip("0") or prefix} & fail_ids)


def _log_tail(log_path: Path, lines: int = 2) -> str:
    try:
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]
    except OSError:
        return ""
    return " ".join(tail).strip()


def run_chain(
    stages: Sequence[Stage],
    root: str | Path,
    *,
    deadline: float | None = None,
    stub: bool = False,
    fail_stage_ids: Iterable[str] = (),
    dry_run: bool = False,
    free_mib: int = 8192,
    poll_seconds: float = 60.0,
    gpu_index: int | None = None,
    claim_path: str | Path | None = None,
    kill_after: float = DEFAULT_KILL_AFTER_S,
    on_stage: Callable[[StageResult], None] | None = None,
) -> ChainResult:
    """Run stages in order under root with supervisor2 semantics.

    .done stages skip (resume; no TSV row, state from markers). A failed,
    timed-out (124) or unspawnable (127) stage writes .failed and the chain
    continues (exit 1 iff any failed). At/after deadline no new stage
    starts: that stage and every still-pending later stage get .stopped
    (exit stays 0 unless an earlier stage failed). Effective timeout is
    min(stage, wall-left) clamped >=1. Stub runs no child, logs argv, rc=1
    for fail ids (exact/prefix), skips GPU wait (:392,418-423). on_stage
    fires for stages that ran/were marked, not resume-skips. dry_run: no writes.
    """
    fail_ids = frozenset(fail_stage_ids)
    if dry_run:
        return ChainResult(
            results=[StageResult(id=s.id, state="pending") for s in stages],
            exit_code=0,
            planned=True,
        )
    base = Path(root)
    (base / "logs").mkdir(parents=True, exist_ok=True)
    (base / "markers").mkdir(parents=True, exist_ok=True)
    (base / "supervisor.pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
    sup_log = base / "supervisor.log"

    def say(message: str) -> None:
        with sup_log.open("a", encoding="utf-8") as fh:
            fh.write(f"{_iso(time.time())} {message}\n")

    result = ChainResult()

    def finish(res: StageResult) -> StageResult:
        result.results.append(res)
        if res.state == "failed":
            result.exit_code = 1
        if on_stage is not None:
            on_stage(res)
        return res

    def stop_now(stage: Stage, reason: str, *, only_if_pending: bool = False) -> StageResult:
        now = time.time()
        if not (only_if_pending and stage_state(base, stage.id) != "pending"):
            write_marker(
                base, stage.id, "stopped", started=now, ended=now, rc="-", wall=0.0, reason=reason
            )
            say(f"stage {stage.id}: STOPPED, {reason}")
        result.stopped = True
        return finish(StageResult(id=stage.id, state="stopped", rc="-", wall=0.0))

    for stage in stages:
        if result.stopped:
            stop_now(
                stage, "deadline reached; earlier stage stopped at the wall", only_if_pending=True
            )
            continue
        if stage_state(base, stage.id) == "done":
            say(f"stage {stage.id}: skip, already done (resume)")
            result.results.append(StageResult(id=stage.id, state="done", rc=0, wall=0.0))
            continue
        if deadline is not None and time.time() >= deadline:
            stop_now(stage, "deadline reached before this stage")
            continue
        if (
            not stub
            and stage.needs_gpu
            and not wait_gpu_free(
                free_mib,
                deadline=deadline,
                poll_seconds=poll_seconds,
                index=gpu_index,
                claim_path=claim_path,
                log=say,
            )
        ):
            stop_now(stage, "deadline reached while waiting for the GPU")
            continue
        eff = effective_timeout(stage.timeout, deadline, now=time.time())
        log_path = base / "logs" / f"{stage.id}.log"
        t0 = time.time()
        say(f"stage {stage.id}: START timeout={eff}s of {stage.timeout}s")
        if stub:
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(f"stub: {shlex.join(stage.argv)}\n")
                if _stub_should_fail(stage.id, fail_ids):
                    fh.write("stub: forced failure (requested via --fail)\n")
                    rc = 1
                else:
                    rc = 0
        else:
            rc = run_logged(
                stage.argv, env=stage.env, timeout=eff, log=log_path, kill_after=kill_after
            )
        wall = time.time() - t0
        peak = journal_peak(stage.journal) if stage.journal is not None else None
        summary = journal_summary(stage.journal, stage.id) if stage.journal is not None else ""
        kind: MarkerKind = "done" if rc == 0 else "failed"
        reason = ""
        if rc != 0:
            reason = (
                f"timeout after {eff}s (stage timeout {stage.timeout}s or deadline); "
                f"tail: {_log_tail(log_path)}"
                if rc == TIMEOUT_RC
                else f"exit {rc}; tail: {_log_tail(log_path)}"
            )
        write_marker(
            base, stage.id, kind, started=t0, ended=time.time(), rc=rc, wall=wall, reason=reason
        )
        say(
            f"stage {stage.id}: {kind.upper()} rc={rc} wall={wall:.0f}s"
            + (f" - {reason} (chain CONTINUES)" if rc != 0 else "")
        )
        finish(
            StageResult(
                id=stage.id,
                state=kind,
                rc=rc,
                wall=wall,
                reason=reason,
                peak_gib=peak,
                summary=summary,
                log=log_path,
            )
        )
    return result

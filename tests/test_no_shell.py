"""NO-SHELL Phase 0 harness (research/NO-SHELL.md sec. 0 and sec. 5).

Covers ``dormouse_train.tools._orchestrate`` on CPU only: fake stages are
``sys.executable`` children in tmp dirs, no GPU, no training, no real
``nvidia-smi`` or ``systemctl`` call. Thread pools are capped at 2 via env
before any test body runs.

Ratchet (F4 hoisted): a hard test asserts the tracked set always equals the
sec. 1.1 manifest exactly (count and members), so a new tracked ``.sh`` or any
drift fails hard. The zero-count gate stays strict-xfail while migration runs;
at count 0 it XPASS-fails, forcing marker removal and the sec. 5 flip.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import pytest

from dormouse_train.tools import _orchestrate as orch

REPO = Path(__file__).resolve().parents[1]

#: sec. 1.1 manifest: tracked ``.sh`` at migration start (2026-12-13).
EXPECTED_CURRENT_SH_COUNT = 24
SH_MANIFEST = (
    "deploy/dormouse-health.sh",
    "deploy/quality_chain.sh",
    "tools/agentic/base_fanout.sh",
    "tools/agentic/generate_batch.sh",
    "tools/agentic/night_after_training.sh",
    "tools/agentic/run_all.sh",
    "tools/build_sft_v3.sh",
    "tools/cont_probe_watch.sh",
    "tools/depth_3seed.sh",
    "tools/file-size.sh",
    "tools/local_lo.sh",
    "tools/loop_ab.sh",
    "tools/loop_ab2.sh",
    "tools/loop_depth_sweep.sh",
    "tools/night_sft.sh",
    "tools/night_supervisor.sh",
    "tools/pack_arms.sh",
    "tools/pack_retry.sh",
    "tools/run_agent_data_round.sh",
    "tools/run_agent_sft.sh",
    "tools/run_chat_sft.sh",
    "tools/sft_then_resume.sh",
    "tools/switch_to_v2mix.sh",
    "tools/tag-release.sh",
)

#: Every future ``tools.<slug>`` entry point from NO-SHELL.md sec. 2 tables.
MODULE_SLUGS = (
    # Phase 1
    "build_sft_v3",
    "tag_release",
    "train_arms",
    "cont_probe_watch",
    "multimodal_smoke",
    # Phase 2
    "quality_chain",
    "pack_arms",
    "pack_retry",
    "switch_to_v2mix",
    "night_sft",
    "sft_then_resume",
    "run_chat_sft",
    "run_agent_sft",
    "local_lo",
    "base_fanout",
    "run_all",
    "night_after_training",
    "generate_batch",
    "run_agent_data_round",
    # Phase 3
    "night_supervisor",
    "night_supervisor2",
    # CI-only
    "file_size",
)


def _module_present(slug: str) -> bool:
    try:
        return importlib.util.find_spec(f"dormouse_train.tools.{slug}") is not None
    except ModuleNotFoundError:
        return False


def _run_module(slug: str, *args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", f"dormouse_train.tools.{slug}", *args],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


@pytest.mark.parametrize("slug", MODULE_SLUGS)
def test_module_dry_run(slug: str) -> None:
    if not _module_present(slug):
        pytest.xfail(reason=f"NO-SHELL migration in progress: tools.{slug} not ported yet")
    proc = _run_module(slug, "--dry-run")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.strip()


@pytest.mark.parametrize("slug", MODULE_SLUGS)
def test_module_stub(slug: str, tmp_path: Path) -> None:
    if not _module_present(slug):
        pytest.xfail(reason=f"NO-SHELL migration in progress: tools.{slug} not ported yet")
    root = tmp_path / slug
    proc = _run_module(slug, "--stub", "--root", str(root))
    assert proc.returncode in (0, 1), proc.stdout + proc.stderr
    assert (root / "markers").is_dir()


def _tracked_sh() -> list[str]:
    proc = subprocess.run(
        ["git", "ls-files", "*.sh"],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return sorted(line.strip() for line in proc.stdout.splitlines() if line.strip())


def test_tracked_sh_matches_manifest_exactly() -> None:
    # Hard ratchet (F4): manifest and tracked set must always agree exactly.
    tracked = _tracked_sh()
    assert len(tracked) == len(SH_MANIFEST) == EXPECTED_CURRENT_SH_COUNT
    assert set(tracked) == set(SH_MANIFEST)


@pytest.mark.xfail(reason="NO-SHELL migration in progress", strict=True)
def test_zero_tracked_shell_files() -> None:
    # Final gate (NO-SHELL.md sec. 5): zero tracked shell files.
    assert _tracked_sh() == []


def test_no_shell_execution_in_orchestrate() -> None:
    source = Path(orch.__file__).read_text(encoding="utf-8")
    needle = "shell" + "=" + "True"
    assert needle not in source
    assert re.search(r"shell\s*=\s*True", source) is None


def test_run_logged_argv_marker_writer(tmp_path: Path) -> None:
    marker = tmp_path / "ran.txt"
    log = tmp_path / "logs" / "stage.log"
    rc = orch.run_logged(
        [
            sys.executable,
            "-c",
            "import pathlib, sys; pathlib.Path(sys.argv[1]).write_text('ok')",
            str(marker),
        ],
        log=log,
    )
    assert rc == 0
    assert marker.read_text(encoding="utf-8") == "ok"
    assert "command:" in log.read_text(encoding="utf-8")


def test_run_logged_rejects_shell_string(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        orch.run_logged("echo must-not-run")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        orch.run_logged([])


def test_run_logged_env_precedence(tmp_path: Path) -> None:
    # F3: default env=None applies merged_env (derived PYTHONPATH roots);
    # explicit env entries are verbatim on top (explicit PYTHONPATH wins).
    payload = (
        "{'path': sys.path, 'mark': os.environ.get('NOS_MARK', ''), "
        "'pp': os.environ.get('PYTHONPATH', '')}"
    )
    code = "import json, os, sys; print(json.dumps(" + payload + "))"
    derived_src = str(REPO / "src")
    default_log = tmp_path / "default.log"
    assert orch.run_logged([sys.executable, "-c", code], log=default_log) == 0
    default_out = json.loads(default_log.read_text(encoding="utf-8").splitlines()[-1])
    assert default_out["pp"].split(os.pathsep)[0] == derived_src
    explicit_log = tmp_path / "explicit.log"
    rc = orch.run_logged(
        [sys.executable, "-c", code],
        env={"PYTHONPATH": "/explicit-nos", "NOS_MARK": "yes"},
        log=explicit_log,
    )
    assert rc == 0
    explicit_out = json.loads(explicit_log.read_text(encoding="utf-8").splitlines()[-1])
    assert "/explicit-nos" in explicit_out["path"]
    assert explicit_out["pp"] == "/explicit-nos"  # verbatim: derived roots dropped
    assert explicit_out["mark"] == "yes"


def test_run_logged_timeout_kill(tmp_path: Path) -> None:
    pidfile = tmp_path / "child.pid"
    code = (
        "import os, pathlib, sys, time; "
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(30)"
    )
    start = time.monotonic()
    rc = orch.run_logged(
        [sys.executable, "-c", code, str(pidfile)],
        timeout=0.5,
        kill_after=0.5,
        log=tmp_path / "slow.log",
    )
    assert rc == orch.TIMEOUT_RC
    assert time.monotonic() - start < 10
    assert orch.pid_alive(int(pidfile.read_text(encoding="utf-8"))) is False
    assert orch.DEFAULT_KILL_AFTER_S == 30.0  # sup2 `timeout -k 30`


def test_run_logged_timeout_kills_sigterm_ignoring_child(tmp_path: Path) -> None:
    pidfile = tmp_path / "stubborn.pid"
    code = (
        "import os, pathlib, signal, sys, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(30)"
    )
    start = time.monotonic()
    rc = orch.run_logged(
        [sys.executable, "-c", code, str(pidfile)],
        timeout=0.5,
        kill_after=0.5,
        log=tmp_path / "stubborn.log",
    )
    assert rc == orch.TIMEOUT_RC
    assert time.monotonic() - start < 10
    assert orch.pid_alive(int(pidfile.read_text(encoding="utf-8"))) is False


def test_deadline_epoch_forms() -> None:
    now = 1_700_000_000.0
    assert orch.deadline_epoch("now", now=now) == now
    assert orch.deadline_epoch(123, now=now) == 123.0
    assert orch.deadline_epoch("1700000000", now=now) == now
    assert orch.deadline_epoch("2023-11-14T22:13:20+00:00", now=now) == now
    assert orch.deadline_epoch("2023-11-14T22:13:20Z", now=now) == now
    nxt = orch.deadline_epoch("11:00", now=now)
    assert nxt > now and nxt - now <= 86_400
    with pytest.raises(ValueError):
        orch.deadline_epoch("not-a-deadline", now=now)
    with pytest.raises(ValueError):
        orch.deadline_epoch("25:99", now=now)


def test_deadline_cut_and_effective_timeout() -> None:
    now = 1_000.0
    assert orch.deadline_cut(100.0, now + 40, now=now) == 40.0
    assert orch.deadline_cut(10.0, now + 40, now=now) == 10.0
    assert orch.deadline_cut(None, now + 40, now=now) == 40.0
    assert orch.deadline_cut(10.0, now - 5, now=now) == 0.0
    assert orch.deadline_cut(10.0, None, now=now) == 10.0
    # Effective timeout clamps to >= 1 s inside the wall (supervisor2 semantics).
    assert orch.effective_timeout(100.0, now + 0.2, now=now) == 1.0


def test_parse_gpu_free_mib() -> None:
    assert orch.parse_gpu_free_mib("8192\n1024\n") == 8192
    assert orch.parse_gpu_free_mib("8192\n1024\n", 1) == 1024
    assert orch.parse_gpu_free_mib("") is None
    assert orch.parse_gpu_free_mib("nope\n") is None
    assert orch.parse_gpu_free_mib("8192\n", 5) is None
    assert orch.parse_gpu_free_mib("8192 MiB\n") is None
    assert orch.parse_gpu_free_mib("N/A\n") is None
    assert orch.parse_gpu_free_mib("8192.9\n") is None
    assert orch.parse_gpu_free_mib("-5\n") is None
    assert orch.parse_gpu_free_mib("8192,1024\n") is None


def test_wait_gpu_free_threshold_then_ready() -> None:
    readings = iter([100, 100, 9000])
    sleeps: list[float] = []
    ready = orch.wait_gpu_free(
        8192,
        deadline=time.monotonic() + 60,
        poll_seconds=5,
        free_fn=lambda _index: next(readings),
        clock=time.monotonic,
        sleep=sleeps.append,
    )
    assert ready is True
    assert sleeps == [5, 5]


def test_wait_gpu_free_deadline() -> None:
    ticks = iter([0.0, 10.0])
    ready = orch.wait_gpu_free(
        8192,
        deadline=5.0,
        poll_seconds=5,
        free_fn=lambda _index: 0,
        clock=lambda: next(ticks),
        sleep=lambda _s: None,
    )
    assert ready is False


def test_wait_gpu_free_none_is_not_free() -> None:
    ticks = iter([0.0, 10.0])
    ready = orch.wait_gpu_free(
        8192,
        deadline=5.0,
        poll_seconds=5,
        free_fn=lambda _index: None,
        clock=lambda: next(ticks),
        sleep=lambda _s: None,
    )
    assert ready is False


def test_wait_pid_dead_and_alive() -> None:
    proc = subprocess.run([sys.executable, "-c", "pass"], check=True)
    # The child pid is already reaped by subprocess.run via its own wait in
    # Popen cleanup; a fresh dead pid check uses an impossible pid instead.
    assert orch.pid_alive(os.getpid()) is True
    assert (
        orch.wait_pid_dead(os.getpid(), deadline=time.monotonic() - 1, clock=time.monotonic)
        is False
    )
    dead_pid = 4_194_304  # above typical pid_max; ProcessLookupError path
    if not orch.pid_alive(dead_pid):
        assert orch.wait_pid_dead(dead_pid, poll_seconds=0.01) is True
    assert proc.returncode == 0


def test_wait_ckpt_step_stable(tmp_path: Path) -> None:
    step = tmp_path / "ckpt.step"
    step.write_text("800", encoding="utf-8")
    assert (
        orch.wait_ckpt_step_stable(
            step,
            quiet_s=0.2,
            poll_seconds=0.05,
            deadline=time.monotonic() + 10,
            clock=time.monotonic,
        )
        is True
    )
    missing = tmp_path / "never.step"
    assert (
        orch.wait_ckpt_step_stable(
            missing,
            quiet_s=0.1,
            poll_seconds=0.01,
            pid=4_194_304,
            deadline=time.monotonic() + 10,
            clock=time.monotonic,
        )
        is False
    )


def test_http_ok_local_server() -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            code = 200 if self.path == "/ok" else 404
            self.send_response(code)
            self.end_headers()

        def log_message(self, *_args: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        assert orch.http_ok(f"{base}/ok", timeout=5) is True
        assert orch.http_ok(f"{base}/missing", timeout=5) is False
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_journal_never_raises(tmp_path: Path) -> None:
    journal = tmp_path / "run.jsonl"
    journal.write_text(
        '{"kind": "eval", "step": 799, "bpb": 1.25, "peak_gib": 3.5}\nnot json\n',
        encoding="utf-8",
    )
    assert orch.journal_peak(journal) == 3.5
    assert "bpb=1.2500" in orch.journal_summary(journal, "stage-x")
    assert orch.journal_peak(tmp_path / "absent.jsonl") is None
    assert "no journal" in orch.journal_summary(tmp_path / "absent.jsonl", "stage-x")


def _fake_stage(stage_id: str, counter: Path, rc: int = 0, sleep_s: float = 0.0) -> orch.Stage:
    code = (
        "import pathlib, sys, time; p = pathlib.Path(sys.argv[1]); "
        "p.parent.mkdir(parents=True, exist_ok=True); "
        "p.write_text((p.read_text() if p.exists() else '') + 'x'); "
        "time.sleep(float(sys.argv[2])); sys.exit(int(sys.argv[3]))"
    )
    return orch.Stage(
        id=stage_id,
        argv=(sys.executable, "-c", code, str(counter), str(sleep_s), str(rc)),
        timeout=30.0,
    )


def test_stub_chain_middle_fails_third_still_runs(tmp_path: Path) -> None:
    root = tmp_path / "chain"
    counters = {name: tmp_path / name / "count.txt" for name in ("01-a", "02-b", "03-c")}
    stages = [
        _fake_stage("01-a", counters["01-a"], rc=0),
        _fake_stage("02-b", counters["02-b"], rc=3),
        _fake_stage("03-c", counters["03-c"], rc=0),
    ]
    seen: list[str] = []
    result = orch.run_chain(stages, root, on_stage=lambda r: seen.append(r.id))
    assert result.exit_code == 1
    assert result.states == {"01-a": "done", "02-b": "failed", "03-c": "done"}
    assert seen == ["01-a", "02-b", "03-c"]
    for counter in counters.values():
        assert counter.read_text(encoding="utf-8") == "x"
    assert (root / "markers" / "01-a.done").is_file()
    assert not (root / "markers" / "01-a.failed").exists()
    failed = (root / "markers" / "02-b.failed").read_text(encoding="utf-8")
    assert "rc=3" in failed and "reason: exit 3" in failed
    assert (root / "markers" / "03-c.done").is_file()
    done = (root / "markers" / "01-a.done").read_text(encoding="utf-8")
    assert done.startswith("started ") and "rc=0 wall=" in done
    rows = (root / "stages.tsv").read_text(encoding="utf-8").splitlines()
    assert rows[0].split("\t")[0] == "stage"
    assert [r.split("\t")[0] for r in rows[1:]] == ["01-a", "02-b", "03-c"]
    assert orch.stage_state(root, "02-b") == "failed"


def test_resume_skips_done_reruns_failed(tmp_path: Path) -> None:
    root = tmp_path / "chain"
    ok_counter = tmp_path / "ok" / "count.txt"
    bad_counter = tmp_path / "bad" / "count.txt"
    stages = [_fake_stage("01-ok", ok_counter, rc=0), _fake_stage("02-bad", bad_counter, rc=1)]
    first = orch.run_chain(stages, root)
    assert first.states == {"01-ok": "done", "02-bad": "failed"}
    second = orch.run_chain(stages, root)
    assert second.states == {"01-ok": "done", "02-bad": "failed"}
    assert ok_counter.read_text(encoding="utf-8") == "x"  # skipped on resume
    assert bad_counter.read_text(encoding="utf-8") == "xx"  # failed stages rerun
    # Resume-skip writes no TSV row; markers are the source of truth (F2).
    rows = (root / "stages.tsv").read_text(encoding="utf-8").splitlines()[1:]
    assert [r.split("\t")[0] for r in rows] == ["01-ok", "02-bad", "02-bad"]


def test_missing_executable_rc127_chain_continues(tmp_path: Path) -> None:
    root = tmp_path / "chain"
    ok_counter = tmp_path / "ok" / "count.txt"
    missing = orch.Stage(id="01-missing", argv=("/nonexistent-noshell/foo",), timeout=30.0)
    ok = _fake_stage("02-ok", ok_counter, rc=0)
    result = orch.run_chain([missing, ok], root)
    assert result.states == {"01-missing": "failed", "02-ok": "done"}
    assert result.results[0].rc == 127
    assert result.exit_code == 1
    assert ok_counter.read_text(encoding="utf-8") == "x"
    failed = (root / "markers" / "01-missing.failed").read_text(encoding="utf-8")
    assert "rc=127" in failed
    assert "spawn failed" in (root / "logs" / "01-missing.log").read_text(encoding="utf-8")
    rows = (root / "stages.tsv").read_text(encoding="utf-8").splitlines()[1:]
    assert [r.split("\t")[0] for r in rows] == ["01-missing", "02-ok"]


def test_write_marker_atomic_replace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "r"
    calls: list[tuple[str, str]] = []
    real_replace = orch.os.replace

    def spy(src: object, dst: object) -> None:
        calls.append((str(src), str(dst)))
        real_replace(src, dst)  # type: ignore[arg-type]

    monkeypatch.setattr(orch.os, "replace", spy)
    path = orch.write_marker(root, "01-a", "done", started=100.0, ended=101.0, rc=0, wall=1.0)
    assert len(calls) == 1
    src, dst = calls[0]
    assert Path(src).parent == path.parent
    assert Path(src).name == path.name + ".tmp"
    assert Path(dst) == path
    assert not Path(src).exists()
    body = path.read_text(encoding="utf-8")
    assert body.startswith("started ") and "rc=0" in body


def test_tsv_failure_does_not_abort_chain(tmp_path: Path) -> None:
    root = tmp_path / "chain"
    root.mkdir(parents=True)
    (root / "stages.tsv").mkdir()  # appends and header writes both fail
    ok_counter = tmp_path / "ok" / "count.txt"
    bad_counter = tmp_path / "bad" / "count.txt"
    stages = [_fake_stage("01-ok", ok_counter, rc=0), _fake_stage("02-bad", bad_counter, rc=1)]
    result = orch.run_chain(stages, root)
    assert result.states == {"01-ok": "done", "02-bad": "failed"}
    assert result.exit_code == 1
    assert (root / "markers" / "01-ok.done").is_file()
    assert (root / "markers" / "02-bad.failed").is_file()
    again = orch.run_chain(stages, root)  # resume still works off markers alone
    assert again.states == {"01-ok": "done", "02-bad": "failed"}
    assert ok_counter.read_text(encoding="utf-8") == "x"
    assert bad_counter.read_text(encoding="utf-8") == "xx"
    assert (root / "stages.tsv").is_dir()


def test_deadline_marks_remaining_stopped(tmp_path: Path) -> None:
    root = tmp_path / "chain"
    counters = [tmp_path / f"s{i}" / "count.txt" for i in range(3)]
    stages = [_fake_stage(f"0{i + 1}-s{i}", counters[i]) for i in range(3)]
    result = orch.run_chain(stages, root, deadline=time.time() - 1)
    assert result.exit_code == 0  # deadline stop is a clean stop (supervisor2)
    assert result.stopped is True
    assert set(result.states.values()) == {"stopped"}
    for counter in counters:
        assert not counter.exists()
    for stage in stages:
        assert (root / "markers" / f"{stage.id}.stopped").is_file()
        body = (root / "markers" / f"{stage.id}.stopped").read_text(encoding="utf-8")
        assert "rc=- wall=0s" in body and "reason: deadline reached" in body


def test_chain_stage_timeout_continues(tmp_path: Path) -> None:
    root = tmp_path / "chain"
    slow_counter = tmp_path / "slow" / "count.txt"
    fast_counter = tmp_path / "fast" / "count.txt"
    slow = _fake_stage("01-slow", slow_counter, rc=0, sleep_s=30.0)
    slow = orch.Stage(id=slow.id, argv=slow.argv, timeout=0.5)
    fast = _fake_stage("02-fast", fast_counter, rc=0)
    result = orch.run_chain([slow, fast], root, kill_after=0.5)
    assert result.exit_code == 1
    assert result.states == {"01-slow": "failed", "02-fast": "done"}
    assert result.results[0].rc == orch.TIMEOUT_RC
    assert "timeout after" in result.results[0].reason
    assert fast_counter.read_text(encoding="utf-8") == "x"


def test_stub_mode_records_calls_and_fail(tmp_path: Path) -> None:
    root = tmp_path / "chain"
    counters = [tmp_path / f"s{i}" / "count.txt" for i in range(3)]
    stages = [_fake_stage(f"0{i + 1}-s{i}", counters[i]) for i in range(3)]
    result = orch.run_chain(stages, root, stub=True, fail_stage_ids={"02"})
    assert result.exit_code == 1
    assert result.states == {"01-s0": "done", "02-s1": "failed", "03-s2": "done"}
    for counter in counters:
        assert not counter.exists()  # stub mode executes nothing
    log = (root / "logs" / "02-s1.log").read_text(encoding="utf-8")
    assert "stub:" in log and "forced failure" in log


def test_dry_run_writes_nothing(tmp_path: Path) -> None:
    root = tmp_path / "chain"
    stages = [_fake_stage("01-only", tmp_path / "c" / "count.txt")]
    plan = orch.format_plan(stages, root, deadline=time.time() + 3600)
    assert "01-only" in plan and "timeout:" in plan
    result = orch.run_chain(stages, root, dry_run=True)
    assert result.planned is True and result.exit_code == 0
    assert not root.exists()

"""Conveyor stub-chain tests (V3 M10): CPU, stub stages only, threads<=2.

Oracle parity vs shell supervisor2 semantics (NO-SHELL.md sec.9): fail-
continue, resume-skip-done, deadline-stop, rc124 timeout; plus fixed
semantics F1 spawn-fail rc127 continues, F2 sha-valid resume, F5 parser.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import pytest

from dormouse_train.conveyor import (
    STAGE_NAMES,
    core,
    parse_gpu_free_mib,
    plan_text,
    run_conveyor,
    stage_state,
    validate_run,
)
from dormouse_train.conveyor.manifest import (
    REQUIRED_PRODUCER_FIELDS,
    canonical_sha,
    tree_sha256,
    validate_manifest,
)

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def _config(tmp_path: Path, **extra: object) -> dict[str, object]:
    source = tmp_path / "source.txt"
    source.write_text("hello conveyor\n", encoding="utf-8")
    cfg: dict[str, object] = {"seed": 7, "inputs": [str(source)]}
    cfg.update(extra)
    return cfg


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    return env


def test_dryrun_e2e_cli_all_ten_stages(tmp_path: Path) -> None:
    cfg_file = tmp_path / "conveyor-dryrun.toml"
    source = tmp_path / "source.txt"
    source.write_text("hello conveyor\n", encoding="utf-8")
    cfg_file.write_text(f'seed = 7\ninputs = ["{source}"]\n', encoding="utf-8")
    out = tmp_path / "run"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "dormouse_train.conveyor",
            "run",
            "--config",
            str(cfg_file),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        env=_env(),
        cwd=str(ROOT),
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    summary = json.loads(proc.stdout.strip().splitlines()[-1])
    assert summary["states"] == {name: "done" for name in STAGE_NAMES}
    for name in STAGE_NAMES:
        manifest = json.loads((out / name / "manifest.json").read_text())
        assert manifest["schema_version"] == 1 and manifest["stage"] == name
        assert manifest["data"]["mix_manifest_sha256"]  # computed from input files
        assert manifest["counters"] == {"rows": 2, "tokens": 0}
        assert manifest["producer"]["dirty"] is not None  # present, may be a list
    cfg = json.loads(json.dumps({"seed": 7, "inputs": [str(source)]}))
    assert validate_run(out, cfg) == []
    merged = [json.loads(ln) for ln in (out / "merged.jsonl").read_text().splitlines()]
    assert {row["stage"] for row in merged} == set(STAGE_NAMES)
    assert all(row["rank"] == 0 for row in merged)
    tsv = (out / "stages.tsv").read_text().splitlines()
    assert tsv[0].startswith("stage\t") and len(tsv) == 11


def test_fail_continue_then_resume_reruns_only_failed(tmp_path: Path) -> None:
    out = tmp_path / "run"
    first = run_conveyor(_config(tmp_path), out, stub=True, fail_stages=("dedup",))
    assert first.exit_code == 1  # ANY_FAILED
    assert first.states["ingest"] == "done"
    assert first.states["dedup"] == "failed"  # chain continues past the failure
    assert first.states["publish"] == "done"
    assert stage_state(out, "dedup") == "failed"
    done_mtime = (out / "ingest" / "ingest.out").stat().st_mtime_ns
    failed_mtime = (out / "dedup" / "dedup.out").stat().st_mtime_ns
    time.sleep(0.02)
    second = run_conveyor(_config(tmp_path), out, stub=True)
    assert second.exit_code == 0
    assert (out / "ingest" / "ingest.out").stat().st_mtime_ns == done_mtime  # skipped
    assert (out / "dedup" / "dedup.out").stat().st_mtime_ns > failed_mtime  # rerun


def test_deadline_past_marks_all_stopped_exit_zero(tmp_path: Path) -> None:
    out = tmp_path / "run"
    result = run_conveyor(_config(tmp_path), out, stub=True, deadline=time.time() - 1)
    assert result.exit_code == 0 and result.stopped
    assert set(result.states.values()) == {"stopped"}
    assert not (out / "ingest" / "ingest.out").exists()


def test_stage_timeout_rc124_continues(tmp_path: Path) -> None:
    out = tmp_path / "run"
    cfg = _config(tmp_path, stage_timeouts={"pretrain": 0.5})
    result = run_conveyor(cfg, out, kill_after=0.5, sleep_stage=("pretrain", 30.0))
    assert result.exit_code == 1
    assert result.states["pretrain"] == "failed"
    assert result.states["publish"] == "done"  # continued after rc124
    assert "rc=124" in (out / "markers" / "pretrain.failed").read_text()


def test_spawn_failure_is_failed_marker_not_abort(tmp_path: Path) -> None:
    # F1: unspawnable argv -> rc127 failed marker, next stage still runs.
    original = core.worker_argv
    core.worker_argv = lambda *a, **k: ["/nonexistent-conveyor/foo"]  # type: ignore[assignment]
    try:
        out = tmp_path / "run"
        cfg = _config(tmp_path)
        result = run_conveyor(cfg, out, stages=core.STAGES[:2])
    finally:
        core.worker_argv = original  # type: ignore[assignment]
    assert result.exit_code == 1
    assert result.states == {"ingest": "failed", "dedup": "failed"}
    assert "rc=127" in (out / "markers" / "ingest.failed").read_text()


def test_manifest_tamper_detected_by_sha_recompute(tmp_path: Path) -> None:
    out = tmp_path / "run"
    cfg = _config(tmp_path)
    assert run_conveyor(cfg, out, stub=True).exit_code == 0
    assert validate_run(out, cfg) == []
    victim = out / "tokenize" / "tokenize.out"
    victim.write_bytes(victim.read_bytes() + b"tamper")
    errors = validate_run(out, cfg)
    assert any("tokenize" in err and "sha/bytes mismatch" in err for err in errors)


def test_resume_reruns_stage_whose_output_was_tampered(tmp_path: Path) -> None:
    # F2/ECOSYSTEM kill-resume: done marker + sha-invalid manifest = rerun.
    out = tmp_path / "run"
    cfg = _config(tmp_path)
    run_conveyor(cfg, out, stub=True)
    victim = out / "sft" / "sft.out"
    victim.write_bytes(b"corrupt\n")
    result = run_conveyor(cfg, out, stub=True)
    assert result.exit_code == 0
    assert victim.read_text().startswith("stage=sft")
    assert validate_run(out, cfg) == []


def test_gpu_poll_injection_and_strict_parser() -> None:
    assert parse_gpu_free_mib("8192\n") == 8192
    assert parse_gpu_free_mib("8192 MiB\n") is None  # F5: garbage is not usable
    assert parse_gpu_free_mib("-5\n") is None
    assert parse_gpu_free_mib("") is None


def test_plan_and_dry_run_write_nothing(tmp_path: Path) -> None:
    assert "ingest" in plan_text(_config(tmp_path))
    out = tmp_path / "run"
    proc = subprocess.run(
        [sys.executable, "-m", "dormouse_train.conveyor", "plan", "--out", str(out)],
        capture_output=True,
        text=True,
        env=_env(),
        cwd=str(ROOT),
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0 and "publish" in proc.stdout
    assert not out.exists()


def test_no_shell_constructs_in_package() -> None:
    pkg = ROOT / "src" / "dormouse_train" / "conveyor"
    for path in pkg.glob("*.py"):
        text = path.read_text()
        assert "shell" + "=True" not in text
        assert "os" + ".system" not in text
        assert "system" + "ctl" not in text


def test_relocated_copy_tamper_detected(tmp_path: Path) -> None:
    # Debugger-A F1: clean copytree validates; 1-byte flip in the COPY is caught
    # (outputs are run-relative, resolved against the copy, not the original).
    out = tmp_path / "run"
    cfg = _config(tmp_path)
    assert run_conveyor(cfg, out, stub=True).exit_code == 0
    manifest = json.loads((out / "tokenize" / "manifest.json").read_text())
    assert all(not Path(row["path"]).is_absolute() for row in manifest["outputs"])
    relocated = tmp_path / "copy_reloc"
    shutil.copytree(out, relocated)
    assert validate_run(relocated, cfg) == []
    victim = relocated / "tokenize" / "tokenize.out"
    data = bytearray(victim.read_bytes())
    data[0] ^= 0xFF
    victim.write_bytes(bytes(data))
    errors = validate_run(relocated, cfg)
    assert any("tokenize" in err and "sha/bytes mismatch" in err for err in errors)


def test_relative_out_validates_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Debugger-A F1: relative --out (API form) resolves absolute at startup,
    # validates from a relative path, and resume reruns only the tampered stage.
    cfg = _config(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert run_conveyor(cfg, "relrun", stub=True).exit_code == 0
    assert validate_run(Path("relrun"), cfg) == []
    victim = tmp_path / "relrun" / "sft" / "sft.out"
    victim.write_bytes(b"corrupt\n")
    monkeypatch.chdir(ROOT)  # cwd changed: resume via absolute path still works
    assert run_conveyor(cfg, tmp_path / "relrun", stub=True).exit_code == 0
    assert victim.read_text().startswith("stage=sft")
    assert validate_run(tmp_path / "relrun", cfg) == []


def test_cli_relative_out_validates(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "dormouse_train.conveyor", "run", "--out", "relrun-cli", "--stub"],
        capture_output=True,
        text=True,
        env=_env(),
        cwd=str(tmp_path),
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    status = subprocess.run(
        [sys.executable, "-m", "dormouse_train.conveyor", "status", "--out", "relrun-cli"],
        capture_output=True,
        text=True,
        env=_env(),
        cwd=str(tmp_path),
        timeout=60,
        check=False,
    )
    assert status.returncode == 0 and "publish\tdone" in status.stdout
    cfg: dict[str, object] = {"seed": 1234, "inputs": []}  # CLI built-in default config
    assert validate_run(tmp_path / "relrun-cli", cfg) == []


def test_producer_required_fields_enforced(tmp_path: Path) -> None:
    # Debugger-A F2: deleting any producer subfield is rejected; deps="unknown"
    # (string) passes; empty git_head rejected (legacy missing git_head too).
    out = tmp_path / "run"
    cfg = _config(tmp_path)
    assert run_conveyor(cfg, out, stub=True).exit_code == 0
    manifest_path = out / "ingest" / "manifest.json"
    original = manifest_path.read_text()
    config_sha, tree = canonical_sha(dict(cfg)), tree_sha256()

    def check(doc: dict) -> list[str]:
        manifest_path.write_text(json.dumps(doc))
        return validate_manifest(manifest_path, out, config_sha=config_sha, tree_sha=tree)

    try:
        for field in REQUIRED_PRODUCER_FIELDS:
            doc = json.loads(original)
            del doc["producer"][field]
            errors = check(doc)
            assert any(field in err for err in errors), (field, errors)
        doc = json.loads(original)
        doc["producer"]["deps"] = "unknown"
        assert check(doc) == []
        doc = json.loads(original)
        doc["producer"]["git_head"] = ""
        assert any("git_head" in err for err in check(doc))
    finally:
        manifest_path.write_text(original)


def test_atomic_write_fsync_failure_raises_and_preserves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Q6 policy: fsync failure raises OSError (never silent); a failed file
    # fsync leaves the previous destination untouched (replace never runs).
    from dormouse_train.conveyor.manifest import atomic_write

    target = tmp_path / "marker.done"
    target.write_text("orig\n", encoding="utf-8")

    def boom(fd: int) -> None:
        raise OSError("fsync boom")

    monkeypatch.setattr(os, "fsync", boom)
    with pytest.raises(OSError, match="fsync boom"):
        atomic_write(target, "new\n")
    assert target.read_text() == "orig\n"

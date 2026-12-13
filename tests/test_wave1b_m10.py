"""WAVE1B M10 regressions: producer/deadline/tmp/truncation/fsync/symlink.

CPU stub only, threads<=2. Baseline tests/test_conveyor.py stays 15 passed;
this file adds exactly 10 tests.
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import pytest

from dormouse_train.conveyor import core, run_conveyor, stage_state, validate_run
from dormouse_train.conveyor.manifest import (
    atomic_write,
    canonical_sha,
    deadline_epoch,
    entry,
    tree_sha256,
    validate_manifest,
)


def _config(tmp_path: Path, **extra: object) -> dict[str, object]:
    source = tmp_path / "source.txt"
    source.write_text("hello conveyor\n", encoding="utf-8")
    cfg: dict[str, object] = {"seed": 7, "inputs": [str(source)]}
    cfg.update(extra)
    return cfg


def test_producer_bypass_shapes_rejected(tmp_path: Path) -> None:
    out = tmp_path / "run"
    cfg = _config(tmp_path)
    assert run_conveyor(cfg, out, stub=True, stages=core.STAGES[:2]).exit_code == 0
    manifest_path = out / "ingest" / "manifest.json"
    original = manifest_path.read_text()
    config_sha, tree = canonical_sha(dict(cfg)), tree_sha256()

    def check(doc: dict) -> list[str]:
        manifest_path.write_text(json.dumps(doc))
        return validate_manifest(manifest_path, out, config_sha=config_sha, tree_sha=tree)

    try:
        for bad_deps in ({}, None, "", [], 123):
            doc = json.loads(original)
            doc["producer"]["deps"] = bad_deps
            assert any("producer.deps" in e for e in check(doc)), bad_deps
        for good_deps in ("unknown", {"dormouse-core": "unknown"}):
            doc = json.loads(original)
            doc["producer"]["deps"] = good_deps
            assert check(doc) == [], good_deps
        for field, bad in (
            ("git_head", "   "),
            ("git_head", "\n"),
            ("git_head", 123),
            ("git_head", None),
            ("entry", ""),
            ("entry", "  "),
            ("entry", 123),
            ("entry", None),
        ):
            doc = json.loads(original)
            doc["producer"][field] = bad
            assert any(f"producer.{field}" in e for e in check(doc)), (field, bad)
    finally:
        manifest_path.write_text(original)


def test_deadline_validation_rejects_bad_values(tmp_path: Path) -> None:
    for spec in (True, float("nan"), float("inf"), -100, 10**400, "9" * 400):
        with pytest.raises(ValueError):
            deadline_epoch(spec)  # type: ignore[arg-type]
    cfg = _config(tmp_path)
    with pytest.raises(ValueError, match="deadline_seconds"):
        run_conveyor({**cfg, "deadline_seconds": 10**400}, tmp_path / "a", stub=True)
    with pytest.raises(ValueError, match="stage_timeouts"):
        run_conveyor({**cfg, "stage_timeouts": {"ingest": True}}, tmp_path / "b", stub=True)
    with pytest.raises(ValueError, match="deadline"):
        run_conveyor(cfg, tmp_path / "c", stub=True, deadline=-1.0)
    assert not (tmp_path / "a" / "ingest" / "ingest.out").exists()


def test_hhmm_deadline_dst_calendar_safe() -> None:
    old_tz = os.environ.get("TZ")
    os.environ["TZ"] = "America/New_York"
    time.tzset()
    try:
        now_ts = datetime(2026, 3, 7, 9, 0, tzinfo=timezone(timedelta(hours=-5))).timestamp()
        got = deadline_epoch("09:00", now=now_ts)
        # Spring-forward day: 09:00 next day is -04:00, not cand+86400 (10:00-04:00).
        assert datetime.fromtimestamp(got).astimezone().isoformat() == "2026-03-08T09:00:00-04:00"
        same_day = datetime(2026, 3, 8, 8, 0, tzinfo=timezone(timedelta(hours=-4))).timestamp()
        got2 = deadline_epoch("09:00", now=same_day)
        assert datetime.fromtimestamp(got2).astimezone().isoformat() == "2026-03-08T09:00:00-04:00"
    finally:
        if old_tz is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = old_tz
        time.tzset()


def test_concurrent_atomic_write_no_torn_content(tmp_path: Path) -> None:
    dest = tmp_path / "shared.done"
    payloads = ("A\n" * 5000, "B" * 7000)
    barrier = threading.Barrier(2)
    errors: list[str] = []

    def writer(payload: str) -> None:
        try:
            barrier.wait(timeout=10)
            atomic_write(dest, payload)
        except Exception as exc:  # collected and asserted below
            errors.append(repr(exc))

    threads = [threading.Thread(target=writer, args=(p,)) for p in payloads]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert all(not t.is_alive() for t in threads)
    assert errors == []
    assert dest.read_text(encoding="utf-8") in payloads  # one whole payload wins
    assert list(tmp_path.glob("*.tmp")) == []


def test_stale_tmps_swept_at_run_start(tmp_path: Path) -> None:
    out = tmp_path / "run"
    stale1 = out / "ingest" / "ingest.done.123.tmp"
    stale2 = out / "markers" / "x.456.tmp"
    keep = out / "keep.txt"
    for path in (stale1, stale2, keep):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("stale\n", encoding="utf-8")
    result = run_conveyor(_config(tmp_path), out, stub=True, stages=core.STAGES[:2])
    assert result.exit_code == 0
    assert not stale1.exists() and not stale2.exists()
    assert keep.exists()


def test_atomic_write_failure_leaves_no_tmp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "marker.done"
    target.write_text("orig\n", encoding="utf-8")

    def boom(fd: int) -> None:
        raise OSError("fsync boom")

    monkeypatch.setattr(os, "fsync", boom)
    with pytest.raises(OSError, match="fsync boom"):
        atomic_write(target, "new\n")
    assert target.read_text() == "orig\n"
    assert list(tmp_path.glob("*.tmp")) == []


def test_done_stage_empty_outputs_or_inputs_rejected_and_rerun(tmp_path: Path) -> None:
    out = tmp_path / "run"
    cfg = _config(tmp_path)
    assert run_conveyor(cfg, out, stub=True, stages=core.STAGES[:2]).exit_code == 0
    assert validate_run(out, cfg) == []
    manifest_path = out / "dedup" / "manifest.json"
    original = manifest_path.read_text()
    try:
        doc = json.loads(original)
        doc["outputs"] = []
        manifest_path.write_text(json.dumps(doc))
        assert any("done stage outputs" in e for e in validate_run(out, cfg))
        doc = json.loads(original)
        doc["inputs"] = []
        manifest_path.write_text(json.dumps(doc))
        assert any("done stage inputs" in e for e in validate_run(out, cfg))
    finally:
        pass
    # Truncated (inputs=[]) done manifest left in place: resume must rerun,
    # not skip-and-abort in the next stage's mix hash.
    result = run_conveyor(cfg, out, stub=True, stages=core.STAGES[:2])
    assert result.exit_code == 0 and result.states["dedup"] == "done"
    assert validate_run(out, cfg) == []


def test_rc0_no_output_stage_failed_and_chain_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_stub = core._stub_worker

    def flaky(stage, stage_dir, seed, input_sha, counters=None):  # type: ignore[no-untyped-def]
        if stage == "ingest":
            stage_dir.mkdir(parents=True, exist_ok=True)
            (stage_dir / "journal.jsonl").write_text(
                '{"counters": {}, "kind": "stage", "step": 0}\n', encoding="utf-8"
            )
            return {}
        return original_stub(stage, stage_dir, seed, input_sha, counters)

    monkeypatch.setattr(core, "_stub_worker", flaky)
    out = tmp_path / "run"
    result = run_conveyor(_config(tmp_path), out, stub=True, stages=core.STAGES[:2])
    assert result.exit_code == 1
    assert result.states == {"ingest": "failed", "dedup": "done"}
    assert not (out / "ingest" / "ingest.out").exists()
    assert "produced no output" in (out / "markers" / "ingest.failed").read_text()
    assert stage_state(out, "ingest") == "failed"


def test_fsync_commit_failure_fails_stage_and_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_fsync = os.fsync
    calls = {"n": 0}

    def flaky(fd: int) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("fsync boom")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", flaky)
    out = tmp_path / "run"
    result = run_conveyor(_config(tmp_path), out, stub=True, stages=core.STAGES[:2])
    assert result.exit_code == 1
    assert result.states == {"ingest": "failed", "dedup": "done"}
    assert "commit failed" in (out / "markers" / "ingest.failed").read_text()
    assert stage_state(out, "ingest") == "failed"
    assert stage_state(out, "dedup") == "done"


def test_symlink_output_escapes_run_tree_flagged(tmp_path: Path) -> None:
    # WAVE1B M10 #6 choice: validate-side fix. entry() keeps its absolute
    # fallback for escaping paths (KNOWN-LIMIT, documented in manifest.entry),
    # and validate_manifest now flags such outputs instead of silently
    # reading the original location after relocation.
    out = tmp_path / "run"
    cfg = _config(tmp_path)
    assert run_conveyor(cfg, out, stub=True, stages=core.STAGES[:2]).exit_code == 0
    assert validate_run(out, cfg) == []
    out_file = out / "ingest" / "ingest.out"
    external = tmp_path / "external.out"
    external.write_bytes(out_file.read_bytes())
    out_file.unlink()
    out_file.symlink_to(external)
    assert Path(entry(out, out_file)["path"]).is_absolute()  # KNOWN-LIMIT fallback
    errors = validate_run(out, cfg)
    assert any("resolves outside run tree" in e for e in errors), errors

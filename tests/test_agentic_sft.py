"""The agentic SFT builder must give each split its own bytes per token."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "tokenizer32k_special.json"


def _builder():
    path = ROOT / "tools" / "agentic" / "sft.py"
    spec = importlib.util.spec_from_file_location("agentic_sft", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _events(path: Path) -> Path:
    line = {
        "type": "tool_use",
        "part": {
            "tool": "shell",
            "state": {
                "status": "completed",
                "input": {"command": "ls"},
                "output": "a.csv",
                "metadata": {"metadata": {"exit": 0}},
            },
        },
    }
    path.write_text(json.dumps(line) + "\n")
    return path


def _tasks(path: Path) -> Path:
    rows = [
        {
            "id": "train-1",
            "prompt": (
                "Explain in several ordinary English sentences why a shared denominator "
                "is wrong for two corpora with different byte ratios."
            ),
            "files": {},
            "split": "train",
            "family": "write",
        },
        {
            "id": "held-1",
            "prompt": "hi",
            "files": {},
            "split": "heldout",
            "family": "write",
        },
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def _build(tmp_path: Path) -> tuple[dict, Path, Tokenizer]:
    module = _builder()
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    out = tmp_path / "agent"
    (out / "trajectories").mkdir(parents=True)
    events = _events(tmp_path / "events.jsonl")
    events_held = _events(tmp_path / "events_held.jsonl")
    records = [
        {"task": "train-1", "rollout": 0, "resolved": True, "events": str(events)},
        {"task": "held-1", "rollout": 0, "resolved": True, "events": str(events_held)},
    ]
    (out / "trajectories" / "fake.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records)
    )
    meta = module.build("fake", out, _tasks(tmp_path / "tasks.jsonl"), TOKENIZER)
    return meta, out, tokenizer


def test_train_manifest_measures_the_train_stream(tmp_path: Path) -> None:
    """The old builder wrote the held-out ratio into train.bin.json as well."""
    meta, out, tokenizer = _build(tmp_path)
    ids = np.fromfile(out / "train.bin", dtype=np.uint16)
    measured = len(tokenizer.decode(ids.tolist(), skip_special_tokens=False).encode()) / ids.size
    assert meta["bytes_per_token"] == pytest.approx(measured, abs=1e-6)
    assert meta["tokenizer_sha"] == hashlib.sha256(TOKENIZER.read_bytes()).hexdigest()


def test_heldout_manifest_keeps_the_heldout_ratio(tmp_path: Path) -> None:
    _, out, tokenizer = _build(tmp_path)
    ids = np.fromfile(out / "heldout.bin", dtype=np.uint16)
    measured = len(tokenizer.decode(ids.tolist(), skip_special_tokens=False).encode()) / ids.size
    held = json.loads((out / "heldout.bin.json").read_text())
    assert held["bytes_per_token"] == pytest.approx(measured, abs=1e-6)
    train = json.loads((out / "train.bin.json").read_text())
    assert train["bytes_per_token"] != held["bytes_per_token"], (
        "the fixture must produce two different ratios, or the old bug is invisible"
    )

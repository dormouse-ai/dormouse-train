"""The curve joins three journal events on the steps they actually completed."""

from __future__ import annotations

import json
import math
import tomllib
from pathlib import Path

from tools import sft_curve


def write_journal(path: Path, rows: list[dict[str, object]]) -> Path:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    return path


def test_an_eval_at_its_zero_based_index_joins_the_gate_at_the_completed_count(
    tmp_path: Path,
) -> None:
    """`sft_format` journals eval step=49 for the 50th step; the gate writes 50."""
    journal = write_journal(
        tmp_path / "run.jsonl",
        [
            {"kind": "gate_base", "step": 0, "loss": 2.0},
            {"kind": "step", "step": 0, "loss": 3.0},
            {"kind": "step", "step": 99, "loss": 2.0},
            {"kind": "eval", "step": 99, "loss": 1.5, "bpb": 0.9},
            {"kind": "gate", "step": 100, "loss": 2.1},
        ],
    )
    train, evals, gates, base = sft_curve.load(journal)
    rows = sft_curve.curve(train, evals, gates, base, base_bytes=3.63578, every=100)
    assert [row["step"] for row in rows] == [100]
    assert rows[0]["gate_step"] == 100
    assert rows[0]["base_bpb"] == 2.1 / math.log(2) / 3.63578


def test_the_train_column_is_the_last_window_not_the_whole_run(tmp_path: Path) -> None:
    rows_in: list[dict[str, object]] = [
        {"kind": "step", "step": step, "loss": 10.0} for step in range(100)
    ]
    rows_in.append({"kind": "step", "step": 199, "loss": 1.0})
    rows_in.append({"kind": "eval", "step": 199, "loss": 0.5, "bpb": 0.1})
    train, evals, gates, base = sft_curve.load(write_journal(tmp_path / "run.jsonl", rows_in))
    rows = sft_curve.curve(train, evals, gates, base, base_bytes=3.5, every=100)
    assert rows[0]["step"] == 200
    assert rows[0]["train"] == 1.0


def test_the_base_denominator_comes_from_the_base_heldout_manifest(tmp_path: Path) -> None:
    base = tmp_path / "heldout.bin"
    base.with_suffix(".bin.json").write_text(json.dumps({"bytes_per_token": 3.63578}))
    config = tmp_path / "run.toml"
    config.write_text(f'[data]\nbase_heldout = "{base}"\n')
    assert sft_curve.base_bytes_per_token(tomllib.loads(config.read_text())) == 3.63578


def test_main_prints_train_sft_and_base_on_one_row(tmp_path: Path, capsys) -> None:
    base = tmp_path / "heldout.bin"
    base.with_suffix(".bin.json").write_text(json.dumps({"bytes_per_token": 3.63578}))
    out = tmp_path / "sft"
    out.mkdir()
    write_journal(
        out / "run.jsonl",
        [
            {"kind": "gate_base", "step": 0, "loss": 2.0},
            {"kind": "step", "step": 0, "loss": 3.0},
            {"kind": "step", "step": 99, "loss": 2.0},
            {"kind": "eval", "step": 99, "loss": 1.5, "bpb": 0.9},
            {"kind": "gate", "step": 100, "loss": 2.1},
        ],
    )
    config = tmp_path / "run.toml"
    config.write_text(f'[data]\nbase_heldout = "{base}"\n[train]\nout = "{out}"\n')
    assert sft_curve.main(["--config", str(config)]) == 0
    printed = capsys.readouterr().out
    assert "| step | train loss | SFT loss | SFT BPB | base BPB |" in printed
    assert f"| 100 | 2.5000 | 1.5000 | 0.9000 | {2.1 / math.log(2) / 3.63578:.4f} |" in printed

"""A pretrain stream without its stop token teaches no document boundaries."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dormouse_train.data.eos import MIN_SHARE, check_eos

#: The reserved `<|end|>` id in the 32k vocabulary.
EOS_ID = 4


def write_bin(path: Path, ids: list[int]) -> Path:
    np.asarray(ids, dtype=np.uint16).tofile(path)
    return path


def test_a_periodic_stop_token_passes(tmp_path: Path) -> None:
    ids = [7] * 99 + [EOS_ID]
    report = check_eos(write_bin(tmp_path / "train.bin", ids * 10))
    assert report.ok, report.violations
    assert report.eos == 10
    assert report.share == 0.01
    assert report.max_gap == 99


def test_a_stream_with_no_stop_token_is_known_bad(tmp_path: Path) -> None:
    report = check_eos(write_bin(tmp_path / "train.bin", [7] * 5000))
    assert not report.ok
    assert report.eos == 0
    assert report.share == 0.0
    assert report.max_gap == 5000
    assert "share" in " ".join(report.violations)


def test_a_gap_longer_than_the_window_is_a_violation(tmp_path: Path) -> None:
    ids = [EOS_ID] + [7] * 20_001 + [EOS_ID]
    report = check_eos(write_bin(tmp_path / "train.bin", ids))
    assert not report.ok
    assert report.max_gap == 20_001
    assert "gap" in " ".join(report.violations)


def test_a_share_above_the_ceiling_is_a_violation(tmp_path: Path) -> None:
    report = check_eos(write_bin(tmp_path / "train.bin", [EOS_ID] * 2000))
    assert not report.ok
    assert report.share == 1.0
    assert "share" in " ".join(report.violations)


def test_another_stop_id_can_be_selected(tmp_path: Path) -> None:
    ids = [7] * 99 + [2]
    report = check_eos(write_bin(tmp_path / "train.bin", ids * 10), eos_id=2)
    assert report.ok, report.violations


def test_real_100m_streams_have_no_stop_token(corpus: Path) -> None:
    """Known defect: the pretrain stream carries no `EOS_ID` at all."""
    for name in ("train.bin", "heldout.bin"):
        path = corpus / "data-100m" / name
        report = check_eos(path)
        assert not report.ok
        assert report.eos == 0
        assert report.share == 0.0
        assert report.max_gap == report.tokens


def test_real_sft_streams_have_a_sane_stop_share(corpus: Path) -> None:
    for name in ("train.bin", "heldout.bin"):
        report = check_eos(corpus / "data-sft" / name)
        assert report.ok, (name, report.violations)
        assert 0.001 <= report.share <= 0.05
        assert report.max_gap <= 20_000


def test_the_real_sft_numbers_are_reported(corpus: Path) -> None:
    """Pin the measured counts so a rebuilt stream cannot drift silently."""
    train = check_eos(corpus / "data-sft" / "train.bin")
    heldout = check_eos(corpus / "data-sft" / "heldout.bin")
    assert (train.tokens, train.eos, train.max_gap) == (100_021_581, 427_790, 16_338)
    assert (heldout.tokens, heldout.eos, heldout.max_gap) == (999_985, 5_560, 4_246)
    # The manifest is what a reader sees; keep the JSON import honest.
    manifest = json.loads((corpus / "data-sft" / "train.bin.json").read_text())
    assert manifest["tokens"] == train.tokens


def test_a_stale_manifest_does_not_decide_the_document_check(tmp_path: Path) -> None:
    """The SFT v1 held-out manifest carried the train document count; that must not fail."""
    stream = tmp_path / "heldout.bin"
    data = np.zeros(10_000, dtype=np.uint16)
    data[::1000] = EOS_ID
    data.tofile(stream)
    stream.with_suffix(".bin.json").write_text('{"tokens": 900000, "documents": 190928}')
    report = check_eos(stream)
    assert report.ok, report.violations


def test_terminated_documents_satisfy_the_check_without_a_share_floor(tmp_path: Path) -> None:
    """One stop per 1,150 tokens is under the share floor but correctly terminated."""
    stream = tmp_path / "train.bin"
    body = np.zeros(1_150, dtype=np.uint16)
    body[0] = EOS_ID
    stream_data = np.tile(body, 1_000)
    assert stream_data.size == 1_150_000
    stream_data.tofile(stream)
    stream.with_suffix(".bin.json").write_text(
        f'{{"tokens": {stream_data.size}, "documents": 1000}}'
    )
    report = check_eos(stream)
    assert report.share < MIN_SHARE
    assert report.ok, report.violations

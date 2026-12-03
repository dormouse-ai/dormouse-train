"""A token stream and its manifest must agree, or the run is reading something else."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from dormouse_train.data.manifest import check_manifest, raise_on_bad_manifest


def write_bin(path: Path, count: int = 100) -> Path:
    """Write `count` distinguishable `uint16` tokens."""
    np.arange(count, dtype=np.uint16).tofile(path)
    return path


def write_manifest(path: Path, **fields: object) -> Path:
    """Write one JSON manifest next to `path` (the `.bin.json` sidecar)."""
    manifest = path.with_suffix(path.suffix + ".json")
    manifest.write_text(json.dumps(fields))
    return manifest


def clean_fields(**overrides: object) -> dict[str, object]:
    """The smallest manifest that satisfies every rule."""
    fields: dict[str, object] = {
        "tokens": 100,
        "dtype": "uint16",
        "bytes_per_token": 4.0,
        "tokenizer_sha": "abc123",
        "sources": {"a": {"share": 0.5}, "b": {"share": 0.5}},
    }
    fields.update(overrides)
    return fields


def test_a_clean_manifest_passes(tmp_path: Path) -> None:
    path = write_bin(tmp_path / "train.bin")
    write_manifest(path, **clean_fields())
    report = check_manifest(path)
    assert report.ok
    assert report.violations == ()
    assert report.tokens == 100
    assert report.actual_tokens == 100


def test_tokens_not_matching_the_file_are_a_violation(tmp_path: Path) -> None:
    path = write_bin(tmp_path / "train.bin", count=100)
    write_manifest(path, **clean_fields(tokens=101))
    report = check_manifest(path)
    assert not report.ok
    assert "tokens" in " ".join(report.violations)


def test_shares_must_sum_to_one(tmp_path: Path) -> None:
    path = write_bin(tmp_path / "train.bin")
    write_manifest(path, **clean_fields(sources={"a": {"share": 0.4}, "b": {"share": 0.4}}))
    report = check_manifest(path)
    assert not report.ok
    assert "share" in " ".join(report.violations)


def test_sft_style_source_share_is_checked(tmp_path: Path) -> None:
    path = write_bin(tmp_path / "train.bin")
    fields = clean_fields()
    del fields["sources"]
    fields["source_share"] = {"a": 0.6, "b": 0.4}
    write_manifest(path, **fields)
    assert check_manifest(path).ok


def test_a_nonpositive_bytes_per_token_is_a_violation(tmp_path: Path) -> None:
    path = write_bin(tmp_path / "train.bin")
    write_manifest(path, **clean_fields(bytes_per_token=0.0))
    report = check_manifest(path)
    assert not report.ok
    assert "bytes_per_token" in " ".join(report.violations)


def test_a_missing_tokenizer_sha_is_a_violation(tmp_path: Path) -> None:
    path = write_bin(tmp_path / "train.bin")
    fields = clean_fields()
    del fields["tokenizer_sha"]
    write_manifest(path, **fields)
    report = check_manifest(path)
    assert not report.ok
    assert "tokenizer_sha" in " ".join(report.violations)


def test_a_missing_manifest_is_a_violation(tmp_path: Path) -> None:
    path = write_bin(tmp_path / "train.bin")
    report = check_manifest(path)
    assert not report.ok
    assert "manifest" in " ".join(report.violations)


def test_raise_on_a_clean_manifest_returns_the_report(tmp_path: Path) -> None:
    path = write_bin(tmp_path / "train.bin")
    write_manifest(path, **clean_fields())
    assert raise_on_bad_manifest(path).ok


def test_raise_on_a_bad_manifest_names_every_violation(tmp_path: Path) -> None:
    path = write_bin(tmp_path / "train.bin")
    write_manifest(path, **clean_fields(tokens=7, bytes_per_token=-1.0))
    with pytest.raises(ValueError, match="tokens") as raised:
        raise_on_bad_manifest(path)
    assert "bytes_per_token" in str(raised.value)


@pytest.mark.parametrize("name", ["train.bin", "heldout.bin"])
def test_real_100m_manifests_converge(corpus: Path, name: str) -> None:
    path = corpus / "data-100m" / name
    report = check_manifest(path)
    assert report.ok, report.violations
    assert report.tokens == report.actual_tokens


def test_real_sft_train_manifest_converges(corpus: Path) -> None:
    report = check_manifest(corpus / "data-sft" / "train.bin")
    assert report.ok, report.violations
    assert report.tokens == report.actual_tokens == 100_021_581


def test_real_sft_heldout_manifest_tokens_are_known_bad(corpus: Path) -> None:
    """Known defect: the held-out manifest copies the train split's `tokens`."""
    report = check_manifest(corpus / "data-sft" / "heldout.bin")
    assert not report.ok
    assert report.tokens == 100_021_581
    assert report.actual_tokens == 999_985
    assert "tokens" in " ".join(report.violations)

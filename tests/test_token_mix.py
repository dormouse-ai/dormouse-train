"""The token mix must realize the shares its byte manifest declares."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

TOOL = Path(__file__).resolve().parents[1] / "tools" / "build_token_mix.py"
WORDS = [f"word{index:02d}" for index in range(40)]
DOC_TOKENS = 10
#: An added token that no document contains, so it can only mark a boundary.
END = "<end>"


def word_tokenizer(path: Path) -> None:
    """A whitespace tokenizer whose vocabulary makes one word one token."""
    corpus = path.parent / "vocab.txt"
    corpus.write_text("\n".join(" ".join(WORDS) for _ in range(20)))
    tokenizer = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.WordLevelTrainer(
        vocab_size=len(WORDS) + 1, special_tokens=["<unk>"], show_progress=False
    )
    tokenizer.train([str(corpus)], trainer)
    tokenizer.save(str(path))


def word_tokenizer_with_end(path: Path) -> int:
    """The same tokenizer plus a reserved `<end>` token; returns its id."""
    corpus = path.parent / "vocab.txt"
    corpus.write_text("\n".join(" ".join(WORDS) for _ in range(20)))
    tokenizer = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.WordLevelTrainer(
        vocab_size=len(WORDS) + 2, special_tokens=["<unk>", END], show_progress=False
    )
    tokenizer.train([str(corpus)], trainer)
    tokenizer.save(str(path))
    return int(Tokenizer.from_file(str(path)).token_to_id(END))


def write_source(path: Path, documents: int, seed: int) -> None:
    """Write `documents` NUL-terminated documents of `DOC_TOKENS` words each."""
    rng = np.random.default_rng(seed)
    docs = (" ".join(rng.choice(WORDS, size=DOC_TOKENS)).encode() for _ in range(documents))
    path.write_bytes(b"".join(doc + b"\x00" for doc in docs))


def test_each_source_share_is_within_one_point(tmp_path: Path) -> None:
    """Unequal sources still land on their target shares, not on their byte sizes."""
    tokenizer = tmp_path / "tokenizer.json"
    word_tokenizer(tokenizer)
    shares = {"a": 0.5, "b": 0.3, "c": 0.2}
    #: Every source holds more than its target, and their sizes differ.
    sizes = {"a": 400, "b": 260, "c": 180}
    for name, documents in sizes.items():
        write_source(tmp_path / f"{name}.bytes", documents, seed=ord(name))
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "kind": "bytes",
                "sources": [{"name": name, "share": share} for name, share in shares.items()],
            }
        )
    )

    out = tmp_path / "out"
    subprocess.run(
        [
            sys.executable,
            str(TOOL),
            "--manifest",
            str(tmp_path / "manifest.json"),
            "--tokenizer",
            str(tokenizer),
            "--out",
            str(out),
            "--tokens",
            "3007",
            "--heldout-tokens",
            "120",
            "--chunk-bytes",
            "128",
        ],
        check=True,
        capture_output=True,
    )

    manifest = json.loads((out / "train.bin.json").read_text())
    assert manifest["tokens"] == 3007
    assert manifest["tokens"] == (out / "train.bin").stat().st_size // 2
    for name, share in shares.items():
        realized = manifest["sources"][name]["tokens"] / manifest["tokens"]
        assert abs(realized - share) <= 0.01, (name, realized, share)

    heldout = json.loads((out / "heldout.bin.json").read_text())
    assert heldout["tokens"] == (out / "heldout.bin").stat().st_size // 2
    assert heldout["tokens"] >= 120
    #: A whole number of documents: the cut never lands mid-document.
    assert heldout["tokens"] % DOC_TOKENS == 0
    assert heldout["bytes_per_token"] > 0
    assert heldout["tokenizer_sha"] == hashlib.sha256(tokenizer.read_bytes()).hexdigest()[:16]


def test_a_dry_source_is_split_in_proportion_by_the_rest(tmp_path: Path) -> None:
    """A source that runs out hands its share to the survivors by weight, not equally."""
    tokenizer = tmp_path / "tokenizer.json"
    word_tokenizer(tokenizer)
    shares = {"a": 0.5, "b": 0.3, "c": 0.2}
    sizes = {"a": 400, "b": 10, "c": 180}
    for name, documents in sizes.items():
        write_source(tmp_path / f"{name}.bytes", documents, seed=ord(name))
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "kind": "bytes",
                "sources": [{"name": name, "share": share} for name, share in shares.items()],
            }
        )
    )

    out = tmp_path / "out"
    subprocess.run(
        [
            sys.executable,
            str(TOOL),
            "--manifest",
            str(tmp_path / "manifest.json"),
            "--tokenizer",
            str(tokenizer),
            "--out",
            str(out),
            "--tokens",
            "1007",
            "--heldout-tokens",
            "120",
            "--chunk-bytes",
            "128",
        ],
        check=True,
        capture_output=True,
    )

    manifest = json.loads((out / "train.bin.json").read_text())
    counts = {name: manifest["sources"][name]["tokens"] for name in shares}
    assert counts["b"] == sizes["b"] * DOC_TOKENS
    remaining = manifest["tokens"] - counts["b"]
    assert abs(counts["a"] / remaining - 0.5 / 0.7) <= 0.01
    assert abs(counts["c"] / remaining - 0.2 / 0.7) <= 0.01


def test_eos_token_terminates_every_document(tmp_path: Path) -> None:
    """With `--eos-token` and `--no-cut`, no document is split and every one ends in it."""
    tokenizer = tmp_path / "tokenizer.json"
    eos = word_tokenizer_with_end(tokenizer)
    shares = {"a": 0.6, "b": 0.4}
    sizes = {"a": 400, "b": 300}
    for name, count in sizes.items():
        write_source(tmp_path / f"{name}.bytes", count, seed=ord(name))
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "kind": "bytes",
                "sources": [{"name": name, "share": share} for name, share in shares.items()],
            }
        )
    )

    out = tmp_path / "out"
    subprocess.run(
        [
            sys.executable,
            str(TOOL),
            "--manifest",
            str(tmp_path / "manifest.json"),
            "--tokenizer",
            str(tokenizer),
            "--out",
            str(out),
            "--tokens",
            "507",
            "--heldout-tokens",
            "120",
            "--chunk-bytes",
            "128",
            "--eos-token",
            str(eos),
            "--no-cut",
        ],
        check=True,
        capture_output=True,
    )

    for split in ("train", "heldout"):
        ids = np.fromfile(out / f"{split}.bin", dtype=np.uint16)
        manifest = json.loads((out / f"{split}.bin.json").read_text())
        assert manifest["tokens"] == ids.size == (out / f"{split}.bin").stat().st_size // 2
        assert manifest["eos_token"] == eos
        assert manifest["documents"] == sum(1 for token in ids if token == eos)
        assert manifest["eos_count"] == manifest["documents"]
        assert int(ids[-1]) == eos
        #: No empty document: two markers never touch, and the stream does not start with one.
        assert not np.any((ids[:-1] == eos) & (ids[1:] == eos))
        assert int(ids[0]) != eos
        #: Every document holds exactly DOC_TOKENS words plus its marker.
        assert (ids.size - manifest["documents"]) % DOC_TOKENS == 0

    train = json.loads((out / "train.bin.json").read_text())
    assert train["tokens"] >= 507
    assert train["bytes_per_token"] > 0


def test_eos_token_without_no_cut_is_refused(tmp_path: Path) -> None:
    """A cut final document would lose its marker, so the builder must refuse."""
    tokenizer = tmp_path / "tokenizer.json"
    eos = word_tokenizer_with_end(tokenizer)
    write_source(tmp_path / "a.bytes", 40, seed=1)
    (tmp_path / "manifest.json").write_text(
        json.dumps({"kind": "bytes", "sources": [{"name": "a", "share": 1.0}]})
    )
    result = subprocess.run(
        [
            sys.executable,
            str(TOOL),
            "--manifest",
            str(tmp_path / "manifest.json"),
            "--tokenizer",
            str(tokenizer),
            "--out",
            str(tmp_path / "out"),
            "--tokens",
            "101",
            "--heldout-tokens",
            "20",
            "--eos-token",
            str(eos),
        ],
        capture_output=True,
    )
    assert result.returncode != 0

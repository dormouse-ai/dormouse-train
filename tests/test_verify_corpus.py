"""`verify_corpus.py` must fail on every way a corpus can lie about itself."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

TOOL = Path(__file__).resolve().parents[1] / "tools" / "verify_corpus.py"
WORDS = [f"w{index}" for index in range(10)]
#: A token that never occurs in the documents, so it can only be a boundary.
END = "<end>"


def boundary_tokenizer(path: Path) -> Tokenizer:
    """A whitespace tokenizer with `END` as an added special token."""
    corpus = path.parent / "vocab.txt"
    corpus.write_text("\n".join(" ".join(WORDS) for _ in range(4)))
    tokenizer = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.train(
        [str(corpus)],
        trainers.WordLevelTrainer(
            vocab_size=len(WORDS) + 2, special_tokens=["<unk>", END], show_progress=False
        ),
    )
    tokenizer.save(str(path))
    return Tokenizer.from_file(str(path))


def write_corpus(
    tmp_path: Path,
    documents: list[list[int]],
    *,
    eos: int | None = None,
    length_mode: bool = False,
    tokens: int | None = None,
    bytes_per_token: float | None = None,
    sha: str | None = None,
) -> tuple[Path, Path, Tokenizer]:
    """Write `<bin>` and its sidecar from whole documents."""
    tokenizer = boundary_tokenizer(tmp_path / "tokenizer.json")
    ids = [token for document in documents for token in document]
    path = tmp_path / "train.bin"
    np.asarray(ids, dtype=np.uint16).tofile(path)
    decoded = tokenizer.decode(ids, skip_special_tokens=False).encode()
    manifest: dict[str, object] = {
        "kind": "pretrain",
        "dtype": "uint16",
        "tokens": len(ids) if tokens is None else tokens,
        "documents": len(documents),
        "bytes_per_token": (
            len(decoded) / len(ids) if bytes_per_token is None else bytes_per_token
        ),
        "tokenizer": str(tmp_path / "tokenizer.json"),
        "tokenizer_sha": (
            hashlib.sha256((tmp_path / "tokenizer.json").read_bytes()).hexdigest()
            if sha is None
            else sha
        ),
    }
    if eos is not None:
        manifest["eos_token"] = eos
        manifest["eos_count"] = sum(1 for token in ids if token == eos)
    if length_mode:
        manifest["document_lengths"] = [len(document) for document in documents]
    (tmp_path / "train.bin.json").write_text(json.dumps(manifest))
    return path, tmp_path / "train.bin.json", tokenizer


def run(path: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    """Run the verifier on `path` and return its result."""
    return subprocess.run(
        [sys.executable, str(TOOL), "--bin", str(path), *extra],
        capture_output=True,
        text=True,
    )


def documents(tokenizer: Tokenizer, rows: list[list[str]], eos: int) -> list[list[int]]:
    """Tokenize whole documents and terminate each with `eos`."""
    return [
        [*tokenizer.encode(" ".join(row), add_special_tokens=False).ids, eos] for row in rows
    ]


def test_a_terminated_corpus_passes(tmp_path: Path) -> None:
    tokenizer = boundary_tokenizer(tmp_path / "tokenizer.json")
    eos = tokenizer.token_to_id(END)
    assert eos is not None
    docs = documents(tokenizer, [["w0", "w1"], ["w2", "w3", "w4"]], eos)
    path, _, _ = write_corpus(tmp_path, docs, eos=eos)
    result = run(path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS" in result.stdout


def test_a_missing_final_marker_fails(tmp_path: Path) -> None:
    tokenizer = boundary_tokenizer(tmp_path / "tokenizer.json")
    eos = tokenizer.token_to_id(END)
    assert eos is not None
    docs = documents(tokenizer, [["w0", "w1"], ["w2", "w3"]], eos)
    docs[-1] = docs[-1][:-1]
    path, _, _ = write_corpus(tmp_path, docs, eos=eos)
    result = run(path)
    assert result.returncode == 1
    assert "end" in (result.stdout + result.stderr).lower()


def test_a_wrong_token_count_fails(tmp_path: Path) -> None:
    tokenizer = boundary_tokenizer(tmp_path / "tokenizer.json")
    eos = tokenizer.token_to_id(END)
    assert eos is not None
    docs = documents(tokenizer, [["w0", "w1"], ["w2", "w3"]], eos)
    path, _, _ = write_corpus(
        tmp_path, docs, eos=eos, tokens=sum(len(document) for document in docs) + 1
    )
    result = run(path)
    assert result.returncode == 1
    assert "tokens" in (result.stdout + result.stderr)


def test_a_wrong_bytes_per_token_fails(tmp_path: Path) -> None:
    tokenizer = boundary_tokenizer(tmp_path / "tokenizer.json")
    eos = tokenizer.token_to_id(END)
    assert eos is not None
    docs = documents(tokenizer, [["w0", "w1"], ["w2", "w3"]], eos)
    path, _, _ = write_corpus(tmp_path, docs, eos=eos, bytes_per_token=99.0)
    result = run(path)
    assert result.returncode == 1
    assert "bytes_per_token" in (result.stdout + result.stderr)


def test_a_wrong_tokenizer_sha_fails(tmp_path: Path) -> None:
    tokenizer = boundary_tokenizer(tmp_path / "tokenizer.json")
    eos = tokenizer.token_to_id(END)
    assert eos is not None
    docs = documents(tokenizer, [["w0", "w1"], ["w2", "w3"]], eos)
    path, _, _ = write_corpus(tmp_path, docs, eos=eos, sha="0" * 64)
    result = run(path)
    assert result.returncode == 1
    assert "sha" in (result.stdout + result.stderr).lower()


def test_a_manifest_without_a_marker_needs_one_on_the_command_line(tmp_path: Path) -> None:
    tokenizer = boundary_tokenizer(tmp_path / "tokenizer.json")
    docs = documents(tokenizer, [["w0", "w1"], ["w2", "w3"]], tokenizer.token_to_id(END))
    path, _, _ = write_corpus(tmp_path, docs)
    assert run(path).returncode == 1
    eos = tokenizer.token_to_id(END)
    assert eos is not None
    assert run(path, "--eos", str(eos)).returncode == 0


def test_document_lengths_are_checked_when_present(tmp_path: Path) -> None:
    tokenizer = boundary_tokenizer(tmp_path / "tokenizer.json")
    eos = tokenizer.token_to_id(END)
    assert eos is not None
    docs = documents(tokenizer, [["w0", "w1"], ["w2", "w3", "w4"]], eos)
    path, _, _ = write_corpus(tmp_path, docs, eos=eos, length_mode=True)
    assert run(path).returncode == 0
    #: Break a declared boundary so the document no longer ends in the marker.
    manifest_path = path.with_suffix(".bin.json")
    manifest = json.loads(manifest_path.read_text())
    manifest["document_lengths"] = [len(docs[0]) - 1, len(docs[1]) + 1]
    manifest_path.write_text(json.dumps(manifest))
    result = run(path)
    assert result.returncode == 1

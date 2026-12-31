"""The merged builder must measure each stream's own bytes per token."""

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
    path = ROOT / "tools" / "build_sft_merged.py"
    spec = importlib.util.spec_from_file_location("build_sft_merged", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _rows(prefix: str, count: int) -> list[dict[str, object]]:
    return [
        {
            "messages": [
                {"role": "user", "content": f"{prefix} question {index}?"},
                {
                    "role": "assistant",
                    "content": (
                        "A long English answer with ordinary prose, punctuation, and "
                        f"a numbered sentence {index} that keeps the bytes per token high."
                    ),
                },
            ],
            "source": "fake",
        }
        for index in range(count)
    ]


def _agent_dir(path: Path, tokenizer: Tokenizer) -> Path:
    """A two-document agent corpus whose token counts match its manifests."""
    path.mkdir()
    train_texts = [
        "<|user|>run ls<|end|><|assistant|>Running the command.\n"
        '<tool_call>{"name":"shell"}</tool_call><|end|><|user|>ok<|end|>'
        "<|assistant|>DONE<|end|>",
    ] * 2
    hold_texts = [
        "<|user|>list it<|end|><|assistant|>Running the command.\n"
        '<tool_call>{"name":"shell"}</tool_call><|end|><|assistant|>DONE<|end|>',
    ]
    train_ids = [tokenizer.encode(text).ids for text in train_texts]
    hold_ids = [tokenizer.encode(text).ids for text in hold_texts]
    np.asarray([token for doc in train_ids for token in doc], dtype=np.uint16).tofile(
        path / "train.bin"
    )
    np.asarray([token for doc in hold_ids for token in doc], dtype=np.uint16).tofile(
        path / "heldout.bin"
    )
    meta = {
        "tokenizer_sha": hashlib.sha256(TOKENIZER.read_bytes()).hexdigest(),
        "teacher": "fake",
        "heldout_tasks": 1,
        "documents_meta": [{"tokens": len(doc)} for doc in train_ids],
        "heldout_documents_meta": [{"tokens": len(doc)} for doc in hold_ids],
    }
    (path / "train.bin.json").write_text(json.dumps(meta))
    return path


def _build(
    tmp_path: Path, monkeypatch, chat_only_out: Path | None = None
) -> tuple[dict, Path, Tokenizer]:
    module = _builder()
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    agent = _agent_dir(tmp_path / "agent", tokenizer)
    splits = {"train": _rows("English", 20), "test": _rows("Held", 2)}

    def fake_load(name: str, config: str, split: str = "train", streaming: bool = True):
        return iter(splits[split])

    monkeypatch.setattr(module, "load_dataset", fake_load)
    out = tmp_path / "merged"
    meta = module.build(
        out=out,
        chat_tokens=200,
        holdout_prompts=2,
        seed=7,
        agent_dir=agent,
        chat_only_out=chat_only_out,
    )
    return meta, out, tokenizer


def test_train_manifest_measures_the_mix_not_the_agent_heldout(tmp_path: Path, monkeypatch) -> None:
    """The old builder copied the agent held-out ratio onto a 77 % chat stream."""
    meta, out, tokenizer = _build(tmp_path, monkeypatch)
    ids = np.fromfile(out / "train.bin", dtype=np.uint16)
    measured = len(tokenizer.decode(ids.tolist(), skip_special_tokens=False).encode()) / ids.size
    assert meta["bytes_per_token"] == pytest.approx(measured, abs=1e-6)
    held = np.fromfile(out / "heldout.bin", dtype=np.uint16)
    held_measured = (
        len(tokenizer.decode(held.tolist(), skip_special_tokens=False).encode()) / held.size
    )
    held_meta = json.loads((out / "heldout.bin.json").read_text())
    assert held_meta["bytes_per_token"] == pytest.approx(held_measured, abs=1e-6)


def test_each_source_carries_its_own_bytes_per_token(tmp_path: Path, monkeypatch) -> None:
    meta, _, _ = _build(tmp_path, monkeypatch)
    sources = meta["sources"]
    assert {source["name"] for source in sources} == {"smoltalk-all", "agentic-bonsai"}
    weighted = sum(source["bytes_per_token"] * source["tokens"] for source in sources) / sum(
        source["tokens"] for source in sources
    )
    assert weighted == pytest.approx(meta["bytes_per_token"], abs=1e-6)


def test_chat_only_train_manifest_measures_the_chat_stream(tmp_path: Path, monkeypatch) -> None:
    """`data-chat/train.bin.json` shipped 3.129258 for a 4.169767-byte/token stream."""
    chat = tmp_path / "chat"
    _build(tmp_path, monkeypatch, chat_only_out=chat)
    ids = np.fromfile(chat / "train.bin", dtype=np.uint16)
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    measured = len(tokenizer.decode(ids.tolist(), skip_special_tokens=False).encode()) / ids.size
    meta = json.loads((chat / "train.bin.json").read_text())
    assert meta["bytes_per_token"] == pytest.approx(measured, abs=1e-6)
    held = json.loads((chat / "heldout.bin.json").read_text())
    held_ids = np.fromfile(chat / "heldout.bin", dtype=np.uint16)
    held_measured = (
        len(tokenizer.decode(held_ids.tolist(), skip_special_tokens=False).encode()) / held_ids.size
    )
    assert held["bytes_per_token"] == pytest.approx(held_measured, abs=1e-6)

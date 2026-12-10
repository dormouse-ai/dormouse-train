"""Build the merged chat + agent SFT corpus.

One stream, two capabilities: permissive chat so the model answers instead of continuing
web text, and our resolved agent trajectories so it speaks the tool protocol. Chat is
~65 % of the tokens, agent ~35 %. Every document is rendered or re-read as `render_chat`
turns; nothing is retokenised with a foreign vocabulary.

The 50 chat prompts come from the SmolTalk test split and are written to
`chat_heldout.jsonl`, never to `train.bin`. The 50 agent held-out tasks are the existing
`data-agentic/heldout.bin`, copied unchanged.

    .venv/bin/python tools/build_sft_merged.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app" / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from sft_encode import encode_chat as _encode  # noqa: E402

from dormouse_train.data.sft import assistant_mask, render_chat  # noqa: E402

#: The training tree's tokenizer is the base 32k vocabulary every checkpoint can index.
#: `app/tokenizer32k.json` adds five ids above 32768, which the 138M base cannot embed.
#: `tokenizer32k_special.json` is the same base vocabulary plus five ids above 32768.
#: The correction head can emit those ids, so the end marker is one decision instead of
#: five; a marker of five ordinary tokens is the product of five probabilities, which is
#: how the first chat attempt reached zero stops at a loss of one point nine.
TOKENIZER = ROOT / "tokenizer32k_special.json"
MAX_DOC_TOKENS = 8192
ROLES = {"system", "user", "assistant"}
ROLE_ALIAS = {"system": "system", "user": "user", "assistant": "assistant", "gpt": "assistant"}
RESERVED = ("<|system|>", "<|user|>", "<|assistant|>", "<|end|>", "<|think|>", "<|/think|>")


def _clean(text: str) -> str:
    """No document may smuggle a role marker into the stream."""
    for marker in RESERVED:
        text = text.replace(marker, marker.replace("<|", "< |").replace("|>", "| >"))
    return text


def _chat_doc(row: dict[str, Any]) -> tuple[list[dict[str, str]], str] | None:
    """Return (turns, first user prompt) for one SmolTalk row, or None."""
    turns: list[dict[str, str]] = []
    for message in row.get("messages") or []:
        role = ROLE_ALIAS.get(str(message.get("role", "")).strip().lower())
        content = message.get("content")
        if role not in ROLES or not isinstance(content, str) or not content.strip():
            return None
        turns.append({"role": role, "content": _clean(content)})
    if not turns or not any(turn["role"] == "assistant" for turn in turns):
        return None
    prompt = next((turn["content"] for turn in turns if turn["role"] == "user"), "")
    if not prompt:
        return None
    return turns, prompt


def _render(turns: list[dict[str, str]]) -> str:
    return render_chat(turns)


def _agent_docs(meta: dict[str, Any], blob: np.ndarray) -> list[np.ndarray]:
    """Split the agent bin at the document lengths recorded by its manifest."""
    lengths = [int(entry["tokens"]) for entry in meta["documents_meta"]]
    if sum(lengths) != blob.size:
        raise SystemExit(f"agent manifest lengths sum to {sum(lengths)}, bin holds {blob.size}")
    docs, start = [], 0
    for length in lengths:
        docs.append(blob[start : start + length])
        start += length
    return docs


def _stream_bytes(tokenizer: Tokenizer, docs: list[np.ndarray]) -> int:
    """The UTF-8 bytes `docs` decode back to, measured on the stream itself.

    A mix needs its own denominator: chat is ~4.17 bytes/token and agent trajectories
    ~2.91, so one source's ratio cannot describe the other half.
    """
    return sum(
        len(tokenizer.decode(doc.tolist(), skip_special_tokens=False).encode()) for doc in docs
    )


def _chat_heldout(count: int, tokenizer: Tokenizer) -> list[dict[str, Any]]:
    """Take `count` single-turn rows from the official test split."""
    held: list[dict[str, Any]] = []
    seen: set[str] = set()
    split = load_dataset("HuggingFaceTB/smoltalk", "all", split="test", streaming=True)
    for row in split:
        parsed = _chat_doc(row)
        if parsed is None:
            continue
        turns, prompt = parsed
        if len(turns) != 2 or turns[0]["role"] != "user" or turns[1]["role"] != "assistant":
            continue
        if prompt in seen:
            continue
        seen.add(prompt)
        held.append(
            {
                "messages": turns,
                "source": row.get("source", "smoltalk"),
                "tokens": len(_encode(tokenizer, _render(turns))),
            }
        )
        if len(held) >= count:
            return held
    raise SystemExit(f"test split produced only {len(held)} clean single-turn prompts")


def build(
    out: Path,
    chat_tokens: int,
    holdout_prompts: int,
    seed: int,
    agent_dir: Path,
    chat_only_out: Path | None,
) -> dict[str, Any]:
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    assistant_ids = tokenizer.encode("<|assistant|>", add_special_tokens=False).ids
    end_ids = tokenizer.encode("<|end|>", add_special_tokens=False).ids
    token_sha = hashlib.sha256(TOKENIZER.read_bytes()).hexdigest()

    agent_meta = json.loads((agent_dir / "train.bin.json").read_text())
    agent_blob = np.frombuffer((agent_dir / "train.bin").read_bytes(), dtype=np.uint16)
    agent_docs = _agent_docs(agent_meta, agent_blob)
    if agent_meta["tokenizer_sha"] != token_sha:
        raise SystemExit("agent bin was built with another tokenizer")

    heldout = _chat_heldout(holdout_prompts, tokenizer)
    prompts = {json.dumps(row["messages"][0]["content"]) for row in heldout}
    if chat_only_out is not None:
        chat_only_out.mkdir(parents=True, exist_ok=True)
        (chat_only_out / "chat_heldout.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in heldout)
        )

    chat_docs: list[np.ndarray] = []
    chat_tokens_seen = 0
    skipped = {"refused": 0, "overlong": 0, "duplicate": 0, "heldout": 0, "empty": 0}
    seen: set[str] = set()
    stream = load_dataset("HuggingFaceTB/smoltalk", "all", split="train", streaming=True)
    for row in stream:
        if chat_tokens_seen >= chat_tokens:
            break
        parsed = _chat_doc(row)
        if parsed is None:
            skipped["refused"] += 1
            continue
        turns, prompt = parsed
        if json.dumps(prompt) in prompts:
            skipped["heldout"] += 1
            continue
        text = _render(turns)
        digest = hashlib.sha256(text.encode()).hexdigest()
        if digest in seen:
            skipped["duplicate"] += 1
            continue
        ids = _encode(tokenizer, text)
        if not ids:
            skipped["empty"] += 1
            continue
        if len(ids) > MAX_DOC_TOKENS:
            skipped["overlong"] += 1
            continue
        seen.add(digest)
        array = np.asarray(ids, dtype=np.uint16)
        chat_docs.append(array)
        chat_tokens_seen += array.size

    if chat_only_out is not None:
        chat_order = np.random.default_rng(seed + 1).permutation(len(chat_docs))
        chat_lengths = [int(chat_docs[int(index)].size) for index in chat_order]
        chat_train = np.concatenate([chat_docs[int(index)] for index in chat_order])
        chat_mask = assistant_mask(chat_train, assistant_ids=assistant_ids, end_ids=end_ids)
        heldout_docs = [
            np.asarray(_encode(tokenizer, _render(row["messages"])), dtype=np.uint16)
            for row in heldout
        ]
        chat_heldout = np.concatenate(heldout_docs) if heldout_docs else np.empty(0, np.uint16)
        chat_heldout_mask = assistant_mask(
            chat_heldout, assistant_ids=assistant_ids, end_ids=end_ids
        )
        chat_heldout_lengths = [int(doc.size) for doc in heldout_docs]
        chat_bytes = _stream_bytes(tokenizer, chat_docs)
        chat_tokens_final = int(sum(doc.size for doc in chat_docs))
        chat_train_bpt = chat_bytes / max(1, chat_tokens_final)
        chat_heldout_bytes = sum(len(_render(row["messages"]).encode()) for row in heldout)
        chat_heldout_bpt = chat_heldout_bytes / max(1, int(chat_heldout.size))
        (chat_only_out / "train.bin").write_bytes(chat_train.tobytes())
        (chat_only_out / "heldout.bin").write_bytes(chat_heldout.tobytes())
        (chat_only_out / "train.bin.json").write_text(
            json.dumps(
                {
                    "kind": "chat-sft",
                    "format": "render_chat turns, uint16",
                    "dtype": "uint16",
                    "tokens": int(chat_train.size),
                    "supervised_tokens": int(chat_mask.sum()),
                    "supervised_fraction": round(float(chat_mask.sum()) / chat_train.size, 4),
                    "documents": len(chat_docs),
                    "document_lengths": chat_lengths,
                    "heldout_tokens": int(chat_heldout.size),
                    "heldout_supervised_tokens": int(chat_heldout_mask.sum()),
                    "heldout_documents": len(heldout_docs),
                    "heldout_document_lengths": chat_heldout_lengths,
                    "bytes_per_token": round(chat_train_bpt, 6),
                    "sources": [
                        {
                            "name": "smoltalk-all",
                            "license": "apache-2.0",
                            "tokens": int(chat_train.size),
                            "documents": len(chat_docs),
                            "bytes_per_token": round(chat_train_bpt, 6),
                            "distillation": True,
                            "teacher": "OpenHermes/GPT-4 style synthetic replies in SmolTalk",
                        }
                    ],
                    "chat_heldout_prompts": len(heldout),
                    "tokenizer": str(TOKENIZER),
                    "tokenizer_sha": token_sha,
                    "seed": seed,
                    "skipped": skipped,
                },
                indent=1,
            )
        )
        (chat_only_out / "heldout.bin.json").write_text(
            json.dumps(
                {
                    "kind": "chat-sft-heldout",
                    "format": "render_chat turns, uint16",
                    "dtype": "uint16",
                    "tokens": int(chat_heldout.size),
                    "supervised_tokens": int(chat_heldout_mask.sum()),
                    "supervised_fraction": round(
                        float(chat_heldout_mask.sum()) / max(1, int(chat_heldout.size)), 4
                    ),
                    "documents": len(heldout_docs),
                    "document_lengths": chat_heldout_lengths,
                    "chat_heldout_prompts": len(heldout),
                    "bytes_per_token": round(chat_heldout_bpt, 6),
                    "sources": [
                        {
                            "name": "smoltalk-all",
                            "license": "apache-2.0",
                            "tokens": int(chat_heldout.size),
                            "documents": len(heldout_docs),
                            "bytes_per_token": round(chat_heldout_bpt, 6),
                            "distillation": True,
                            "teacher": "OpenHermes/GPT-4 style synthetic replies in SmolTalk",
                        }
                    ],
                    "tokenizer": str(TOKENIZER),
                    "tokenizer_sha": token_sha,
                    "seed": seed,
                },
                indent=1,
            )
        )

    docs = chat_docs + agent_docs
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(docs))
    docs = [docs[index] for index in order]
    train = np.concatenate(docs)
    mask = assistant_mask(train, assistant_ids=assistant_ids, end_ids=end_ids)
    doc_lengths = [int(doc.size) for doc in docs]

    chat_tokens_final = int(sum(doc.size for doc in chat_docs))
    agent_tokens = int(sum(doc.size for doc in agent_docs))
    chat_bytes = _stream_bytes(tokenizer, chat_docs)
    agent_bytes = _stream_bytes(tokenizer, agent_docs)
    total = int(train.size)
    supervised = int(mask.sum())
    if chat_tokens_final == 0 or agent_tokens == 0:
        raise SystemExit("one half of the mix is empty")
    #: The stream's own measurement, weighted by the two halves. The previous value was
    #: the agent held-out split's ratio (2.821304) stamped on a 77 % chat mix whose real
    #: ratio is 3.881055: a 37.6 % error in every BPB that divides by it.
    train_bpt = (chat_bytes + agent_bytes) / max(1, total)

    out.mkdir(parents=True, exist_ok=True)
    (out / "train.bin").write_bytes(train.tobytes())
    (out / "heldout.bin").write_bytes((agent_dir / "heldout.bin").read_bytes())
    agent_heldout_blob = np.frombuffer((agent_dir / "heldout.bin").read_bytes(), dtype=np.uint16)
    heldout_entries = agent_meta.get("heldout_documents_meta")
    if not heldout_entries:
        raise SystemExit("agent manifest has no heldout_documents_meta")
    agent_heldout_lengths = [int(entry["tokens"]) for entry in heldout_entries]
    if sum(agent_heldout_lengths) != agent_heldout_blob.size:
        raise SystemExit(
            f"agent heldout lengths sum to {sum(agent_heldout_lengths)}, "
            f"bin holds {agent_heldout_blob.size}"
        )
    agent_heldout_mask = assistant_mask(
        agent_heldout_blob, assistant_ids=assistant_ids, end_ids=end_ids
    )
    agent_heldout_supervised = int(agent_heldout_mask.sum())
    agent_heldout_bytes = len(
        tokenizer.decode(agent_heldout_blob.tolist(), skip_special_tokens=False).encode()
    )
    (out / "chat_heldout.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in heldout)
    )
    meta = {
        "kind": "merged-sft",
        "format": "render_chat turns, uint16",
        "dtype": "uint16",
        "tokens": total,
        "supervised_tokens": supervised,
        "supervised_fraction": round(supervised / total, 4),
        "documents": len(docs),
        "document_lengths": doc_lengths,
        "chat_tokens": chat_tokens_final,
        "chat_fraction": round(chat_tokens_final / total, 4),
        "agent_tokens": agent_tokens,
        "agent_fraction": round(agent_tokens / total, 4),
        "chat_documents": len(chat_docs),
        "agent_documents": len(agent_docs),
        "chat_heldout_prompts": len(heldout),
        "agent_heldout_tokens": int((agent_dir / "heldout.bin").stat().st_size // 2),
        "bytes_per_token": round(train_bpt, 6),
        "agent_heldout_tasks": agent_meta["heldout_tasks"],
        "agent_heldout_supervised_tokens": agent_heldout_supervised,
        "sources": [
            {
                "name": "smoltalk-all",
                "license": "apache-2.0",
                "tokens": chat_tokens_final,
                "documents": len(chat_docs),
                "bytes_per_token": round(chat_bytes / max(1, chat_tokens_final), 6),
                "distillation": True,
                "teacher": "OpenHermes/GPT-4 style synthetic replies in SmolTalk",
            },
            {
                "name": "agentic-bonsai",
                "license": "internal",
                "tokens": agent_tokens,
                "documents": len(agent_docs),
                "bytes_per_token": round(agent_bytes / max(1, agent_tokens), 6),
                "distillation": True,
                "teacher": agent_meta.get("teacher"),
            },
        ],
        "tokenizer": str(TOKENIZER),
        "tokenizer_sha": token_sha,
        "seed": seed,
        "skipped": skipped,
        "agent_bin": str(agent_dir / "train.bin"),
    }
    (out / "train.bin.json").write_text(json.dumps(meta, indent=1))
    (out / "heldout.bin.json").write_text(
        json.dumps(
            {
                "kind": "merged-sft-heldout-agent",
                "format": "render_chat turns, uint16",
                "dtype": "uint16",
                "tokens": int(agent_heldout_blob.size),
                "supervised_tokens": agent_heldout_supervised,
                "supervised_fraction": round(
                    agent_heldout_supervised / max(1, int(agent_heldout_blob.size)), 4
                ),
                "documents": len(agent_heldout_lengths),
                "document_lengths": agent_heldout_lengths,
                "bytes_per_token": round(
                    agent_heldout_bytes / max(1, int(agent_heldout_blob.size)), 6
                ),
                "agent_heldout_tasks": agent_meta["heldout_tasks"],
                "sources": [
                    {
                        "name": "agentic-bonsai",
                        "license": "internal",
                        "tokens": int(agent_heldout_blob.size),
                        "documents": len(agent_heldout_lengths),
                        "distillation": True,
                        "teacher": agent_meta.get("teacher"),
                    }
                ],
                "tokenizer": str(TOKENIZER),
                "tokenizer_sha": token_sha,
                "seed": seed,
                "agent_bin": str(agent_dir / "train.bin"),
            },
            indent=1,
        )
    )
    for label, count, supervised_count in (
        ("train", total, supervised),
        ("heldout", int(agent_heldout_blob.size), agent_heldout_supervised),
    ):
        if supervised_count > count:
            raise SystemExit(f"{label}: {supervised_count} supervised > {count} tokens")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data-merged")
    parser.add_argument("--chat-tokens", type=int, default=480_000)
    parser.add_argument("--holdout-prompts", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--agent", type=Path, default=ROOT / "data-agentic-clean")
    parser.add_argument("--chat-only-out", type=Path, default=ROOT / "data-chat")
    args = parser.parse_args()
    meta = build(
        args.out,
        args.chat_tokens,
        args.holdout_prompts,
        args.seed,
        args.agent,
        args.chat_only_out,
    )
    print(json.dumps({k: v for k, v in meta.items() if k != "sources"}, indent=1))
    print("sources:", json.dumps(meta["sources"]))


if __name__ == "__main__":
    main()

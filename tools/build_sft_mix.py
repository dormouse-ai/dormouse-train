"""Build the SFT stream: chat, Russian instructions, math and code reasoning.

The 100M pretrain mix teaches language; this one teaches the turn format and the
instruction/reasoning behaviour. Every document is rendered through `format_turn`,
so the role ids, the `<|think|>` block and the `<end>` stop are the ones the
tokenizer and the SFT loader expect. Sources are streamed through `datasets`
and tokenised as they arrive, so no parquet is kept.

Shares: chat 60 % (smoltalk2 40 + tulu-3 20), Russian 20 % (saiga_scored),
reasoning 20 % (OpenMathReasoning 10 + Jackrong code distill 10).

The heldout slice is every 50th accepted document, so it spans each source.
The train documents are permuted directly with `--seed`.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1].parent / "app" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dormouse.data.tokenizer import format_turn, sha_file
from sft_encode import encode_chat as _encode

from dormouse_train.data.sft import assistant_mask

ROOT = Path(__file__).resolve().parents[1]
#: The base 32k vocabulary every checkpoint can index. The app copy adds ids above
#: 32768, which the model's 32768-row embedding cannot read.
TOKENIZER = ROOT / "tokenizer32k.json"
MAX_DOC_TOKENS = 16_384


def encode_document(tokenizer: Tokenizer, text: str) -> list[int]:
    """Encode one document with the shared marker-preserving encoder.

    Raw `tokenizer.encode` fuses `><` and ` <` at role boundaries, so the loader's
    marker scan misses a turn or supervises the following tool result. Every SFT
    builder must go through `tools/sft_encode.py`.
    """
    return _encode(tokenizer, text)


HELDOUT_EVERY = 50
#: Each source holds out this share of its own token budget, with a floor so a small
#: source still gets a measurable slice. Distributing the global heldout in source order
#: starves whatever comes last, which is how russian/math/code reached zero heldout.
HELDOUT_FRACTION = 0.01
HELDOUT_MIN = 20_000

ROLES = {"system", "user", "assistant"}
#: Hub role spellings that mean the same turn. `saiga_scored` writes the assistant as
#: `bot`; without this alias every one of its rows is refused by `_render`.
MESSAGE_ROLES = {
    "system": "system",
    "user": "user",
    "assistant": "assistant",
    "bot": "assistant",
    "gpt": "assistant",
}
SHAREGPT = {
    "system": "system",
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
}


@dataclass(frozen=True)
class Stream:
    """One Hub stream that feeds a source."""

    dataset: str
    config: str
    split: str


@dataclass(frozen=True)
class Source:
    """One share of the mix, with the streams that can serve it."""

    name: str
    share: float
    group: str
    license: str
    streams: tuple[Stream, ...]
    kind: str = "messages"


SOURCES = (
    Source(
        "frontier",
        0.30,
        "chat",
        "see-card",
        (
            Stream(
                "Manusagents/GPT-5.5-Gemini-3.1-Pro-Grok-4-Claude-Fable-5-Mythos-5-"
                "Qwen-3.7-Max-and-more-Distillation-Dataset",
                "default",
                "train",
            ),
        ),
        kind="frontier",
    ),
    Source(
        "smoltalk",
        0.25,
        "chat",
        "apache-2.0",
        (
            Stream("HuggingFaceTB/smoltalk2", "SFT", "OpenHermes_2.5_no_think"),
            Stream("HuggingFaceTB/smoltalk2", "SFT", "smoltalk_smollm3_smol_magpie_ultra_no_think"),
            Stream("HuggingFaceTB/smoltalk2", "SFT", "smoltalk_multilingual8_Qwen3_32B_think"),
        ),
    ),
    Source(
        "tulu",
        0.15,
        "chat",
        "odc-by",
        (Stream("allenai/tulu-3-sft-mixture", "default", "train"),),
    ),
    Source(
        "russian",
        0.15,
        "russian",
        "see-card",
        (Stream("IlyaGusev/saiga_scored", "default", "train"),),
    ),
    Source(
        "math",
        0.08,
        "reasoning",
        "cc-by-4.0",
        (Stream("nvidia/OpenMathReasoning", "default", "cot"),),
        kind="openmath",
    ),
    Source(
        "code",
        0.07,
        "reasoning",
        "see-card",
        (
            Stream(
                "Jackrong/DeepSeek-V4.1-Flash-Nemotron-Competitive-Coding-Distill",
                "default",
                "train",
            ),
        ),
        kind="sharegpt",
    ),
)


def _messages(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the row's messages, decoding a JSON string if that is what it carries."""
    raw = row.get("messages")
    if isinstance(raw, str):
        raw = json.loads(raw)
    return [m for m in (raw or []) if isinstance(m, dict)]


def _sharegpt(row: dict[str, Any]) -> list[dict[str, str]]:
    """Return ShareGPT turns as `{role, content}`, or an empty list."""
    raw = row.get("conversations")
    if isinstance(raw, str):
        raw = json.loads(raw)
    if raw:
        turns = []
        for item in raw:
            role = SHAREGPT.get(str(item.get("from", "")).strip().lower())
            content = item.get("value")
            if role and isinstance(content, str) and content.strip():
                turns.append({"role": role, "content": content})
        return turns
    problem = row.get("input")
    answer = row.get("output")
    if isinstance(problem, str) and isinstance(answer, str) and problem.strip() and answer.strip():
        return [
            {"role": "user", "content": problem},
            {"role": "assistant", "content": answer},
        ]
    return []


def _render(row: dict[str, Any], kind: str) -> str | None:
    """Render one row as turns through `format_turn`; None means skip."""
    if kind == "frontier":
        instruction = row.get("instruction")
        answer = row.get("response")
        if isinstance(instruction, str):
            #: The column mixes JSON and Python-repr dicts; both mean the same messages.
            try:
                instruction = json.loads(instruction)
            except ValueError:
                try:
                    instruction = ast.literal_eval(instruction)
                except (ValueError, SyntaxError):
                    return None
        if not isinstance(instruction, dict) or not isinstance(answer, str):
            return None
        turns = [
            {
                "role": MESSAGE_ROLES.get(str(m.get("role", "")).strip().lower()),
                "content": m.get("content"),
            }
            for m in instruction.get("messages", [])
        ]
        turns.append({"role": "assistant", "content": answer})
        if not turns:
            return None
        parts: list[str] = []
        for turn in turns:
            role, text = turn.get("role"), turn.get("content")
            if role not in ROLES or not isinstance(text, str) or not text.strip():
                return None
            try:
                parts.append(format_turn(role, text))
            except Exception:
                return None
        return "".join(parts)
    if kind == "openmath":
        problem = row.get("problem")
        solution = row.get("generated_solution")
        if not (isinstance(problem, str) and isinstance(solution, str)):
            return None
        if not problem.strip() or not solution.strip():
            return None
        return format_turn("user", problem) + format_turn("assistant", solution)
    if kind == "sharegpt":
        turns = _sharegpt(row)
    else:
        turns = [
            {
                "role": MESSAGE_ROLES.get(str(m.get("role", "")).strip().lower()),
                "content": m.get("content"),
            }
            for m in _messages(row)
        ]
    if not turns:
        return None
    parts: list[str] = []
    for turn in turns:
        role = turn.get("role")
        text = turn.get("content")
        if role not in ROLES or not isinstance(text, str) or not text.strip():
            return None
        try:
            parts.append(format_turn(role, text))
        except Exception:
            return None
    return "".join(parts)


def check_heldout(hold_tokens: dict[str, int]) -> None:
    """Refuse a build where any source held out nothing.

    A zero slice is not visible in the loss: the source is simply absent from the only
    held-out number that would have judged it.
    """
    empty = [name for name, count in hold_tokens.items() if count == 0]
    if empty:
        raise SystemExit(
            f"no heldout tokens for {', '.join(empty)}; every source must hold out a slice"
        )


def heldout_quotas(budgets: dict[str, int], heldout: int) -> dict[str, int]:
    """Return each source's heldout token quota, proportional to its own budget.

    A source's quota is `HELDOUT_FRACTION` of the tokens it may stream, never below
    `HELDOUT_MIN`. When the quotas together exceed the global `heldout`, they are scaled
    down by the same factor so the proportions hold and no source is left at zero.
    """
    raw = {
        name: max(HELDOUT_MIN, round(budget * HELDOUT_FRACTION)) for name, budget in budgets.items()
    }
    total = sum(raw.values())
    if total > heldout:
        scale = heldout / total
        raw = {name: max(1, int(value * scale)) for name, value in raw.items()}
    return raw


def build(tokens: int, out: Path, heldout: int, seed: int, sample: int | None) -> None:
    """Stream, render, tokenize and write the two bins with their manifests."""
    target = tokens if sample is None else min(tokens, sample)
    tok = Tokenizer.from_file(str(TOKENIZER))
    rng = random.Random(seed)
    cache = out / ".hf-cache"
    seen: set[str] = set()

    train: list[tuple[np.ndarray, str, str]] = []
    hold: list[tuple[np.ndarray, str, str]] = []
    source_tokens: dict[str, int] = {s.name: 0 for s in SOURCES}
    hold_tokens: dict[str, int] = {s.name: 0 for s in SOURCES}
    source_docs: dict[str, int] = {s.name: 0 for s in SOURCES}
    quotas = heldout_quotas({s.name: round(target * s.share) for s in SOURCES}, heldout)
    skipped = {"overlong": 0, "duplicate": 0, "bad": 0, "refused": 0}
    served: dict[str, list[str]] = {s.name: [] for s in SOURCES}
    bytes_total = 0
    hold_bytes = 0
    accepted = 0

    for source in SOURCES:
        budget = round(target * source.share)
        used = 0
        for hub in source.streams:
            if used >= budget:
                break
            served[source.name].append(f"{hub.dataset}/{hub.config}/{hub.split}")
            ds = load_dataset(
                hub.dataset, hub.config, split=hub.split, streaming=True, cache_dir=str(cache)
            )
            for row in ds:
                if used >= budget:
                    break
                if source.name == "russian" and row.get("is_bad_by_regex") is True:
                    skipped["bad"] += 1
                    continue
                try:
                    doc = _render(row, source.kind)
                except Exception:
                    #: One malformed row must not end a 10M-row stream early; the
                    #: frontier aggregate mixes several schemas under one column.
                    skipped["refused"] += 1
                    continue
                if doc is None:
                    skipped["refused"] += 1
                    continue
                digest = hashlib.sha256(doc.encode()).hexdigest()
                if digest in seen:
                    skipped["duplicate"] += 1
                    continue
                ids = encode_document(tok, doc)
                if len(ids) > MAX_DOC_TOKENS:
                    skipped["overlong"] += 1
                    continue
                if not ids:
                    skipped["bad"] += 1
                    continue
                seen.add(digest)
                array = np.asarray(ids, dtype=np.uint16)
                accepted += 1
                source_docs[source.name] += 1
                #: Held out per SOURCE, not by a global counter: a global modulus never
                #: lands on a multiple inside a small source (math got zero heldout).
                #: The first document of a source is always held out, so a small source
                #: (math: 30 docs) still has a held-out slice; the rest fall on the
                #: per-source modulus.
                first_of_source = source_docs[source.name] == 1
                keep_holdout = (
                    first_of_source or source_docs[source.name] % HELDOUT_EVERY == 0
                ) and hold_tokens[source.name] + len(ids) <= quotas[source.name]
                if keep_holdout:
                    hold.append((array, source.name, digest))
                    hold_tokens[source.name] += len(ids)
                    hold_bytes += len(doc.encode())
                else:
                    train.append((array, source.name, digest))
                    used += len(ids)
                    source_tokens[source.name] += len(ids)
                bytes_total += len(doc.encode())
        print(
            f"{source.name:10s} {source_tokens[source.name]:,} train + "
            f"{hold_tokens[source.name]:,} heldout tokens "
            f"(quota {quotas[source.name]:,}), {source_docs[source.name]:,} docs",
            flush=True,
        )

    empty = [name for name, count in hold_tokens.items() if count == 0]
    if empty:
        raise SystemExit(
            f"no heldout tokens for {', '.join(empty)}; every source must hold out a slice"
        )
    print(f"{'source':10s} {'train':>14s} {'heldout':>12s} {'quota':>10s}")
    for source in SOURCES:
        print(
            f"{source.name:10s} {source_tokens[source.name]:>14,} "
            f"{hold_tokens[source.name]:>12,} {quotas[source.name]:>10,}"
        )

    if not train:
        raise SystemExit("no documents; check the streams and the tokenizer")
    rng.shuffle(train)
    rng.shuffle(hold)

    train_ids = np.concatenate([a for a, _, _ in train])
    hold_ids = np.concatenate([a for a, _, _ in hold]) if hold else np.zeros(0, dtype=np.uint16)
    assistant_ids = tok.encode("<|assistant|>", add_special_tokens=False).ids
    end_ids = tok.encode("<|end|>", add_special_tokens=False).ids
    train_mask = assistant_mask(train_ids, assistant_ids=assistant_ids, end_ids=end_ids)
    hold_mask = assistant_mask(hold_ids, assistant_ids=assistant_ids, end_ids=end_ids)
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.bin").write_bytes(train_ids.tobytes())
    (out / "heldout.bin").write_bytes(hold_ids.tobytes())
    train_hashes = out / "train.bin.docs.json"
    hold_hashes = out / "heldout.bin.docs.json"
    train_hashes.write_text(json.dumps([d for _, _, d in train]))
    hold_hashes.write_text(json.dumps([d for _, _, d in hold]))
    token_sha = sha_file(TOKENIZER)
    meta = {
        "kind": "sft",
        "dtype": "uint16",
        "tokens": int(train_ids.size),
        "supervised_tokens": int(train_mask.sum()),
        "supervised_fraction": round(float(train_mask.sum()) / max(1, int(train_ids.size)), 4),
        "heldout_tokens": int(hold_ids.size),
        "documents": len(train),
        "heldout_documents": len(hold),
        "tokenizer_sha": token_sha,
        "requested_tokens": target,
        "seed": seed,
        "source_tokens": source_tokens,
        "source_heldout_tokens": hold_tokens,
        "source_documents": source_docs,
        "source_share": {s.name: s.share for s in SOURCES},
        "source_group": {s.name: s.group for s in SOURCES},
        "source_license": {s.name: s.license for s in SOURCES},
        "served_by": served,
        "skipped": skipped,
        "bytes_per_token": bytes_total / max(1, int(train_ids.size) + int(hold_ids.size)),
    }
    (out / "train.bin.json").write_text(
        json.dumps(
            {
                **meta,
                "sha256": hashlib.sha256((out / "train.bin").read_bytes()).hexdigest(),
                "doc_hashes_sha": hashlib.sha256(train_hashes.read_bytes()).hexdigest(),
            },
            indent=1,
        )
    )
    #: The held-out manifest describes the held-out file, not the training one: sharing
    #: `meta` verbatim claimed 100M tokens for a 1M-token file.
    heldout_meta = {
        **meta,
        "tokens": int(hold_ids.size),
        "supervised_tokens": int(hold_mask.sum()),
        "supervised_fraction": round(float(hold_mask.sum()) / max(1, int(hold_ids.size)), 4),
        "documents": len(hold),
        "bytes_per_token": hold_bytes / max(1, int(hold_ids.size)),
    }
    (out / "heldout.bin.json").write_text(
        json.dumps(
            {
                **heldout_meta,
                "sha256": hashlib.sha256((out / "heldout.bin").read_bytes()).hexdigest(),
                "doc_hashes_sha": hashlib.sha256(hold_hashes.read_bytes()).hexdigest(),
            },
            indent=1,
        )
    )
    print(f"train.bin {train_ids.size:,} tokens, {len(train):,} docs")
    print(f"heldout.bin {hold_ids.size:,} tokens, {len(hold):,} docs")
    print(f"skipped {skipped}")


def main() -> None:
    """Parse the CLI and build the sample or the full SFT stream."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=100_000_000)
    parser.add_argument("--out", type=Path, default=ROOT / "data-sft")
    parser.add_argument("--sample", type=int, default=None)
    parser.add_argument("--heldout", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    out = args.out if args.out.is_absolute() else Path.cwd() / args.out
    cache = out / ".hf-cache"
    try:
        build(args.tokens, out, args.heldout, args.seed, args.sample)
    finally:
        shutil.rmtree(cache, ignore_errors=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()

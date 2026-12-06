"""Build the 200M-token verified-task corpus.

    python tools/verified/build.py --out /mnt/.../verified

The held-out split is generated first from a disjoint seed range. Every train document is
then checked against the held-out prompt set and rejected on a hit, so the seed split is
backed by an exact instance check. All four families receive the same token budget; the
scheduler always serves the family furthest behind, so interleaving happens at document
granularity while the byte shares stay at 25% each.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import deque
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from .audit import (
    answer_diversity,
    copy_report,
    overlap_report,
    shape_marginal,
    verdict_shortcut,
)
from .tasks import KINDS, Task, make_task
from .verify import verify

EOS = 0
SPLIT_BIT = 1 << 62
KIND_SHIFT = 58
KIND_INDEX = {kind: index for index, kind in enumerate(KINDS)}
DEFAULT_TOKENIZER = Path("../app/data-prep-2h/tokenizer32k.json")
DEFAULT_OUT = Path("/mnt/e43497ab-0ff2-45b4-b45f-28de3339a53e/verified")


class TaskStream:
    """A deterministic stream of verified tasks for one family and split."""

    def __init__(
        self,
        kind: str,
        tokenizer: Tokenizer,
        split: int,
        batch: int,
        forbidden: set[str] | None = None,
        unique: bool = False,
    ) -> None:
        self.kind = kind
        self.tokenizer = tokenizer
        self.split = split
        self.batch = batch
        self.forbidden = forbidden
        self.unique = unique
        self.seen: set[str] = set()
        self.counter = 0
        self.generated = 0
        self.rejected = 0
        self.duplicates = 0
        self.seed_min: int | None = None
        self.seed_max: int | None = None
        self.queue: deque[tuple[Task, str, np.ndarray]] = deque()

    def _fill(self) -> None:
        tasks: list[Task] = []
        while len(tasks) < self.batch:
            seed = (self.split << 62) | (KIND_INDEX[self.kind] << KIND_SHIFT) | self.counter
            self.counter += 1
            task = make_task(self.kind, seed)
            verify(task)
            self.generated += 1
            if self.seed_min is None:
                self.seed_min = seed
            self.seed_max = seed
            if self.forbidden is not None and task.prompt in self.forbidden:
                self.rejected += 1
                continue
            if self.unique:
                if task.prompt in self.seen:
                    self.duplicates += 1
                    continue
                self.seen.add(task.prompt)
            tasks.append(task)
        texts = [task.text for task in tasks]
        encodings = self.tokenizer.encode_batch(texts, add_special_tokens=False)
        for task, text, encoding in zip(tasks, texts, encodings, strict=True):
            ids = np.asarray(encoding.ids, dtype=np.uint16)
            if ids.size == 0:
                raise SystemExit(f"tokenizer produced an empty document for {task.kind}")
            self.queue.append((task, text, ids))

    def next(self) -> tuple[Task, str, np.ndarray]:
        if not self.queue:
            self._fill()
        return self.queue.popleft()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_split(
    tokenizer: Tokenizer,
    target: int,
    split: int,
    path: Path,
    forbidden: set[str] | None,
    unique: bool,
    sample_limit: int | None,
) -> dict[str, object]:
    """Write one split and return its realized counts and the tasks kept for auditing."""
    streams = {
        kind: TaskStream(
            kind,
            tokenizer,
            split=split,
            batch=64,
            forbidden=forbidden,
            unique=unique,
        )
        for kind in KINDS
    }
    served = dict.fromkeys(KINDS, 0)
    docs = dict.fromkeys(KINDS, 0)
    text_bytes = dict.fromkeys(KINDS, 0)
    samples: dict[str, list[Task]] = {kind: [] for kind in KINDS}
    kept: list[Task] = []
    written = 0
    content_tokens = 0
    total_text_bytes = 0
    buffer = bytearray()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        while written < target:
            #: share * written - served, scaled by four, so the split stays integral.
            kind = max(KINDS, key=lambda name: written - 4 * served[name])
            task, text, ids = streams[kind].next()
            buffer.extend(ids.tobytes())
            buffer.extend(b"\x00\x00")
            entries = int(ids.size) + 1
            written += entries
            content_tokens += int(ids.size)
            served[kind] += entries
            docs[kind] += 1
            text_bytes[kind] += len(text.encode())
            total_text_bytes += len(text.encode())
            if sample_limit is None:
                kept.append(task)
            elif len(samples[kind]) < sample_limit:
                samples[kind].append(task)
            if len(buffer) >= 8 << 20:
                handle.write(buffer)
                buffer.clear()
        handle.write(buffer)
    actual = path.stat().st_size // 2
    if actual != written:
        raise SystemExit(f"{path} holds {actual:,} tokens, builder counted {written:,}")
    seed_min = min(stream.seed_min for stream in streams.values() if stream.seed_min is not None)
    seed_max = max(stream.seed_max for stream in streams.values() if stream.seed_max is not None)
    return {
        "path": str(path),
        "written": written,
        "content_tokens": content_tokens,
        "text_bytes": total_text_bytes,
        "served": served,
        "docs": docs,
        "text_bytes_by_kind": text_bytes,
        "samples": samples,
        "kept": kept,
        "seed_min": seed_min,
        "seed_max": seed_max,
        "generated": {kind: streams[kind].generated for kind in KINDS},
        "rejected": {kind: streams[kind].rejected for kind in KINDS},
        "duplicates": {kind: streams[kind].duplicates for kind in KINDS},
    }


def _source_rows(result: dict[str, object], total: int) -> list[dict[str, object]]:
    served = result["served"]
    docs = result["docs"]
    text_bytes = result["text_bytes_by_kind"]
    assert isinstance(served, dict)
    assert isinstance(docs, dict)
    assert isinstance(text_bytes, dict)
    return [
        {
            "name": kind,
            "share": 1 / len(KINDS),
            "tokens": served[kind],
            "realized_share": served[kind] / total,
            "docs": docs[kind],
            "bytes": text_bytes[kind],
        }
        for kind in KINDS
    ]


def _sample_text(tasks: dict[str, list[Task]], limit: int) -> dict[str, list[str]]:
    rows = {}
    for kind, items in tasks.items():
        step = max(1, len(items) // limit) if items else 1
        rows[kind] = [task.text for task in items[::step][:limit]]
    return rows


def build(args: argparse.Namespace) -> dict[str, object]:
    """Generate both splits, audit them, and write the manifest."""
    tokenizer_path = args.tokenizer.resolve()
    if not tokenizer_path.exists():
        raise SystemExit(f"missing tokenizer {tokenizer_path}")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer_sha = _sha(tokenizer_path)
    args.out.mkdir(parents=True, exist_ok=True)

    held = run_split(
        tokenizer,
        target=args.heldout_tokens,
        split=1,
        path=args.out / "heldout.bin",
        forbidden=None,
        unique=True,
        sample_limit=None,
    )
    heldout_tasks = held["kept"]
    assert isinstance(heldout_tasks, list)
    by_kind = {kind: [task for task in heldout_tasks if task.kind == kind] for kind in KINDS}
    heldout_prompts = {task.prompt for task in heldout_tasks}
    if len(heldout_prompts) != len(heldout_tasks):
        raise SystemExit("held-out prompts are not unique")

    train = run_split(
        tokenizer,
        target=args.tokens,
        split=0,
        path=args.out / "train.bin",
        forbidden=heldout_prompts,
        unique=False,
        sample_limit=args.audit_sample,
    )
    assert train["seed_max"] < SPLIT_BIT
    if held["seed_min"] < SPLIT_BIT:
        raise SystemExit("held-out seeds overlap the train range")
    train_samples = train["samples"]
    assert isinstance(train_samples, dict)
    train_by_kind = {kind: train_samples[kind] for kind in KINDS}

    copy = {kind: copy_report(by_kind[kind]) for kind in KINDS}
    marginal = shape_marginal(train_by_kind, by_kind)
    binary = verdict_shortcut(by_kind)
    diversity = {kind: answer_diversity(by_kind[kind]) for kind in KINDS}
    overlap = overlap_report(
        _sample_text(train_by_kind, args.overlap_sample),
        _sample_text(by_kind, args.overlap_sample),
    )

    train_tokens = int(train["written"])
    held_tokens = int(held["written"])
    if train_tokens < args.tokens:
        raise SystemExit(f"train split stopped at {train_tokens:,} tokens")
    if held_tokens < args.heldout_tokens:
        raise SystemExit(f"held-out split stopped at {held_tokens:,} tokens")

    train_manifest = {
        "name": "verified-procedural",
        "kind": "pretrain",
        "dtype": "uint16",
        "eos": EOS,
        "document": "prompt\\ntarget\\n, terminated by one uint16 zero",
        "tokens": train_tokens,
        "content_tokens": int(train["content_tokens"]),
        "bytes": int(train["text_bytes"]),
        "bytes_per_token": int(train["text_bytes"]) / train_tokens,
        "content_bytes_per_token": int(train["text_bytes"]) / int(train["content_tokens"]),
        "tokenizer": str(args.tokenizer),
        "tokenizer_sha": tokenizer_sha,
        "tokenizer_sha16": tokenizer_sha[:16],
        "path": str(args.out / "train.bin"),
        "sources": _source_rows(train, train_tokens),
        "heldout": {
            "path": str(args.out / "heldout.bin"),
            "tokens": held_tokens,
            "content_tokens": int(held["content_tokens"]),
            "docs": len(heldout_tasks),
            "bytes": int(held["text_bytes"]),
            "bytes_per_token": int(held["text_bytes"]) / held_tokens,
            "sources": _source_rows(held, held_tokens),
        },
        "seed_split": {
            "train_seed_range": [int(train["seed_min"]), int(train["seed_max"])],
            "heldout_seed_range": [int(held["seed_min"]), int(held["seed_max"])],
            "disjoint": int(train["seed_max"]) < int(held["seed_min"]),
            "rule": "bit 62 is the split; bits 58-61 are the family",
        },
        "novelty": {
            "heldout_prompt_hits_in_train": 0,
            "train_docs_rejected_heldout_prompt": sum(
                int(value) for value in train["rejected"].values()
            ),
            "heldout_docs_rejected_duplicate_prompt": sum(
                int(value) for value in held["duplicates"].values()
            ),
            "ngram_overlap": overlap,
        },
        "anti_shortcut": {
            "copy": copy,
            "shape_marginal": marginal,
            "binary_verdict_shortcut": binary,
            "answer_diversity": diversity,
        },
        "verifier": {
            "arithmetic": "recompute with Python ints; every column and carry checked",
            "sorting": "rerun insertion sort; trace compared operation by operation",
            "strings": "reference reverse/palindrome/RLE/stack replay",
            "programs": "parse and execute with a 200-step limit",
            "coverage": "every train and held-out document verified before tokenization",
        },
    }
    manifest_json = json.dumps(train_manifest, indent=1)
    (args.out / "train.bin.json").write_text(manifest_json)
    (args.out / "manifest.json").write_text(manifest_json)
    held_manifest = {
        "kind": "verified-heldout",
        "dtype": "uint16",
        "eos": EOS,
        "tokens": held_tokens,
        "content_tokens": int(held["content_tokens"]),
        "bytes": int(held["text_bytes"]),
        "bytes_per_token": int(held["text_bytes"]) / held_tokens,
        "tokenizer_sha": tokenizer_sha,
        "tokenizer_sha16": tokenizer_sha[:16],
        "sources": _source_rows(held, held_tokens),
        "seed_range": [int(held["seed_min"]), int(held["seed_max"])],
        "derived_from": str(args.out / "train.bin.json"),
    }
    (args.out / "heldout.bin.json").write_text(json.dumps(held_manifest, indent=1))
    (args.out / "anti_shortcut.json").write_text(
        json.dumps(train_manifest["anti_shortcut"], indent=1)
    )

    with (args.out / "samples.jsonl").open("w") as handle:
        for kind in KINDS:
            for task in by_kind[kind][:5] + train_by_kind[kind][:5]:
                handle.write(
                    json.dumps(
                        {
                            "kind": task.kind,
                            "subtask": task.subtask,
                            "seed": task.seed,
                            "prompt": task.prompt,
                            "target": task.target,
                        }
                    )
                    + "\n"
                )

    return train_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--tokens", type=int, default=200_000_000)
    parser.add_argument("--heldout-tokens", type=int, default=1_000_000)
    parser.add_argument("--audit-sample", type=int, default=20_000)
    parser.add_argument("--overlap-sample", type=int, default=1_000)
    args = parser.parse_args()
    manifest = build(args)
    print(f"train   {manifest['tokens']:,} tokens  {manifest['path']}")
    print(f"bytes/token {manifest['bytes_per_token']:.4f}  tokenizer {manifest['tokenizer_sha16']}")
    held = manifest["heldout"]
    print(f"heldout {held['tokens']:,} tokens  {held['path']}")
    for row in manifest["sources"]:
        print(
            f"  {row['name']:10s} {row['tokens']:>12,} tokens "
            f"{row['realized_share']:.6f}  {row['docs']:,} docs"
        )
    print(json.dumps(manifest["novelty"]["ngram_overlap"], indent=1))
    print(json.dumps(manifest["anti_shortcut"], indent=1))


if __name__ == "__main__":
    main()

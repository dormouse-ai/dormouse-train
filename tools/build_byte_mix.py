"""Build a raw byte corpus from hard sources, streamed straight from Hugging Face.

The mix is chosen for difficulty, not volume: code, proofs, competition mathematics and
reasoning traces cannot be predicted without the underlying procedure, and natural-language
prose is kept only as the floor that lets the model speak. Web prose is absent.

    python tools/build_byte_mix.py --out /mnt/.../data-bytes-hard --gb 6
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

#: A NUL byte never appears in text, so it marks a document boundary without a tokenizer.
EOS = b"\x00"

#: name, config, split, candidate columns, share, why it is in the mix
SOURCES: list[tuple[str, str | None, str | None, list[str], float, str]] = [
    (
        "HuggingFaceFW/fineweb-edu",
        "sample-10BT",
        "train",
        ["text"],
        0.32,
        "language floor: a chatbot has to speak",
    ),
    (
        "HuggingFaceFW/fineweb-2",
        "rus_Cyrl",
        "train",
        ["text"],
        0.08,
        "Russian prose: the assistant answers in Russian",
    ),
    (
        "bigcode/the-stack-dedup",
        None,
        "train",
        ["content"],
        0.15,
        "code: structure and state, not the majority",
    ),
    (
        "nvidia/Nemotron-CC-Math-v1",
        "4plus",
        "train",
        ["text"],
        0.15,
        "curated mathematics, four quality filters",
    ),
    (
        "open-r1/OpenR1-Math-220k",
        None,
        "train",
        ["solution", "problem"],
        0.08,
        "competition mathematics with worked solutions",
    ),
    (
        "HuggingFaceTB/smollm-corpus",
        "cosmopedia-v2",
        "train",
        ["text"],
        0.09,
        "textbook-style exposition",
    ),
    (
        "wikimedia/wikipedia",
        "20231101.en",
        "train",
        ["text"],
        0.09,
        "dense factual prose, the knowledge carrier",
    ),
    (
        "nvidia/OpenMathReasoning",
        None,
        "cot",
        ["generated_solution", "problem"],
        0.04,
        "reasoning traces over competition problems",
    ),
]


def stream(name: str, config: str | None, split: str, columns: list[str], limit_bytes: int):
    """Yield documents as bytes until `limit_bytes` have been produced."""
    from datasets import load_dataset

    dataset = load_dataset(name, config, split=split, streaming=True)
    produced = 0
    for row in dataset:
        text = next((row[c] for c in columns if isinstance(row.get(c), str)), None)
        if not isinstance(text, str) or len(text) < 400:
            continue
        payload = text.encode("utf-8", errors="ignore")
        if len(payload) < 400:
            continue
        yield payload
        produced += len(payload)
        if produced >= limit_bytes:
            break


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gb", type=float, default=6.0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    total_bytes = int(args.gb * 1e9)
    seen: set[bytes] = set()
    dropped = 0
    written_sources: list[dict[str, object]] = []
    for name, config, split, columns, share, why in SOURCES:
        target = int(total_bytes * share)
        path = args.out / f"{name.split('/')[-1]}.bytes"
        if path.exists() and path.stat().st_size >= target * 0.95:
            #: Resume: a source that already reached its share is not streamed again.
            print(f"{name}: already {path.stat().st_size / 1e9:.2f}B, skipping", flush=True)
            written_sources.append(
                {
                    "name": name,
                    "config": config,
                    "share": share,
                    "why": why,
                    "bytes": path.stat().st_size,
                }
            )
            continue
        written = 0
        try:
            with path.open("wb") as handle:
                for payload in stream(name, config, split, columns, target):
                    #: Exact duplicates teach nothing twice, and they are free to drop.
                    digest = hashlib.blake2b(payload[:8192], digest_size=8).digest()
                    if digest in seen:
                        dropped += 1
                        continue
                    seen.add(digest)
                    handle.write(payload)
                    handle.write(EOS)
                    written += len(payload) + len(EOS)
        except Exception as exc:  # a missing config must not kill the rest of the mix
            print(f"{name}: FAILED {str(exc)[:120]}", flush=True)
            continue
        print(f"{name}: {written / 1e9:.2f}B bytes ({why})", flush=True)
        written_sources.append(
            {"name": name, "config": config, "share": share, "why": why, "bytes": written}
        )

    manifest = {
        "kind": "bytes",
        "alphabet": 256,
        "eos": 0,
        "dropped_duplicates": dropped,
        "sources": written_sources,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()

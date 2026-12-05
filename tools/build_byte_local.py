"""Build a raw byte corpus from what is already on this machine, plus a few HF streams.

Most of the text is local: DCLM as JSONL shards, FineWeb-2 Russian and SYNTH as parquet. The
code and mathematics sources are streamed, because those are not on disk yet. Nothing is
tokenized; a NUL byte separates documents.

    python tools/build_byte_local.py --out /mnt/.../data-bytes-local --gb 12
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
from pathlib import Path

EOS = b"\x00"
ROOT = Path("/mnt/e43497ab-0ff2-45b4-b45f-28de3339a53e/dormouse-datasets")


def dclm(limit: int):
    """DCLM shards: zstd-compressed JSONL, one document per line under `text`."""
    pattern = str(ROOT / "dclm" / "*" / "*" / "*.jsonl.zst")
    produced = 0
    for path in sorted(glob.glob(pattern)):
        import subprocess

        with subprocess.Popen(["zstd", "-dc", path], stdout=subprocess.PIPE) as proc:
            assert proc.stdout is not None
            for line in proc.stdout:
                try:
                    text = json.loads(line)["text"]
                except Exception:
                    continue
                if not isinstance(text, str) or len(text) < 400:
                    continue
                payload = text.encode("utf-8", errors="ignore")
                yield payload
                produced += len(payload)
                if produced >= limit:
                    return


def parquet_text(pattern: str, columns: list[str], limit: int):
    """Any parquet corpus with a text column."""
    import pyarrow.parquet as pq

    produced = 0
    for path in sorted(glob.glob(pattern)):
        table = pq.ParquetFile(path)
        for batch in table.iter_batches(batch_size=1024):
            frame = batch.to_pydict()
            for index in range(len(frame[columns[0]])):
                text = next(
                    (frame[c][index] for c in columns if isinstance(frame.get(c), list)),
                    None,
                )
                if not isinstance(text, str) or len(text) < 400:
                    continue
                payload = text.encode("utf-8", errors="ignore")
                yield payload
                produced += len(payload)
                if produced >= limit:
                    return


def hf_stream(name: str, config: str | None, split: str | None, columns: list[str], limit: int):
    """A Hugging Face stream for the sources that are not on disk."""
    from datasets import load_dataset

    dataset = load_dataset(name, config, split=split, streaming=True)
    produced = 0
    for row in dataset:
        text = next((row[c] for c in columns if isinstance(row.get(c), str)), None)
        if not isinstance(text, str) or len(text) < 400:
            continue
        payload = text.encode("utf-8", errors="ignore")
        yield payload
        produced += len(payload)
        if produced >= limit:
            return


REMOTE = [
    ("bigcode/the-stack-dedup", None, "train", ["content"], 0.16, "code: state, not surface"),
    ("nvidia/Nemotron-CC-Math-v1", "4plus", "train", ["text"], 0.19, "curated mathematics"),
    (
        "open-r1/OpenR1-Math-220k",
        None,
        "train",
        ["solution", "problem"],
        0.09,
        "competition mathematics",
    ),
    (
        "nvidia/OpenMathReasoning",
        None,
        "cot",
        ["generated_solution", "problem"],
        0.05,
        "reasoning traces",
    ),
    ("wikimedia/wikipedia", "20231101.en", "train", ["text"], 0.12, "facts worth recalling"),
    (
        "HuggingFaceTB/smollm-corpus",
        "cosmopedia-v2",
        "train",
        ["text"],
        0.10,
        "textbook exposition",
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gb", type=float, default=12.0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    total = int(args.gb * 1e9)
    seen: set[bytes] = set()
    sources: list[dict[str, object]] = []

    def write(name: str, stream, share: float, why: str) -> None:
        path = args.out / f"{name.replace('/', '-')}.bytes"
        target = int(total * share)
        written = 0
        try:
            with path.open("wb") as handle:
                for payload in stream(target):
                    digest = hashlib.blake2b(payload[:8192], digest_size=8).digest()
                    if digest in seen:
                        continue
                    seen.add(digest)
                    handle.write(payload)
                    handle.write(EOS)
                    written += len(payload) + 1
        except Exception as exc:
            print(f"{name}: FAILED {str(exc)[:100]}", flush=True)
            return
        print(f"{name}: {written / 1e9:.2f}B bytes ({why})", flush=True)
        sources.append({"name": name, "share": share, "bytes": written, "why": why})

    write("dclm", dclm, 0.15, "DCLM: the language floor, one fifth and no more")
    write(
        "fw2_rus",
        lambda n: parquet_text(str(ROOT / "fw2_rus/data/rus_Cyrl/train/*.parquet"), ["text"], n),
        0.06,
        "Russian web",
    )
    write(
        "synth",
        lambda n: parquet_text(str(ROOT / "synth/*.parquet"), ["query", "exercise"], n),
        0.08,
        "SYNTH exercises",
    )
    for name, config, split, columns, share, why in REMOTE:
        write(
            name,
            lambda n, a=name, b=config, c=split, d=columns: hf_stream(a, b, c, d, n),
            share,
            why,
        )

    (args.out / "manifest.json").write_text(
        json.dumps({"kind": "bytes", "alphabet": 256, "eos": 0, "sources": sources}, indent=1)
    )


if __name__ == "__main__":
    main()

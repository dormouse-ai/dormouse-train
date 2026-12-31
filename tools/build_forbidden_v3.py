#!/usr/bin/env python3
"""Decode lines from train.bin / heldout.bin into sorted 64-byte line-shingle hashes.

Same hash/anchoring as tools/build_corpus_v2.py so v3 dedup is comparable with v2.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path("/home/sehaxe/dormouse2/train")
TMP = Path("/tmp/opencode/corpusv3")
TMP.mkdir(parents=True, exist_ok=True)
TOKENIZER_PATH = ROOT / "tokenizer32k_special.json"
SRC = {
    "train": ROOT / "data-pretrain-bound" / "train.bin",
    "heldout": ROOT / "data-eval-contract" / "heldout.bin",
}
SAMPLE_MASK = 0


def hash64_at(buf: bytes, starts: np.ndarray) -> np.ndarray:
    if starts.size == 0:
        return np.empty(0, dtype=np.uint64)
    n = len(buf)
    pad_len = ((n + 96 + 7) // 8) * 8
    padded = buf + b"\x00" * (pad_len - n)
    h = np.full(starts.size, 0x243F6A8885A308D3, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for k in range(8):
            pos = starts + np.int64(8 * k)
            w = np.empty(starts.size, dtype=np.uint64)
            for r in range(8):
                m = (pos & 7) == r
                if not m.any():
                    continue
                idx = (pos[m] - r) >> 3
                end = r + ((pad_len - r) // 8) * 8
                view = np.frombuffer(padded[r:end], dtype=np.uint64)
                w[m] = view[idx]
            h = h ^ w
            h = h * np.uint64(0x9E3779B97F4A7C15)
            h = h ^ (h >> np.uint64(29))
        h = h ^ (h >> np.uint64(30))
        h = h * np.uint64(0xBF58476D1CE4E5B9)
        h = h ^ (h >> np.uint64(27))
        h = h * np.uint64(0x94D049BB133111EB)
        h = h ^ (h >> np.uint64(31))
    return h


def single_text_hashes(text_bytes: bytes) -> np.ndarray:
    n = len(text_bytes)
    if n < 64:
        return np.empty(0, dtype=np.uint64)
    arr = np.frombuffer(text_bytes, dtype=np.uint8)
    starts = np.flatnonzero(arr == 10).astype(np.int64) + 1
    starts = starts[starts <= n - 64]
    starts = np.concatenate([np.array([0], dtype=np.int64), starts])
    h = hash64_at(text_bytes, starts)
    keep = (starts == 0) | ((h & np.uint64(SAMPLE_MASK)) == 0)
    return np.unique(h[keep])


_WORKER_TOK: Tokenizer | None = None


def _init_worker() -> None:
    global _WORKER_TOK
    _WORKER_TOK = Tokenizer.from_file(str(TOKENIZER_PATH))


def _decode_chunk(args: tuple[str, int, int]) -> np.ndarray:
    path, start, end = args
    assert _WORKER_TOK is not None
    arr = np.memmap(path, dtype=np.uint16, mode="r")[start:end]
    text = _WORKER_TOK.decode(arr.tolist(), skip_special_tokens=False)
    return single_text_hashes(text.encode("utf-8", errors="replace"))


def build(name: str, src: Path) -> None:
    dst = TMP / f"forbidden_{name}.npy"
    if dst.exists() and dst.stat().st_size > 0:
        print(f"forbidden {name}: cached {dst}", flush=True)
        return
    t0 = time.time()
    tokens = src.stat().st_size // 2
    chunk = 2_000_000
    jobs = [(str(src), s, min(tokens, s + chunk)) for s in range(0, tokens, chunk)]
    workers = min(24, os.cpu_count() or 4)
    parts: list[np.ndarray] = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        for i, part in enumerate(ex.map(_decode_chunk, jobs)):
            parts.append(part)
            if (i + 1) % 20 == 0 or i + 1 == len(jobs):
                print(f"forbidden {name}: {i + 1}/{len(jobs)} chunks, {time.time() - t0:.1f}s", flush=True)
    merged = np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.uint64)
    tmp = dst.with_suffix(".tmp.npy")
    np.save(tmp, merged)
    tmp.rename(dst)
    print(f"forbidden {name}: tokens={tokens} shingles={merged.size} time={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    for name in ("train", "heldout"):
        build(name, SRC[name])

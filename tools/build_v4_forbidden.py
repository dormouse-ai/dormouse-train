"""Build 64-byte line-start shingle sets for Corpus v3 and eval-contract.

Same hash/anchor as build_corpus_v3.batch_line_hashes: uuid views of 8-byte
rolling chunks at doc start and after every newline. Decoded special markers
are replaced by newlines so doc/turn starts are anchors too.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path("/home/sehaxe/dormouse2/train")
TMP = Path("/tmp/opencode/corpusv4")
TMP.mkdir(parents=True, exist_ok=True)
TOK_PATH = ROOT / "tokenizer32k_special.json"
MARKERS = ("<|end|>", "<|user|>", "<|assistant|>", "<|tool|>", "<|result|>", "<|system|>", "<|think|>", "<|/think|>")
CHUNK = 2_000_000
_TOK = None


def _init():
    global _TOK
    _TOK = Tokenizer.from_file(str(TOK_PATH))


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


def line_hashes(raw: bytes) -> np.ndarray:
    n = len(raw)
    if n < 64:
        return np.empty(0, dtype=np.uint64)
    arr = np.frombuffer(raw, dtype=np.uint8)
    starts = np.flatnonzero(arr == 10).astype(np.int64) + 1
    starts = starts[starts <= n - 64]
    starts = np.concatenate([np.array([0], dtype=np.int64), starts])
    return np.unique(hash64_at(raw, starts))


def _work(args):
    path, start, end = args
    arr = np.memmap(path, dtype=np.uint16, mode="r")[start:end]
    text = _TOK.decode(arr.tolist(), skip_special_tokens=False)
    for m in MARKERS:
        text = text.replace(m, "\n")
    return line_hashes(text.encode("utf-8", errors="replace"))


def main():
    t0 = time.time()
    bins = sorted(p for p in (ROOT / "data-corpus-v3").glob("*.bin") if p.name != "train.interleaved.bin")
    jobs = []
    for p in bins:
        toks = p.stat().st_size // 2
        jobs += [(str(p), s, min(toks, s + CHUNK)) for s in range(0, toks, CHUNK)]
    print(f"v3 bins={len(bins)} jobs={len(jobs)}", flush=True)
    parts = []
    with ProcessPoolExecutor(max_workers=24, initializer=_init) as ex:
        for i, part in enumerate(ex.map(_work, jobs, chunksize=1)):
            parts.append(part)
            if (i + 1) % 50 == 0 or i + 1 == len(jobs):
                print(f"  {i+1}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
    v3 = np.unique(np.concatenate(parts))
    np.save(TMP / "forbidden_v3.npy", v3)
    print(f"forbidden_v3 shingles={v3.size} {time.time()-t0:.1f}s", flush=True)
    raw = (ROOT / "data-bytes-v3" / "eval-contract-heldout.bytes").read_bytes()
    ev = line_hashes(raw)
    np.save(TMP / "forbidden_eval.npy", ev)
    print(f"forbidden_eval bytes={len(raw)} shingles={ev.size}", flush=True)


if __name__ == "__main__":
    main()

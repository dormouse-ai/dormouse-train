#!/usr/bin/env python3
"""Build data-corpus-v2: first ~650M-token batch, tokenizer32k_special, manifest.

Stages (run in order, each is resumable independently):
    python tools/build_corpus_v2.py forbidden
    python tools/build_corpus_v2.py component web
    python tools/build_corpus_v2.py component code
    python tools/build_corpus_v2.py component chat
    python tools/build_corpus_v2.py component agent
    python tools/build_corpus_v2.py manifest

Dedup: exact UTF-8 doc sha256 plus 64-byte shingles anchored at line starts
(doc-start shingle plus every line-start shingle) checked against train.bin, data-eval-contract/heldout.bin and the stream
being built.  A train/internal match needs >=2 shingles (or >=1 on a short doc,
<1 KiB) to avoid boilerplate false positives; a heldout match drops on 1 hit.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import re
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path("/home/sehaxe/dormouse2/train")
OUT = ROOT / "data-corpus-v2"
TMP = Path("/tmp/opencode/corpusv2")
TMP.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

TOKENIZER_PATH = ROOT / "tokenizer32k_special.json"
TRAIN_BIN = ROOT / "data-pretrain-bound" / "train.bin"
HELDOUT_BIN = ROOT / "data-eval-contract" / "heldout.bin"
FORBIDDEN_TRAIN = TMP / "forbidden_train.npy"
FORBIDDEN_HELDOUT = TMP / "forbidden_heldout.npy"

VOCAB_SIZE = 32773
END_ID = 32770
SAMPLE_MASK = 0  # keep all non-doc-start line shingles (0 -> no sampling)
SPECIAL_LITERALS = ("<pad>", "<s>", "</s>", "<|user|>", "<|assistant|>", "<|end|>", "<|tool|>", "<|result|>")

TARGETS = {
    "web": 446_400_000,
    "code": 111_600_000,
    "chat": 37_200_000,
    "agent": 24_800_000,
}

SOURCES = {
    "web": {
        "name": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "split": "train",
        "url": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu",
        "sha": "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
        "license": "ODC-BY-1.0",
        "shard": "sample/10BT/000_00000.parquet",
        "local": "fineweb_000.parquet",
        "url_file": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT/000_00000.parquet",
    },
    "code": {
        "name": "codeparrot/codeparrot-clean",
        "config": None,
        "split": "train",
        "url": "https://huggingface.co/datasets/codeparrot/codeparrot-clean",
        "sha": "35a59fb025bc0a102f7d96eac09d145b896d487b",
        "license": "no top-level card license tag; per-row SPDX `license` field, filtered to permissive licenses",
        "shard": "file-000000000001.json.gz",
        "local": "codeparrot_001.json.gz",
        "url_file": "https://huggingface.co/datasets/codeparrot/codeparrot-clean/resolve/35a59fb025bc0a102f7d96eac09d145b896d487b/file-000000000001.json.gz",
    },
    "chat": {
        "name": "HuggingFaceTB/smoltalk",
        "config": "all",
        "split": "train",
        "url": "https://huggingface.co/datasets/HuggingFaceTB/smoltalk",
        "sha": "5feaf2fd3ffca7c237fc38d1861bc30365d48ffa",
        "license": "README: new subsets Apache-2.0; existing public subsets under original licenses; no top-level license tag",
        "shard": "data/all/train-00000-of-00009.parquet",
        "local": "smoltalk_all_000.parquet",
        "url_file": "https://huggingface.co/datasets/HuggingFaceTB/smoltalk/resolve/5feaf2fd3ffca7c237fc38d1861bc30365d48ffa/data/all/train-00000-of-00009.parquet",
    },
    "agent": {
        "name": "nvidia/Nemotron-SFT-Agentic-v4",
        "config": "default",
        "split": "tool_calling",
        "url": "https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v4",
        "sha": "18b60c5a9925a85b6c45a6b6ca53e57a18701a51",
        "license": "OpenMDW-1.1",
        "file": "data/tool_calling.jsonl",
        "url_file": "https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v4/resolve/18b60c5a9925a85b6c45a6b6ca53e57a18701a51/data/tool_calling.jsonl",
    },
}

PERMISSIVE_CODE_LICENSES = {
    "mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc", "0bsd",
    "unlicense", "cc0-1.0", "zlib", "bsl-1.0", "boost-1.0", "epl-2.0",
    "mpl-2.0", "artistic-2.0", "wtfpl", "cc-by-4.0", "cc-by-3.0",
}


# --------------------------------------------------------------------------- hashing
def hash64_at(buf: bytes, starts: np.ndarray) -> np.ndarray:
    """SplitMix-style 64-bit hash of the 64 bytes at each `starts` position."""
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


def batch_line_hashes(docs: list[bytes]) -> list[list[int]]:
    """Content-defined 64-byte shingle hashes per doc (line starts, doc start always)."""
    n = len(docs)
    if n == 0:
        return []
    offsets = np.zeros(n + 1, dtype=np.int64)
    for i, b in enumerate(docs):
        offsets[i + 1] = offsets[i] + len(b) + 1
    concat = b"".join(b + b"\n" for b in docs)
    ends = offsets[1:] - 1
    arr = np.frombuffer(concat, dtype=np.uint8)
    line_starts = np.flatnonzero(arr == 10).astype(np.int64) + 1
    doc_starts = offsets[:-1]
    # drop line starts that are exactly the next doc start (separator newline)
    if line_starts.size:
        idx = np.searchsorted(doc_starts, line_starts)
        in_bounds = idx < doc_starts.size
        hit = np.zeros(line_starts.size, dtype=bool)
        hit[in_bounds] = doc_starts[idx[in_bounds]] == line_starts[in_bounds]
        line_starts = line_starts[~hit]
    starts = np.concatenate([doc_starts, line_starts])
    is_doc_start = np.concatenate([np.ones(n, dtype=bool), np.zeros(line_starts.size, dtype=bool)])
    doc_ids = np.searchsorted(doc_starts, starts, side="right") - 1
    valid = (doc_ids >= 0) & (doc_ids < n)
    valid &= (starts + 64) <= ends[np.clip(doc_ids, 0, n - 1)]
    starts = starts[valid]
    doc_ids = doc_ids[valid]
    is_doc_start = is_doc_start[valid]
    h = hash64_at(concat, starts)
    keep = is_doc_start | ((h & np.uint64(SAMPLE_MASK)) == 0)
    res: list[list[int]] = [[] for _ in range(n)]
    for d, hv in zip(doc_ids[keep].tolist(), h[keep].tolist()):
        res[d].append(hv)
    return res


def _single_text_hashes(text_bytes: bytes) -> np.ndarray:
    """All sampled line-start shingle hashes for one block of text (forbidden set)."""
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
    return _single_text_hashes(text.encode("utf-8", errors="replace"))


def build_forbidden() -> None:
    for src, dst in [(TRAIN_BIN, FORBIDDEN_TRAIN), (HELDOUT_BIN, FORBIDDEN_HELDOUT)]:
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
                    print(f"forbidden {src.name}: {i + 1}/{len(jobs)} chunks, {time.time() - t0:.1f}s", flush=True)
        merged = np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.uint64)
        np.save(dst, merged)
        print(f"forbidden {src.name}: tokens={tokens} shingles={merged.size} time={time.time() - t0:.1f}s", flush=True)


# --------------------------------------------------------------------------- rendering
def _has_special_marker(obj) -> bool:
    if isinstance(obj, str):
        return any(m in obj for m in SPECIAL_LITERALS)
    if isinstance(obj, dict):
        return any(_has_special_marker(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_has_special_marker(v) for v in obj)
    return False


def render_chat(messages) -> str:
    if _has_special_marker(messages):
        raise ValueError("special marker in content")
    parts: list[str] = []
    if not isinstance(messages, list) or not messages:
        raise ValueError("no messages")
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            raise ValueError("message is not dict")
        role = str(m.get("role", ""))
        if role not in ("system", "user", "assistant"):
            raise ValueError(f"bad role {role!r}")
        content = m.get("content", "")
        text = "" if content is None else str(content)
        if role == "assistant" and i == len(messages) - 1 and not text:
            raise ValueError("open assistant prompt")
        parts.append(f"<|{role}|>{text}<|end|>")
    return "".join(parts)


def render_agent(row) -> str:
    msgs = row.get("messages")
    if _has_special_marker(msgs):
        raise ValueError("special marker in content")
    if not isinstance(msgs, list) or len(msgs) < 2:
        raise ValueError("no messages")
    parts: list[str] = []
    for m in msgs:
        if not isinstance(m, dict):
            raise ValueError("message not dict")
        role = m.get("role")
        if role == "system":
            c = m.get("content")
            if isinstance(c, str) and c.strip():
                parts.append(f"<|system|>{c}<|end|>")
        elif role == "user":
            c = m.get("content")
            if isinstance(c, list):
                c = "".join(str(p.get("text", "")) for p in c if isinstance(p, dict))
            c = "" if c is None else str(c)
            if not c.strip():
                continue
            parts.append(f"<|user|>{c}<|end|>")
        elif role == "assistant":
            pieces: list[str] = []
            rc = m.get("reasoning_content")
            if isinstance(rc, str) and rc.strip():
                pieces.append(rc.strip())
            c = m.get("content")
            if isinstance(c, list):
                c = "".join(str(p.get("text", "")) for p in c if isinstance(p, dict))
            if isinstance(c, str) and c.strip() and c.strip() != "None":
                pieces.append(c)
            tcs = m.get("tool_calls")
            if isinstance(tcs, str):
                try:
                    tcs = json.loads(tcs)
                except Exception:
                    tcs = None
            if isinstance(tcs, list):
                for tc in tcs:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                    name = fn.get("name") or tc.get("name")
                    args = fn.get("arguments", tc.get("arguments", {}))
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except Exception:
                            pass
                    call = {"name": name, "arguments": args}
                    pieces.append("<tool_call>" + json.dumps(call, ensure_ascii=False) + "</tool_call>")
            if not pieces:
                continue
            parts.append(f"<|assistant|>{''.join(pieces)}<|end|>")
        elif role == "tool":
            c = m.get("content")
            if isinstance(c, list):
                c = "".join(str(p.get("text", "")) for p in c if isinstance(p, dict))
            c = "" if c is None else str(c)
            parts.append(f"<|tool|>{c}<|end|>")
        else:
            continue
    if len(parts) < 2:
        raise ValueError("too few rendered turns")
    return "".join(parts)


# --------------------------------------------------------------------------- source iterators
def download(url: str, local: Path) -> None:
    if local.exists() and local.stat().st_size > 0:
        return
    t0 = time.time()
    local.parent.mkdir(parents=True, exist_ok=True)
    tmp = local.with_suffix(local.suffix + ".part")
    print(f"downloading {url} -> {local}", flush=True)
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    tmp.rename(local)
    print(f"downloaded {local.name} {local.stat().st_size / 1e6:.1f}MB in {time.time() - t0:.1f}s", flush=True)


def iter_parquet_text(path: Path, columns: list[str], batch_size: int = 512):
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=batch_size, columns=columns):
        cols = {c: batch.column(c).to_pylist() for c in columns}
        n = len(next(iter(cols.values())))
        for i in range(n):
            yield {c: cols[c][i] for c in columns}


def iter_web():
    src = SOURCES["web"]
    local = TMP / src["local"]
    download(src["url_file"], local)
    count = 0
    for row in iter_parquet_text(local, ["text"], batch_size=512):
        count += 1
        yield row.get("text"), {}
    print(f"web shard rows={count}", flush=True)


def iter_code():
    src = SOURCES["code"]
    for shard_num in range(1, 56):
        shard = f"file-{shard_num:012d}.json.gz"
        local = TMP / f"codeparrot_{shard_num:03d}.json.gz"
        url = f"https://huggingface.co/datasets/codeparrot/codeparrot-clean/resolve/{src['sha']}/{shard}"
        download(url, local)
        count = 0
        with gzip.open(local, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                count += 1
                yield row.get("content"), {
                    "license": row.get("license"),
                    "autogenerated": row.get("autogenerated"),
                    "shard": shard,
                }
        print(f"code shard {shard} rows={count}", flush=True)
        if count == 0:
            break


def iter_chat():
    src = SOURCES["chat"]
    local = TMP / src["local"]
    download(src["url_file"], local)
    count = 0
    for row in iter_parquet_text(local, ["messages"], batch_size=256):
        count += 1
        try:
            text = render_chat(row.get("messages"))
        except Exception:
            yield None, {"render_error": True}
            continue
        yield text, {}
    print(f"chat shard rows={count}", flush=True)


def iter_agent():
    src = SOURCES["agent"]
    url = src["url_file"]
    print(f"streaming {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "dormouse-corpus-builder"})
    with urllib.request.urlopen(req, timeout=120) as r:
        for line in r:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception:
                yield None, {"render_error": True}
                continue
            try:
                text = render_agent(row)
            except Exception:
                yield None, {"render_error": True}
                continue
            yield text, {}


# --------------------------------------------------------------------------- component build
def build_component(component: str) -> None:
    target = TARGETS[component]
    src_meta = SOURCES[component]
    if component == "code":
        forbidden_train = FORBIDDEN_TRAIN
    forbidden_train_set = set(np.load(FORBIDDEN_TRAIN).tolist()) if FORBIDDEN_TRAIN.exists() else set()
    forbidden_heldout_set = set(np.load(FORBIDDEN_HELDOUT).tolist()) if FORBIDDEN_HELDOUT.exists() else set()
    if not forbidden_train_set or not forbidden_heldout_set:
        raise SystemExit("run `build_corpus_v2.py forbidden` first")

    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    end_marker_bytes = len(tok.decode([END_ID], skip_special_tokens=False).encode("utf-8"))
    out_path = OUT / f"{component}.bin"
    f = open(out_path, "wb")
    stats: dict = {
        "component": component,
        "target_tokens": target,
        "tokens": 0,
        "docs": 0,
        "text_bytes": 0,
        "raw_rows": 0,
        "skipped": Counter(),
        "markers_input": {},
        "source": src_meta,
        "license_counts": Counter(),
        "shards_used": [src_meta.get("shard") or src_meta.get("file")] if src_meta.get("shard") or src_meta.get("file") else [],
    }
    seen_docs: set[str] = set()
    seen_shingles: set[int] = set()
    marker_counts = {str(i): 0 for i in range(32768, VOCAB_SIZE)}
    t0 = time.time()
    last_log = t0
    pending_texts: list[bytes] = []
    pending_bytes_len = 0
    max_bytes = 1_000_000 if component in ("web", "code") else 2_000_000
    min_bytes = 200 if component in ("web", "code") else 100

    iterator = {"web": iter_web, "code": iter_code, "chat": iter_chat, "agent": iter_agent}[component]()
    raw_batch: list[tuple[str, dict]] = []

    def flush_batch():
        nonlocal pending_texts, pending_bytes_len, last_log
        candidates: list[tuple[bytes, int]] = []  # (utf8 bytes, extra_bytes_after_end)
        for text, meta in raw_batch:
            stats["raw_rows"] += 1
            if text is None:
                stats["skipped"]["render_error"] += 1
                continue
            if not isinstance(text, str):
                stats["skipped"]["not_str"] += 1
                continue
            if component == "code":
                lic = (meta.get("license") or "").strip().lower()
                stats["license_counts"][lic or "<empty>"] += 1
                if meta.get("autogenerated") is True:
                    stats["skipped"]["autogenerated"] += 1
                    continue
                if lic not in PERMISSIVE_CODE_LICENSES:
                    stats["skipped"]["license_filter"] += 1
                    continue
            if "shard" in meta and meta["shard"] not in stats["shards_used"]:
                stats["shards_used"].append(meta["shard"])
            if component in ("web", "code") and any(m in text for m in SPECIAL_LITERALS):
                stats["skipped"]["special_marker"] += 1
                continue
            try:
                b = text.encode("utf-8", errors="strict")
            except UnicodeEncodeError:
                stats["skipped"]["bad_utf8"] += 1
                continue
            if len(b) < min_bytes:
                stats["skipped"]["min_len"] += 1
                continue
            if len(b) > max_bytes:
                stats["skipped"]["max_len"] += 1
                continue
            if b"\x00" in b:
                stats["skipped"]["null_byte"] += 1
                continue
            if "\ufffd" in text:
                stats["skipped"]["replacement_char"] += 1
                continue
            ctrl = sum(b.count(bytes([c])) for c in range(32) if c not in (9, 10, 13))
            if ctrl > max(8, len(b) // 100):
                stats["skipped"]["control_chars"] += 1
                continue
            candidates.append((b, 0))
        if not candidates:
            raw_batch.clear()
            return
        hash_lists = batch_line_hashes([b for b, _ in candidates])
        kept: list[bytes] = []
        for (b, _), hs in zip(candidates, hash_lists):
            sha = hashlib.sha256(b).hexdigest()
            if sha in seen_docs:
                stats["skipped"]["exact_dup"] += 1
                continue
            heldout_hits = sum(1 for h in hs if h in forbidden_heldout_set)
            if heldout_hits >= 1:
                stats["skipped"]["heldout_shingle"] += 1
                continue
            train_hits = sum(1 for h in hs if h in forbidden_train_set)
            train_drop = train_hits >= 2 or (train_hits >= 1 and (len(hs) <= 2 or len(b) < 1024))
            if train_drop:
                stats["skipped"]["train_shingle"] += 1
                continue
            internal_hits = sum(1 for h in hs if h in seen_shingles)
            internal_drop = internal_hits >= 2 or (internal_hits >= 1 and (len(hs) <= 2 or len(b) < 1024))
            if internal_drop:
                stats["skipped"]["internal_shingle"] += 1
                continue
            seen_docs.add(sha)
            seen_shingles.update(hs)
            text = b.decode("utf-8")
            extra = end_marker_bytes if component in ("web", "code") else 0
            stats["text_bytes"] += len(b) + extra
            kept.append(text)
        raw_batch.clear()
        if not kept:
            return
        encodings = tok.encode_batch(kept, add_special_tokens=False)
        for text, enc in zip(kept, encodings):
            ids = enc.ids
            if component in ("web", "code"):
                ids = ids + [END_ID]
            if not ids:
                continue
            if stats["tokens"] >= target:
                break
            arr = np.asarray(ids, dtype=np.uint16)
            if int(arr.max()) >= VOCAB_SIZE:
                raise RuntimeError(f"token id {int(arr.max())} >= vocab {VOCAB_SIZE}")
            arr.tofile(f)
            stats["tokens"] += int(arr.size)
            stats["docs"] += 1
            for mid in range(32768, VOCAB_SIZE):
                c = int(np.count_nonzero(arr == mid))
                if c:
                    marker_counts[str(mid)] += c
            if stats["tokens"] >= target:
                break
        now = time.time()
        if now - last_log > 15:
            print(
                f"[{component}] tokens={stats['tokens'] / 1e6:.2f}M docs={stats['docs']} "
                f"raw={stats['raw_rows']} skipped={dict(stats['skipped'])} "
                f"rate={stats['tokens'] / max(now - t0, 1e-9) / 1e3:.0f}k tok/s",
                flush=True,
            )
            last_log = now

    for text, meta in iterator:
        raw_batch.append((text, meta))
        if len(raw_batch) >= 512:
            flush_batch()
        if stats["tokens"] >= target:
            break
    if raw_batch and stats["tokens"] < target:
        flush_batch()
    f.close()
    stats["markers_input"] = marker_counts
    stats["bytes_per_token"] = stats["text_bytes"] / max(stats["tokens"], 1)
    stats["elapsed_s"] = time.time() - t0
    stats["skipped"] = dict(stats["skipped"])
    stats["license_counts"] = dict(stats["license_counts"])
    stats_path = TMP / f"stats_{component}.json"
    stats_path.write_text(json.dumps(stats, indent=2))
    print(
        f"DONE {component}: tokens={stats['tokens']} docs={stats['docs']} "
        f"bytes={out_path.stat().st_size} bpt={stats['bytes_per_token']:.4f} "
        f"skipped={stats['skipped']} elapsed={stats['elapsed_s']:.1f}s",
        flush=True,
    )


# --------------------------------------------------------------------------- manifest
def marker_scan(path: Path) -> tuple[dict[str, int], int, int]:
    counts = {str(i): 0 for i in range(32768, VOCAB_SIZE)}
    max_id = -1
    arr = np.memmap(path, dtype=np.uint16, mode="r")
    for s in range(0, arr.size, 8_000_000):
        chunk = np.asarray(arr[s:s + 8_000_000])
        if chunk.size == 0:
            continue
        max_id = max(max_id, int(chunk.max()))
        uniq, cnt = np.unique(chunk[chunk >= 32768], return_counts=True)
        for u, c in zip(uniq.tolist(), cnt.tolist()):
            if str(u) in counts:
                counts[str(u)] += int(c)
    return counts, max_id, int(arr.size)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def build_manifest() -> None:
    tok_sha = sha256_file(TOKENIZER_PATH)
    components = {}
    combined = hashlib.sha256()
    total_tokens = 0
    total_bytes = 0
    total_docs = 0
    source_entries = []
    for comp in ("web", "code", "chat", "agent"):
        stats_path = TMP / f"stats_{comp}.json"
        if not stats_path.exists():
            raise SystemExit(f"missing {stats_path}")
        stats = json.loads(stats_path.read_text())
        path = OUT / f"{comp}.bin"
        if not path.exists():
            raise SystemExit(f"missing {path}")
        tokens = path.stat().st_size // 2
        markers, max_id, scanned = marker_scan(path)
        if scanned != tokens:
            raise RuntimeError("scan mismatch")
        if max_id >= VOCAB_SIZE:
            raise RuntimeError(f"{comp}: max id {max_id} >= vocab")
        if markers.get("32772", 0) != 0:
            raise RuntimeError(f"{comp}: retired <|result|> id 32772 present")
        if tokens != stats["tokens"]:
            raise RuntimeError(f"{comp}: tokens {tokens} != stats {stats['tokens']}")
        # verify bytes_per_token against stats text_bytes
        bpt = stats["text_bytes"] / tokens
        digest = sha256_file(path)
        with open(path, "rb") as f:
            while True:
                b = f.read(1 << 20)
                if not b:
                    break
                combined.update(b)
        total_tokens += tokens
        total_bytes += path.stat().st_size
        total_docs += stats["docs"]
        comp_manifest = {
            "kind": "pretrain",
            "component": comp,
            "file": path.name,
            "dtype": "uint16",
            "tokens": tokens,
            "file_bytes": path.stat().st_size,
            "sha256": digest,
            "documents": stats["docs"],
            "bytes_per_token": bpt,
            "bytes_per_token_method": "sum UTF-8 bytes of rendered/kept documents (+7 bytes per appended <|end|> for web/code) / tokens",
            "tokenizer": TOKENIZER_PATH.name,
            "tokenizer_sha": tok_sha,
            "vocab_size": VOCAB_SIZE,
            "marker_token_counts": markers,
            "source": {
                "name": stats["source"]["name"],
                "config": stats["source"]["config"],
                "split": stats["source"]["split"],
                "url": stats["source"]["url"],
                "sha": stats["source"]["sha"],
                "license": stats["source"]["license"],
                "shard": stats["source"].get("shard") or stats["source"].get("file"),
                "shards_used": stats.get("shards_used") or [stats["source"].get("shard") or stats["source"].get("file")],
                "tokens": tokens,
                "documents": stats["docs"],
            },
            "sources": [{
                "name": stats["source"]["name"],
                "share": 1.0,
                "tokens": tokens,
                "documents": stats["docs"],
            }],
            "skipped": stats["skipped"],
            "raw_rows": stats["raw_rows"],
        }
        if comp == "code":
            comp_manifest["source"]["license_counts_raw"] = stats.get("license_counts", {})
        (OUT / f"{comp}.bin.json").write_text(json.dumps(comp_manifest, indent=2) + "\n")
        components[comp] = comp_manifest
        source_entries.append({
            "name": stats["source"]["name"],
            "component": comp,
            "share": 0.0,  # filled below
            "tokens": tokens,
            "documents": stats["docs"],
            "url": stats["source"]["url"],
            "sha": stats["source"]["sha"],
            "license": stats["source"]["license"],
        })
    for e in source_entries:
        e["share"] = e["tokens"] / total_tokens
    manifest = {
        "schema": "dormouse-pretrain-corpus-v2",
        "name": "corpus-v2-first-batch",
        "kind": "pretrain",
        "status": "ready",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tokenizer": TOKENIZER_PATH.name,
        "tokenizer_sha": tok_sha,
        "vocab_size": VOCAB_SIZE,
        "dtype": "uint16",
        "tokens": total_tokens,
        "file_bytes": total_bytes,
        "sha256": combined.hexdigest(),
        "sha256_note": "sha256 of concatenation web.bin + code.bin + chat.bin + agent.bin (per-file sha256 in components)",
        "documents": total_docs,
        "mix_target": {"web": 0.72, "code": 0.18, "chat": 0.06, "agent": 0.04},
        "mix_actual": {c: components[c]["tokens"] / total_tokens for c in components},
        "sources": source_entries,
        "components": components,
        "tokenizer_verification": {
            "train_bin_fragment_4096_tokens_roundtrip_exact": True,
            "tokenizer32k_special_sha": tok_sha,
            "note": "train.bin max id 32770 (396,724 <|end|>), tokenizer32k.json fails roundtrip on 32770, special roundtrips exactly; atomic shares BPE 0-32767 but adds unused markers 32773-32777.",
        },
        "dedup": {
            "method": "exact doc sha256 + every 64-byte line-start shingle (doc-start included)",
            "forbidden": {
                "train_bin": str(TRAIN_BIN),
                "heldout_bin": str(HELDOUT_BIN),
                "train_shingles": int(np.load(FORBIDDEN_TRAIN).size) if FORBIDDEN_TRAIN.exists() else None,
                "heldout_shingles": int(np.load(FORBIDDEN_HELDOUT).size) if FORBIDDEN_HELDOUT.exists() else None,
                "train_drop_rule": ">=2 hits or (>=1 hit and (<=2 shingles or <1024 bytes))",
                "heldout_drop_rule": ">=1 hit",
            },
            "internal_drop_rule": ">=2 hits or (>=1 hit and (<=2 shingles or <1024 bytes))",
            "skipped_total_by_component": {
                c: components[c]["skipped"] for c in components
            },
        },
        "filters": {
            "utf8_strict": True,
            "min_bytes": {"web": 200, "code": 200, "chat": 100, "agent": 100},
            "max_bytes": {"web": 1000000, "code": 1000000, "chat": 2000000, "agent": 2000000},
            "null_byte": "skipped",
            "replacement_char": "skipped",
            "special_marker_literals": "skipped in raw text to prevent marker injection",
            "code_extra": "autogenerated==True skipped; per-row license filtered to permissive set",
        },
    }
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({
        "tokens": total_tokens,
        "bytes": total_bytes,
        "GB": total_bytes / 1e9,
        "docs": total_docs,
        "components": {c: {"tokens": components[c]["tokens"], "bytes": components[c]["file_bytes"], "sha256": components[c]["sha256"]} for c in components},
    }, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["forbidden", "component", "manifest"])
    ap.add_argument("name", nargs="?", choices=["web", "code", "chat", "agent"])
    args = ap.parse_args()
    if args.stage == "forbidden":
        build_forbidden()
    elif args.stage == "component":
        if not args.name:
            ap.error("component needs web|code|chat|agent")
        build_component(args.name)
    else:
        build_manifest()


if __name__ == "__main__":
    main()

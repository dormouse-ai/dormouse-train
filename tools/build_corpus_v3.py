#!/usr/bin/env python3
"""Build data-corpus-v3: hard 550M-token mix, tokenizer32k_special, manifest.

Output goes to /tmp/opencode/corpusv3/out first; the caller swaps it into
train/data-corpus-v3 after verifying. Dedup: exact UTF-8 sha256 + 64-byte
line-start shingles against train.bin, data-eval-contract/heldout.bin and
previously kept docs of the same component (same hash/masks/rule as v2).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import time
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from tokenizers import Tokenizer

ROOT = Path("/home/sehaxe/dormouse2/train")
TMP = Path("/tmp/opencode/corpusv3")
OUT = TMP / "out"
DOWNLOADS = TMP / "downloads"
DOWNLOADS.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
TOKENIZER_PATH = ROOT / "tokenizer32k_special.json"
FORBIDDEN_TRAIN = TMP / "forbidden_train.npy"
FORBIDDEN_HELDOUT = TMP / "forbidden_heldout.npy"
VOCAB_SIZE = 32773
END_ID = 32770
SAMPLE_MASK = 0
SPECIAL_LITERALS = ("<pad>", "<s>", "</s>", "<|user|>", "<|assistant|>", "<|end|>", "<|tool|>", "<|result|>")
PERMISSIVE_CODE_LICENSES = {
    "mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc", "0bsd",
    "unlicense", "cc0-1.0", "zlib", "bsl-1.0", "boost-1.0", "epl-2.0",
    "mpl-2.0", "artistic-2.0", "wtfpl", "cc-by-4.0", "cc-by-3.0",
}

TOTAL_TARGET = 550_000_000
_RUS_ALL = [f"data/rus_Cyrl/train/{d:03d}_{i:05d}.parquet" for d in range(6) for i in range(80 if d < 5 else 40)]
_RUS_SHARDS = _RUS_ALL[100:] + _RUS_ALL[:100]
TARGETS = {
    "web": 82_500_000,             # 15%
    "rus": 33_000_000,             # 6%
    "math_openmath": 104_500_000,  # 19% (replacement for gated Nemotron-CC-Math-v1)
    "math_openr1": 49_500_000,     # 9%
    "math_finemath": 27_500_000,   # 5%
    "code": 88_000_000,            # 16%
    "wiki": 66_000_000,            # 12%
    "cosmopedia": 55_000_000,      # 10%
    "chat": 22_000_000,            # 4%
    "agent": 22_000_000,           # 4%
}
ORDER = list(TARGETS)

SOURCES = {
    "web": {
        "name": "HuggingFaceFW/fineweb-edu", "config": "sample-10BT", "split": "train",
        "url": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu",
        "sha": "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9", "license": "ODC-BY-1.0",
        "shards": ["sample/10BT/000_00000.parquet"],
    },
    "rus": {
        "name": "HuggingFaceFW/fineweb-2", "config": "rus_Cyrl", "split": "train",
        "url": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-2",
        "sha": "af9c13333eb981300149d5ca60a8e9d659b276b9", "license": "ODC-BY-1.0",
        "shards": _RUS_SHARDS,
    },
    "math_openmath": {
        "name": "nvidia/OpenMathReasoning", "config": "cot", "split": "train",
        "url": "https://huggingface.co/datasets/nvidia/OpenMathReasoning",
        "sha": "d3d08664755704f422af97d43a7ff0ded4bd95df", "license": "CC-BY-4.0",
        "shards": [f"data/cot-{i:05d}-of-00144.parquet" for i in list(range(72, 144)) + list(range(72))],
        "note": "Replacement for nvidia/Nemotron-CC-Math-v1 (gated, HTTP 401 without HF token).",
    },
    "math_openr1": {
        "name": "open-r1/OpenR1-Math-220k", "config": "all", "split": "train",
        "url": "https://huggingface.co/datasets/open-r1/OpenR1-Math-220k",
        "sha": "e4e141ec9dea9f8326f4d347be56105859b2bd68", "license": "Apache-2.0",
        "shards": [f"all/train-{i:05d}-of-00020.parquet" for i in range(20)],
    },
    "math_finemath": {
        "name": "HuggingFaceTB/finemath", "config": "finemath-4plus", "split": "train",
        "url": "https://huggingface.co/datasets/HuggingFaceTB/finemath",
        "sha": "e92b25a616738fe95dc186b64dfb19f9c8525594", "license": "ODC-BY-1.0",
        "shards": [f"finemath-4plus/train-{i:05d}-of-00064.parquet" for i in range(64) if i >= 32] + [f"finemath-4plus/train-{i:05d}-of-00064.parquet" for i in range(32)],
    },
    "code": {
        "name": "codeparrot/codeparrot-clean", "config": None, "split": "train",
        "url": "https://huggingface.co/datasets/codeparrot/codeparrot-clean",
        "sha": "35a59fb025bc0a102f7d96eac09d145b896d487b",
        "license": "no top-level card license tag; per-row SPDX `license` field, filtered to permissive licenses",
        "shards": None,
    },
    "wiki": {
        "name": "wikimedia/wikipedia", "config": "20231101.en", "split": "train",
        "url": "https://huggingface.co/datasets/wikimedia/wikipedia",
        "sha": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa", "license": "CC-BY-SA-3.0 + GFDL",
        "shards": [f"20231101.en/train-{i:05d}-of-00041.parquet" for i in list(range(20, 41)) + list(range(20))],
    },
    "cosmopedia": {
        "name": "HuggingFaceTB/cosmopedia-v2", "config": "cosmopedia-v2", "split": "train",
        "url": "https://huggingface.co/datasets/HuggingFaceTB/cosmopedia-v2",
        "sha": "3ba9d605774198c5868892d7a8deda78031a781f", "license": "ODC-BY-1.0",
        "shards": [f"cosmopedia-v2/train-{i:05d}-of-00104.parquet" for i in list(range(50, 104)) + list(range(50))],
    },
    "chat": {
        "name": "HuggingFaceTB/smoltalk", "config": "all", "split": "train",
        "url": "https://huggingface.co/datasets/HuggingFaceTB/smoltalk",
        "sha": "5feaf2fd3ffca7c237fc38d1861bc30365d48ffa",
        "license": "README: new subsets Apache-2.0; existing public subsets under original licenses; no top-level license tag",
        "shards": [f"data/all/train-{i:05d}-of-00009.parquet" for i in range(9)],
    },
    "agent": {
        "name": "nvidia/Nemotron-SFT-Agentic-v4", "config": "default", "split": "tool_calling",
        "url": "https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v4",
        "sha": "18b60c5a9925a85b6c45a6b6ca53e57a18701a51", "license": "OpenMDW-1.1",
        "file": "data/tool_calling.jsonl",
    },
}
PLAIN = {"web", "rus", "math_openmath", "math_openr1", "math_finemath", "code", "wiki", "cosmopedia"}
PLAIN_COLUMNS = {
    "web": ["text"], "rus": ["text"], "math_finemath": ["text"], "wiki": ["text"],
    "cosmopedia": ["text"],
}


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


def batch_line_hashes(docs: list[bytes]) -> list[list[int]]:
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


def render_openmath(row) -> str:
    p = row.get("problem")
    s = row.get("generated_solution")
    a = row.get("expected_answer")
    p = "" if p is None else str(p)
    s = "" if s is None else str(s)
    if not p.strip() or not s.strip():
        raise ValueError("missing problem/solution")
    txt = p.rstrip() + "\n\nSolution:\n" + s.strip()
    if a is not None and str(a).strip():
        txt += "\n\nAnswer: " + str(a).strip()
    return txt


def render_openr1(row) -> str:
    p = row.get("problem")
    p = "" if p is None else str(p)
    body = ""
    msgs = row.get("messages")
    if isinstance(msgs, list):
        parts = []
        for m in msgs:
            if isinstance(m, dict) and m.get("role") == "assistant":
                c = m.get("content")
                if isinstance(c, str) and c.strip():
                    parts.append(c.strip())
        if parts:
            body = "\n\n".join(parts)
    if not body:
        s = row.get("solution")
        body = "" if s is None else str(s).strip()
    if not p.strip() or not body:
        raise ValueError("missing problem/solution")
    txt = p.rstrip() + "\n\nSolution:\n" + body
    a = row.get("answer")
    if a is not None and str(a).strip():
        txt += "\n\nAnswer: " + str(a).strip()
    return txt


def _hffs() -> HfFileSystem:
    global _FS
    if "_FS" not in globals():
        _FS = HfFileSystem()
    return _FS


def parquet_rows(repo: str, sha: str, shards: list[str], columns: list[str], batch_size: int = 512):
    fs = _hffs()
    for shard in shards:
        path = f"datasets/{repo}@{sha}/{shard}"
        with fs.open(path, "rb") as f:
            pf = pq.ParquetFile(f)
            for batch in pf.iter_batches(batch_size=batch_size, columns=columns):
                cols = {c: batch.column(c).to_pylist() for c in columns}
                n = batch.num_rows
                for i in range(n):
                    yield shard, {c: cols[c][i] for c in columns}


def download(url: str, local: Path) -> None:
    if local.exists() and local.stat().st_size > 0:
        return
    t0 = time.time()
    print(f"downloading {url} -> {local}", flush=True)
    tmp = local.with_suffix(local.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "dormouse-corpus-builder"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    tmp.rename(local)
    print(f"downloaded {local.name} {local.stat().st_size / 1e6:.1f}MB in {time.time() - t0:.1f}s", flush=True)


def iter_source(comp: str):
    src = SOURCES[comp]
    if comp in PLAIN_COLUMNS:
        cols = PLAIN_COLUMNS[comp]
        for shard, row in parquet_rows(src["name"], src["sha"], src["shards"], cols):
            yield row.get("text"), {"shard": shard}
    elif comp == "math_openmath":
        cols = ["problem", "generated_solution", "expected_answer"]
        for shard, row in parquet_rows(src["name"], src["sha"], src["shards"], cols):
            try:
                txt = render_openmath(row)
            except Exception:
                yield None, {"render_error": True, "shard": shard}
                continue
            yield txt, {"shard": shard}
    elif comp == "math_openr1":
        cols = ["problem", "solution", "answer", "messages"]
        for shard, row in parquet_rows(src["name"], src["sha"], src["shards"], cols):
            try:
                txt = render_openr1(row)
            except Exception:
                yield None, {"render_error": True, "shard": shard}
                continue
            yield txt, {"shard": shard}
    elif comp == "code":
        for shard_num in range(1, 55):
            shard = f"file-{shard_num:012d}.json.gz"
            local = DOWNLOADS / f"codeparrot_{shard_num:03d}.json.gz"
            url = f"https://huggingface.co/datasets/{src['name']}/resolve/{src['sha']}/{shard}"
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
    elif comp == "chat":
        for shard, row in parquet_rows(src["name"], src["sha"], src["shards"], ["messages"], batch_size=256):
            try:
                txt = render_chat(row.get("messages"))
            except Exception:
                yield None, {"render_error": True, "shard": shard}
                continue
            yield txt, {"shard": shard}
    elif comp == "agent":
        url = f"https://huggingface.co/datasets/{src['name']}/resolve/{src['sha']}/{src['file']}"
        print(f"streaming {url}", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "dormouse-corpus-builder"})
        with urllib.request.urlopen(req, timeout=120) as r:
            for line in r:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    yield None, {"render_error": True, "shard": src["file"]}
                    continue
                try:
                    txt = render_agent(row)
                except Exception:
                    yield None, {"render_error": True, "shard": src["file"]}
                    continue
                yield txt, {"shard": src["file"]}
    else:
        raise KeyError(comp)


def count_hits_for_docs(sorted_arr: np.ndarray, hash_lists: list[list[int]]):
    sizes = [len(h) for h in hash_lists]
    total = sum(sizes)
    counts = [0] * len(hash_lists)
    if total == 0 or sorted_arr.size == 0:
        return counts
    flat = np.fromiter((h for hs in hash_lists for h in hs), dtype=np.uint64, count=total)
    idx = np.searchsorted(sorted_arr, flat)
    valid = idx < sorted_arr.size
    hit = np.zeros(total, dtype=bool)
    hit[valid] = sorted_arr[idx[valid]] == flat[valid]
    cum = np.concatenate(([0], np.cumsum(hit, dtype=np.int64).astype(np.int64)))
    pos = 0
    for i, s in enumerate(sizes):
        counts[i] = int(cum[pos + s] - cum[pos])
        pos += s
    return counts


def build_component(comp: str, tok: Tokenizer, forbidden_train: np.ndarray, forbidden_heldout: np.ndarray,
                    seen_docs: set[str], seen_shingles: set[int]) -> None:
    target = TARGETS[comp]
    src_meta = SOURCES[comp]
    end_marker_bytes = len(tok.decode([END_ID], skip_special_tokens=False).encode("utf-8"))
    out_path = OUT / f"{comp}.bin"
    f = open(out_path, "wb")
    stats: dict = {
        "component": comp,
        "target_tokens": target,
        "tokens": 0,
        "docs": 0,
        "text_bytes": 0,
        "raw_rows": 0,
        "skipped": Counter(),
        "source": src_meta,
        "license_counts": Counter(),
        "shards_used": [],
    }
    marker_counts = {str(i): 0 for i in range(32768, VOCAB_SIZE)}
    t0 = time.time()
    last_log = t0
    max_bytes = 1_000_000 if comp in PLAIN else 2_000_000
    min_bytes = 200 if comp in PLAIN else 100
    raw_batch: list[tuple[str | None, dict]] = []

    def flush_batch():
        nonlocal raw_batch, last_log
        if not raw_batch:
            return
        batch = raw_batch
        raw_batch = []
        candidates: list[bytes] = []
        for text, meta in batch:
            stats["raw_rows"] += 1
            shard = meta.get("shard")
            if shard and shard not in stats["shards_used"]:
                stats["shards_used"].append(shard)
            if text is None:
                stats["skipped"]["render_error"] += 1
                continue
            if not isinstance(text, str):
                stats["skipped"]["not_str"] += 1
                continue
            if comp == "code":
                lic = (meta.get("license") or "").strip().lower()
                stats["license_counts"][lic or "<empty>"] += 1
                if meta.get("autogenerated") is True:
                    stats["skipped"]["autogenerated"] += 1
                    continue
                if lic not in PERMISSIVE_CODE_LICENSES:
                    stats["skipped"]["license_filter"] += 1
                    continue
            if comp in PLAIN and any(m in text for m in SPECIAL_LITERALS):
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
            candidates.append(b)
        if not candidates:
            return
        hash_lists = batch_line_hashes(candidates)
        train_counts = count_hits_for_docs(forbidden_train, hash_lists)
        held_counts = count_hits_for_docs(forbidden_heldout, hash_lists)
        kept: list[tuple[bytes, str]] = []
        extra = end_marker_bytes if comp in PLAIN else 0
        for b, hs, train_hits, held_hits in zip(candidates, hash_lists, train_counts, held_counts):
            sha = hashlib.sha256(b).hexdigest()
            if sha in seen_docs:
                stats["skipped"]["exact_dup"] += 1
                continue
            if held_hits >= 1:
                stats["skipped"]["heldout_shingle"] += 1
                continue
            if train_hits >= 2 or (train_hits >= 1 and (len(hs) <= 2 or len(b) < 1024)):
                stats["skipped"]["train_shingle"] += 1
                continue
            hits = 0
            for h in hs:
                if h in seen_shingles:
                    hits += 1
                    if hits >= 2:
                        break
            if hits >= 2 or (hits >= 1 and (len(hs) <= 2 or len(b) < 1024)):
                stats["skipped"]["internal_shingle"] += 1
                continue
            seen_docs.add(sha)
            seen_shingles.update(hs)
            kept.append((b, b.decode("utf-8")))
        if not kept:
            return
        texts = [t for _, t in kept]
        encodings = tok.encode_batch(texts, add_special_tokens=False)
        for (b, _), enc in zip(kept, encodings):
            if stats["tokens"] >= target:
                break
            ids = enc.ids
            if comp in PLAIN:
                ids = ids + [END_ID]
            if not ids:
                continue
            arr = np.asarray(ids, dtype=np.uint16)
            if int(arr.max()) >= VOCAB_SIZE:
                raise RuntimeError(f"token id {int(arr.max())} >= vocab {VOCAB_SIZE}")
            arr.tofile(f)
            stats["tokens"] += int(arr.size)
            stats["docs"] += 1
            stats["text_bytes"] += len(b) + extra
            special = arr[arr >= 32768]
            if special.size:
                uniq, cnt = np.unique(special, return_counts=True)
                for u, c in zip(uniq.tolist(), cnt.tolist()):
                    key = str(u)
                    if key in marker_counts:
                        marker_counts[key] += int(c)
        now = time.time()
        if now - last_log > 10:
            print(
                f"[{comp}] tokens={stats['tokens'] / 1e6:.2f}M docs={stats['docs']} "
                f"raw={stats['raw_rows']} skipped={dict(stats['skipped'])} "
                f"rate={stats['tokens'] / max(now - t0, 1e-9) / 1e3:.0f}k tok/s",
                flush=True,
            )
            last_log = now

    for text, meta in iter_source(comp):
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
    (TMP / f"stats_{comp}.json").write_text(json.dumps(stats, indent=2))
    print(
        f"DONE {comp}: tokens={stats['tokens']} docs={stats['docs']} bytes={out_path.stat().st_size} "
        f"bpt={stats['bytes_per_token']:.4f} skipped={stats['skipped']} elapsed={stats['elapsed_s']:.1f}s",
        flush=True,
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def marker_scan(path: Path):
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


def fetch_shard_hashes(repo: str) -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        url = f"https://huggingface.co/api/datasets/{repo}?blobs=true"
        req = urllib.request.Request(url, headers={"User-Agent": "dormouse-corpus-builder"})
        with urllib.request.urlopen(req, timeout=60) as r:
            j = json.load(r)
        for s in j.get("siblings", []):
            name = s.get("rfilename")
            sha = (s.get("lfs") or {}).get("sha256")
            if name and sha:
                out[name] = sha
    except Exception as e:
        print(f"warning: cannot fetch shard hashes for {repo}: {e}", flush=True)
    return out


def build_manifest() -> None:
    tok_sha = sha256_file(TOKENIZER_PATH)
    components = {}
    combined = hashlib.sha256()
    total_tokens = total_bytes = total_docs = total_text_bytes = 0
    source_entries = []
    all_shards = {}
    for comp in ORDER:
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
            raise RuntimeError(f"{comp}: max id {max_id} >= vocab {VOCAB_SIZE}")
        if markers.get("32772", 0) != 0:
            raise RuntimeError(f"{comp}: retired <|result|> id 32772 present")
        if tokens != stats["tokens"]:
            raise RuntimeError(f"{comp}: tokens {tokens} != stats {stats['tokens']}")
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
        total_text_bytes += stats["text_bytes"]
        src = stats["source"]
        if src["name"] not in all_shards:
            all_shards[src["name"]] = fetch_shard_hashes(src["name"])
        used_shards = stats.get("shards_used") or []
        shard_hashes = {s: all_shards[src["name"]].get(s) for s in used_shards}
        source_block = {
            "name": src["name"],
            "config": src["config"],
            "split": src["split"],
            "url": src["url"],
            "sha": src["sha"],
            "license": src["license"],
            "shards_used": used_shards,
            "shard_lfs_sha256": shard_hashes,
            "tokens": tokens,
            "documents": stats["docs"],
        }
        if src.get("note"):
            source_block["note"] = src["note"]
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
            "bytes_per_token_method": "sum UTF-8 bytes of written documents (+7 bytes per appended <|end|> for plain components) / tokens",
            "tokenizer": TOKENIZER_PATH.name,
            "tokenizer_sha": tok_sha,
            "vocab_size": VOCAB_SIZE,
            "marker_token_counts": markers,
            "source": source_block,
            "sources": [{
                "name": src["name"],
                "share": 1.0,
                "tokens": tokens,
                "documents": stats["docs"],
            }],
            "mix_target_share": stats["target_tokens"] / TOTAL_TARGET,
            "skipped": stats["skipped"],
            "raw_rows": stats["raw_rows"],
            "elapsed_s": stats["elapsed_s"],
        }
        if comp == "code":
            comp_manifest["source"]["license_counts_raw"] = stats.get("license_counts", {})
        (OUT / f"{comp}.bin.json").write_text(json.dumps(comp_manifest, indent=2) + "\n")
        components[comp] = comp_manifest
        source_entries.append({
            "name": src["name"],
            "component": comp,
            "share": 0.0,
            "tokens": tokens,
            "documents": stats["docs"],
            "url": src["url"],
            "sha": src["sha"],
            "license": src["license"],
            "config": src["config"],
            "split": src["split"],
            "shards_used": used_shards,
            "shard_lfs_sha256": shard_hashes,
            **({"note": src["note"]} if src.get("note") else {}),
        })
    for e in source_entries:
        e["share"] = e["tokens"] / total_tokens
    manifest = {
        "schema": "dormouse-pretrain-corpus-v3",
        "name": "corpus-v3-hard-mix",
        "kind": "pretrain",
        "status": "ready",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tokenizer": TOKENIZER_PATH.name,
        "tokenizer_sha": tok_sha,
        "vocab_size": VOCAB_SIZE,
        "dtype": "uint16",
        "tokens": total_tokens,
        "file_bytes": total_bytes,
        "bytes_per_token": total_text_bytes / total_tokens,
        "sha256": combined.hexdigest(),
        "sha256_note": "sha256 of concatenation of component bins in order: " + ", ".join(ORDER),
        "documents": total_docs,
        "mix_target": {c: TARGETS[c] / TOTAL_TARGET for c in ORDER},
        "mix_groups_target": {
            "web_en": 0.15, "rus": 0.06, "math_total": 0.33,
            "code": 0.16, "knowledge_total": 0.22, "chat_agent_total": 0.08,
        },
        "mix_actual": {c: components[c]["tokens"] / total_tokens for c in ORDER},
        "sources": source_entries,
        "components": components,
        "attempted_sources": [{
            "name": "nvidia/Nemotron-CC-Math-v1",
            "url": "https://huggingface.co/datasets/nvidia/Nemotron-CC-Math-v1",
            "sha": "f0fd1110231866c0b74b45b7d372994a019cae12",
            "config_attempted": "4plus",
            "status": "unavailable",
            "reason": "HTTP 401 on resolve URL: dataset is gated (auto) and no HF_TOKEN was present in the environment",
            "replacement": "nvidia/OpenMathReasoning config cot for the 19% math slot",
        }],
        "tokenizer_verification": {
            "tokenizer32k_special_sha": tok_sha,
            "note": "same tokenizer file as corpus-v2; special ids 32768..32772; retired <|result|> (32772) count is 0 in every bin",
        },
        "dedup": {
            "method": "exact doc sha256 + every 64-byte line-start shingle (doc-start included), per component (as in v2; no cross-component dedup)",
            "forbidden": {
                "train_bin": str(ROOT / "data-pretrain-bound" / "train.bin"),
                "heldout_bin": str(ROOT / "data-eval-contract" / "heldout.bin"),
                "train_shingles": int(np.load(FORBIDDEN_TRAIN).size),
                "heldout_shingles": int(np.load(FORBIDDEN_HELDOUT).size),
                "train_drop_rule": ">=2 hits or (>=1 hit and (<=2 shingles or <1024 bytes))",
                "heldout_drop_rule": ">=1 hit",
            },
            "internal_drop_rule": ">=2 hits or (>=1 hit and (<=2 shingles or <1024 bytes))",
            "skipped_total_by_component": {c: components[c]["skipped"] for c in ORDER},
        },
        "filters": {
            "utf8_strict": True,
            "min_bytes": {"plain": 200, "chat": 100, "agent": 100},
            "max_bytes": {"plain": 1000000, "chat": 2000000, "agent": 2000000},
            "null_byte": "skipped",
            "replacement_char": "skipped",
            "special_marker_literals": "skipped in plain raw text to prevent marker injection; chat/agent rendered with explicit markers",
            "code_extra": "autogenerated==True skipped; per-row license filtered to permissive set",
        },
    }
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({
        "tokens": total_tokens,
        "bytes": total_bytes,
        "GB": total_bytes / 1e9,
        "docs": total_docs,
        "components": {c: {"tokens": components[c]["tokens"], "share": components[c]["tokens"] / total_tokens,
                           "bytes": components[c]["file_bytes"], "sha256": components[c]["sha256"]} for c in ORDER},
    }, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["all", "component", "manifest"])
    ap.add_argument("name", nargs="?", choices=ORDER)
    args = ap.parse_args()
    if args.stage in ("all", "component"):
        forbidden_train = np.load(FORBIDDEN_TRAIN)
        forbidden_heldout = np.load(FORBIDDEN_HELDOUT)
        tok = Tokenizer.from_file(str(TOKENIZER_PATH))
        seen_docs: set[str] = set()
        seen_shingles: set[int] = set()
        if args.stage == "component":
            if not args.name:
                ap.error("component needs a name")
            names = [args.name]
        else:
            names = ORDER
        for comp in names:
            print(f"=== building {comp} target={TARGETS[comp]} ===", flush=True)
            build_component(comp, tok, forbidden_train, forbidden_heldout, seen_docs, seen_shingles)
        if args.stage == "all":
            build_manifest()
    else:
        build_manifest()


if __name__ == "__main__":
    main()

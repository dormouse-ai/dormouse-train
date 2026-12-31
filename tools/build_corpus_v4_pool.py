"""Download/stream new public data for Corpus v4, dedup vs Corpus v3 + eval, save raw + bin.

Sources (new shards not used in Corpus v3 where applicable):
  web             FineWeb-Edu sample-10BT 001_00000.parquet (streamed)
  rus             FineWeb-2 rus_Cyrl train/001_00021.parquet (streamed)
  code            codeparrot-clean file-000000000004.json.gz (local download)
  math_openr1     OpenR1-Math-220k all/train-00004-of-00020.parquet (local)
  math_openwebmath open-web-math data/train-00000-of-00114-*.parquet (local)
  cosmopedia      cosmopedia-v2 train-00051-of-00104.parquet (streamed)

Dedup: strict UTF-8 + length/NUL/replacement/control filters + special-literal filter for
plain/code, code license filter; exact sha256 internal; 64-byte line-start shingles
against data-corpus-v3 (>=2 hits, or >=1 if short) and eval-contract (>=1). Same
rule/hash as build_corpus_v3. Writes:
  train/data-corpus-v4-raw/<comp>.jsonl.gz
  train/data-corpus-v4/<comp>.bin (uint32 LE, tokenizer128k_v4, <|end|> per doc)
  train/data-corpus-v4/train.bin (component concatenation)
  train/data-corpus-v4/MANIFEST.json
"""
from __future__ import annotations

import gzip
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from tokenizers import Tokenizer

ROOT = Path("/home/sehaxe/dormouse2/train")
sys.path.insert(0, str(ROOT / "tools"))
import build_corpus_v3 as v3  # noqa: E402

WORK = Path("/tmp/opencode/corpusv4")
DL = WORK / "dl"
RAW_OUT = ROOT / "data-corpus-v4-raw"
BIN_OUT = ROOT / "data-corpus-v4"
RAW_OUT.mkdir(parents=True, exist_ok=True)
BIN_OUT.mkdir(parents=True, exist_ok=True)
TOK_PATH = ROOT / "tokenizer128k_v4.json"
VOCAB = 131072
PERMISSIVE = v3.PERMISSIVE_CODE_LICENSES
SPECIAL_LITERALS = v3.SPECIAL_LITERALS
BASE_SPECIALS = ("<pad>", "<s>", "</s>", "<|user|>", "<|assistant|>", "<|end|>",
                 "<|tool|>", "<|result|>", "<tool_call>", "</tool_call>",
                 "<|system|>", "<|think|>", "<|/think|>")

FINEWEBEDU_SHA = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
FINEWEB2_SHA = "af9c13333eb981300149d5ca60a8e9d659b276b9"
COSMO_SHA = "3ba9d605774198c5868892d7a8deda78031a781f"
CP_SHA = "35a59fb025bc0a102f7d96eac09d145b896d487b"
OR1_SHA = "e4e141ec9dea9f8326f4d347be56105859b2bd68"
OWM_SHA = "fde8ef8de230"

COMPONENTS = {
    "web": {
        "kind": "remote_parquet", "columns": ["text"],
        "repo": "HuggingFaceFW/fineweb-edu", "sha": FINEWEBEDU_SHA,
        "config": "sample-10BT", "split": "train",
        "shard": "sample/10BT/001_00000.parquet", "cap_mb": 320,
        "license": "ODC-BY-1.0",
        "url": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu",
    },
    "rus": {
        "kind": "remote_parquet", "columns": ["text"],
        "repo": "HuggingFaceFW/fineweb-2", "sha": FINEWEB2_SHA,
        "config": "rus_Cyrl", "split": "train",
        "shard": "data/rus_Cyrl/train/001_00021.parquet", "cap_mb": 180,
        "license": "ODC-BY-1.0",
        "url": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-2",
    },
    "code": {
        "kind": "local_jsonl_gz", "path": str(DL / "codeparrot-004.json.gz"),
        "repo": "codeparrot/codeparrot-clean", "sha": CP_SHA,
        "config": None, "split": "train", "shard": "file-000000000004.json.gz",
        "cap_mb": 220, "license": "per-row SPDX, permissive-filtered",
        "url": "https://huggingface.co/datasets/codeparrot/codeparrot-clean",
    },
    "math_openr1": {
        "kind": "local_parquet", "columns": ["problem", "solution", "answer", "messages"],
        "path": str(DL / "openr1-train-004.parquet"),
        "repo": "open-r1/OpenR1-Math-220k", "sha": OR1_SHA,
        "config": "all", "split": "train", "shard": "all/train-00004-of-00020.parquet",
        "cap_mb": 160, "license": "Apache-2.0",
        "url": "https://huggingface.co/datasets/open-r1/OpenR1-Math-220k",
    },
    "math_openwebmath": {
        "kind": "local_parquet", "columns": ["text"],
        "path": str(DL / "openwebmath-000.parquet"),
        "repo": "open-web-math/open-web-math", "sha": OWM_SHA,
        "config": None, "split": "train",
        "shard": "data/train-00000-of-00114-5a023365406cb9c4.parquet",
        "cap_mb": 180, "license": "unknown/no card license tag (check before ship)",
        "url": "https://huggingface.co/datasets/open-web-math/open-web-math",
    },
    "cosmopedia": {
        "kind": "remote_parquet", "columns": ["text"],
        "repo": "HuggingFaceTB/cosmopedia-v2", "sha": COSMO_SHA,
        "config": "cosmopedia-v2", "split": "train",
        "shard": "cosmopedia-v2/train-00051-of-00104.parquet", "cap_mb": 70,
        "license": "ODC-BY-1.0",
        "url": "https://huggingface.co/datasets/HuggingFaceTB/cosmopedia-v2",
    },
}
ORDER = list(COMPONENTS)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def size_of(s: dict) -> int:
    return int(s.get("size") or (s.get("lfs") or {}).get("size") or 0)


def source_size(repo: str, shard: str) -> int:
    try:
        import urllib.request

        req = urllib.request.Request(
            f"https://huggingface.co/api/datasets/{repo}?blobs=true",
            headers={"User-Agent": "dormouse-corpus-builder"},
        )
        with urllib.request.urlopen(req, timeout=60) as f:
            j = json.load(f)
        for s in j.get("siblings", []):
            if s.get("rfilename") == shard:
                return size_of(s)
    except Exception:
        pass
    return 0


def iter_docs(comp: str):
    meta = COMPONENTS[comp]
    kind = meta["kind"]
    if kind in ("remote_parquet", "local_parquet"):
        if kind == "remote_parquet":
            fs = HfFileSystem()
            path = f"datasets/{meta['repo']}@{meta['sha']}/{meta['shard']}"
            ctx = fs.open(path, "rb")
        else:
            ctx = open(meta["path"], "rb")
        with ctx as f:
            pf = pq.ParquetFile(f)
            cols = meta["columns"]
            for batch in pf.iter_batches(batch_size=256, columns=cols):
                data = {c: batch.column(c).to_pylist() for c in cols}
                for i in range(batch.num_rows):
                    row = {c: data[c][i] for c in cols}
                    if comp == "math_openr1":
                        try:
                            txt = v3.render_openr1(row)
                        except Exception:
                            yield None, {"render_error": True}
                            continue
                    else:
                        txt = row.get("text")
                    yield txt, {}
    elif kind == "local_jsonl_gz":
        with gzip.open(meta["path"], "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                yield row.get("content"), {
                    "license": row.get("license"), "autogenerated": row.get("autogenerated")
                }
    else:
        raise KeyError(kind)


def main() -> None:
    t_all = time.time()
    tok = Tokenizer.from_file(str(TOK_PATH))
    end_id = tok.token_to_id("<|end|>")
    assert end_id is not None and end_id < VOCAB
    end_bytes = len(tok.decode([end_id], skip_special_tokens=False).encode("utf-8"))
    forbidden_v3 = np.load(WORK / "forbidden_v3.npy")
    forbidden_eval = np.load(WORK / "forbidden_eval.npy")
    log(f"tok vocab={tok.get_vocab_size(with_added_tokens=True)} end_id={end_id}; "
        f"forbidden v3={forbidden_v3.size} eval={forbidden_eval.size}")

    manifest = {
        "schema": "corpus-v4-pool-manifest-v1",
        "name": "corpus-v4-raw-pool",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "kind": "pretrain-pool",
        "note": (
            "New public-data pool for Corpus v4 (not the final mix). Tokenized with "
            "tokenizer128k_v4.json (vocab 131072) -> uint32 LE bins because 131072 > uint16."
        ),
        "tokenizer": {
            "path": str(TOK_PATH),
            "sha256": hashlib.sha256(TOK_PATH.read_bytes()).hexdigest(),
            "vocab_with_added": tok.get_vocab_size(with_added_tokens=True),
            "dtype": "uint32",
            "byteorder": "little",
            "end_id": end_id,
        },
        "dedup": {
            "method": "exact sha256 + 64-byte line-start shingles (hash64_at), same as Corpus v3",
            "forbidden_v3_shingles": int(forbidden_v3.size),
            "forbidden_eval_shingles": int(forbidden_eval.size),
            "eval_rule": ">=1 shingle drops",
            "v3_rule": ">=2 shingles drop, or >=1 if doc has <=2 shingles or <1024 bytes",
            "internal_rule": "exact sha256 + same shingle rule against earlier kept docs",
        },
        "components": {},
    }

    for comp in ORDER:
        meta = COMPONENTS[comp]
        cap = meta["cap_mb"] * 1_000_000
        raw_path = RAW_OUT / f"{comp}.jsonl.gz"
        bin_path = BIN_OUT / f"{comp}.bin"
        stats = {
            "component": comp, "cap_text_bytes": cap, "raw_rows": 0, "raw_text_bytes": 0,
            "docs": 0, "tokens": 0, "text_bytes": 0, "skipped": Counter(),
            "dedup": Counter(), "source": {
                k: meta[k] for k in ("repo", "sha", "config", "split", "shard", "license", "url")
            },
        }
        seen_docs: set[str] = set()
        seen_shingles: set[int] = set()
        batch: list[tuple[str | None, dict]] = []
        fraw = gzip.open(raw_path, "wt", encoding="utf-8", compresslevel=6)
        fbin = open(bin_path, "wb")
        t0 = time.time()

        def flush() -> None:
            if not batch:
                return
            items = batch[:]
            batch.clear()
            candidates: list[bytes] = []
            for text, m in items:
                stats["raw_rows"] += 1
                if text is None:
                    stats["skipped"]["render_error"] += 1
                    continue
                if not isinstance(text, str):
                    stats["skipped"]["not_str"] += 1
                    continue
                if comp == "code":
                    lic = (m.get("license") or "").strip().lower()
                    if m.get("autogenerated") is True:
                        stats["skipped"]["autogenerated"] += 1
                        continue
                    if lic not in PERMISSIVE:
                        stats["skipped"]["license_filter"] += 1
                        continue
                if any(s in text for s in SPECIAL_LITERALS):
                    stats["skipped"]["special_marker"] += 1
                    continue
                try:
                    b = text.encode("utf-8", errors="strict")
                except UnicodeEncodeError:
                    stats["skipped"]["bad_utf8"] += 1
                    continue
                if len(b) < 200:
                    stats["skipped"]["min_len"] += 1
                    continue
                if len(b) > 1_000_000:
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
                stats["raw_text_bytes"] += len(b)
                candidates.append(b)
            if not candidates:
                return
            hash_lists = v3.batch_line_hashes(candidates)
            v3_hits = v3.count_hits_for_docs(forbidden_v3, hash_lists)
            ev_hits = v3.count_hits_for_docs(forbidden_eval, hash_lists)
            kept: list[tuple[bytes, str, list[int]]] = []
            for b, hs, v3h, evh in zip(candidates, hash_lists, v3_hits, ev_hits):
                sha = hashlib.sha256(b).hexdigest()
                if sha in seen_docs:
                    stats["dedup"]["exact_internal"] += 1
                    continue
                if evh >= 1:
                    stats["dedup"]["eval_shingle"] += 1
                    continue
                if v3h >= 2 or (v3h >= 1 and (len(hs) <= 2 or len(b) < 1024)):
                    stats["dedup"]["v3_shingle"] += 1
                    continue
                hits = 0
                for h in hs:
                    if h in seen_shingles:
                        hits += 1
                        if hits >= 2:
                            break
                if hits >= 2 or (hits >= 1 and (len(hs) <= 2 or len(b) < 1024)):
                    stats["dedup"]["internal_shingle"] += 1
                    continue
                seen_docs.add(sha)
                seen_shingles.update(hs)
                kept.append((b, b.decode("utf-8"), hs))
            if not kept:
                return
            texts = [t for _, t, _ in kept]
            encs = tok.encode_batch(texts, add_special_tokens=False)
            for (b, txt, _), enc in zip(kept, encs):
                ids = enc.ids + [end_id]
                arr = np.asarray(ids, dtype="<u4")
                if int(arr.max()) >= VOCAB:
                    raise RuntimeError(f"token id {int(arr.max())} >= vocab {VOCAB}")
                arr.tofile(fbin)
                stats["tokens"] += int(arr.size)
                stats["docs"] += 1
                stats["text_bytes"] += len(b) + end_bytes
                fraw.write(json.dumps(
                    {"source": comp, "shard": meta["shard"], "bytes": len(b), "text": txt},
                    ensure_ascii=False,
                ) + "\n")

        for text, m in iter_docs(comp):
            batch.append((text, m))
            if len(batch) >= 256:
                flush()
            if stats["raw_text_bytes"] >= cap:
                break
        if stats["raw_text_bytes"] < cap and batch:
            flush()
        fraw.close()
        fbin.close()
        stats["skipped"] = dict(stats["skipped"])
        stats["dedup"] = dict(stats["dedup"])
        stats["bin_bytes"] = bin_path.stat().st_size
        stats["bpt"] = stats["text_bytes"] / max(stats["tokens"], 1)
        stats["sha256_bin"] = v3.sha256_file(bin_path)
        stats["raw_gz_bytes"] = raw_path.stat().st_size
        stats["raw_gz_sha256"] = v3.sha256_file(raw_path)
        stats["source_file_bytes"] = source_size(meta["repo"], meta["shard"])
        stats["elapsed_s"] = round(time.time() - t0, 1)
        manifest["components"][comp] = stats
        log(f"DONE {comp}: tokens={stats['tokens']:,} docs={stats['docs']} "
            f"bpt={stats['bpt']:.3f} bin={stats['bin_bytes']/1e6:.0f}MB "
            f"raw_gz={stats['raw_gz_bytes']/1e6:.0f}MB skip={stats['skipped']} "
            f"dedup={stats['dedup']} {stats['elapsed_s']:.0f}s")

    # combined train.bin (component concatenation) + totals
    comb = BIN_OUT / "train.bin"
    h = hashlib.sha256()
    with open(comb, "wb") as out:
        for comp in ORDER:
            data = (BIN_OUT / f"{comp}.bin").read_bytes()
            out.write(data)
            h.update(data)
    tot_tokens = sum(c["tokens"] for c in manifest["components"].values())
    tot_docs = sum(c["docs"] for c in manifest["components"].values())
    tot_text = sum(c["text_bytes"] for c in manifest["components"].values())
    manifest["totals"] = {
        "components": len(ORDER), "tokens": tot_tokens, "docs": tot_docs,
        "text_bytes": tot_text, "bin_bytes": comb.stat().st_size,
        "bytes_per_token": tot_text / max(tot_tokens, 1),
        "sha256_train_bin": h.hexdigest(),
        "raw_gz_bytes_total": sum(c["raw_gz_bytes"] for c in manifest["components"].values()),
    }
    manifest["elapsed_s"] = round(time.time() - t_all, 1)
    (BIN_OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    (RAW_OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    log("TOTALS " + json.dumps(manifest["totals"]))


if __name__ == "__main__":
    main()

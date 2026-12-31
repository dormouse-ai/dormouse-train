"""R21 data-quality A/B probe: pool + scorer + pairing proof, no training.

Spec: research/RESEARCH50-data-quality.md §4 (decisive A/B, fixed 32.768M
tokens/arm, dedup off) and its cheapest-next-step (§5 tail): prove pool access
and score column on one shard before launching the 3.6 GPU-h A/B.

What this proves, on one local DCLM shard:
1. Pool: inventory of raw (non-hard15) shards actually on disk, paths + sizes,
   and a measured token estimate for the pool (full-shard doc/byte count times
   strided tokenizer counts, extrapolated over the shard count: ESTIMATE).
2. Scorer: the spec'd primary is FineWeb-Edu educational_score >= 3 (precomputed
   column on FineWeb, or the Snowflake-arctic-embed linear classifier). This
   tool searches the HF caches for both. If absent it reports BLOCKED-WEIGHTS
   with the exact missing artifacts and does NOT silently substitute a
   heuristic. It then uses, openly labelled, the §4.1 fallback scorer when the
   pool carries it precomputed: the DCLM fastText
   (OpenHermes-2.5 + r/ELI5 vs RefinedWeb) probability column, top-decile keep.
3. Pairing: seeded random arm and filtered arm built from the same scanned
   docs to the same exact trainer-token target (tokenizer32k counts), disjoint
   by construction.

No downloads, no training. GPU: only the (absent) classifier path would use
one; it pins the freest GPU only when other processes hold < 2 GiB there,
else CPU. Disk: refuses to write output when free space drops under 3 GiB.

    .venv/bin/python tools/data_quality_probe.py --out /tmp/opencode/r21.json
    .venv/bin/python tools/data_quality_probe.py --shard .../shard_00000000_processed.jsonl.zst \
        --arm-tokens 1000000 --emit-arms /tmp/opencode/r21-arms
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

MNT = Path("/mnt/e43497ab-0ff2-45b4-b45f-28de3339a53e")
POOL_DIR = MNT / "dormouse-datasets/dclm/global-shard_01_of_10/local-shard_0_of_10"
REPO = Path(__file__).resolve().parent.parent
TOKENIZER_JSON = REPO / "tokenizer32k.json"
EDU_COLUMN = "educational_score"
DCLM_COLUMN = "fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train_prob"
FALLBACK_COLUMNS = (EDU_COLUMN, DCLM_COLUMN)
# RESEARCH50 §4.2 training arithmetic (DEDUP-AB.md solo median 15,183 tok/s).
AB_TOKENS_PER_ARM = 32_768_000
AB_RUNS = 6  # 2 arms x 3 paired seeds
AB_TOK_S = 15_183
POOL_TOKENS_SPEC = 378_000_000  # §4.1: 32.768M / 0.087 keep rate
MIN_FREE_BYTES = 3 * 1024**3
# --build-arms (R21 fallback build): derived output on the writable /mnt pool volume.
ARMS_OUT_DEFAULT = MNT / "dormouse-datasets/data-quality-ab-r21"
ARMS_TOKENS = 32_768_000
HELDOUT_TOKENS = 1_000_000
HELDOUT_SEED = 7001
#: §6 measured: 5,286 text bytes/doc and 1,311.8 tok/doc on shard 0 -> 4.03 B/tok.
#: Used only to decide when candidate estimates are large enough; selection uses exact counts.
EST_BYTES_PER_TOKEN = 4.03
RAND_LOTTERY_P = 0.08
HELD_LOTTERY_P = 0.01
WALL_CAP_S = 45 * 60


def pct(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    return sorted_vals[min(len(sorted_vals) - 1, int(q * len(sorted_vals)))]


def gpu_snapshot() -> list[dict[str, object]]:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        ).stdout.strip()
    except Exception:
        return []
    rows = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 5:
            rows.append(
                {
                    "index": int(parts[0]),
                    "name": parts[1],
                    "used_mib": int(parts[2]),
                    "total_mib": int(parts[3]),
                    "util_pct": int(parts[4]),
                }
            )
    return rows


def pick_gpu(rows: list[dict[str, object]]) -> int | None:
    """Freest GPU, only when other processes hold < 2 GiB on it (task rule)."""
    ok = [r for r in rows if int(r["used_mib"]) < 2048]
    return int(min(ok, key=lambda r: int(r["used_mib"]))["index"]) if ok else None


def inventory() -> dict[str, object]:
    def tree(p: Path, suffixes: tuple[str, ...]) -> dict[str, object]:
        files = [f for f in p.glob("*") if f.is_file()] if p.is_dir() else []
        picked = [f for f in files if f.suffix in suffixes] or files
        return {
            "path": str(p),
            "exists": p.exists(),
            "files": len(picked),
            "bytes": sum(f.stat().st_size for f in picked),
        }

    caches = []
    for root in (Path.home() / ".cache/huggingface/hub", MNT / "hf-home/hub"):
        if root.is_dir():
            caches += [str(d) for d in sorted(root.iterdir()) if d.is_dir()]
    return {
        "dclm_pool": tree(POOL_DIR, (".zst",)),
        "fw2_rus_parquet_excluded_ru": tree(
            MNT / "dormouse-datasets/fw2_rus/data/rus_Cyrl/train", (".parquet",)
        ),
        "hard15_bytes_excluded_filtered": tree(MNT / "data-bytes-final", (".bytes",)),
        "hf_cache_dataset_dirs": caches,
    }


def primary_scorer_status() -> dict[str, object]:
    """FineWeb-Edu classifier weights / edu-score shards in local HF caches."""
    roots = [Path.home() / ".cache/huggingface", MNT / "hf-home"]
    hits: list[str] = []
    for root in roots:
        if not root.is_dir():
            continue
        for hit in root.rglob("*"):
            name = hit.name.lower()
            if any(k in name for k in ("arctic", "snowflake", "fineweb-edu-classifier")) or (
                hit.is_file()
                and hit.suffix in (".safetensors", ".bin")
                and "fineweb" in str(hit).lower()
            ):
                hits.append(str(hit))
    edu_cache = [
        c
        for c in inventory()["hf_cache_dataset_dirs"]  # type: ignore[arg-type]
        if "fineweb-edu" in c
    ]
    blobs: dict[str, int] = {}
    for cache in edu_cache:
        for blob in (Path(cache) / "blobs").glob("*") if (Path(cache) / "blobs").is_dir() else []:
            blobs[str(blob)] = blob.stat().st_size
    blocked = not hits
    return {
        "scorer_spec": "RESEARCH50 §1.1/§2/§4.1: FineWeb-Edu educational_score >= 3 "
        "(precomputed column) or Snowflake-arctic-embed linear classifier",
        "status": "BLOCKED-WEIGHTS" if blocked else "WEIGHTS-FOUND",
        "weight_hits": hits,
        "fineweb_edu_cache_blobs_bytes": blobs,
        "missing_artifacts": [
            "Snowflake arctic-embed weights (model.safetensors) in any HF cache",
            "FineWeb-Edu linear classifier head weights",
            "FineWeb sample shards carrying the educational_score column "
            "(HuggingFaceFW/fineweb-edu cache holds only a 26,354 B README blob)",
        ]
        if blocked
        else [],
    }


def scan_shard(shard: Path, encode_cap: int, max_docs: int) -> dict[str, object]:
    t0 = time.time()
    scores: list[float] = []
    used_column = None
    docs = text_bytes = 0
    kept_texts: list[str] = []
    kept_meta: list[dict[str, object]] = []
    stride = 2  # every 2nd doc: sample spans the shard, not only its head
    with subprocess.Popen(["zstd", "-dc", str(shard)], stdout=subprocess.PIPE) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            try:
                row = json.loads(line)
            except Exception:
                continue
            text = row.get("text")
            if not isinstance(text, str) or not text:
                continue
            docs += 1
            text_bytes += len(text.encode("utf-8", "ignore"))
            col = next((c for c in FALLBACK_COLUMNS if isinstance(row.get(c), (int, float))), None)
            if col is not None:
                used_column = col
                scores.append(float(row[col]))
            if docs % stride == 0 and len(kept_texts) < encode_cap:
                kept_texts.append(text)
                kept_meta.append(
                    {
                        "doc_hash": hashlib.blake2b(
                            text[:4096].encode("utf-8", "ignore"), digest_size=8
                        ).hexdigest(),
                        "score": float(row[col]) if col else None,
                        "bytes": len(text.encode("utf-8", "ignore")),
                    }
                )
            if max_docs and docs >= max_docs:
                break
    wall = time.time() - t0
    return {
        "docs": docs,
        "text_bytes": text_bytes,
        "column": used_column,
        "scores": scores,
        "kept_texts": kept_texts,
        "kept_meta": kept_meta,
        "wall_s": wall,
        "compressed_bytes": shard.stat().st_size,
    }


def encode_counts(texts: list[str]) -> list[int]:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(TOKENIZER_JSON))
    return [len(enc.ids) for enc in tok.encode_batch(texts, add_special_tokens=False)]


def build_arms(
    meta: list[dict[str, object]], counts: list[int], scores: list[float], target: int, seed: int
) -> dict[str, object]:
    docs = [
        dict(m, tokens=c)
        for m, c in zip(meta, counts, strict=True)
        if c > 0 and m["score"] is not None
    ]
    srt = sorted(scores)
    thr = pct(srt, 0.90)
    rng = random.Random(seed)
    filt = [d for d in docs if float(d["score"]) >= thr]
    rng.shuffle(filt)

    def take(pool: list[dict[str, object]], banned: set[str]) -> dict[str, object]:
        picked, total = [], 0
        for d in pool:
            if d["doc_hash"] in banned:
                continue
            picked.append(d)
            total += int(d["tokens"])
            if total >= target:
                break
        return {"docs": picked, "tokens": total}

    arm_f = take(filt, set())
    banned = {str(d["doc_hash"]) for d in arm_f["docs"]}
    pool_r = list(docs)
    rng.shuffle(pool_r)
    arm_r = take(pool_r, banned)
    top_tok = sum(int(d["tokens"]) for d in docs if float(d["score"]) >= thr)
    all_tok = sum(int(d["tokens"]) for d in docs)
    return {
        "seed": seed,
        "target_tokens": target,
        "top_decile_doc_threshold": thr,
        "top_decile_token_share": top_tok / all_tok if all_tok else None,
        "arm_filtered_docs": len(arm_f["docs"]),
        "arm_filtered_tokens": arm_f["tokens"],
        "arm_filtered_reached_target": arm_f["tokens"] >= target,
        "arm_random_docs": len(arm_r["docs"]),
        "arm_random_tokens": arm_r["tokens"],
        "arm_random_reached_target": arm_r["tokens"] >= target,
        "arms_disjoint": not banned & {str(d["doc_hash"]) for d in arm_r["docs"]},
        "_arm_f_docs": arm_f["docs"],
        "_arm_r_docs": arm_r["docs"],
    }


def _lottery(doc_hash: str, bucket: str, seed: int) -> float:
    digest = hashlib.blake2b(f"{seed}:{bucket}:{doc_hash}".encode(), digest_size=8).hexdigest()
    return int(digest, 16) / 2**64


def _threshold_from_shard(shard: Path) -> tuple[float, int]:
    """Probe-exact doc-level p90: reuse pct() over every scored doc in shard 0 (§6)."""
    scores: list[float] = []
    with subprocess.Popen(["zstd", "-dc", str(shard)], stdout=subprocess.PIPE) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            try:
                row = json.loads(line)
            except Exception:
                continue
            if isinstance(row.get("text"), str) and isinstance(row.get(DCLM_COLUMN), (int, float)):
                scores.append(float(row[DCLM_COLUMN]))
    return pct(sorted(scores), 0.90), len(scores)


def _encode_counts_batched(tok: object, texts: list[str]) -> list[int]:
    counts: list[int] = []
    for i in range(0, len(texts), 2048):
        counts += [
            len(e.ids)
            for e in tok.encode_batch(texts[i : i + 2048], add_special_tokens=False)  # type: ignore[attr-defined]
        ]
    return counts


def _take(pool: list[dict[str, object]], target: int, banned: set[str]) -> dict[str, object]:
    picked: list[dict[str, object]] = []
    total = 0
    for d in pool:
        if str(d["doc_hash"]) in banned:
            continue
        picked.append(d)
        total += int(d["tokens"])  # type: ignore[arg-type]
        if total >= target:
            break
    return {"docs": picked, "tokens": total}


def _write_bin(
    tok: object, picked: list[dict[str, object]], target: int, out: Path
) -> dict[str, object]:
    """Write exactly target uint16 tokens: probe encoding, no EOS token added.

    Existing convention (tools/build_token_mix.py defaults): encode_batch with
    add_special_tokens=False, documents concatenated, last document truncated
    to hit the budget exactly, eos_token=None (no separator token inserted).
    """
    import numpy as np

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".bin.tmp")
    sha = hashlib.sha256()
    remaining = target
    written = 0
    decoded_bytes = 0
    docs_written = 0
    truncated = 0
    with tmp.open("wb") as handle:
        for i in range(0, len(picked), 512):
            batch = picked[i : i + 512]
            encs = tok.encode_batch([str(d["text"]) for d in batch], add_special_tokens=False)  # type: ignore[attr-defined]
            for _d, enc in zip(batch, encs, strict=True):
                ids = np.asarray(enc.ids, dtype=np.uint16)
                if ids.size == 0:
                    continue
                if ids.size <= remaining:
                    part = ids
                else:
                    part = ids[:remaining]
                    truncated += int(ids.size - remaining)
                raw = part.tobytes()
                handle.write(raw)
                sha.update(raw)
                decoded_bytes += len(tok.decode(part.tolist(), skip_special_tokens=False).encode())  # type: ignore[attr-defined]
                written += int(part.size)
                remaining -= int(part.size)
                docs_written += 1
                if remaining == 0:
                    break
            if remaining == 0:
                break
    if written != target:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"write shortfall for {out}: {written} of {target} tokens")
    os.replace(tmp, out)
    return {
        "docs_written": docs_written,
        "tokens": written,
        "tokens_before_truncation": written + truncated,
        "truncated_last_doc_tokens": truncated,
        "bytes_per_token_docwise": decoded_bytes / written if written else None,
        "sha256": sha.hexdigest(),
    }


def _whole_bytes_per_token(path: Path, tok: object) -> float:
    """Checker-exact ratio for <=8M-token bins: whole-file decode (manifest.py)."""
    import numpy as np

    ids = np.fromfile(path, dtype=np.uint16)
    text = tok.decode(ids.tolist(), skip_special_tokens=False)  # type: ignore[attr-defined]
    return len(text.encode()) / max(1, int(ids.size))


def build_arms_mode(args: argparse.Namespace) -> int:
    """R21 FALLBACK arms build: filtered vs random at fixed 32.768M tokens, dedup off.

    Threshold choice (stated): doc-level p90 of the DCLM fastText column over
    all scored docs in shard_00000000 (probe pct() exact, §6 measured p90
    0.5249 doc-level; token share of that slice was 5.59% in the probe).
    Token-level vs doc-level thus follows the probe's doc-rank rule.
    Heldout: no existing heldout for this pool is named in §6 (hard15 heldout
    is a different, already-filtered pool), so a NEW 1M-token broad heldout
    is carved from disjoint random-lottery docs and labelled NEW.
    """
    out_dir: Path = args.arms_out
    arms_tokens: int = args.arms_tokens
    heldout_tokens: int = args.heldout_tokens
    seed: int = args.seed
    held_seed: int = args.heldout_seed
    cap_s: float = args.wall_cap_s
    t_start = time.time()
    load1 = os.getloadavg()[0]
    print(
        "R21 BUILD-ARMS header: fallback DCLM fastText doc-level top-decile vs random, "
        f"target={arms_tokens:,}/arm heldout={heldout_tokens:,} "
        f"seed={seed} heldout_seed={held_seed}",
        flush=True,
    )
    print(
        "wall estimate (probe rates §6: scan 14,376 docs/s, encode 1.24M tok/s; "
        "pool needed 32.768M/0.0559=586M tok ~=447k docs ~=31 s scan, "
        "~95M candidate + ~67M picked re-encode ~=130 s encode; realistic "
        f"5-15 min under load, hard cap {cap_s:.0f}s, threads<=4 via env)",
        flush=True,
    )
    print(f"loadavg1={load1:.2f} gate<{args.load_max} out={out_dir}", flush=True)
    if load1 >= args.load_max:
        print(
            f"NOT-BUILT load gate: {load1:.2f} >= {args.load_max}, queue and retry", file=sys.stderr
        )
        return 2
    parent = out_dir.parent if out_dir.parent.is_dir() else POOL_DIR
    free0 = shutil.disk_usage(parent).free
    if free0 < MIN_FREE_BYTES:
        print(f"NOT-BUILT disk guard: {free0} B free < 3 GiB at {parent}", file=sys.stderr)
        return 2
    if out_dir.exists() and any(out_dir.iterdir()) and not args.force:
        print(f"NOT-BUILT output exists (use --force): {out_dir}", file=sys.stderr)
        return 2
    shards = sorted(POOL_DIR.glob("*_processed.jsonl.zst"))
    if not shards:
        print(f"NOT-BUILT no shards in {POOL_DIR}", file=sys.stderr)
        return 2
    first_shard = shards[0]
    thr, thr_n = _threshold_from_shard(first_shard)
    print(
        f"threshold doc-level p90 from {first_shard.name}: {thr!r} over {thr_n:,} docs", flush=True
    )

    filt_cand: list[dict[str, object]] = []
    rand_cand: list[dict[str, object]] = []
    held_cand: list[dict[str, object]] = []
    docs_scanned = 0
    docs_scored = 0
    docs_filt_scored = 0
    filt_est_tok = 0.0
    rand_est_tok = 0.0
    held_est_tok = 0.0
    scanned_shards: list[str] = []
    filt_cap_tok = arms_tokens * 1.30
    for shard in shards:
        with subprocess.Popen(["zstd", "-dc", str(shard)], stdout=subprocess.PIPE) as proc:
            assert proc.stdout is not None
            for line in proc.stdout:
                docs_scanned += 1
                if docs_scanned % 4096 == 0 and time.time() - t_start > cap_s:
                    prog = {
                        "status": "NOT-BUILT wall cap during scan",
                        "elapsed_s": round(time.time() - t_start, 1),
                        "docs_scanned": docs_scanned,
                        "filt_candidates": len(filt_cand),
                        "rand_candidates": len(rand_cand),
                        "held_candidates": len(held_cand),
                        "filt_est_tokens": round(filt_est_tok),
                        "rand_est_tokens": round(rand_est_tok),
                        "scanned_shards": scanned_shards,
                    }
                    print(json.dumps(prog), file=sys.stderr, flush=True)
                    return 3
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                text = row.get("text")
                score = row.get(DCLM_COLUMN)
                if not isinstance(text, str) or not text or not isinstance(score, (int, float)):
                    continue
                docs_scored += 1
                fscore = float(score)
                is_filt = fscore >= thr
                docs_filt_scored += int(is_filt)
                doc_hash = hashlib.blake2b(
                    text[:4096].encode("utf-8", "ignore"), digest_size=8
                ).hexdigest()
                in_rand = _lottery(doc_hash, "random", seed) < RAND_LOTTERY_P
                in_held = _lottery(doc_hash, "heldout", seed) < HELD_LOTTERY_P
                want_filt = is_filt and filt_est_tok < filt_cap_tok
                if not (want_filt or in_rand or in_held):
                    continue
                item: dict[str, object] = {
                    "doc_hash": doc_hash,
                    "score": fscore,
                    "text": text,
                    "shard": shard.name,
                }
                est_tok = len(text.encode("utf-8", "ignore")) / EST_BYTES_PER_TOKEN
                if want_filt:
                    filt_cand.append(item)
                    filt_est_tok += est_tok
                if in_rand:
                    rand_cand.append(item)
                    rand_est_tok += est_tok
                if in_held:
                    held_cand.append(item)
                    held_est_tok += est_tok
        scanned_shards.append(shard.name)
        print(
            f"scanned {shard.name}: docs_scored={docs_scored:,} filt_est={filt_est_tok:,.0f} "
            f"rand_est={rand_est_tok:,.0f} held_est={held_est_tok:,.0f} "
            f"elapsed={time.time() - t_start:.1f}s",
            flush=True,
        )
        if (
            filt_est_tok >= arms_tokens * 1.15
            and rand_est_tok >= arms_tokens * 1.10
            and held_est_tok >= heldout_tokens * 1.5
        ):
            break
    if time.time() - t_start > cap_s:
        print("NOT-BUILT wall cap hit before encode", file=sys.stderr)
        return 3

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(TOKENIZER_JSON))
    for cand in (filt_cand, rand_cand, held_cand):
        counts = _encode_counts_batched(tok, [str(d["text"]) for d in cand])
        for d, c in zip(cand, counts, strict=True):
            d["tokens"] = c
    token_share = None
    if rand_cand:
        top_tok = sum(int(d["tokens"]) for d in rand_cand if float(d["score"]) >= thr)  # type: ignore[arg-type]
        all_tok = sum(int(d["tokens"]) for d in rand_cand)  # type: ignore[arg-type]
        token_share = top_tok / all_tok if all_tok else None
    doc_share = docs_filt_scored / docs_scored if docs_scored else None

    rng = random.Random(seed)
    filt_pool = list(filt_cand)
    rng.shuffle(filt_pool)
    arm_f = _take(filt_pool, arms_tokens, set())
    banned = {str(d["doc_hash"]) for d in arm_f["docs"]}  # type: ignore[attr-defined]
    rand_pool = list(rand_cand)
    rng.shuffle(rand_pool)
    arm_r = _take(rand_pool, arms_tokens, banned)
    banned_r = banned | {str(d["doc_hash"]) for d in arm_r["docs"]}  # type: ignore[attr-defined]
    held_pool = [d for d in held_cand if str(d["doc_hash"]) not in banned_r]
    random.Random(held_seed).shuffle(held_pool)
    arm_h = _take(held_pool, heldout_tokens, banned_r)
    for name, arm in (("filtered", arm_f), ("random", arm_r), ("heldout", arm_h)):
        if int(arm["tokens"]) < (heldout_tokens if name == "heldout" else arms_tokens):  # type: ignore[arg-type]
            print(f"NOT-BUILT {name} short: {arm['tokens']} tokens in candidates", file=sys.stderr)
            return 3
    hashes = {
        n: {str(d["doc_hash"]) for d in a["docs"]}  # type: ignore[attr-defined]
        for n, a in (("filtered", arm_f), ("random", arm_r), ("heldout", arm_h))
    }
    disjoint = (
        not (hashes["filtered"] & hashes["random"])
        and not (hashes["filtered"] & hashes["heldout"])
        and not (hashes["random"] & hashes["heldout"])
    )
    if not disjoint:
        print("NOT-BUILT disjoint assertion failed", file=sys.stderr)
        return 3
    if time.time() - t_start > cap_s:
        print("NOT-BUILT wall cap hit before write", file=sys.stderr)
        return 3

    out_dir.mkdir(parents=True, exist_ok=True)
    tok_sha = hashlib.sha256(TOKENIZER_JSON.read_bytes()).hexdigest()
    arms_info: dict[str, object] = {}
    for name, arm, target, fname in (
        ("filtered", arm_f, arms_tokens, "train.bin"),
        ("random", arm_r, arms_tokens, "train.bin"),
        ("heldout", arm_h, heldout_tokens, "heldout.bin"),
    ):
        picked: list[dict[str, object]] = arm["docs"]  # type: ignore[assignment]
        sub = out_dir / name
        bin_path = sub / fname
        stats = _write_bin(tok, picked, int(target), bin_path)
        bpt = float(stats["bytes_per_token_docwise"])  # type: ignore[arg-type]
        if int(stats["tokens"]) <= 8_000_000:
            bpt = _whole_bytes_per_token(bin_path, tok)
        shard_names = sorted({str(d["shard"]) for d in picked})
        info = {
            "docs_picked": len(picked),
            "tokens_before_truncation": int(arm["tokens"]),  # type: ignore[arg-type]
            **stats,
            "bytes_per_token": bpt,
            "bin_path": str(bin_path),
            "shard_first": shard_names[0] if shard_names else None,
            "shard_last": shard_names[-1] if shard_names else None,
            "shards_touched": shard_names,
        }
        arms_info[name] = info
        sidecar = {
            "kind": "pretrain",
            "dtype": "uint16",
            "name": f"r21-fallback-{name}" + ("-NEW" if name == "heldout" else ""),
            "tokens": int(stats["tokens"]),
            "documents": int(stats["docs_written"]),
            "eos_token": None,
            "eos_count": 0,
            "bytes_per_token": bpt,
            "tokenizer_sha": tok_sha,
            "tokenizer": str(TOKENIZER_JSON.resolve()),
            "sources": {
                "dclm": {"share": 1.0, "tokens": int(stats["tokens"]), "path": str(POOL_DIR)}
            },
            "seed": held_seed if name == "heldout" else seed,
            "dedup": "off (no dedup pass)",
        }
        (sub / f"{fname}.json").write_text(json.dumps(sidecar, indent=1))
    wall = time.time() - t_start
    train_cmds = [
        "CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m dormouse_train.cli train "
        f"--config configs/r21_{a}_s{s}.toml --steps 4000"
        for a in ("filtered", "random")
        for s in (7, 8, 9)
    ]
    manifest = {
        "spec": "RESEARCH50 §4 fallback A/B (§6 CONDITIONAL GO): "
        "DCLM fastText top-decile vs random, fixed tokens",
        "threshold": thr,
        "threshold_method": f"doc-level p90 over {thr_n:,} scored docs in "
        f"{first_shard.name} (probe pct exact; §6 printed 0.5249)",
        "threshold_column": DCLM_COLUMN,
        "top_decile_doc_share_scanned": doc_share,
        "top_decile_token_share_lottery_estimate": token_share,
        "top_decile_token_share_lottery_n_docs": len(rand_cand),
        "top_decile_token_share_probe_measured": 0.0559,
        "seeds": {"arms": seed, "heldout": held_seed, "lottery": seed},
        "dedup": "off both arms (no MinHash, no exact dedup pass; "
        "doc_hash only for disjointness accounting, probe code)",
        "packing": "tokenizer32k encode_batch add_special_tokens=False "
        "(probe exact); no EOS token inserted (build_token_mix "
        "eos_token=None default; eos.py known id-4 defect); docs "
        "concatenated in seeded shuffled picked order; last doc "
        "truncated to hit exact token target",
        "heldout_label": "NEW broad guardrail (no existing heldout "
        "for this pool named in §6; hard15 heldout is a different "
        "pool, not used)",
        "scanned_shards": scanned_shards,
        "docs_scored_scanned": docs_scored,
        "arms": arms_info,
        "disjoint_doc_hash_assert": disjoint,
        "wall_s": round(wall, 1),
        "wall_cap_s": cap_s,
        "loadavg1_at_start": load1,
        "disk_free_bytes_at_start": free0,
        "disk_free_bytes_at_end": shutil.disk_usage(parent).free,
        "training_commands_NOT_launched": train_cmds,
        "training_config_derivation": "configs/r21_{filtered,random}_s{7,8,9}.toml "
        "= configs/dedup_raw.toml with only "
        "data.train=<built arm bin>, data.heldout=<NEW heldout bin>, "
        "train.seed and train.out changed (§6)",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    summary = {
        "status": "BUILT",
        "threshold": thr,
        "token_share_lottery": token_share,
        "doc_share_scanned": doc_share,
        "wall_s": round(wall, 1),
        "arms": arms_info,
        "disjoint": disjoint,
        "manifest": str(out_dir / "manifest.json"),
    }
    print(json.dumps(summary, indent=1), flush=True)
    return 0


EDU_THRESHOLD = 0.5249453783035278  # shard-0 doc-level p90, arms-build measured
EDU_HELDOUT_TOKENS = 1_000_000
EDU_OUT_DEFAULT = MNT / "dormouse-datasets/data-quality-ab-r21/edu-heldout"
ARMS_MANIFEST = MNT / "dormouse-datasets/data-quality-ab-r21/manifest.json"


def _doc_hash(text: str) -> str:
    return hashlib.blake2b(text[:4096].encode("utf-8", "ignore"), digest_size=8).hexdigest()


def _iter_docs(shard: Path):
    with subprocess.Popen(["zstd", "-dc", str(shard)], stdout=subprocess.PIPE) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            try:
                row = json.loads(line)
            except Exception:
                continue
            text = row.get("text")
            if isinstance(text, str) and text:
                yield row, text


def edu_heldout_build_mode(args: argparse.Namespace) -> int:
    """Edu-proxy heldout: fastText top-decile docs disjoint from arms+heldout.

    Disjointness construction (stated): the arms build scanned only the
    shards listed in the arms manifest (`scanned_shards`). Every doc_hash in
    those shards is banned; candidates come only from later pool shards, so
    no arm/heldout doc can be picked. Asserted again on the picked set.
    Same packing/bpt rules as the arms build (_write_bin, whole-file bpt).
    """
    out_dir: Path = args.edu_out
    parent = out_dir.parent if out_dir.parent.is_dir() else POOL_DIR
    if shutil.disk_usage(parent).free < MIN_FREE_BYTES:
        print(f"NOT-BUILT disk guard at {parent}", file=sys.stderr)
        return 2
    arms_shards: list[str] = []
    if ARMS_MANIFEST.is_file():
        arms_shards = json.loads(ARMS_MANIFEST.read_text()).get("scanned_shards", [])
    all_shards = sorted(POOL_DIR.glob("*_processed.jsonl.zst"))
    if not arms_shards:
        arms_shards = [p.name for p in all_shards[:8]]
    banned: set[str] = set()
    banned_docs = 0
    t0 = time.time()
    for name in arms_shards:
        for _row, text in _iter_docs(POOL_DIR / name):
            banned.add(_doc_hash(text))
            banned_docs += 1
    print(
        f"banned_hashes={len(banned):,} from {banned_docs:,} docs in "
        f"{len(arms_shards)} arms shards, {time.time() - t0:.1f}s",
        flush=True,
    )
    cand: list[dict[str, object]] = []
    seen: set[str] = set()
    est_tok = 0.0
    src_shards: list[str] = []
    for shard in all_shards:
        if shard.name in arms_shards:
            continue
        src_shards.append(shard.name)
        for row, text in _iter_docs(shard):
            score = row.get(DCLM_COLUMN)
            if not isinstance(score, (int, float)) or float(score) < EDU_THRESHOLD:
                continue
            h = _doc_hash(text)
            if h in banned or h in seen:
                continue
            seen.add(h)
            cand.append({"doc_hash": h, "score": float(score), "text": text, "shard": shard.name})
            est_tok += len(text.encode("utf-8", "ignore")) / EST_BYTES_PER_TOKEN
            if est_tok >= EDU_HELDOUT_TOKENS * 1.3:
                break
        print(f"src {shard.name}: cand={len(cand):,} est_tok={est_tok:,.0f}", flush=True)
        if est_tok >= EDU_HELDOUT_TOKENS * 1.3:
            break
    if est_tok < EDU_HELDOUT_TOKENS:
        print(f"NOT-BUILT candidates short: est {est_tok:,.0f} < target", file=sys.stderr)
        return 3
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(TOKENIZER_JSON))
    for d, c in zip(cand, _encode_counts_batched(tok, [str(d["text"]) for d in cand]), strict=True):
        d["tokens"] = c
    random.Random(7001).shuffle(cand)
    picked = _take(cand, EDU_HELDOUT_TOKENS, banned)["docs"]
    picked_hashes = {str(d["doc_hash"]) for d in picked}
    assert not (picked_hashes & banned), "edu heldout overlaps arms/heldout hashes"
    assert len(picked_hashes) == len(picked), "duplicate hashes in edu heldout"
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / "heldout.bin"
    stats = _write_bin(tok, picked, EDU_HELDOUT_TOKENS, bin_path)
    bpt = _whole_bytes_per_token(bin_path, tok)
    tok_sha = hashlib.sha256(TOKENIZER_JSON.read_bytes()).hexdigest()
    (out_dir / "heldout.bin.json").write_text(
        json.dumps(
            {
                "kind": "pretrain",
                "dtype": "uint16",
                "name": "r21-fallback-edu-proxy-heldout",
                "tokens": int(stats["tokens"]),
                "documents": int(stats["docs_written"]),
                "eos_token": None,
                "eos_count": 0,
                "bytes_per_token": bpt,
                "tokenizer_sha": tok_sha,
                "tokenizer": str(TOKENIZER_JSON.resolve()),
                "sources": {
                    "dclm": {"share": 1.0, "tokens": int(stats["tokens"]), "path": str(POOL_DIR)}
                },
                "seed": 7001,
                "dedup": "off (no dedup pass)",
            },
            indent=1,
        )
    )
    manifest = {
        "spec": "RESEARCH50 4.3 EDU heldout, fallback-scorer form (fastText top-decile)",
        "threshold": EDU_THRESHOLD,
        "threshold_column": DCLM_COLUMN,
        "target_tokens": EDU_HELDOUT_TOKENS,
        "docs_picked": len(picked),
        "tokens": int(stats["tokens"]),
        "sha256": stats["sha256"],
        "bytes_per_token": bpt,
        "bin_path": str(bin_path),
        "disjoint_construction": "candidates only from shards after the arms-build "
        "scanned_shards; every doc_hash in those arms shards banned and asserted "
        "disjoint from picked hashes",
        "banned_hashes": len(banned),
        "banned_docs": banned_docs,
        "arms_scanned_shards": arms_shards,
        "source_shards": src_shards,
        "candidates": len(cand),
        "wall_s": round(time.time() - t0, 1),
    }
    (out_dir / "edu-heldout-manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({"status": "BUILT", **manifest}, indent=1), flush=True)
    return 0


def edu_eval_mode(args: argparse.Namespace) -> int:
    """Post-hoc BPB on the edu-proxy heldout, same subset method as training
    evals (cli._evaluate): 32 deterministic 2048-tok windows from the stream
    start, sidecar bytes_per_token denominator. GPU only if verified free
    (<2 GiB others) else CPU; hard wall cap, complete pairs only for deltas."""
    import gc

    import torch

    from dormouse_train.config_load import load_config
    from dormouse_train.data.bin import TokenBin
    from dormouse_train.eval.bpb import bpb, heldout_bytes_per_token, heldout_loss
    from dormouse_train.model.model import DormouseModel
    from dormouse_train.train.checkpoint import load

    edu_bin: Path = args.edu_heldout
    t0 = time.time()
    cap = float(args.edu_eval_cap_s)
    cfg = load_config(REPO / "configs/r21_filtered_s7.toml")
    gpus = gpu_snapshot()
    pin = pick_gpu(gpus) if args.edu_device == "auto" else None
    if args.edu_device == "cpu":
        pin = None
    device = torch.device(f"cuda:{pin}") if pin is not None else torch.device("cpu")
    print(
        json.dumps(
            {
                "device": str(device),
                "gpu_snapshot": gpus,
                "pinned_gpu": pin,
                "edu_bin": str(edu_bin),
                "cap_s": cap,
            }
        ),
        flush=True,
    )
    bpt = heldout_bytes_per_token(edu_bin, cfg.train.bytes_per_token)
    tokens = TokenBin(edu_bin, cfg.data.dtype)
    results: dict[str, float] = {}
    order = [(arm, s) for s in (7, 8, 9) for arm in ("filtered", "random")]
    for arm, seed in order:
        if time.time() - t0 > cap:
            print(
                json.dumps({"status": "CAP", "elapsed_s": round(time.time() - t0, 1)}), flush=True
            )
            break
        ckpt = REPO / f"runs/data-quality-ab/{arm}_s{seed}/ckpt.pt"
        ts = time.time()
        model = DormouseModel(cfg.model).to(device)
        model.load_state_dict(load(ckpt).model)
        loss = heldout_loss(
            model,
            tokens,
            batches=cfg.train.eval_batches,
            batch=cfg.train.batch,
            seq_len=cfg.model.seq_len,
            seed=cfg.train.seed,
            device=device,
        )
        value = bpb(loss, bpt)
        results[f"{arm}_s{seed}"] = value
        print(
            json.dumps(
                {
                    "run": f"{arm}_s{seed}",
                    "bpb_edu": value,
                    "loss": loss,
                    "bytes_per_token": bpt,
                    "wall_s": round(time.time() - ts, 1),
                }
            ),
            flush=True,
        )
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    deltas: dict[str, float] = {}
    for s in (7, 8, 9):
        if f"filtered_s{s}" in results and f"random_s{s}" in results:
            deltas[f"s{s}"] = results[f"filtered_s{s}"] - results[f"random_s{s}"]
    summary = {
        "status": "DONE",
        "device": str(device),
        "bytes_per_token": bpt,
        "bpb_edu": results,
        "deltas_filtered_minus_random": deltas,
        "paired_mean_delta": (sum(deltas.values()) / len(deltas)) if deltas else None,
        "n_complete_pairs": len(deltas),
        "wall_s": round(time.time() - t0, 1),
    }
    print(json.dumps(summary, indent=1), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shard", type=Path, default=POOL_DIR / "shard_00000000_processed.jsonl.zst")
    ap.add_argument("--max-docs", type=int, default=0, help="0 = full shard scan")
    ap.add_argument("--encode-cap", type=int, default=30_000)
    ap.add_argument("--arm-tokens", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument(
        "--emit-arms",
        type=Path,
        default=None,
        help="directory for demo arm .bytes files + manifest",
    )
    ap.add_argument("--out", type=Path, default=None, help="JSON report path (default stdout)")
    ap.add_argument(
        "--build-arms", action="store_true", help="build R21 fallback arms (no probe scan)"
    )
    ap.add_argument("--arms-out", type=Path, default=ARMS_OUT_DEFAULT)
    ap.add_argument("--arms-tokens", type=int, default=ARMS_TOKENS)
    ap.add_argument("--heldout-tokens", type=int, default=HELDOUT_TOKENS)
    ap.add_argument("--heldout-seed", type=int, default=HELDOUT_SEED)
    ap.add_argument("--wall-cap-s", type=float, default=float(WALL_CAP_S))
    ap.add_argument("--load-max", type=float, default=50.0)
    ap.add_argument("--force", action="store_true", help="overwrite a non-empty arms-out dir")
    ap.add_argument(
        "--edu-heldout-build",
        action="store_true",
        help="build edu-proxy heldout (top-decile, disjoint from arms)",
    )
    ap.add_argument("--edu-out", type=Path, default=EDU_OUT_DEFAULT)
    ap.add_argument("--edu-eval", action="store_true", help="eval 6 ckpts on edu heldout")
    ap.add_argument("--edu-heldout", type=Path, default=EDU_OUT_DEFAULT / "heldout.bin")
    ap.add_argument("--edu-device", choices=("auto", "cpu"), default="auto")
    ap.add_argument("--edu-eval-cap-s", type=float, default=2400.0)
    args = ap.parse_args()
    if args.build_arms:
        return build_arms_mode(args)
    if args.edu_heldout_build:
        return edu_heldout_build_mode(args)
    if args.edu_eval:
        return edu_eval_mode(args)

    free = shutil.disk_usage(REPO).free
    if free < MIN_FREE_BYTES:
        print(f"disk guard: {free} B free < 3 GiB, refusing", file=sys.stderr)
        return 2

    gpus = gpu_snapshot()
    inv = inventory()
    primary = primary_scorer_status()
    n_shards = int(inv["dclm_pool"]["files"])  # type: ignore[arg-type]
    pool_compressed = int(inv["dclm_pool"]["bytes"])  # type: ignore[arg-type]

    scan = scan_shard(args.shard, args.encode_cap, args.max_docs)
    texts: list[str] = scan.pop("kept_texts")  # type: ignore[assignment]
    meta: list[dict[str, object]] = scan.pop("kept_meta")  # type: ignore[assignment]
    scores: list[float] = scan.pop("scores")  # type: ignore[assignment]
    t_enc = time.time()
    counts = encode_counts(texts) if texts else []
    enc_wall = time.time() - t_enc
    for m, c in zip(meta, counts, strict=True):
        m["tokens"] = c

    arms = build_arms(meta, counts, scores, args.arm_tokens, args.seed)
    arm_f_docs = arms.pop("_arm_f_docs")
    arm_r_docs = arms.pop("_arm_r_docs")

    docs_shard = int(scan["docs"])
    mean_tok_doc = (sum(counts) / len(counts)) if counts else 0.0
    shard_tokens_est = mean_tok_doc * docs_shard
    pool_est_tokens = shard_tokens_est * n_shards if docs_shard else 0
    # Shards differ in compressed size (shard_00000000 is 141 MB vs 259 MB mean),
    # so the byte-scaled estimate is the headline; the per-shard one is a floor.
    pool_est_tokens_byte_scaled = (
        shard_tokens_est * pool_compressed / scan["compressed_bytes"]
        if docs_shard and scan["compressed_bytes"]
        else 0
    )
    srt = sorted(scores)
    deciles = {f"p{int(q * 100)}": pct(srt, q) for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)}
    docs_per_s = docs_shard / scan["wall_s"] if scan["wall_s"] else 0.0
    share = arms["top_decile_token_share"] or 0.0
    pool_needed = AB_TOKENS_PER_ARM / share if share else float("inf")
    scan_wall_full_pool = (
        pool_needed / mean_tok_doc / docs_per_s if docs_per_s and mean_tok_doc else None
    )

    emitted = None
    if args.emit_arms:
        if shutil.disk_usage(args.emit_arms.parent).free < MIN_FREE_BYTES:
            print("disk guard on emit dir", file=sys.stderr)
            return 2
        args.emit_arms.mkdir(parents=True, exist_ok=True)
        by_hash = {str(m["doc_hash"]): t for m, t in zip(meta, texts, strict=True)}
        for name, picked in (("filtered", arm_f_docs), ("random", arm_r_docs)):
            payload = b"\x00".join(
                by_hash[str(d["doc_hash"])].encode("utf-8", "ignore") for d in picked
            )
            (args.emit_arms / f"{name}.bytes").write_bytes(payload)
        (args.emit_arms / "manifest.json").write_text(
            json.dumps(
                {
                    "seed": args.seed,
                    "target_tokens": args.arm_tokens,
                    "filtered_tokens": arms["arm_filtered_tokens"],
                    "random_tokens": arms["arm_random_tokens"],
                    "dedup": "off (exact docs only, RESEARCH50 §4.1)",
                },
                indent=1,
            )
        )
        emitted = str(args.emit_arms)

    run_s = AB_TOKENS_PER_ARM / AB_TOK_S
    report = {
        "spec": "RESEARCH50 §4 decisive A/B + §5 cheapest next step",
        "gpu": {
            "devices": gpus,
            "pinned_for_classifier": pick_gpu(gpus),
            "classifier_gpu_note": "weights absent, so no GPU used; fallback column is CPU",
        },
        "disk_free_bytes_at_start": free,
        "pool_inventory": inv,
        "shards_in_pool_dir": n_shards,
        "pool_compressed_bytes": pool_compressed,
        "primary_edu_scorer": primary,
        "shard_scan": {k: v for k, v in scan.items()},
        "fallback_scorer": {
            "source": f"precomputed column {scan['column']!r} in shard rows (§4.1 fallback, §1.2)",
            "docs_scored": len(scores),
            "mean": sum(scores) / len(scores) if scores else None,
            "deciles": deciles,
            "keep_rule": "top decile by score (doc rank); token share in pairing block",
        },
        "encoded_subset": {
            "docs": len(counts),
            "tokens": sum(counts),
            "mean_tokens_per_doc": mean_tok_doc,
            "encode_wall_s": enc_wall,
        },
        "pool_tokens_estimate": {
            "tokens_byte_scaled": pool_est_tokens_byte_scaled,
            "tokens_per_shard_count_floor": pool_est_tokens,
            "method": "mean trainer tokens/doc (every-2nd-doc sample) x docs/shard "
            "(full scan), scaled by pool/shard compressed bytes",
            "label": "ESTIMATE (single-shard doc/tok rates applied pool-wide)",
            "spec_minimum": POOL_TOKENS_SPEC,
            "meets_spec": pool_est_tokens_byte_scaled >= POOL_TOKENS_SPEC,
        },
        "pairing_demo": arms,
        "throughput": {
            "docs_per_s_scan": docs_per_s,
            "compressed_mb_per_s": scan["compressed_bytes"] / scan["wall_s"] / 1e6,
            "encode_tokens_per_s": sum(counts) / enc_wall if enc_wall else None,
            "pool_tokens_needed_for_one_filtered_arm": pool_needed,
            "est_scan_wall_s_for_that_pool": scan_wall_full_pool,
        },
        "ab_training_wall": {
            "per_run_s_at_15183_tok_s": run_s,
            "total_gpu_h_6_runs": AB_RUNS * run_s / 3600,
            "source": "RESEARCH50 §4.2 (DEDUP-AB.md solo median)",
        },
        "emitted_arms_dir": emitted,
    }
    text = json.dumps(report, indent=1)
    if args.out:
        args.out.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

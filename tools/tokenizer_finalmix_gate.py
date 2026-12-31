"""Final-mix tokenizer gate: retrain 64k candidates on a BEST-DATA-proportioned
sample and measure fertility vs shipped 32k on a disjoint held-out slice.

Sample (<=300MB total train+heldout): HF-streamed FineWeb-Edu + Smol-SmolTalk
(StarCoderData is gated unauthenticated -> owned stack-dedup top-up, labelled),
owned /mnt data-bytes-final rows (dclm/smollm/wiki/fw2_rus/math/stack), decoded
data-chat + data-agentic-special bins. Stage on /mnt (349G free fs), HF cache
redirected there too; /home untouched except research outputs.

Candidates: A = base 65527 + 9 STRUCTURAL_MARKERS (same recipe as
tools/train_tokenizer64k.py), B = base 65524 + 12 markers (video/audio/image
inserted before the 9, per research/NATIVE-AV.md marker table), control32 =
base 32768 same sample. Also evaluates the existing hard15-trained
tokenizer64k_atomic.json as-is (no retrain). Threads capped at 4 via env.

    OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=true RAYON_NUM_THREADS=4 \
    HF_DATASETS_CACHE=<mnt stage>/hf-cache \
      .venv/bin/python tools/tokenizer_finalmix_gate.py [--skip-stream]
Writes research/tokenizer-finalmix-metrics.json + prints manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "agentic"))
from protocol import STRUCTURAL_MARKERS  # noqa: E402

MNT = Path("/mnt/e43497ab-0ff2-45b4-b45f-28de3339a53e")
STAGE = MNT / "tok-finalmix-gate"
BYTES_DIR = MNT / "data-bytes-final"
ATOMIC32 = ROOT / "tokenizer32k_atomic.json"
EXISTING64 = ROOT / "tokenizer64k_atomic.json"
RESULT = ROOT / "research" / "tokenizer-finalmix-metrics.json"
MANIFEST_MD = ROOT / "research" / "TOKENIZER-FINALMIX.md"

ATOMIC_SPECIALS = [
    "<pad>", "<s>", "</s>", "<|user|>", "<|assistant|>", "<|end|>", "<|tool|>",
    "<|result|>", "<tool_call>", "</tool_call>", "<|system|>", "<|think|>",
    "<|/think|>", "<|image|>", "<|audio|>", "<|video|>",
]
BASE_SPECIALS = ["<pad>", "<s>", "</s>"]
AV_MARKERS = ["<|video|>", "<|audio|>", "<|image|>"]  # NATIVE-AV id order 65524-26

# (source-key, train MB, heldout MB) -- proportional to BEST-DATA seen shares.
STREAM_TARGETS = {  # key -> (hf repo, train MB, heldout MB)
    "fineweb-edu": ("HuggingFaceFW/fineweb-edu", 55.0, 7.0),
    "smol-smoltalk": ("HuggingFaceTB/smol-smoltalk", 14.0, 1.8),
}
OWNED_TARGETS = {  # filename -> (train MB, heldout MB)
    "dclm.bytes": (20.0, 2.5),
    "HuggingFaceTB-smollm-corpus.bytes": (10.0, 1.3),
    "wikimedia-wikipedia.bytes": (12.0, 1.5),
    "fw2_rus.bytes": (8.0, 1.0),
    "nvidia-Nemotron-CC-Math-v1.bytes": (18.0, 2.3),
    "nvidia-OpenMathReasoning.bytes": (8.0, 1.0),
    "open-r1-OpenR1-Math-220k.bytes": (3.0, 0.4),
    "bigcode-the-stack-dedup.bytes": (30.0, 3.8),
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def clean(text: str) -> tuple[str, int]:
    n = 0
    for s in ATOMIC_SPECIALS:
        n += text.count(s)
        text = text.replace(s, "\n\n")
    return text, n


def write_docs(path: Path, docs: list[str]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = "\x00".join(docs)
    path.write_bytes(blob.encode())
    return len(blob.encode())


def stream_source(repo: str, train_mb: float, held_mb: float, key: str,
                  render) -> dict:
    """Sequential stream: first docs -> heldout, then -> train (disjoint)."""
    from datasets import load_dataset

    ds = load_dataset(repo, split="train", streaming=True)
    held_docs: list[str] = []
    train_docs: list[str] = []
    held_b = train_b = 0
    t0 = time.time()
    for row in ds:
        text = render(row)
        if not text:
            continue
        b = len(text.encode())
        if held_b < held_mb * 1e6:
            held_docs.append(text)
            held_b += b
        elif train_b < train_mb * 1e6:
            train_docs.append(text)
            train_b += b
        if held_b >= held_mb * 1e6 and train_b >= train_mb * 1e6:
            break
    hb = write_docs(STAGE / "heldout" / f"{key}.txt", held_docs)
    tb = write_docs(STAGE / "train" / f"{key}.txt", train_docs)
    return {"source": repo, "mode": "hf-stream", "train_bytes": tb,
            "heldout_bytes": hb, "train_docs": len(train_docs),
            "heldout_docs": len(held_docs), "stream_s": round(time.time() - t0, 1)}


def owned_slice(fname: str, train_mb: float, held_mb: float) -> dict:
    """Strided windows from a \\x00-separated bytes file; train windows in the
    first 60% of file, heldout windows in [70%,85%] -- disjoint by offset."""
    src = BYTES_DIR / fname
    size = src.stat().st_size
    key = fname.replace(".bytes", "")
    train_docs: list[str] = []
    held_docs: list[str] = []
    train_b = held_b = 0
    train_windows = []
    # 6 train windows spread over [2%,55%], 2 heldout over [70%,85%]
    for i in range(6):
        off = int(size * (0.02 + 0.09 * i))
        train_windows.append((off, train_mb * 1e6 / 6))
    held_windows = [(int(size * 0.70), held_mb * 1e6 / 2),
                    (int(size * 0.78), held_mb * 1e6 / 2)]
    with open(src, "rb") as f:
        for off, want in train_windows:
            f.seek(off)
            raw = f.read(int(want) + 262144)
            docs = raw.decode("utf-8", errors="ignore").split("\x00")[1:-1]
            win_b = 0
            for d in docs:
                train_docs.append(d)
                win_b += len(d.encode())
                train_b += len(d.encode())
                if win_b >= want:
                    break
        for off, want in held_windows:
            f.seek(off)
            raw = f.read(int(want) + 262144)
            docs = raw.decode("utf-8", errors="ignore").split("\x00")[1:-1]
            win_b = 0
            for d in docs:
                held_docs.append(d)
                win_b += len(d.encode())
                held_b += len(d.encode())
                if win_b >= want:
                    break
    tb = write_docs(STAGE / "train" / f"{key}.txt", train_docs)
    hb = write_docs(STAGE / "heldout" / f"{key}.txt", held_docs)
    return {"source": fname, "mode": "owned-mnt-bytes", "train_bytes": tb,
            "heldout_bytes": hb, "train_docs": len(train_docs),
            "heldout_docs": len(held_docs),
            "train_offsets": [w[0] for w in train_windows],
            "heldout_offsets": [w[0] for w in held_windows], "file_bytes": size}


def decode_bin(tok32: Tokenizer, path: Path) -> str:
    ids = np.memmap(path, dtype=np.uint16, mode="r")
    parts = []
    for i in range(0, len(ids), 100_000):
        parts.append(tok32.decode(ids[i:i + 100_000].tolist(),
                                   skip_special_tokens=False))
    return "".join(parts)


def load_chunks() -> tuple[list[str], dict[str, int], dict[str, tuple[str, str]]]:
    chunks: list[str] = []
    per: dict[str, int] = {}
    paths: dict[str, tuple[str, str]] = {}
    n_rep = 0
    for split in ("train", "heldout"):
        for p in sorted((STAGE / split).glob("*.txt")):
            text = p.read_text()
            text, k = clean(text)
            n_rep += k
            paths.setdefault(p.stem, ("", ""))
            if split == "train":
                for piece in text.split("\x00"):
                    if piece:
                        chunks.append(piece)
                per[p.stem] = per.get(p.stem, 0) + len(text.encode())
                paths[p.stem] = (str(p), paths[p.stem][1])
            else:
                paths[p.stem] = (paths[p.stem][0], str(p))
    log(f"loaded {len(chunks):,} train docs, {sum(per.values())/1e6:.1f} MB, "
        f"{n_rep:,} special strings replaced")
    return chunks, per, paths


def train_bpe(template: Tokenizer, chunks: list[str], vocab: int,
              extra_markers: list[str], out: Path) -> dict:
    tok = Tokenizer(models.BPE(byte_fallback=True))
    tok.normalizer = template.normalizer
    tok.pre_tokenizer = template.pre_tokenizer
    tok.decoder = template.decoder
    t0 = time.time()
    tok.train_from_iterator(iter(chunks), trainers.BpeTrainer(
        vocab_size=vocab, min_frequency=2, special_tokens=BASE_SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False))
    train_s = time.time() - t0
    base_rows = tok.get_vocab_size(with_added_tokens=False)
    if extra_markers:
        tok.add_special_tokens(extra_markers)
    tok.save(str(out))
    ids = {m: tok.token_to_id(m) for m in extra_markers}
    for m, mid in ids.items():
        assert tok.encode(m, add_special_tokens=False).ids == [mid], m
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    log(f"trained {out.name}: base={vocab} rows={base_rows} "
        f"final={tok.get_vocab_size(with_added_tokens=True)} "
        f"in {train_s:.0f}s sha={sha[:12]}")
    return {"path": str(out), "sha256": sha, "base_vocab": vocab,
            "base_rows": base_rows,
            "final_vocab": tok.get_vocab_size(with_added_tokens=True),
            "train_s": round(train_s, 1), "marker_ids": ids}


def fertility(tok: Tokenizer, text: str) -> dict:
    t0 = time.time()
    n = len(tok.encode(text, add_special_tokens=False).ids)
    dt = time.time() - t0
    b = len(text.encode())
    return {"tokens": n, "bytes": b, "bytes_per_token": round(b / n, 4),
            "tok_per_s_single": int(n / dt) if dt else 0, "encode_s": round(dt, 2)}


def batch_speed(tok: Tokenizer, docs: list[str]) -> dict:
    t0 = time.time()
    enc = tok.encode_batch(docs, add_special_tokens=False)
    dt = time.time() - t0
    n = sum(len(e.ids) for e in enc)
    return {"tokens": n, "s": round(dt, 2), "tok_per_s_batch": int(n / dt)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-stream", action="store_true",
                    help="reuse staged slices (skip HF streaming)")
    ap.add_argument("--skip-owned", action="store_true")
    args = ap.parse_args()
    t_all = time.time()
    os.environ.setdefault("HF_DATASETS_CACHE", str(STAGE / "hf-cache"))
    STAGE.mkdir(parents=True, exist_ok=True)
    (STAGE / "train").mkdir(exist_ok=True)
    (STAGE / "heldout").mkdir(exist_ok=True)
    tok32 = Tokenizer.from_file(str(ATOMIC32))
    manifest: dict[str, object] = {"sources": [], "threads_env": {
        k: os.environ.get(k) for k in
        ("OMP_NUM_THREADS", "TOKENIZERS_PARALLELISM", "RAYON_NUM_THREADS")},
        "hf_datasets_cache": os.environ.get("HF_DATASETS_CACHE")}

    # ---- streamed sources -------------------------------------------------
    if not args.skip_stream:
        def render_fineweb(row):
            return row.get("text") or ""

        def render_chat(row):
            msgs = row.get("messages") or []
            parts = []
            for m in msgs:
                if isinstance(m, dict):
                    parts.append(f"{m.get('role', '')}: {m.get('content', '')}")
            return "\n".join(parts)

        renders = {"fineweb-edu": render_fineweb, "smol-smoltalk": render_chat}
        for key, (repo, tr_mb, he_mb) in STREAM_TARGETS.items():
            held_p = STAGE / "heldout" / f"{key}.txt"
            train_p = STAGE / "train" / f"{key}.txt"
            if train_p.exists() and held_p.exists():
                log(f"{key}: staged files exist, skipping stream")
                manifest["sources"].append({  # type: ignore[attr-defined]
                    "source": repo, "mode": "hf-stream(cached)",
                    "train_bytes": train_p.stat().st_size,
                    "heldout_bytes": held_p.stat().st_size})
                continue
            try:
                t0 = time.time()
                info = stream_source(repo, tr_mb, he_mb, key, renders[key])
                info["wall_s"] = round(time.time() - t0, 1)
            except Exception as e:  # gated/unavailable -> fallback below
                info = {"source": repo, "mode": "STREAM-FAILED",
                        "error": f"{type(e).__name__}: {str(e)[:200]}"}
                log(f"{key}: STREAM FAILED {type(e).__name__}: {str(e)[:160]}")
            manifest["sources"].append(info)  # type: ignore[attr-defined]
            log(f"{key}: {info}")
        # StarCoderData: gated unauthenticated (probed) -> owned stack top-up is
        # already the bigcode row below; record explicitly, no extra slice.
        manifest["sources"].append({  # type: ignore[attr-defined]
            "source": "bigcode/starcoderdata", "mode": "GATED-401",
            "fallback": "owned bigcode-the-stack-dedup row enlarged (30MB train)"})

    # ---- owned sources ------------------------------------------------------
    if not args.skip_owned:
        for fname, (tr_mb, he_mb) in OWNED_TARGETS.items():
            key = fname.replace(".bytes", "")
            if (STAGE / "train" / f"{key}.txt").exists():
                log(f"{key}: staged, skipping owned slice")
                continue
            info = owned_slice(fname, tr_mb, he_mb)
            manifest["sources"].append(info)  # type: ignore[attr-defined]
            log(f"{key}: train={info['train_bytes']/1e6:.1f}MB "
                f"held={info['heldout_bytes']/1e6:.1f}MB")
    # decoded chat/agent bins (small, whole-file; train/heldout already split)
    for key, tr_path, he_path in [
            ("data-chat", ROOT / "data-chat" / "train.bin",
             ROOT / "data-chat" / "heldout.bin"),
            ("data-agentic-special", ROOT / "data-agentic-special" / "train.bin",
             None)]:
        if not tr_path.exists():
            continue
        tr = decode_bin(tok32, tr_path)
        tb = write_docs(STAGE / "train" / f"{key}.txt", [tr])
        hb = 0
        if he_path and he_path.exists():
            hb = write_docs(STAGE / "heldout" / f"{key}.txt",
                            [decode_bin(tok32, he_path)])
        manifest["sources"].append({  # type: ignore[attr-defined]
            "source": str(tr_path), "mode": "owned-decoded-bin",
            "train_bytes": tb, "heldout_bytes": hb})
        log(f"{key}: train={tb/1e6:.2f}MB held={hb/1e6:.2f}MB")

    chunks, per_source_train, _ = load_chunks()
    manifest["train_bytes_by_source"] = per_source_train

    # ---- train candidates A, B, control ------------------------------------
    cand: dict[str, dict] = {}
    cand["A_65527+9"] = train_bpe(
        tok32, chunks, 65527, list(STRUCTURAL_MARKERS),
        STAGE / "tokenizerA_finalmix.json")
    cand["B_65524+12"] = train_bpe(
        tok32, chunks, 65524, AV_MARKERS + list(STRUCTURAL_MARKERS),
        STAGE / "tokenizerB_finalmix.json")
    cand["control32_32768"] = train_bpe(
        tok32, chunks, 32768, [], STAGE / "tokenizerControl32_finalmix.json")

    toks = {
        "shipped32k": tok32,
        "A_65527+9": Tokenizer.from_file(cand["A_65527+9"]["path"]),
        "B_65524+12": Tokenizer.from_file(cand["B_65524+12"]["path"]),
        "control32": Tokenizer.from_file(cand["control32_32768"]["path"]),
        "existing64k_hard15": Tokenizer.from_file(str(EXISTING64)),
    }

    # ---- fertility on heldout (concatenated + per-source) ------------------
    held_texts: dict[str, str] = {}
    for p in sorted((STAGE / "heldout").glob("*.txt")):
        t, _ = clean(p.read_text())
        held_texts[p.stem] = t
    all_held = "\n\n".join(held_texts.values())
    res: dict[str, object] = {"manifest": manifest, "candidates": cand,
                              "heldout_sources": sorted(held_texts)}
    overall = {name: fertility(t, all_held) for name, t in toks.items()}
    ship = overall["shipped32k"]["tokens"]
    for name, m in overall.items():
        m["reduction_vs_shipped_pct"] = round(100 * (1 - m["tokens"] / ship), 3)
    ctrl = overall["control32"]["tokens"]
    for name in ("A_65527+9", "B_65524+12", "existing64k_hard15"):
        overall[name]["reduction_vs_control32_pct"] = round(
            100 * (1 - overall[name]["tokens"] / ctrl), 3)
    res["heldout_overall"] = overall
    log(f"heldout overall ({len(all_held.encode())/1e6:.1f}MB): " +
        ", ".join(f"{k}={v['tokens']:,}" for k, v in overall.items()))

    per_src: dict[str, object] = {}
    for src, text in held_texts.items():
        if len(text.encode()) < 50_000:
            continue
        row = {name: fertility(t, text) for name, t in toks.items()
               if name in ("shipped32k", "A_65527+9", "B_65524+12", "control32")}
        s32 = row["shipped32k"]["tokens"]
        for name in ("A_65527+9", "B_65524+12"):
            row[name]["reduction_vs_shipped_pct"] = round(
                100 * (1 - row[name]["tokens"] / s32), 3)
        per_src[src] = row
    res["heldout_per_source"] = per_src

    # RU slice = fw2_rus heldout (report Cyrillic share)
    ru_key = "fw2_rus"
    if ru_key in held_texts:
        txt = held_texts[ru_key]
        cyr = sum(1 for ch in txt if "\u0400" <= ch <= "\u04ff")
        res["ru_slice_fw2_rus"] = {
            "bytes": len(txt.encode()),
            "cyrillic_char_pct": round(100 * cyr / max(len(txt), 1), 2),
            **{name: fertility(t, txt) for name, t in toks.items()
               if name in ("shipped32k", "A_65527+9", "B_65524+12", "control32")}}
        r = res["ru_slice_fw2_rus"]
        for name in ("A_65527+9", "B_65524+12"):
            r[name]["reduction_vs_shipped_pct"] = round(
                100 * (1 - r[name]["tokens"] / r["shipped32k"]["tokens"]), 3)

    docs = [t for t in held_texts.values()]
    for name in ("shipped32k", "A_65527+9", "B_65524+12"):
        res[f"encode_batch_{name}"] = batch_speed(toks[name], docs)
    res["total_s"] = round(time.time() - t_all, 1)
    RESULT.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    log(f"wrote {RESULT} total {res['total_s']}s")
    print(json.dumps(res["heldout_overall"], indent=1))


if __name__ == "__main__":
    main()

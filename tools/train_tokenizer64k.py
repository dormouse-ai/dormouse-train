"""Train a 64k BPE candidate and measure its fertility against the 32k atomic tokenizer.

One-off measurement for `research/TOKENIZER-64K-DECISION.md`. Everything is
from owned corpora on disk: the training sample is decoded text strided
across `data-token-hard15/train.bin` (2.0B uint16 tokens), with one RU-heavy
zone reserved (excluded from the sample) as the Russian fertility slice.
Fertility is measured on `data-token-hard15/heldout.bin`, which neither
tokenizer was trained on.

    .venv/bin/python tools/train_tokenizer64k.py

Writes `tokenizer64k_atomic.json` (never overwrites an existing tokenizer)
and `research/tokenizer64k-measurement.json`.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "agentic"))
from protocol import STRUCTURAL_MARKERS  # noqa: E402

HARD15 = Path("/mnt/e43497ab-0ff2-45b4-b45f-28de3339a53e/data-token-hard15")
ATOMIC32 = ROOT / "tokenizer32k_atomic.json"
OUT64 = ROOT / "tokenizer64k_atomic.json"
RESULT = ROOT / "research" / "tokenizer64k-measurement.json"

#: Every string that is a special token in the 32k atomic file: replaced with a
#: doc separator in training text so BPE never spends merges spelling a marker.
ATOMIC_SPECIALS = [
    "<pad>",
    "<s>",
    "</s>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
    "<|tool|>",
    "<|result|>",
    "<tool_call>",
    "</tool_call>",
    "<|system|>",
    "<|think|>",
    "<|/think|>",
]
BASE_SPECIALS = ["<pad>", "<s>", "</s>"]

# Sampling: 60 chunks of 1M old tokens, evenly strided over the 2.0B stream,
# topped up chunk-by-chunk until >=210MB of text. The RU zone is excluded.
CHUNKS = 60
CHUNK_TOKENS = 1_000_000
TARGET_BYTES = 210_000_000
EXCL_LO, EXCL_HI = 1_895_000_000, 1_925_000_000
RU_WINDOW = (1_900_000_000, 1_920_000_000)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def decode_range(tok32: Tokenizer, ids: np.ndarray) -> str:
    """Decode a long id slice in pieces (one decode call per 100k ids)."""
    parts = []
    for i in range(0, len(ids), 100_000):
        parts.append(tok32.decode(ids[i : i + 100_000].tolist(), skip_special_tokens=False))
    return "".join(parts)


def clean(text: str) -> tuple[str, int]:
    n = 0
    for s in ATOMIC_SPECIALS:
        n += text.count(s)
        text = text.replace(s, "\n\n")
    return text, n


def overlaps(start: int, length: int) -> bool:
    return start < EXCL_HI and start + length > EXCL_LO


def main() -> None:
    if OUT64.exists():
        raise SystemExit(f"{OUT64} exists; refusing to overwrite a tokenizer")
    t_all = time.time()
    tok32 = Tokenizer.from_file(str(ATOMIC32))
    hard = np.memmap(HARD15 / "train.bin", dtype=np.uint16, mode="r")
    n_tokens = len(hard)
    log(f"hard15 train tokens (measured from file): {n_tokens:,}")

    # ---- training sample -------------------------------------------------
    starts = [int(i * n_tokens / CHUNKS) for i in range(CHUNKS)]
    starts = [EXCL_HI + 1 if overlaps(s, CHUNK_TOKENS) else s for s in starts]
    chunks: list[str] = []
    n_replaced = 0
    sample_bytes = 0

    def take(start: int) -> None:
        nonlocal n_replaced, sample_bytes
        text = decode_range(tok32, hard[start : start + CHUNK_TOKENS])
        text, k = clean(text)
        n_replaced += k
        sample_bytes += len(text.encode())
        chunks.append(text)

    t0 = time.time()
    for s in starts:
        take(s)
    extra = 0
    while sample_bytes < TARGET_BYTES and extra < 40:
        s = int((extra + 0.5) * n_tokens / 97) % (n_tokens - CHUNK_TOKENS)
        if overlaps(s, CHUNK_TOKENS):
            s = EXCL_HI + 1
        take(s)
        extra += 1
    log(
        f"sample: {len(chunks)} chunks, {sample_bytes / 1e6:.1f} MB text, "
        f"{n_replaced:,} special-token strings replaced, decode {time.time() - t0:.0f}s"
    )
    assert sample_bytes >= 200_000_000, sample_bytes

    # ---- train the 64k BPE ------------------------------------------------
    tok = Tokenizer(models.BPE(byte_fallback=True))
    tok.normalizer = tok32.normalizer
    tok.pre_tokenizer = tok32.pre_tokenizer
    tok.decoder = tok32.decoder
    # uint16 ceiling: corpus bins store ids as uint16 (`MAX_VOCAB = 65_536` in
    # app/src/dormouse/data/tokenizer.py:79), so the BPE base is 65527 rows and
    # the 9 structural markers take ids 65527-65535, total vocab exactly 65536.
    trainer = trainers.BpeTrainer(
        vocab_size=65527,
        min_frequency=2,
        special_tokens=BASE_SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    t0 = time.time()
    tok.train_from_iterator(iter(chunks), trainer)
    train_s = time.time() - t0

    # Same-sample 32k control: isolates the vocab-size effect from the
    # training-data-scale effect (the shipped 32k saw the full 2.0B stream;
    # this control and the candidate saw only the sample above). /tmp only.
    tokc = Tokenizer(models.BPE(byte_fallback=True))
    tokc.normalizer = tok32.normalizer
    tokc.pre_tokenizer = tok32.pre_tokenizer
    tokc.decoder = tok32.decoder
    t0 = time.time()
    tokc.train_from_iterator(
        iter(chunks),
        trainers.BpeTrainer(
            vocab_size=32768,
            min_frequency=2,
            special_tokens=BASE_SPECIALS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    control_s = time.time() - t0
    control_path = Path("/tmp/opencode/tokenizer32k_same_sample.json")
    tokc.save(str(control_path))
    log(f"32k same-sample control trained in {control_s:.0f}s -> {control_path}")
    base_vocab = tok.get_vocab_size(with_added_tokens=False)
    log(
        f"BPE trained in {train_s:.0f}s, base vocab rows={base_vocab}, "
        f"ids 0-2={[tok.token_to_id(s) for s in BASE_SPECIALS]}"
    )

    # ---- structural markers on top ----------------------------------------
    tok.add_special_tokens(list(STRUCTURAL_MARKERS))
    marker_ids = {m: tok.token_to_id(m) for m in STRUCTURAL_MARKERS}
    final_vocab = tok.get_vocab_size(with_added_tokens=True)
    for m, mid in marker_ids.items():
        ids = tok.encode(m, add_special_tokens=False).ids
        assert ids == [mid], (m, ids, mid)
    tok.save(str(OUT64))
    sha = hashlib.sha256(OUT64.read_bytes()).hexdigest()
    log(f"saved {OUT64.name}: vocab={final_vocab}, markers={marker_ids}, sha256={sha}")

    tok64 = Tokenizer.from_file(str(OUT64))
    tok32c = Tokenizer.from_file(str(control_path))

    # ---- fertility on hard15 heldout (clean for both tokenizers) ----------
    held_ids = np.memmap(HARD15 / "heldout.bin", dtype=np.uint16, mode="r")
    t0 = time.time()
    held_text = decode_range(tok32, held_ids)
    decode_s = time.time() - t0
    held_bytes = len(held_text.encode())
    # Re-encoding the heldout with the 32k tokenizer should reproduce its
    # token count; a mismatch is reported, not hidden.
    res: dict[str, object] = {
        "sample_bytes": sample_bytes,
        "sample_chunks": len(chunks),
        "special_strings_replaced_in_sample": n_replaced,
        "bpe_train_s": round(train_s, 1),
        "control32_train_s": round(control_s, 1),
        "base_vocab_rows": base_vocab,
        "final_vocab": final_vocab,
        "marker_ids": marker_ids,
        "tokenizer64k_file": OUT64.name,
        "tokenizer64k_sha256": sha,
        "heldout_bytes": held_bytes,
        "heldout_32k_token_count_on_disk": len(held_ids),
        "heldout_decode_s": round(decode_s, 1),
    }

    def fertility(name: str, text: str) -> dict[str, object]:
        out: dict[str, object] = {"bytes": len(text.encode())}
        for label, t in (("32k", tok32), ("64k", tok64), ("32k_same_sample", tok32c)):
            t1 = time.time()
            enc = t.encode(text)
            dt = time.time() - t1
            out[label] = {
                "tokens": len(enc.ids),
                "distinct_ids_used": len(set(enc.ids)),
                "tokens_per_byte": len(enc.ids) / out["bytes"],  # type: ignore[operator]
                "bytes_per_token": out["bytes"] / len(enc.ids),  # type: ignore[operator]
                "encode_s": round(dt, 2),
                "encode_tok_per_s": int(len(enc.ids) / dt),
            }
            log(f"{name} {label}: {len(enc.ids):,} tokens, {dt:.1f}s")
        g32, g64 = out["32k"], out["64k"]  # type: ignore[assignment]
        gain = 1 - g64["tokens"] / g32["tokens"]  # type: ignore[index]
        out["token_reduction_pct"] = round(100 * gain, 3)
        out["token_reduction_vs_control32_pct"] = round(
            100 * (1 - g64["tokens"] / out["32k_same_sample"]["tokens"]), 3
        )  # type: ignore[index]
        out["bytes_per_token_gain_pct"] = round(
            100 * (g64["bytes_per_token"] / g32["bytes_per_token"] - 1), 3
        )  # type: ignore[index]
        return out

    res["heldout"] = fertility("heldout", held_text)
    # roundtrip sanity on a prefix, both tokenizers
    for label, t in (("32k", tok32), ("64k", tok64)):
        probe = held_text[:200_000]
        back = t.decode(t.encode(probe).ids, skip_special_tokens=False)
        res[f"roundtrip_{label}_prefix200k"] = back == probe

    # encode_batch speed (parallel) over the heldout docs, for corpus-build costing
    docs = held_text.split("\x00")
    for label, t in (("32k", tok32), ("64k", tok64)):
        t1 = time.time()
        enc = t.encode_batch(docs)
        dt = time.time() - t1
        ntok = sum(len(e.ids) for e in enc)
        res[f"encode_batch_{label}"] = {
            "tokens": ntok,
            "s": round(dt, 2),
            "tok_per_s": int(ntok / dt),
        }
        log(f"encode_batch {label}: {ntok:,} tokens in {dt:.1f}s")

    # ---- RU slice: reserved zone of hard15 train, never sampled -----------
    ru_parts: list[str] = []
    ru_bytes = 0
    win = hard[RU_WINDOW[0] : RU_WINDOW[1]]
    for i in range(0, len(win), 200_000):
        txt = decode_range(tok32, win[i : i + 200_000])
        txt, _ = clean(txt)
        cyr = sum(1 for ch in txt if "\u0400" <= ch <= "\u04ff")
        if len(txt) and cyr / len(txt) > 0.35:
            ru_parts.append(txt)
            ru_bytes += len(txt.encode())
    ru_text = "".join(ru_parts)
    res["ru_slice_bytes"] = ru_bytes
    res["ru_slice"] = fertility("RU-slice", ru_text) if ru_bytes else None
    if ru_bytes:
        log(f"RU slice: {ru_bytes / 1e6:.2f} MB from reserved zone")

    res["total_s"] = round(time.time() - t_all, 1)
    RESULT.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    log(f"wrote {RESULT} in {res['total_s']}s")
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

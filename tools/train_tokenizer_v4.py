"""Train 64k/128k byte-level BPE tokenizers on train.bytes (v4 recipe) and measure.

Sample: 200 MB from data-bytes-v3/train.bytes, strided over [0, 880 MB), sliced on
newline boundaries (no line cut), special-token literals replaced with "\\n\\n".
Recipe: settings identical to tokenizer32k_atomic/64k_atomic (NFC, GPT-2 split,
ByteLevel), BpeTrainer(min_frequency=2, initial_alphabet=ByteLevel.alphabet(),
base_specials pad/s/eos), then STRUCTURAL_MARKERS appended as atomic ids.
64k_v4 base 65527 + 9 = 65536; 128k_v4 base 131063 + 9 = 131072.

Writes train/tokenizer64k_v4.json, train/tokenizer128k_v4.json and
train/research/tokenizer-v4-measurement.json. Never overwrites tokenizers.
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

TRAIN = ROOT / "data-bytes-v3" / "train.bytes"
EVAL = ROOT / "data-bytes-v3" / "eval-contract-heldout.bytes"
RESULT = ROOT / "research" / "tokenizer-v4-measurement.json"
BASE_SPECIALS = ["<pad>", "<s>", "</s>"]
SPECIAL_LITERALS = [
    "<pad>", "<s>", "</s>", "<|user|>", "<|assistant|>", "<|end|>",
    "<|tool|>", "<|result|>", "<tool_call>", "</tool_call>",
    "<|system|>", "<|think|>", "<|/think|>",
]
TARGET_BYTES = 205_000_000
REGION_END = 880_000_000
TAIL_OFFSET, TAIL_LEN = 900_000_000, 30_000_000
END_TAIL_LEN = 30_000_000


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def clean(text: str) -> tuple[str, int]:
    n = 0
    for s in SPECIAL_LITERALS:
        n += text.count(s)
        text = text.replace(s, "\n\n")
    return text, n


def make_sample() -> tuple[list[str], int, int, int]:
    data = TRAIN.read_bytes()
    region_end = min(REGION_END, len(data))
    n_blocks = 240
    block = 1_400_000
    chunks: list[str] = []
    total = 0
    replaced = 0
    for i in range(n_blocks):
        if total >= TARGET_BYTES:
            break
        off = int(i * region_end / n_blocks)
        raw = data[off : min(region_end, off + block)]
        a = raw.find(b"\n")
        b = raw.rfind(b"\n")
        if a < 0 or b <= a:
            continue
        raw = raw[a + 1 : b + 1]
        if not raw:
            continue
        try:
            txt = raw.decode("utf-8")
        except UnicodeDecodeError:
            txt = raw.decode("utf-8", errors="ignore")
            if not txt:
                continue
        txt, k = clean(txt)
        replaced += k
        chunks.append(txt)
        total += len(txt.encode("utf-8"))
    return chunks, total, replaced, len(chunks)


def train_one(name: str, vocab_size: int, ref: Tokenizer, chunks: list[str], out: Path) -> dict:
    t0 = time.time()
    tok = Tokenizer(models.BPE(byte_fallback=True))
    tok.normalizer = ref.normalizer
    tok.pre_tokenizer = ref.pre_tokenizer
    tok.decoder = ref.decoder
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=BASE_SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(iter(chunks), trainer)
    train_s = time.time() - t0
    base_vocab = tok.get_vocab_size(with_added_tokens=False)
    tok.add_special_tokens(list(STRUCTURAL_MARKERS))
    marker_ids = {m: tok.token_to_id(m) for m in STRUCTURAL_MARKERS}
    final_vocab = tok.get_vocab_size(with_added_tokens=True)
    for m, mid in marker_ids.items():
        ids = tok.encode(m, add_special_tokens=False).ids
        assert ids == [mid], (m, ids, mid)
    tok.save(str(out))
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    log(f"{name}: base_vocab={base_vocab} final={final_vocab} train={train_s:.0f}s sha={sha[:16]}")
    return {
        "file": out.name,
        "sha256": sha,
        "base_vocab": base_vocab,
        "final_vocab": final_vocab,
        "marker_ids": marker_ids,
        "train_s": round(train_s, 1),
    }


def measure_slice(label: str, raw: bytes, toks: dict[str, Tokenizer]) -> dict:
    text = raw.decode("utf-8", errors="replace")
    out: dict = {"label": label, "bytes": len(raw)}
    for name, tok in toks.items():
        t0 = time.time()
        ids = tok.encode(text, add_special_tokens=False).ids
        dt = time.time() - t0
        out[name] = {
            "tokens": len(ids),
            "bytes_per_token": len(raw) / len(ids),
            "tokens_per_byte": len(ids) / len(raw),
            "encode_s": round(dt, 1),
            "distinct_ids": len(set(ids)),
            "max_id": max(ids),
        }
        log(f"{label} {name}: tokens={len(ids):,} B/tok={len(raw) / len(ids):.3f} ({dt:.0f}s)")
    return out


def main() -> None:
    t_all = time.time()
    out64 = ROOT / "tokenizer64k_v4.json"
    out128 = ROOT / "tokenizer128k_v4.json"
    for p in (out64, out128):
        if p.exists():
            raise SystemExit(f"{p} exists; refusing to overwrite")
    ref = Tokenizer.from_file(str(ROOT / "tokenizer32k_atomic.json"))
    chunks, sample_bytes, replaced, nchunks = make_sample()
    log(f"sample: {sample_bytes / 1e6:.1f} MB in {nchunks} line-aligned chunks, {replaced} specials replaced")
    assert sample_bytes >= 200_000_000, sample_bytes

    meta = {
        "sample_bytes": sample_bytes,
        "sample_chunks": nchunks,
        "special_strings_replaced": replaced,
        "sample_region": [0, REGION_END],
        "tokenizers": {},
    }
    meta["tokenizers"]["64k_v4"] = train_one("64k_v4", 65527, ref, chunks, out64)
    meta["tokenizers"]["128k_v4"] = train_one("128k_v4", 131063, ref, chunks, out128)

    toks = {
        "32k_special": Tokenizer.from_file(str(ROOT / "tokenizer32k_special.json")),
        "64k_atomic": Tokenizer.from_file(str(ROOT / "tokenizer64k_atomic.json")),
        "64k_v4": Tokenizer.from_file(str(out64)),
        "128k_v4": Tokenizer.from_file(str(out128)),
    }
    # roundtrip prefix for new tokenizers
    raw_eval = EVAL.read_bytes()
    probe = raw_eval[:100_000].decode("utf-8", errors="ignore")
    meta["roundtrip_prefix100k"] = {
        n: toks[n].decode(toks[n].encode(probe, add_special_tokens=False).ids, skip_special_tokens=False) == probe
        for n in ("64k_v4", "128k_v4")
    }
    raw_tail = TRAIN.read_bytes()[TAIL_OFFSET : TAIL_OFFSET + TAIL_LEN]
    raw_end = TRAIN.read_bytes()[-END_TAIL_LEN:]
    meta["slices"] = {
        "offset_900MB_30MB": measure_slice("offset_900MB_30MB", raw_tail, toks),
        "tail_30MB": measure_slice("tail_30MB", raw_end, toks),
        "eval_contract_heldout": measure_slice("eval_contract_heldout", raw_eval, toks),
    }
    meta["total_s"] = round(time.time() - t_all, 1)
    RESULT.write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(json.dumps(meta, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

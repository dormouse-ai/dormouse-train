#!/usr/bin/env python3
"""Stage-0 byte toolkit for the v3 byte patcher (ByteLevel tokenizer32k_special).

Exact decode
------------
`tokenizer32k_special.json` is a GPT-2 ByteLevel BPE tokenizer:
  * base token ids map to raw bytes through the GPT-2 byte-to-unicode table
    (`char_to_byte`, e.g. U+0120 'Ġ' -> 0x20, U+010A 'Ċ' -> 0x0A);
  * added tokens ids 0,1,2 and 32768..32772 map to their literal UTF-8 content
    ('<pad>', '<s>', '</s>', '<|user|>', '<|assistant|>', '<|end|>', '<|tool|>',
    '<|result|>').
Concatenating pieces equals `tokenizer.decode(ids, skip_special_tokens=False)
.encode("utf-8")` exactly. The tokenizer SHA-256 is pinned to the Stage-0
contract (`0eaa43...`); a different file is refused.

Byte BPB formulas
-----------------
For a scored byte span of B real bytes with total CE NLL N nats:
    BPB_byte = N / (ln2 * B) = CE_nats_per_byte / ln2.
For a token model scored on the same span with T targets, total NLL N nats,
and exact byte length B of those T target tokens (recomputed on the span,
never stream-wide):
    BPB_token = N / (ln2 * B)
              = (N / T) / ln2 / (B / T)
              = CE_nats_per_token / ln2 / bytes_per_token_scored
which is `dormouse_train.eval.bpb.bpb(loss, B/T)`. EOS/format control-token
spans (added/special ids) are excluded from N and B and reported separately as
`off`/`off_bytes`; they never enter BPB.

S1/S2 reporting contract (exact fields to log in run journal + eval JSON)
-------------------------------------------------------------------------
Every byte-BPB evaluation writes one JSON object:
    {
      "metric": "byte_bpb",
      "bytes_scored": int,      # exact denominator B, > 0
      "nats": float,            # sum CE nats over scored target bytes only
      "bpb": float,             # nats / (ln2 * bytes_scored)
      "off": float,             # excluded EOS/format CE nats (never in bpb)
      "off_bytes": int,         # excluded EOS/format bytes
      "sha": str,               # sha256 hex of the scored byte stream
      "window_count": int,      # number of eval windows (16 screen, 64 confirm)
      "window": 2048,           # bytes per window target
      "tokenizer_sha256": str,  # pinned 0eaa43...
      "source": str,            # heldout byte file path
      "checkpoint": str,        # checkpoint path/step
      "model": str,             # arm label (e.g. patcher_t3.3, bpe_p1, ...)
      "kind": str               # "screen" (agentic 16w) or "confirm" (contract 64w)
    }
A paired BPE token re-score on the same windows logs the same fields via
`make_token_bpb_report` plus `tokens_scored`, `bytes_per_token_scored`,
`mean_nats_per_token`, `bpb_classic`; `check_paired_gate` enforces identical
`bytes_scored`, `sha`, `window_count` and byte BPB <= token BPB + 0.10.
Non-finite values, zero denominators, bad hashes and mismatched spans raise.

CLI
---
    python train/tools/byte_v3.py build      # train + heldout byte files/manifests
    python train/tools/byte_v3.py selftest   # roundtrip, full-stream, BPB anchors
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent
TOKENIZER_JSON = TRAIN / "tokenizer32k_special.json"
TRAIN_BIN = TRAIN / "data-pretrain-bound" / "train.bin"
EVAL_HELDOUT = TRAIN / "data-eval-contract" / "heldout.bin"
AGENTIC_HELDOUT = TRAIN / "data-agentic-special" / "heldout.bin"
STAGE0_DIR = TRAIN / "byte-stage0"
BYTES_DIR = TRAIN / "data-bytes-v3"

LN2 = math.log(2.0)
TOKENIZER_SHA256 = "0eaa43c92f155dde98041a768be28beab0c689e8509f5886e78293e295c9ba77"
STAGE0_TOTAL_BYTES = 1_191_499_615
STAGE0_TRAIN20M_SHA = "8bc43bb18d4a4d09cb52f0e3ab64acbed571d0e83871f4ce5d216f57121690f9"
STAGE0_HELDOUT4M_SHA = "14e50d44b590c963990377263ef0571da0f54f3d9b2ca5816c38fe62cfe2431d"
STAGE0_AGENTIC_SHA = "743d403bbb932b0eaea90f8ad209a830e0ea5751372bed58d0c5d47bbbf421b1"
STAGE0_EVAL_SHA = "28d5904f09d1e128b36c667eedda99e889e502633b4a993fad98cc62cf8decb7"
DEFAULT_WINDOW = 2048
MIN_FREE_BYTES = 5 * 1024**3


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def gpt2_char_to_byte() -> dict[str, int]:
    """Standard GPT-2 byte-to-unicode inverse, with the two notation anchors."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for byte in range(256):
        if byte not in bs:
            bs.append(byte)
            cs.append(256 + n)
            n += 1
    mapping = {chr(c): b for b, c in zip(bs, cs, strict=True)}
    if len(mapping) != 256 or set(mapping.values()) != set(range(256)):
        raise ValueError("GPT-2 byte table is not a bijection over 256 bytes")
    if mapping.get("Ġ") != 0x20 or mapping.get("Ċ") != 0x0A:
        raise ValueError("GPT-2 byte table anchors failed: Ġ must be 0x20, Ċ 0x0A")
    return mapping


@dataclass(frozen=True)
class ByteTable:
    """Exact id -> byte piece table for a ByteLevel tokenizer with added tokens."""

    pieces: tuple[bytes, ...]
    lengths: np.ndarray
    added: tuple[tuple[int, str], ...]
    special_ids: tuple[int, ...]
    tokenizer_sha256: str
    tokenizer_path: str

    @property
    def vocab_size(self) -> int:
        return len(self.pieces)


def load_byte_level(
    tokenizer_path: Path | str = TOKENIZER_JSON,
    *,
    expected_sha256: str | None = TOKENIZER_SHA256,
) -> ByteTable:
    """Build and validate the exact byte table bound to the GPT-2 byte table."""
    path = Path(tokenizer_path)
    digest = sha256_file(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"tokenizer sha256 {digest} != pinned {expected_sha256} ({path})")
    data = json.loads(path.read_text())
    model = data.get("model", {})
    if model.get("type") != "BPE":
        raise ValueError(f"{path}: model.type={model.get('type')!r}, expected BPE")
    if data.get("decoder", {}).get("type") != "ByteLevel":
        raise ValueError(f"{path}: decoder is not ByteLevel")

    char_to_byte = gpt2_char_to_byte()
    id_to_piece: dict[int, str] = {}
    for piece, index in model["vocab"].items():
        token_id = int(index)
        if token_id in id_to_piece:
            raise ValueError(f"duplicate vocab id {token_id}")
        id_to_piece[token_id] = piece

    specials: dict[int, bytes] = {}
    added: list[tuple[int, str]] = []
    for token in data.get("added_tokens", []):
        token_id = int(token["id"])
        content = token["content"]
        if token_id in specials:
            raise ValueError(f"duplicate added token id {token_id}")
        specials[token_id] = content.encode("utf-8")
        added.append((token_id, content))
    for required in range(32768, 32773):
        if required not in specials:
            raise ValueError(f"missing added token id {required}")

    size = max(max(id_to_piece), max(specials)) + 1
    pieces: list[bytes] = []
    for token_id in range(size):
        if token_id in specials:
            raw = specials[token_id]
            if token_id in id_to_piece:
                translated = bytes(char_to_byte[c] for c in id_to_piece[token_id])
                if translated != raw:
                    raise ValueError(
                        f"id {token_id}: vocab piece bytes {translated!r} "
                        f"!= added token literal {raw!r}"
                    )
        elif token_id in id_to_piece:
            try:
                raw = bytes(char_to_byte[c] for c in id_to_piece[token_id])
            except KeyError as exc:
                raise ValueError(
                    f"id {token_id}: vocab piece {id_to_piece[token_id]!r} has "
                    f"char {exc.args[0]!r} outside the GPT-2 byte table"
                ) from exc
        else:
            raise ValueError(f"no byte piece for token id {token_id}")
        pieces.append(raw)

    if len(pieces) != 32773:
        raise ValueError(f"expected vocab 32773 (32768 BPE + 5 added), got {len(pieces)}")
    expected_literals = {
        32768: b"<|user|>",
        32769: b"<|assistant|>",
        32770: b"<|end|>",
        32771: b"<|tool|>",
        32772: b"<|result|>",
    }
    for token_id, literal in expected_literals.items():
        if pieces[token_id] != literal:
            raise ValueError(f"id {token_id}: piece {pieces[token_id]!r} != {literal!r}")

    lengths = np.array([len(piece) for piece in pieces], dtype=np.uint16)
    special_ids = tuple(sorted(specials))
    return ByteTable(
        pieces=tuple(pieces),
        lengths=lengths,
        added=tuple(added),
        special_ids=special_ids,
        tokenizer_sha256=digest,
        tokenizer_path=str(path),
    )


def _validate_ids(ids: np.ndarray, vocab_size: int) -> np.ndarray:
    arr = np.asarray(ids)
    if arr.ndim != 1:
        raise ValueError(f"ids must be 1-D, got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"ids must be integers, got dtype {arr.dtype}")
    if arr.size:
        lo, hi = int(arr.min()), int(arr.max())
        if lo < 0 or hi >= vocab_size:
            raise ValueError(f"token id out of range [0,{vocab_size}): {lo}..{hi}")
    return arr


def decode_ids(ids: Sequence[int] | np.ndarray, table: ByteTable) -> bytes:
    """Exact ByteLevel decode(ids) -> bytes (no UTF-8 replacement)."""
    arr = _validate_ids(np.asarray(ids), table.vocab_size)
    if arr.size == 0:
        return b""
    return b"".join([table.pieces[int(x)] for x in arr.tolist()])


def decode_chunks(
    ids: np.ndarray,
    table: ByteTable,
    *,
    chunk_tokens: int = 2_000_000,
) -> Iterator[tuple[int, bytes]]:
    """Yield (token_count, decoded bytes) chunks while accumulating nothing."""
    if chunk_tokens <= 0:
        raise ValueError("chunk_tokens must be > 0")
    total = len(ids)
    for start in range(0, total, chunk_tokens):
        chunk = _validate_ids(ids[start : start + chunk_tokens], table.vocab_size)
        yield len(chunk), b"".join([table.pieces[int(x)] for x in chunk.tolist()])


def decode_bin(
    bin_path: Path | str,
    table: ByteTable,
    *,
    out_path: Path | str | None = None,
    chunk_tokens: int = 2_000_000,
) -> dict:
    """Decode a uint16 token bin to exact bytes, verify lengths, and describe it.

    If `out_path` is given the stream is written atomically (tmp + replace) and
    hashed while writing; otherwise only statistics and the stream hash are
    computed. Full-stream length is checked against sum(count * piece_length).
    """
    source = Path(bin_path)
    size = source.stat().st_size
    if size % 2 != 0:
        raise ValueError(f"{source}: {size} bytes is not a uint16 token stream")
    ids = np.memmap(source, dtype=np.uint16, mode="r")
    tokens = len(ids)
    counts = np.zeros(table.vocab_size, dtype=np.int64)
    digest = hashlib.sha256()
    total_bytes = 0
    max_id = -1
    out = None
    tmp_path = None
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_name(out_path.name + ".tmp")
        out = tmp_path.open("wb")
    try:
        for start in range(0, tokens, chunk_tokens):
            chunk = _validate_ids(ids[start : start + chunk_tokens], table.vocab_size)
            if chunk.size:
                max_id = max(max_id, int(chunk.max()))
                counts += np.bincount(chunk, minlength=table.vocab_size)[: table.vocab_size]
            raw = b"".join([table.pieces[int(x)] for x in chunk.tolist()])
            total_bytes += len(raw)
            digest.update(raw)
            if out is not None:
                out.write(raw)
        if out is not None:
            out.flush()
            out.close()
            out = None
    except BaseException:
        if out is not None:
            out.close()
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()
        raise

    expected = int(np.dot(counts, table.lengths.astype(np.int64)))
    if total_bytes != expected:
        raise RuntimeError(
            f"{source}: decoded {total_bytes} bytes != sum(count*piece_len) {expected}"
        )
    if int(counts.sum()) != tokens:
        raise RuntimeError(f"{source}: token count mismatch {int(counts.sum())} != {tokens}")

    if tmp_path is not None and out_path is not None:
        tmp_path.replace(out_path)

    max_len = int(table.lengths.max())
    length_hist = np.zeros(max_len + 1, dtype=np.int64)
    for token_id in range(table.vocab_size):
        length_hist[int(table.lengths[token_id])] += int(counts[token_id])
    histogram = {
        str(length): {
            "tokens": int(length_hist[length]),
            "bytes": int(length * length_hist[length]),
        }
        for length in range(max_len + 1)
        if length_hist[length]
    }
    special_tokens = {}
    for token_id in table.special_ids:
        content = next(c for i, c in table.added if i == token_id)
        special_tokens[str(token_id)] = {
            "content": content,
            "bytes_len": int(table.lengths[token_id]),
            "tokens": int(counts[token_id]),
            "bytes": int(counts[token_id] * int(table.lengths[token_id])),
        }
    special_bytes = sum(int(item["bytes"]) for item in special_tokens.values())
    eos_info = {
        "definition": (
            "added/special ids (pad, bos, eos, role/tool/result tags) are control "
            "spans: excluded from BPB scored bytes/CE and reported in off/off_bytes; "
            "their literal bytes remain in the decoded stream"
        ),
        "candidate_eos_ids": [2, 32770],
        "candidate_eos_tokens": {
            "2": int(counts[2]),
            "32770": int(counts[32770]),
        },
        "special_ids": list(table.special_ids),
        "special_tokens": special_tokens,
        "special_tokens_total": int(sum(v["tokens"] for v in special_tokens.values())),
        "special_bytes_total": int(special_bytes),
        "scored_bytes_excluding_specials": int(total_bytes - special_bytes),
    }
    stream_sha = digest.hexdigest()
    if out_path is not None and sha256_file(out_path) != stream_sha:
        raise RuntimeError(f"{out_path}: written file hash differs from stream hash")
    return {
        "source": {
            "path": str(source.resolve()),
            "sha256": sha256_file(source),
            "file_bytes": size,
            "dtype": "uint16",
            "byteorder": sys.byteorder,
            "tokens": int(tokens),
            "max_id": int(max_id),
        },
        "output": str(out_path.resolve()) if out_path is not None else None,
        "bytes": int(total_bytes),
        "sha256": stream_sha,
        "bytes_per_token": float(total_bytes / tokens) if tokens else 0.0,
        "token_byte_length": {
            "min": int(np.nonzero(length_hist)[0][0]) if tokens else 0,
            "max": int(np.nonzero(length_hist)[0][-1]) if tokens else 0,
            "mean": float(total_bytes / tokens) if tokens else 0.0,
            "histogram": histogram,
        },
        "eos_tag": eos_info,
    }


# ---------------------------------------------------------------------------
# Byte windows and token <-> byte alignment


@dataclass(frozen=True)
class ByteWindow:
    """Target byte span [start, end) for causal byte scoring."""

    index: int
    start: int
    end: int

    @property
    def length(self) -> int:
        return self.end - self.start


def tile_windows(total_bytes: int, window: int = DEFAULT_WINDOW) -> Iterator[ByteWindow]:
    """Sequential non-overlapping windows of `window` bytes tiling [0,total).

    Stride equals `window`; the final window may be shorter; every real byte is
    covered exactly once, so sum(length) == total_bytes is the exact denominator.
    """
    if total_bytes < 0 or window <= 0:
        raise ValueError(f"bad window args total_bytes={total_bytes} window={window}")
    index = 0
    start = 0
    while start < total_bytes:
        end = min(start + window, total_bytes)
        yield ByteWindow(index, start, end)
        index += 1
        start = end


def sliding_windows(
    total_bytes: int, window: int = DEFAULT_WINDOW, stride: int = 1
) -> Iterator[ByteWindow]:
    """Full `window`-byte windows with stride `stride` (stride=1 -> every offset)."""
    if total_bytes < 0 or window <= 0 or stride <= 0:
        raise ValueError(
            f"bad window args total_bytes={total_bytes} window={window} stride={stride}"
        )
    if total_bytes < window:
        return
    for index, start in enumerate(range(0, total_bytes - window + 1, stride)):
        yield ByteWindow(index, start, start + window)


def iter_window_bytes(
    data: bytes, window: int = DEFAULT_WINDOW, stride: int | None = None
) -> Iterator[tuple[ByteWindow, bytes]]:
    """Yield (window, bytes). stride=None tiles all bytes; stride=k slides full windows."""
    if stride is None:
        for span in tile_windows(len(data), window):
            yield span, data[span.start : span.end]
    else:
        for span in sliding_windows(len(data), window, stride):
            yield span, data[span.start : span.end]


def token_byte_offsets(ids: Sequence[int] | np.ndarray, table: ByteTable) -> np.ndarray:
    """Cumulative byte offset before/after each token, length len(ids)+1."""
    arr = _validate_ids(np.asarray(ids), table.vocab_size)
    lengths = table.lengths[arr].astype(np.int64) if arr.size else np.zeros(0, np.int64)
    return np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(lengths, dtype=np.int64)))


def scored_byte_mask(
    ids: Sequence[int] | np.ndarray,
    table: ByteTable,
    *,
    special_ids: Sequence[int] | None = None,
) -> np.ndarray:
    """Boolean per-byte mask over decode(ids): False for EOS/format special spans."""
    arr = _validate_ids(np.asarray(ids), table.vocab_size)
    excluded = tuple(table.special_ids if special_ids is None else special_ids)
    is_special = np.isin(arr, np.asarray(excluded, dtype=np.int64))
    lengths = table.lengths[arr].astype(np.int64) if arr.size else np.zeros(0, np.int64)
    return np.repeat(~is_special, lengths)


def eos_tag_accounting(
    ids: Sequence[int] | np.ndarray,
    table: ByteTable,
    *,
    special_ids: Sequence[int] | None = None,
) -> dict:
    """Exact byte denominator split into scored real bytes vs off (special) bytes."""
    arr = _validate_ids(np.asarray(ids), table.vocab_size)
    excluded = tuple(table.special_ids if special_ids is None else special_ids)
    lengths = table.lengths[arr].astype(np.int64) if arr.size else np.zeros(0, np.int64)
    is_special = np.isin(arr, np.asarray(excluded, dtype=np.int64))
    total = int(lengths.sum())
    off_bytes = int(lengths[is_special].sum())
    return {
        "tokens": int(arr.size),
        "special_tokens": int(is_special.sum()),
        "total_bytes": total,
        "scored_bytes": int(total - off_bytes),
        "off_bytes": off_bytes,
    }


# ---------------------------------------------------------------------------
# BPB helpers and S1/S2 report contract


def _check_nats(nats: float) -> float:
    if not math.isfinite(nats):
        raise ValueError(f"CE nats is not finite: {nats!r}")
    if nats < 0.0:
        raise ValueError(f"CE nats cannot be negative: {nats!r}")
    return float(nats)


def byte_bpb(nats: float, bytes_scored: int) -> float:
    """Primary byte BPB: sum_CE_nats / (ln2 * bytes_scored)."""
    value = _check_nats(nats)
    if not isinstance(bytes_scored, (int, np.integer)) or int(bytes_scored) <= 0:
        raise ValueError(f"bytes_scored={bytes_scored!r} cannot carry a BPB")
    return value / (LN2 * int(bytes_scored))


def token_bpb_classic(mean_nats_per_token: float, bytes_per_token_scored: float) -> float:
    """Existing eval/bpb.py form: CE_nats_per_token / ln2 / bytes_per_token_scored."""
    loss = _check_nats(mean_nats_per_token)
    if not math.isfinite(bytes_per_token_scored) or bytes_per_token_scored <= 0.0:
        raise ValueError(f"bytes_per_token_scored={bytes_per_token_scored!r} cannot carry bytes")
    return loss / LN2 / float(bytes_per_token_scored)


def token_bpb_from_accounting(
    nats: float,
    *,
    tokens_scored: int,
    bytes_scored: int,
) -> dict:
    """Crosswalk total token NLL and exact same-span byte denominator."""
    value = _check_nats(nats)
    if int(tokens_scored) <= 0 or int(bytes_scored) <= 0:
        raise ValueError(f"tokens_scored={tokens_scored} bytes_scored={bytes_scored} must be > 0")
    crosswalk = byte_bpb(value, int(bytes_scored))
    bpt = int(bytes_scored) / int(tokens_scored)
    classic = token_bpb_classic(value / int(tokens_scored), bpt)
    if abs(crosswalk - classic) > 1e-12:
        raise ValueError(f"BPB crosswalk mismatch: {crosswalk} vs {classic}")
    return {
        "nats": value,
        "tokens_scored": int(tokens_scored),
        "bytes_scored": int(bytes_scored),
        "bytes_per_token_scored": bpt,
        "mean_nats_per_token": value / int(tokens_scored),
        "bpb": crosswalk,
        "bpb_classic": classic,
    }


REPORT_REQUIRED_KEYS = (
    "metric",
    "bytes_scored",
    "nats",
    "bpb",
    "off",
    "off_bytes",
    "sha",
    "window_count",
)


def _check_sha(value: object) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"sha must be a 64-hex sha256 string, got {value!r}")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ValueError(f"sha is not hex: {value!r}") from exc
    return value


def make_byte_bpb_report(
    *,
    nats: float,
    bytes_scored: int,
    off: float,
    off_bytes: int,
    sha: str,
    window_count: int,
    source: str,
    checkpoint: str,
    model: str,
    kind: str = "screen",
    window: int = DEFAULT_WINDOW,
    tokenizer_sha256: str = TOKENIZER_SHA256,
) -> dict:
    """Build the exact S1/S2 byte-BPB report JSON (see module docstring)."""
    report = {
        "metric": "byte_bpb",
        "bytes_scored": int(bytes_scored),
        "nats": _check_nats(nats),
        "bpb": byte_bpb(nats, int(bytes_scored)),
        "off": _check_nats(off),
        "off_bytes": int(off_bytes),
        "sha": _check_sha(sha),
        "window_count": int(window_count),
        "window": int(window),
        "tokenizer_sha256": tokenizer_sha256,
        "source": str(source),
        "checkpoint": str(checkpoint),
        "model": str(model),
        "kind": str(kind),
    }
    return validate_byte_bpb_report(report)


def validate_byte_bpb_report(report: dict) -> dict:
    """Reject non-finite, zero-denominator, or inconsistent reports."""
    missing = [key for key in REPORT_REQUIRED_KEYS if key not in report]
    if missing:
        raise ValueError(f"byte BPB report missing fields: {missing}")
    if int(report["bytes_scored"]) <= 0:
        raise ValueError(f"bytes_scored={report['bytes_scored']} is not a measurement")
    if int(report["window_count"]) <= 0:
        raise ValueError("window_count must be > 0")
    if int(report["off_bytes"]) < 0:
        raise ValueError("off_bytes cannot be negative")
    _check_sha(report["sha"])
    expected = byte_bpb(report["nats"], int(report["bytes_scored"]))
    if not math.isfinite(report["bpb"]) or abs(report["bpb"] - expected) > 1e-9:
        raise ValueError(f"bpb={report['bpb']} != formula {expected}")
    if report["tokenizer_sha256"] != TOKENIZER_SHA256:
        raise ValueError(f"tokenizer_sha256={report['tokenizer_sha256']} is not pinned")
    return report


def make_token_bpb_report(
    *,
    nats: float,
    tokens_scored: int,
    bytes_scored: int,
    sha: str,
    window_count: int,
    source: str,
    checkpoint: str,
    model: str,
    kind: str = "screen",
    window: int = DEFAULT_WINDOW,
    tokenizer_sha256: str = TOKENIZER_SHA256,
) -> dict:
    """Paired BPE token re-score on the exact same byte span/windows.

    `bytes_scored` must be the sum of exact target-token byte lengths on that
    span, not a stream-wide bytes-per-token average.
    """
    accounting = token_bpb_from_accounting(
        nats, tokens_scored=int(tokens_scored), bytes_scored=int(bytes_scored)
    )
    report = {
        "metric": "token_bpb_paired",
        "bytes_scored": accounting["bytes_scored"],
        "tokens_scored": accounting["tokens_scored"],
        "nats": accounting["nats"],
        "mean_nats_per_token": accounting["mean_nats_per_token"],
        "bytes_per_token_scored": accounting["bytes_per_token_scored"],
        "bpb": accounting["bpb"],
        "bpb_classic": accounting["bpb_classic"],
        "sha": _check_sha(sha),
        "window_count": int(window_count),
        "window": int(window),
        "tokenizer_sha256": tokenizer_sha256,
        "source": str(source),
        "checkpoint": str(checkpoint),
        "model": str(model),
        "kind": str(kind),
    }
    if report["bytes_scored"] <= 0 or report["window_count"] <= 0:
        raise ValueError("paired token report has empty denominator or windows")
    if report["tokenizer_sha256"] != TOKENIZER_SHA256:
        raise ValueError(f"tokenizer_sha256={report['tokenizer_sha256']} is not pinned")
    return report


def check_paired_gate(byte_report: dict, token_report: dict, *, max_gap: float = 0.10) -> dict:
    """Gate byte BPB <= token BPB + max_gap on identical spans/windows/sha."""
    validate_byte_bpb_report(byte_report)
    if token_report.get("metric") != "token_bpb_paired":
        raise ValueError("token_report is not a paired token BPB report")
    for key in ("bytes_scored", "sha", "window_count"):
        if byte_report[key] != token_report[key]:
            raise ValueError(
                f"paired reports disagree on {key}: {byte_report[key]!r} != {token_report[key]!r}"
            )
    if int(token_report["tokens_scored"]) <= 0:
        raise ValueError("token_report has no scored tokens")
    gap = float(byte_report["bpb"]) - float(token_report["bpb"])
    return {
        "byte_bpb": float(byte_report["bpb"]),
        "token_bpb": float(token_report["bpb"]),
        "gap": gap,
        "max_gap": float(max_gap),
        "pass": gap <= float(max_gap),
        "bytes_scored": int(byte_report["bytes_scored"]),
        "window_count": int(byte_report["window_count"]),
        "sha": byte_report["sha"],
    }


# ---------------------------------------------------------------------------
# Build and selftest


def _roundtrip_check(tokenizer, table: ByteTable, ids: np.ndarray) -> bytes:
    arr = _validate_ids(np.asarray(ids), table.vocab_size)
    id_list = [int(x) for x in arr.tolist()]
    text = tokenizer.decode(id_list, skip_special_tokens=False)
    raw = decode_ids(arr, table)
    if text.encode("utf-8") != raw:
        raise AssertionError("table bytes != tokenizer.decode bytes")
    encoded = tokenizer.encode(text, add_special_tokens=False).ids
    if encoded != id_list:
        raise AssertionError("encode(decode(ids)) != ids")
    return raw


def _find_first(ids: np.memmap, target: int, chunk: int = 2_000_000) -> int | None:
    for start in range(0, len(ids), chunk):
        chunk_ids = np.asarray(ids[start : start + chunk])
        hits = np.flatnonzero(chunk_ids == target)
        if hits.size:
            return start + int(hits[0])
    return None


def _stage0_anchors(table: ByteTable, report: bool = True) -> dict:
    """Reproduce BYTE-STAGE0 bpb_sanity.py anchors with the byte_v3 helpers."""
    manifest = json.loads((STAGE0_DIR / "stage0.json").read_text())
    train_raw = (STAGE0_DIR / "train20m.bytes").read_bytes()
    held_raw = (STAGE0_DIR / "heldout4m.bytes").read_bytes()
    assert sha256_bytes(train_raw) == STAGE0_TRAIN20M_SHA
    assert sha256_bytes(held_raw) == STAGE0_HELDOUT4M_SHA
    train_bytes, held_bytes = len(train_raw), len(held_raw)
    source = manifest["slices"]["train"]["source"]
    ids = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    train_ids = np.asarray(ids[source["start_token"] : source["end_token"]])
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(TOKENIZER_JSON))
    held_ids = np.array(
        tokenizer.encode(held_raw.decode("utf-8"), add_special_tokens=False).ids,
        dtype=np.int64,
    )
    decoded = tokenizer.decode(held_ids.tolist(), skip_special_tokens=False)
    assert decoded.encode("utf-8") == held_raw
    held_tokens = len(held_ids)
    bpt_scored = held_bytes / held_tokens
    assert abs(bpt_scored - 3.776469679) < 1e-6

    # Uniform byte -> 8.000000 BPB.
    nll_ubyte = held_bytes * math.log(256.0)
    uniform_byte = byte_bpb(nll_ubyte, held_bytes)
    # Uniform 4-byte patch -> also 8.000000.
    patches, rem = divmod(held_bytes, 4)
    uniform_patch = byte_bpb((patches * 4 + rem) * math.log(256.0), held_bytes)
    # Uniform token over 32773 ids, crosswalk vs classic.
    nll_utok = held_tokens * math.log(32773)
    uniform_tok = token_bpb_from_accounting(
        nll_utok, tokens_scored=held_tokens, bytes_scored=held_bytes
    )
    # Byte unigram (Laplace) from train slice.
    train_bc = np.bincount(np.frombuffer(train_raw, dtype=np.uint8), minlength=256).astype(
        np.float64
    )
    prob_b = (train_bc + 1.0) / (train_bytes + 256.0)
    held_bc = np.bincount(np.frombuffer(held_raw, dtype=np.uint8), minlength=256).astype(np.float64)
    nll_unigram_byte = float(-np.sum(held_bc * np.log(prob_b)))
    unigram_byte = byte_bpb(nll_unigram_byte, held_bytes)
    # Token unigram (Laplace) from train tokens.
    train_tc = np.bincount(train_ids, minlength=32773).astype(np.float64)
    prob_t = (train_tc + 1.0) / (len(train_ids) + 32773)
    held_tc = np.bincount(held_ids, minlength=32773).astype(np.float64)
    nll_unigram_tok = float(-np.sum(held_tc * np.log(prob_t)))
    unigram_tok = token_bpb_from_accounting(
        nll_unigram_tok, tokens_scored=held_tokens, bytes_scored=held_bytes
    )
    anchors = {
        "slices": {
            "train_bytes": train_bytes,
            "held_bytes": held_bytes,
            "held_tokens": held_tokens,
            "bytes_per_token_scored": bpt_scored,
        },
        "uniform_byte_bpb": uniform_byte,
        "uniform_patch4_bpb": uniform_patch,
        "uniform_token_bpb_crosswalk": uniform_tok["bpb"],
        "uniform_token_bpb_classic": uniform_tok["bpb_classic"],
        "unigram_byte_bpb": unigram_byte,
        "unigram_token_bpb_crosswalk": unigram_tok["bpb"],
        "unigram_token_bpb_classic": unigram_tok["bpb_classic"],
    }
    # Pinned anchors from BYTE-STAGE0 (6 decimals).
    assert round(uniform_byte, 6) == 8.0 and round(uniform_patch, 6) == 8.0
    assert round(uniform_tok["bpb"], 6) == 3.972022
    assert round(unigram_byte, 6) == 5.384912
    assert round(unigram_tok["bpb"], 6) == 3.046068
    assert abs(uniform_tok["bpb"] - uniform_tok["bpb_classic"]) < 1e-12
    assert abs(unigram_tok["bpb"] - unigram_tok["bpb_classic"]) < 1e-12
    if report:
        print(
            f"anchors held_bytes={held_bytes} held_tokens={held_tokens} bpt_scored={bpt_scored:.9f}"
        )
        print(
            f"anchors uniform_byte_bpb={uniform_byte:.6f} "
            f"uniform_patch4_bpb={uniform_patch:.6f} "
            f"uniform_token_bpb={uniform_tok['bpb']:.6f}"
        )
        print(
            f"anchors unigram_byte_bpb={unigram_byte:.6f} "
            f"unigram_token_bpb={unigram_tok['bpb']:.6f} "
            f"ce_nats_per_token={unigram_tok['mean_nats_per_token']:.6f}"
        )
    return anchors


def build_bytes(out_dir: Path = BYTES_DIR, *, check_disk: bool = True) -> dict:
    """Decode the full pretrain stream + both reference heldouts with manifests."""
    t0 = time.time()
    out_dir = Path(out_dir)
    anchor = TRAIN if TRAIN.exists() else Path("/home")
    free = shutil.disk_usage(anchor).free
    print(f"DISK free_bytes={free} free_gib={free / 1024**3:.1f} need_bytes~1191500000")
    if check_disk and free < MIN_FREE_BYTES:
        raise RuntimeError(f"only {free / 1024**3:.1f} GiB free under {anchor}; need >= 5 GiB")
    out_dir.mkdir(parents=True, exist_ok=True)
    table = load_byte_level()
    stage0 = json.loads((STAGE0_DIR / "stage0.json").read_text())
    if stage0["tokenizer_sha256"] != table.tokenizer_sha256:
        raise RuntimeError("stage0 tokenizer sha != byte_v3 tokenizer sha")

    # Full train stream.
    t1 = time.time()
    train_stats = decode_bin(TRAIN_BIN, table, out_path=out_dir / "train.bytes")
    train_stats["timing_s"] = round(time.time() - t1, 3)
    print(
        f"TRAIN tokens={train_stats['source']['tokens']} bytes={train_stats['bytes']} "
        f"bpt={train_stats['bytes_per_token']:.9f} "
        f"sha256={train_stats['sha256']} sec={train_stats['timing_s']}"
    )
    if train_stats["bytes"] != STAGE0_TOTAL_BYTES:
        raise RuntimeError(f"train.bytes={train_stats['bytes']} != stage0 {STAGE0_TOTAL_BYTES}")
    special_counts = {k: v["tokens"] for k, v in train_stats["eos_tag"]["special_tokens"].items()}
    print(f"TRAIN special_counts={special_counts}")

    # Verify stage-0 train20m slice is the exact prefix of the full byte stream,
    # and the stage-0 heldout4m slice hash is unchanged.
    train20m = (STAGE0_DIR / "train20m.bytes").read_bytes()
    if sha256_bytes(train20m) != STAGE0_TRAIN20M_SHA:
        raise RuntimeError("stage0 train20m.bytes hash changed")
    with (out_dir / "train.bytes").open("rb") as handle:
        prefix = handle.read(len(train20m))
    if prefix != train20m:
        raise RuntimeError("train20m.bytes is not the exact prefix of train.bytes")
    held4m_sha = sha256_file(STAGE0_DIR / "heldout4m.bytes")
    if held4m_sha != STAGE0_HELDOUT4M_SHA:
        raise RuntimeError("stage0 heldout4m.bytes hash changed")
    print(
        f"STAGE0_PREFIX train20m_bytes={len(train20m)} match=PASS "
        f"heldout4m_sha_match={held4m_sha == STAGE0_HELDOUT4M_SHA}"
    )

    # Reference heldouts with manifests + stage0 hash verification.
    refs = {}
    for name, source, expected_sha, expected_bytes in (
        ("eval-contract-heldout", EVAL_HELDOUT, STAGE0_EVAL_SHA, 601_884),
        ("agentic-special-heldout", AGENTIC_HELDOUT, STAGE0_AGENTIC_SHA, 670_278),
    ):
        t2 = time.time()
        out_name = name + ".bytes"
        stats = decode_bin(source, table, out_path=out_dir / out_name)
        stats["timing_s"] = round(time.time() - t2, 3)
        stats["manifest"] = name + ".manifest.json"
        if stats["sha256"] != expected_sha:
            raise RuntimeError(f"{name}: sha {stats['sha256']} != stage0 {expected_sha}")
        if stats["bytes"] != expected_bytes:
            raise RuntimeError(f"{name}: bytes {stats['bytes']} != stage0 {expected_bytes}")
        stats["stage0_sha_match"] = True
        refs[name] = stats
        print(
            f"HELDOUT {name} tokens={stats['source']['tokens']} bytes={stats['bytes']} "
            f"bpt={stats['bytes_per_token']:.9f} sha256={stats['sha256']} PASS"
        )
        special_counts = {k: v["tokens"] for k, v in stats["eos_tag"]["special_tokens"].items()}
        print(
            f"HELDOUT {name} specials={special_counts} "
            f"scored_bytes_excl_specials="
            f"{stats['eos_tag']['scored_bytes_excluding_specials']}"
        )
        manifest = {
            "schema": "byte-v3-manifest-v1",
            "tokenizer": {
                "path": str(TOKENIZER_JSON),
                "sha256": table.tokenizer_sha256,
                "vocab_with_added": table.vocab_size,
                "byte_level": "GPT-2 byte-to-unicode; added tokens literal UTF-8",
            },
            "file": out_name,
            **stats,
        }
        (out_dir / (name + ".manifest.json")).write_text(json.dumps(manifest, indent=1) + "\n")

    # eval-contract exact scored-byte denominator check (spec §6.1.1).
    eval_stats = refs["eval-contract-heldout"]
    eval_manifest = json.loads(Path(str(EVAL_HELDOUT) + ".json").read_text())
    eval_ids = np.fromfile(EVAL_HELDOUT, dtype=np.uint16)
    scored_bytes = 0
    for window in eval_manifest["windows"]:
        start = window["scored_start"]
        end = start + window["scored_tokens"]
        scored_bytes += int(table.lengths[eval_ids[start:end]].astype(np.int64).sum())
    expected_scored = int(eval_manifest["token_stats"]["utf8_bytes_scored_sum"])
    if scored_bytes != expected_scored or scored_bytes != 601_572:
        raise RuntimeError(
            f"eval-contract scored bytes {scored_bytes} != manifest {expected_scored} != 601572"
        )
    bpt_scored = scored_bytes / int(eval_manifest["scored_tokens"])
    if abs(bpt_scored - eval_manifest["bytes_per_token_scored"]) > 1e-9:
        raise RuntimeError(
            f"eval-contract bpt_scored {bpt_scored} != manifest "
            f"{eval_manifest['bytes_per_token_scored']}"
        )
    eval_stats["eval_contract"] = {
        "window_count": int(eval_manifest["eval"]["windows"]),
        "window_bytes": int(eval_manifest["eval"]["seq_len"]),
        "window_tokens": int(eval_manifest["eval"]["window_tokens"]),
        "scored_tokens": int(eval_manifest["scored_tokens"]),
        "scored_bytes": int(scored_bytes),
        "bytes_per_token_scored": float(bpt_scored),
        "whole_bytes": int(eval_stats["bytes"]),
        "whole_bytes_per_token": float(eval_stats["bytes_per_token"]),
    }
    print(
        f"EVAL_CONTRACT scored_tokens={eval_manifest['scored_tokens']} "
        f"scored_bytes={scored_bytes} bpt_scored={bpt_scored:.9f} "
        f"whole_bytes={eval_stats['bytes']} windows={eval_manifest['eval']['windows']} PASS"
    )
    # Rewrite eval manifest with eval_contract section.
    eval_path = out_dir / "eval-contract-heldout.manifest.json"
    eval_full = json.loads(eval_path.read_text())
    eval_full["eval_contract"] = eval_stats["eval_contract"]
    eval_path.write_text(json.dumps(eval_full, indent=1) + "\n")

    agentic_stats = refs["agentic-special-heldout"]
    agentic_manifest_src = json.loads(Path(str(AGENTIC_HELDOUT) + ".json").read_text())
    if abs(agentic_stats["bytes_per_token"] - agentic_manifest_src["bytes_per_token"]) > 1e-5:
        raise RuntimeError("agentic heldout bpt differs from source manifest")
    agentic_full = json.loads((out_dir / "agentic-special-heldout.manifest.json").read_text())
    agentic_full["source_manifest_check"] = {
        "bytes_per_token_declared": agentic_manifest_src["bytes_per_token"],
        "bytes_per_token_exact": agentic_stats["bytes_per_token"],
        "matches_declared_1e-5": True,
        "heldout_documents": agentic_manifest_src.get("heldout_documents"),
        "heldout_supervised_tokens": agentic_manifest_src.get("heldout_supervised_tokens"),
    }
    (out_dir / "agentic-special-heldout.manifest.json").write_text(
        json.dumps(agentic_full, indent=1) + "\n"
    )

    manifest = {
        "schema": "byte-v3-train-manifest-v1",
        "tokenizer": {
            "path": str(TOKENIZER_JSON),
            "sha256": table.tokenizer_sha256,
            "vocab_with_added": table.vocab_size,
            "byte_level": "GPT-2 byte-to-unicode; added tokens literal UTF-8",
            "added_tokens": [
                {"id": i, "content": c, "bytes_len": len(table.pieces[i])} for i, c in table.added
            ],
        },
        "file": "train.bytes",
        **train_stats,
        "bpb_formula": "BPB_byte = sum_CE_nats / (ln2 * scored_bytes); EOS/format excluded as off",
        "reference_heldouts": {
            name: {
                "bytes_file": name + ".bytes",
                "manifest": name + ".manifest.json",
                "bytes": ref["bytes"],
                "sha256": ref["sha256"],
                "source_sha256": ref["source"]["sha256"],
                "tokens": ref["source"]["tokens"],
                "bytes_per_token": ref["bytes_per_token"],
                "stage0_sha_match": True,
                **({"eval_contract": ref["eval_contract"]} if "eval_contract" in ref else {}),
            }
            for name, ref in refs.items()
        },
        "stage0_verification": {
            "manifest": str(STAGE0_DIR / "stage0.json"),
            "train20m_sha256": STAGE0_TRAIN20M_SHA,
            "train20m_bytes": len(train20m),
            "train20m_is_exact_prefix": True,
            "heldout4m_sha256": held4m_sha,
            "heldout4m_unchanged": held4m_sha == STAGE0_HELDOUT4M_SHA,
            "total_stream_bytes_match": train_stats["bytes"] == STAGE0_TOTAL_BYTES,
            "eval_contract_scored_bytes": scored_bytes,
            "agentic_special_heldout_bytes": agentic_stats["bytes"],
        },
        "timing_s": round(time.time() - t0, 3),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(
        f"WROTE {out_dir / 'train.bytes'} {train_stats['bytes']} bytes "
        f"sha256={train_stats['sha256']}"
    )
    print(f"WROTE {out_dir / 'manifest.json'} total_sec={manifest['timing_s']}")
    return manifest


def selftest(*, full_stream: bool = True) -> dict:
    """Run table, roundtrip, window, masking, and BPB anchor self-tests."""
    t0 = time.time()
    table = load_byte_level()
    assert table.vocab_size == 32773
    assert table.pieces[32768] == b"<|user|>"
    assert table.pieces[32769] == b"<|assistant|>"
    assert table.pieces[32770] == b"<|end|>"
    assert table.pieces[32771] == b"<|tool|>"
    assert table.pieces[32772] == b"<|result|>"
    assert table.tokenizer_sha256 == TOKENIZER_SHA256
    print(
        f"TABLE vocab={table.vocab_size} tokenizer_sha256={table.tokenizer_sha256[:12]}... "
        f"anchors Ġ->0x20 Ċ->0x0A added_literals=PASS"
    )

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(TOKENIZER_JSON))
    ids = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    total_tokens = len(ids)
    offsets = [0, 100_000_000, 200_000_000, total_tokens - 20_000]
    for offset in offsets:
        sample = np.asarray(ids[offset : offset + 20_000])
        raw = _roundtrip_check(tokenizer, table, sample)
        raw.decode("utf-8")
    print(f"ROUNDTRIP train.bin offsets={offsets} tokens_per=20000 PASS")

    # Around the first literal <|end|> (id 32770) to pin added-token bytes.
    first_end = _find_first(ids, 32770)
    assert first_end is not None
    start = max(0, first_end - 4096)
    raw = _roundtrip_check(tokenizer, table, np.asarray(ids[start : start + 8192]))
    assert b"<|end|>" in raw
    print(f"ROUNDTRIP added_token id=32770 at_token={first_end} literal=PASS")

    # Full heldout decode equality (agentic has role tags, eval contract is clean).
    # These slices are not guaranteed canonical BPE re-encodings, so the check
    # here is exact decode-to-bytes + UTF-8 + stage0 sha256, not encode(decode).
    for path, expected_sha in (
        (EVAL_HELDOUT, STAGE0_EVAL_SHA),
        (AGENTIC_HELDOUT, STAGE0_AGENTIC_SHA),
    ):
        held = np.fromfile(path, dtype=np.uint16)
        raw = decode_ids(held, table)
        text = tokenizer.decode(held.tolist(), skip_special_tokens=False)
        assert text.encode("utf-8") == raw
        raw.decode("utf-8")
        assert sha256_bytes(raw) == expected_sha
        print(
            f"ROUNDTRIP {path.name} tokens={len(held)} bytes={len(raw)} "
            f"decode_eq=True sha256={sha256_bytes(raw)[:12]}... stage0_sha=PASS"
        )

    # Windows semantics.
    toy = b"0123456789"
    tiles = list(iter_window_bytes(toy, window=4))
    assert [w.length for w, _ in tiles] == [4, 4, 2]
    assert b"".join(chunk for _, chunk in tiles) == toy
    assert sum(w.length for w, _ in tiles) == len(toy)
    slide = list(iter_window_bytes(toy, window=4, stride=1))
    assert len(slide) == 7 and [w.start for w, _ in slide] == list(range(7))
    assert all(chunk == toy[s.start : s.end] for s, chunk in slide)
    assert sum(w.length for w in tile_windows(0)) == 0
    print(
        f"WINDOWS tile={[(w.start, w.end) for w, _ in tiles]} "
        f"stride1_count={len(slide)} partition_bytes={len(toy)} PASS"
    )

    # EOS/format masking and exact denominator.
    toy_ids = np.array([3, 32770, 5], dtype=np.int64)  # '!' + '<|end|>' + '%'
    offsets_toy = token_byte_offsets(toy_ids, table)
    assert offsets_toy.tolist() == [0, 1, 8, 9]
    mask = scored_byte_mask(toy_ids, table)
    assert mask.tolist() == [True, False, False, False, False, False, False, False, True]
    acct = eos_tag_accounting(toy_ids, table)
    assert acct == {
        "tokens": 3,
        "special_tokens": 1,
        "total_bytes": 9,
        "scored_bytes": 2,
        "off_bytes": 7,
    }
    byte_nll = np.arange(1, 10, dtype=np.float64) * 0.01
    report = make_byte_bpb_report(
        nats=float(byte_nll[mask].sum()),
        bytes_scored=acct["scored_bytes"],
        off=float(byte_nll[~mask].sum()),
        off_bytes=acct["off_bytes"],
        sha=sha256_bytes(b"!%"),
        window_count=1,
        source="toy",
        checkpoint="toy",
        model="toy",
    )
    assert report["bytes_scored"] == 2
    assert abs(report["bpb"] - byte_bpb(0.01 + 0.09, 2)) < 1e-12
    assert abs(report["off"] - (0.02 + 0.03 + 0.04 + 0.05 + 0.06 + 0.07 + 0.08)) < 1e-12
    tok_report = make_token_bpb_report(
        nats=0.01 + 0.09,
        tokens_scored=2,
        bytes_scored=2,
        sha=sha256_bytes(b"!%"),
        window_count=1,
        source="toy",
        checkpoint="toy",
        model="toy-token",
    )
    gate = check_paired_gate(report, tok_report)
    assert gate["pass"] and abs(gate["gap"]) < 1e-12
    bad = dict(report, bpb=0.0)
    try:
        validate_byte_bpb_report(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("bad report was accepted")
    print(
        f"MASK exact_denominator total_bytes=9 scored_bytes=2 off_bytes=7 "
        f"report_bpb={report['bpb']:.6f} paired_gate=PASS"
    )

    # BPB anchor self-tests: uniform 8.000000 and BYTE-STAGE0 unigram 3.046068.
    assert abs(byte_bpb(1024 * math.log(256.0), 1024) - 8.0) < 1e-12
    assert abs(byte_bpb(0.0, 1024) - 0.0) < 1e-12
    for bad_nats, bad_bytes in (
        (float("nan"), 10),
        (float("inf"), 10),
        (-1.0, 10),
        (1.0, 0),
    ):
        try:
            byte_bpb(bad_nats, bad_bytes)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted bad BPB args {bad_nats}, {bad_bytes}")
    _stage0_anchors(table, report=True)
    print("BPB uniform_256=8.000000 perfect=0.000000 bad_inputs_refused=PASS")

    # Full-stream length/hash self-test against built manifest or stage0 total.
    if full_stream:
        t1 = time.time()
        manifest_path = BYTES_DIR / "manifest.json"
        expected_bytes = STAGE0_TOTAL_BYTES
        expected_sha = None
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            expected_bytes = int(manifest["bytes"])
            expected_sha = manifest["sha256"]
        digest = hashlib.sha256()
        seen_tokens = 0
        seen_bytes = 0
        for count, raw in decode_chunks(ids, table):
            seen_tokens += count
            seen_bytes += len(raw)
            digest.update(raw)
        stream_sha = digest.hexdigest()
        assert seen_tokens == total_tokens
        assert seen_bytes == STAGE0_TOTAL_BYTES == expected_bytes
        if expected_sha is not None:
            assert stream_sha == expected_sha
        print(
            f"FULL_STREAM tokens={seen_tokens} bytes={seen_bytes} "
            f"expected_bytes={STAGE0_TOTAL_BYTES} sha256={stream_sha} "
            f"sec={time.time() - t1:.1f} PASS"
        )
        if (BYTES_DIR / "train.bytes").exists():
            assert sha256_file(BYTES_DIR / "train.bytes") == stream_sha

    # Built files vs stage0 slices if present.
    if (BYTES_DIR / "train.bytes").exists() and (STAGE0_DIR / "train20m.bytes").exists():
        with (BYTES_DIR / "train.bytes").open("rb") as handle:
            prefix = handle.read(19_999_996)
        assert sha256_bytes(prefix) == STAGE0_TRAIN20M_SHA
        print("FILES train.bytes prefix == stage0 train20m.bytes PASS")

    print(f"SELFTEST PASS total_sec={time.time() - t0:.1f}")
    return {"ok": True, "sec": time.time() - t0}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_build = sub.add_parser("build", help="decode train + reference heldouts to bytes")
    p_build.add_argument("--out-dir", type=Path, default=BYTES_DIR)
    p_build.add_argument("--skip-disk-check", action="store_true")
    p_test = sub.add_parser("selftest", help="roundtrip, full-stream, windows, BPB anchors")
    p_test.add_argument("--skip-full-stream", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            build_bytes(args.out_dir, check_disk=not args.skip_disk_check)
        elif args.command == "selftest":
            selftest(full_stream=not args.skip_full_stream)
    except (AssertionError, ValueError, RuntimeError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

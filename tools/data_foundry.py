"""Data foundry: own dedup, quality filter, verified subsets, mix recipes, manifest schema.

CPU-only reference toolkit for building dormouse corpora from public data. Every stage is
callable from Python; `python tools/data_foundry.py selftest` proves the invariants on
planted duplicates, near-duplicates, substring copies and eval-contract contamination.

Pipeline stages, in order:
  1. exact dedup: sha256 of whitespace-normalized lowercase text;
  2. eval decontamination: 64-byte shingles, any shared shingle drops the document;
  3. near dedup: MinHash LSH (Jaccard, 8 bands x 8 rows) and SimHash (64-bit Hamming);
  4. substring dedup: SA-IS suffix array + LCP, shared verbatim spans >= 64 bytes;
  5. quality filter: heuristics (length, characters, stopwords, repetition) + optional
     hashed linear classifier;
  6. verified subsets: code executed with tests, math exact answer, agentic checker, all
     carrying provenance;
  7. mix recipes + equal-FLOPs comparison protocol + manifest validation.

The Python SA-IS is the correctness reference and is fast for shard-sized inputs (up to
a few MB). For 1-10B-token substring dedup, reuse the C++ SA-IS in
`wt-v3/tools/exponent_cpu_gates.cpp` (measured: 319.8M tokens in 181 s, ~5.5 GB RAM);
the memory/time table is in `research/DATA-FOUNDRY.md`.

    python tools/data_foundry.py selftest
    python tools/data_foundry.py eval-overlap --train data-bytes-v3/train.bytes \\
        --eval data-bytes-v3/eval-contract-heldout.bytes --limit-mb 4
    python tools/data_foundry.py manifest-check manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

PIPELINE_VERSION = "data-foundry-0.1"
SHINGLE_BYTES = 64
#: Near-dup shingle width: 9 bytes matches `src/dormouse_train/data/minhash.py`; 64-byte
#: windows cover too much of a short chat/agent document for a stable Jaccard estimate.
MINHASH_SHINGLE_BYTES = 9
MINHASH_PERM = 64
MINHASH_BANDS = 8
MINHASH_ROWS = 8
SUBSTRING_MIN_BYTES = 64
EVAL_MIN_SHARED = 1
MAX_FINGERPRINT_BYTES = 20_000

_WHITESPACE = re.compile(r"\s+")
_WORD = re.compile(r"[A-Za-z0-9_]+")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")

STOPWORDS = frozenset(
    [
        "the",
        "of",
        "and",
        "to",
        "in",
        "a",
        "is",
        "that",
        "for",
        "it",
        "as",
        "with",
        "was",
        "on",
        "are",
        "be",
        "by",
        "this",
        "not",
        "or",
        "from",
        "have",
        "an",
        "at",
        "which",
        "but",
        "had",
        "they",
        "you",
        "were",
        "their",
        "one",
        "all",
        "we",
        "can",
        "her",
        "has",
        "there",
        "been",
        "if",
        "more",
        "when",
        "will",
        "would",
        "who",
        "so",
        "no",
        "than",
        "then",
        "them",
        "these",
        "those",
        "into",
        "over",
        "after",
        "before",
        "out",
        "about",
        "up",
        "down",
        "its",
        "his",
        "our",
        "your",
        "my",
        "me",
        "he",
        "she",
        "him",
        "us",
        "do",
        "does",
        "did",
        "done",
    ]
)

#: Deterministic permutation salts: signatures are comparable across processes.
_SALTS = np.random.default_rng(2026).integers(0, 2**63, size=128, dtype=np.uint64)


# --------------------------------------------------------------------------- exact hash


def normalize_text(text: str) -> str:
    """Whitespace-collapsed lowercase text, the canonical form for exact dedup."""
    return _WHITESPACE.sub(" ", text.lower()).strip()


def sha256_bytes(data: bytes) -> str:
    """Hex sha256 of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """Hex sha256 of a JSON-serializable object or text (canonical JSON for non-str)."""
    if isinstance(text, str):
        return sha256_bytes(text.encode("utf-8"))
    return sha256_bytes(json.dumps(text, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def exact_hash(text: str) -> str:
    """Exact-dedup key: sha256 of the normalized text."""
    return sha256_text(normalize_text(text))


# ----------------------------------------------------------------------- 64-byte shingles


def _as_bytes(data: str | bytes) -> bytes:
    if isinstance(data, str):
        return normalize_text(data).encode("utf-8")
    return bytes(data)


def _shingle_u64(data: bytes, k: int = SHINGLE_BYTES) -> np.ndarray:
    """One blake2b-64 hash per k-byte window; a short document is one shingle."""
    if not data:
        return np.empty(0, dtype=np.uint64)
    if len(data) <= k:
        digest = hashlib.blake2b(data, digest_size=8).digest()
        return np.frombuffer(digest, dtype=">u8").astype(np.uint64)
    digests = (
        hashlib.blake2b(data[i : i + k], digest_size=8).digest() for i in range(len(data) - k + 1)
    )
    return np.frombuffer(b"".join(digests), dtype=">u8").astype(np.uint64)


def shingle_hashes(data: str | bytes, k: int = SHINGLE_BYTES) -> set[int]:
    """Set of 64-bit hashes of the normalized text's k-byte shingles."""
    return {int(v) for v in _shingle_u64(_as_bytes(data), k)}


class EvalShingleIndex:
    """64-byte shingle index of the frozen eval contract; shared shingle = contaminated."""

    def __init__(self, docs: list[str | bytes] | None = None, k: int = SHINGLE_BYTES) -> None:
        self.k = k
        self.hashes: set[int] = set()
        self.docs = 0
        for doc in docs or []:
            self.add_doc(doc)

    def add_doc(self, doc: str | bytes) -> None:
        self.hashes.update(shingle_hashes(doc, self.k))
        self.docs += 1

    @classmethod
    def from_bytes(cls, data: bytes, k: int = SHINGLE_BYTES) -> EvalShingleIndex:
        index = cls(k=k)
        index.hashes = shingle_hashes(data, k)
        index.docs = 1
        return index

    def overlap(self, doc: str | bytes) -> tuple[int, float]:
        """(shared shingle count, fraction of the document's shingles present in eval)."""
        hashes = shingle_hashes(doc, self.k)
        if not hashes:
            return 0, 0.0
        shared = len(hashes & self.hashes)
        return shared, shared / len(hashes)

    def contaminated(self, doc: str | bytes, min_shared: int = EVAL_MIN_SHARED) -> bool:
        return self.overlap(doc)[0] >= min_shared


# ---------------------------------------------------------------------- near-dup: MinHash


def minhash_signature(
    doc: str | bytes, num_perm: int = MINHASH_PERM, k: int = MINHASH_SHINGLE_BYTES
) -> tuple[int, ...]:
    """MinHash signature over k-byte shingles; empty tuple for empty input."""
    data = _as_bytes(doc)[:MAX_FINGERPRINT_BYTES]
    shingles = _shingle_u64(data, k)
    if shingles.size == 0:
        return ()
    marks = np.bitwise_xor(shingles[None, :], _SALTS[:num_perm, None]).min(axis=1)
    return tuple(int(value) for value in marks)


def jaccard_estimate(a: tuple[int, ...], b: tuple[int, ...]) -> float:
    """Fraction of MinHash rows that agree; unbiased estimate of shingle Jaccard."""
    if not a or len(a) != len(b):
        return 0.0
    return sum(x == y for x, y in zip(a, b, strict=True)) / len(a)


class MinHashLSH:
    """Banded MinHash LSH index; `add` returns False for a near-duplicate.

    Defaults (bands=8, rows=8) put the S = 1 - (1 - J^8)^8 inflection near Jaccard 0.8.
    """

    def __init__(
        self,
        num_perm: int = MINHASH_PERM,
        bands: int = MINHASH_BANDS,
        rows: int = MINHASH_ROWS,
        k: int = MINHASH_SHINGLE_BYTES,
    ) -> None:
        if bands * rows > num_perm:
            raise ValueError(f"{bands} bands of {rows} rows need {bands * rows} permutations")
        self.num_perm, self.bands, self.rows, self.k = num_perm, bands, rows, k
        self.index: dict[tuple[int, bytes], int] = {}
        self.kept = 0
        self.dropped = 0
        self.seeded = 0

    def _keys(self, sig: tuple[int, ...]) -> list[tuple[int, bytes]]:
        return [
            (
                band,
                hashlib.blake2b(
                    b"".join(
                        v.to_bytes(8, "big") for v in sig[band * self.rows : (band + 1) * self.rows]
                    ),
                    digest_size=8,
                ).digest(),
            )
            for band in range(self.bands)
        ]

    def query(self, doc: str | bytes) -> set[int]:
        """Ids of indexed documents sharing at least one band with `doc`."""
        sig = minhash_signature(doc, self.num_perm, self.k)
        if not sig:
            return set()
        return {self.index[key] for key in self._keys(sig) if key in self.index}

    def add(self, doc: str | bytes, doc_id: int | None = None, *, seed: bool = False) -> bool:
        """Index a document; False means near-duplicate of an indexed document."""
        sig = minhash_signature(doc, self.num_perm, self.k)
        if not sig:
            if not seed:
                self.kept += 1
            return True
        keys = self._keys(sig)
        duplicate = any(key in self.index for key in keys)
        if duplicate and not seed:
            self.dropped += 1
            return False
        ident = (
            self.seeded
            if doc_id is None and seed
            else (doc_id if doc_id is not None else self.kept + self.dropped + self.seeded)
        )
        for key in keys:
            self.index.setdefault(key, ident)
        if seed:
            self.seeded += 1
        else:
            self.kept += 1
        return True

    @property
    def rate(self) -> float:
        total = self.kept + self.dropped
        return self.dropped / total if total else 0.0


# ---------------------------------------------------------------------- near-dup: SimHash


def simhash(doc: str | bytes, bits: int = 64, k: int = MINHASH_SHINGLE_BYTES) -> int:
    """64-bit SimHash over k-byte shingle hashes (majority vote per bit)."""
    data = _as_bytes(doc)[:MAX_FINGERPRINT_BYTES]
    hashes = _shingle_u64(data, k)
    if hashes.size == 0:
        return 0
    weights = np.zeros(bits, dtype=np.int64)
    for bit in range(bits):
        ones = int(np.count_nonzero((hashes >> np.uint64(bit)) & np.uint64(1)))
        weights[bit] = 2 * ones - int(hashes.size)
    out = 0
    for bit in range(bits):
        if weights[bit] > 0:
            out |= 1 << bit
    return out


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def simhash_near_dup(a: str | bytes, b: str | bytes, max_hamming: int = 3) -> bool:
    """True when two documents' 64-bit SimHashes differ by at most `max_hamming` bits."""
    return hamming_distance(simhash(a), simhash(b)) <= max_hamming


# --------------------------------------------------------- substring dedup: SA-IS + LCP


def _sa_naive(s: list[int]) -> list[int]:
    return sorted(range(len(s)), key=lambda i: s[i:])


def _sa_doubling(s: list[int]) -> list[int]:
    n = len(s)
    sa = list(range(n))
    rank = list(s)
    tmp = [0] * n
    k = 1
    while k < n:
        sa.sort(key=lambda x: (rank[x], rank[x + k] if x + k < n else -1))
        tmp[sa[0]] = 0
        for i in range(1, n):
            prev, cur = sa[i - 1], sa[i]
            prev_key = (rank[prev], rank[prev + k] if prev + k < n else -1)
            cur_key = (rank[cur], rank[cur + k] if cur + k < n else -1)
            tmp[cur] = tmp[prev] + (prev_key < cur_key)
        rank, tmp = tmp, rank
        if rank[sa[-1]] == n - 1:
            break
        k *= 2
    return sa


def _sa_is(s: list[int], upper: int) -> list[int]:
    n = len(s)
    if n == 0:
        return []
    if n == 1:
        return [0]
    if n == 2:
        return [0, 1] if s[0] < s[1] else [1, 0]
    if n < 10:
        return _sa_naive(s)
    if n < 40:
        return _sa_doubling(s)
    ls = [False] * n
    for i in range(n - 2, -1, -1):
        ls[i] = ls[i + 1] if s[i] == s[i + 1] else s[i] < s[i + 1]
    sum_l = [0] * (upper + 2)
    sum_s = [0] * (upper + 2)
    for i in range(n):
        if not ls[i]:
            sum_s[s[i]] += 1
        else:
            sum_l[s[i] + 1] += 1
    for i in range(upper + 1):
        sum_s[i] += sum_l[i]
        if i < upper:
            sum_l[i + 1] += sum_s[i]
    sa = [-1] * n

    def induce(lms: list[int]) -> None:
        sa[:] = [-1] * n
        buf = sum_s[:]
        for d in lms:
            if d == n:
                continue
            sa[buf[s[d]]] = d
            buf[s[d]] += 1
        buf = sum_l[:]
        sa[buf[s[n - 1]]] = n - 1
        buf[s[n - 1]] += 1
        for i in range(n):
            v = sa[i]
            if v >= 1 and not ls[v - 1]:
                sa[buf[s[v - 1]]] = v - 1
                buf[s[v - 1]] += 1
        buf = sum_l[:]
        for i in range(n - 1, -1, -1):
            v = sa[i]
            if v >= 1 and ls[v - 1]:
                buf[s[v - 1] + 1] -= 1
                sa[buf[s[v - 1] + 1]] = v - 1

    lms_map = [-1] * (n + 1)
    m = 0
    for i in range(1, n):
        if not ls[i - 1] and ls[i]:
            lms_map[i] = m
            m += 1
    lms = [i for i in range(1, n) if not ls[i - 1] and ls[i]]
    induce(lms)
    if m:
        sorted_lms = [v for v in sa if lms_map[v] != -1]
        rec_s = [0] * m
        rec_upper = 0
        rec_s[lms_map[sorted_lms[0]]] = 0
        for i in range(1, m):
            left, right = sorted_lms[i - 1], sorted_lms[i]
            end_l = lms[lms_map[left] + 1] if lms_map[left] + 1 < m else n
            end_r = lms[lms_map[right] + 1] if lms_map[right] + 1 < m else n
            same = end_l - left == end_r - right
            if same:
                while left < end_l and s[left] == s[right]:
                    left += 1
                    right += 1
                if left == n or s[left] != s[right]:
                    same = False
            if not same:
                rec_upper += 1
            rec_s[lms_map[sorted_lms[i]]] = rec_upper
        rec_sa = _sa_is(rec_s, rec_upper)
        sorted_lms = [lms[rec_sa[i]] for i in range(m)]
        induce(sorted_lms)
    return sa


def suffix_array(s: list[int] | bytes) -> list[int]:
    """SA-IS suffix array for an integer sequence with symbols >= 0."""
    seq = list(s)
    if not seq:
        return []
    return _sa_is(seq, max(seq))


def lcp_array(s: list[int] | bytes, sa: list[int]) -> list[int]:
    """Kasai LCP array: lcp[i] = LCP(sa[i], sa[i+1])."""
    n = len(s)
    if n <= 1:
        return []
    rank = [0] * n
    for i, pos in enumerate(sa):
        rank[pos] = i
    lcp = [0] * (n - 1)
    h = 0
    for i in range(n):
        r = rank[i]
        if r == 0:
            continue
        j = sa[r - 1]
        while i + h < n and j + h < n and s[i + h] == s[j + h]:
            h += 1
        lcp[r - 1] = h
        if h:
            h -= 1
    return lcp


def substring_duplicates(
    docs: list[str | bytes], min_len: int = SUBSTRING_MIN_BYTES
) -> dict[tuple[int, int], int]:
    """Pairs of document ids sharing a verbatim span >= min_len bytes, with max span."""
    encoded = [_as_bytes(doc) for doc in docs]
    seq: list[int] = []
    owner: list[int] = []
    remaining: list[int] = []
    for doc_id, data in enumerate(encoded):
        if doc_id:
            seq.append(0)
            owner.append(-1)
            remaining.append(0)
        for offset, byte in enumerate(data):
            seq.append(byte + 1)
            owner.append(doc_id)
            remaining.append(len(data) - offset)
    if len(seq) < 2:
        return {}
    sa = suffix_array(seq)
    lcp = lcp_array(seq, sa)
    pairs: dict[tuple[int, int], int] = {}
    for idx in range(len(sa) - 1):
        left, right = sa[idx], sa[idx + 1]
        if owner[left] < 0 or owner[right] < 0 or owner[left] == owner[right]:
            continue
        shared = min(lcp[idx], remaining[left], remaining[right])
        if shared < min_len:
            continue
        key = (min(owner[left], owner[right]), max(owner[left], owner[right]))
        if shared > pairs.get(key, 0):
            pairs[key] = shared
    return pairs


# ----------------------------------------------------------------------- dedup pipeline


@dataclass
class DedupResult:
    """Kept documents plus the counters that go into the manifest."""

    kept: list[str]
    kept_ids: list[int]
    stats: dict[str, Any]
    drop_reasons: dict[int, str] = field(default_factory=dict)


def dedup_documents(
    docs: list[str],
    *,
    eval_docs: list[str] | None = None,
    eval_index: EvalShingleIndex | None = None,
    seed_docs: list[str] | None = None,
    substring_min: int = SUBSTRING_MIN_BYTES,
    use_substring: bool = True,
    use_simhash: bool = False,
    simhash_max_hamming: int = 3,
    minhash_k: int = MINHASH_SHINGLE_BYTES,
) -> DedupResult:
    """Run exact -> eval-overlap -> MinHash LSH -> substring dedup on `docs`.

    `eval_docs` builds a 64-byte shingle index used both to drop contaminated documents and
    to measure overlap; `seed_docs` pre-seed near-dup indexes without being returned.
    """
    if eval_index is None:
        eval_index = EvalShingleIndex(eval_docs or [])
    seeds = list(seed_docs or [])
    submitted = len(docs)
    exact_seen: set[str] = set()
    for seed in seeds:
        exact_seen.add(exact_hash(seed))
    lsh = MinHashLSH(k=minhash_k)
    for seed_id, seed in enumerate(seeds):
        lsh.add(seed, seed_id, seed=True)
    simhash_seen: list[int] = [simhash(seed) for seed in seeds]
    reasons: dict[int, str] = {}
    stage1: list[tuple[int, str]] = []

    for doc_id, text in enumerate(docs):
        if not text or not text.strip():
            reasons[doc_id] = "empty"
            continue
        digest = exact_hash(text)
        if digest in exact_seen:
            reasons[doc_id] = "exact"
            continue
        exact_seen.add(digest)
        if eval_index.hashes and eval_index.contaminated(text):
            reasons[doc_id] = "eval"
            continue
        if not lsh.add(text, doc_id):
            reasons[doc_id] = "near"
            continue
        if use_simhash:
            fp = simhash(text)
            if any(hamming_distance(fp, other) <= simhash_max_hamming for other in simhash_seen):
                reasons[doc_id] = "near"
                continue
            simhash_seen.append(fp)
        stage1.append((doc_id, text))

    substring_dropped = 0
    substring_pairs = 0
    max_shared = 0
    if use_substring and stage1:
        all_docs = seeds + [text for _, text in stage1]
        pairs = substring_duplicates(all_docs, substring_min)
        parent = list(range(len(all_docs)))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for (a, b), shared in pairs.items():
            substring_pairs += 1
            max_shared = max(max_shared, shared)
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
        kept_stage1: list[tuple[int, str]] = []
        for offset, (doc_id, text) in enumerate(stage1):
            global_id = len(seeds) + offset
            root = find(global_id)
            if root < len(seeds) or root != global_id:
                reasons[doc_id] = "substring"
                substring_dropped += 1
            else:
                kept_stage1.append((doc_id, text))
        stage1 = kept_stage1

    kept_ids = [doc_id for doc_id, _ in stage1]
    kept = [text for _, text in stage1]
    drops = Counter(reasons.values())
    stats: dict[str, Any] = {
        "submitted": submitted,
        "kept": len(kept),
        "keep_rate": len(kept) / submitted if submitted else 0.0,
        "empty_dropped": drops.get("empty", 0),
        "exact_dropped": drops.get("exact", 0),
        "eval_dropped": drops.get("eval", 0),
        "near_dropped": drops.get("near", 0),
        "substring_dropped": substring_dropped,
        "substring_pairs": substring_pairs,
        "max_shared_substring": max_shared,
        "eval_shingles": len(eval_index.hashes),
        "seed_docs": len(seeds),
        "thresholds": {
            "shingle_bytes": SHINGLE_BYTES,
            "minhash_shingle_bytes": minhash_k,
            "minhash_bands": MINHASH_BANDS,
            "minhash_rows": MINHASH_ROWS,
            "minhash_perm": MINHASH_PERM,
            "minhash_jaccard_inflection": 0.8,
            "substring_min_bytes": substring_min,
            "simhash_max_hamming": simhash_max_hamming,
            "eval_min_shared": EVAL_MIN_SHARED,
        },
    }
    return DedupResult(kept=kept, kept_ids=kept_ids, stats=stats, drop_reasons=reasons)


# ---------------------------------------------------------------------------- quality


QUALITY_PROFILES: dict[str, dict[str, float]] = {
    "prose": {
        "min_chars": 200,
        "max_chars": 200_000,
        "min_alpha_ratio": 0.55,
        "min_stopword_ratio": 0.05,
        "min_unique_word_ratio": 0.25,
        "max_repeat_5gram_ratio": 0.30,
        "max_line_repeat_ratio": 0.50,
        "max_char_run": 40,
    },
    "code": {
        "min_chars": 100,
        "max_chars": 200_000,
        "min_alpha_ratio": 0.15,
        "min_stopword_ratio": 0.0,
        "min_unique_word_ratio": 0.15,
        "max_repeat_5gram_ratio": 0.60,
        "max_line_repeat_ratio": 0.70,
        "max_char_run": 80,
    },
    "chat": {
        "min_chars": 80,
        "max_chars": 200_000,
        "min_alpha_ratio": 0.45,
        "min_stopword_ratio": 0.04,
        "min_unique_word_ratio": 0.20,
        "max_repeat_5gram_ratio": 0.40,
        "max_line_repeat_ratio": 0.60,
        "max_char_run": 50,
    },
}


def _max_char_run(text: str) -> int:
    best = run = 1 if text else 0
    for prev, cur in itertools.pairwise(text):
        run = run + 1 if cur == prev else 1
        if run > best:
            best = run
    return best


def quality_metrics(text: str) -> dict[str, float]:
    """Heuristic features for one document (all ratios are 0..1)."""
    chars = len(text)
    words = [w.lower() for w in _WORD.findall(text)]
    word_count = len(words)
    non_space = sum(not ch.isspace() for ch in text)
    alpha = sum(ch.isalpha() for ch in text)
    stopwords = sum(w in STOPWORDS for w in words)
    unique_words = len(set(words))
    if word_count >= 5:
        grams = [tuple(words[i : i + 5]) for i in range(word_count - 4)]
        repeat_5gram = 1.0 - len(set(grams)) / len(grams) if grams else 0.0
    else:
        repeat_5gram = 0.0
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    line_repeat = 1.0 - len(set(lines)) / len(lines) if len(lines) >= 2 else 0.0
    return {
        "chars": chars,
        "words": word_count,
        "alpha_ratio": alpha / non_space if non_space else 0.0,
        "stopword_ratio": stopwords / word_count if word_count else 0.0,
        "unique_word_ratio": unique_words / word_count if word_count else 0.0,
        "repeat_5gram_ratio": repeat_5gram,
        "line_repeat_ratio": line_repeat,
        "max_char_run": _max_char_run(text),
    }


def quality_filter(
    text: str,
    *,
    profile: str = "prose",
    thresholds: dict[str, float] | None = None,
    classifier: Callable[[str], float] | None = None,
    classifier_threshold: float = 0.5,
) -> tuple[bool, dict[str, Any]]:
    """Apply heuristic thresholds (and optional classifier); returns (keep, report)."""
    if thresholds is None:
        if profile not in QUALITY_PROFILES:
            raise ValueError(f"unknown quality profile {profile!r}")
        thresholds = QUALITY_PROFILES[profile]
    metrics = quality_metrics(text)
    reasons: list[str] = []
    if metrics["chars"] < thresholds["min_chars"]:
        reasons.append("too_short")
    if metrics["chars"] > thresholds["max_chars"]:
        reasons.append("too_long")
    if metrics["alpha_ratio"] < thresholds["min_alpha_ratio"]:
        reasons.append("alpha_ratio")
    if metrics["stopword_ratio"] < thresholds["min_stopword_ratio"]:
        reasons.append("stopword_ratio")
    if metrics["unique_word_ratio"] < thresholds["min_unique_word_ratio"]:
        reasons.append("unique_word_ratio")
    if metrics["repeat_5gram_ratio"] > thresholds["max_repeat_5gram_ratio"]:
        reasons.append("repeat_5gram")
    if metrics["line_repeat_ratio"] > thresholds["max_line_repeat_ratio"]:
        reasons.append("line_repeat")
    if metrics["max_char_run"] > thresholds["max_char_run"]:
        reasons.append("char_run")
    score = None
    if classifier is not None:
        score = float(classifier(text))
        if score < classifier_threshold:
            reasons.append("classifier")
    report = {
        "profile": profile,
        "metrics": metrics,
        "reasons": reasons,
        "classifier_score": score,
        "thresholds": dict(thresholds),
    }
    return not reasons, report


class HashedLinearClassifier:
    """Optional tiny logistic classifier on hashed word uni/bi-grams (CPU, no deps)."""

    def __init__(self, dim: int = 1 << 14) -> None:
        self.dim = dim
        self.weights = [0.0] * dim

    def _features(self, text: str) -> list[int]:
        words = _WORD.findall(text.lower())
        feats = words + [f"{a}_{b}" for a, b in itertools.pairwise(words)]
        out = []
        for feat in feats:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            out.append(int.from_bytes(digest, "big") % self.dim)
        return out

    def score(self, text: str) -> float:
        feats = self._features(text)
        if not feats:
            return 0.5
        z = sum(self.weights[i] for i in feats) / math.sqrt(len(feats))
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))

    def fit(
        self,
        positives: list[str],
        negatives: list[str],
        *,
        epochs: int = 20,
        lr: float = 0.5,
    ) -> HashedLinearClassifier:
        rows = [(text, 1.0) for text in positives] + [(text, 0.0) for text in negatives]
        for _ in range(epochs):
            for text, label in rows:
                feats = self._features(text)
                if not feats:
                    continue
                z = sum(self.weights[i] for i in feats) / math.sqrt(len(feats))
                prob = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
                grad = (label - prob) / math.sqrt(len(feats))
                for i in feats:
                    self.weights[i] += lr * grad
        return self


# ------------------------------------------------------------------- verified subsets


@dataclass
class VerifiedRecord:
    """One verified example with provenance; only `passed` records enter a corpus."""

    kind: str
    task_id: str
    passed: bool
    checker: str
    detail: str
    input_sha256: str
    provenance: dict[str, Any]
    pipeline_version: str = PIPELINE_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "task_id": self.task_id,
            "passed": self.passed,
            "checker": self.checker,
            "detail": self.detail,
            "input_sha256": self.input_sha256,
            "provenance": self.provenance,
            "pipeline_version": self.pipeline_version,
        }


def _provenance(provenance: dict[str, Any] | None) -> dict[str, Any]:
    base: dict[str, Any] = {
        "source": "unspecified",
        "url": None,
        "license": "UNVERIFIED",
        "split": "train",
        "pipeline_version": PIPELINE_VERSION,
    }
    if provenance:
        base.update(provenance)
    return base


def verify_code(
    task_id: str,
    code: str,
    tests: str,
    *,
    timeout: float = 10.0,
    provenance: dict[str, Any] | None = None,
) -> VerifiedRecord:
    """Run `code + tests` in an isolated tempdir subprocess; pass = exit 0."""
    script = code.rstrip() + "\n\n" + tests.rstrip() + "\n"
    passed = False
    detail = ""
    try:
        with tempfile.TemporaryDirectory(prefix="foundry-code-") as tmp:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", script],
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        passed = proc.returncode == 0
        detail = (proc.stdout + proc.stderr).strip()[-800:]
        if not detail:
            detail = f"exit {proc.returncode}"
    except subprocess.TimeoutExpired:
        detail = f"timeout {timeout}s"
    return VerifiedRecord(
        kind="code",
        task_id=task_id,
        passed=passed,
        checker="python-subprocess+assert",
        detail=detail,
        input_sha256=sha256_text({"task_id": task_id, "code": code, "tests": tests}),
        provenance=_provenance(provenance),
    )


def extract_answer(solution: str) -> str:
    """Last \\boxed{...} answer, else the last non-empty line (stripping `answer:`)."""
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", solution)
    if boxed:
        return boxed[-1].strip()
    lines = [line.strip() for line in solution.splitlines() if line.strip()]
    if not lines:
        return ""
    match = re.match(r"(?i)^(?:final\s+)?answer\s*(?:is|:|=)\s*(.+)$", lines[-1])
    return match.group(1).strip() if match else lines[-1]


def canonical_answer(answer: str) -> str:
    """Strip math delimiters/punctuation and collapse whitespace."""
    text = answer.strip().strip("$").rstrip(".").strip()
    return _WHITESPACE.sub(" ", text)


def answers_equal(a: str, b: str) -> bool:
    """Exact canonical match, with exact rational equality for numeric answers."""
    ca, cb = canonical_answer(a), canonical_answer(b)
    if ca.lower() == cb.lower():
        return True
    try:
        return Fraction(ca.replace(",", "")) == Fraction(cb.replace(",", ""))
    except (ValueError, ZeroDivisionError):
        return False


def verify_math(
    task_id: str,
    problem: str,
    solution: str,
    expected: str,
    *,
    provenance: dict[str, Any] | None = None,
) -> VerifiedRecord:
    """Exact-answer math check: extracted answer must equal the reference exactly."""
    extracted = extract_answer(solution)
    passed = bool(extracted) and answers_equal(extracted, expected)
    detail = f"extracted={extracted!r} expected={expected!r}"
    return VerifiedRecord(
        kind="math",
        task_id=task_id,
        passed=passed,
        checker="exact-answer",
        detail=detail,
        input_sha256=sha256_text(
            {"task_id": task_id, "problem": problem, "solution": solution, "expected": expected}
        ),
        provenance=_provenance(provenance),
    )


def verify_agentic(
    task_id: str,
    trajectory: Any,
    checker: Callable[[Any], bool | tuple[bool, str]],
    *,
    checker_name: str | None = None,
    provenance: dict[str, Any] | None = None,
) -> VerifiedRecord:
    """Agentic check: run the task checker on the trajectory/workspace result."""
    passed = False
    detail = ""
    try:
        result = checker(trajectory)
        if isinstance(result, tuple):
            passed, detail = bool(result[0]), str(result[1])
        else:
            passed, detail = bool(result), ""
    except Exception as exc:  # checker failure is a failed example, not a crash
        detail = f"checker error: {exc}"
    name = checker_name or getattr(checker, "__name__", type(checker).__name__)
    return VerifiedRecord(
        kind="agentic",
        task_id=task_id,
        passed=passed,
        checker=name,
        detail=detail,
        input_sha256=sha256_text({"task_id": task_id, "trajectory": trajectory}),
        provenance=_provenance(provenance),
    )


def verified_manifest(records: list[VerifiedRecord]) -> dict[str, Any]:
    """Summary + content digest of the passed verified subset (failed excluded)."""
    passed = [record for record in records if record.passed]
    canonical = json.dumps(
        [record.to_dict() for record in passed], sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    by_kind = Counter(record.kind for record in passed)
    licenses = sorted({str(record.provenance.get("license", "UNVERIFIED")) for record in passed})
    return {
        "schema": "data-foundry-verified-v1",
        "pipeline_version": PIPELINE_VERSION,
        "records": len(records),
        "passed": len(passed),
        "failed": len(records) - len(passed),
        "by_kind": dict(sorted(by_kind.items())),
        "licenses": licenses,
        "content_sha256": sha256_bytes(canonical),
    }


# ------------------------------------------------------------------- mix recipes / A/B


MIX_RECIPES: dict[str, dict[str, Any]] = {
    "balanced": {
        "description": "BEST-DATA/NEXT primary: web+math 72 / code 18 / chat 6 / agent 4",
        "shares": {"web": 0.72, "code": 0.18, "chat": 0.06, "agent": 0.04},
        "epoch_caps": {"web": 2, "code": 2, "chat": 4, "agent": 4},
        "selection": {
            "web": "prose quality, exact+MinHash+substring dedup, seeded subsample",
            "code": "code quality, permissive license, test-verified where available",
            "chat": "render_chat protocol, quality chat profile",
            "agent": "checker_passed verified trajectories only, per-family minima",
        },
        "dedup": {"exact": True, "minhash_lsh": True, "substring_min_bytes": 64},
        "decontaminate": {
            "eval_shingle_bytes": 64,
            "eval_min_shared": 1,
            "token_ngram": 13,
        },
    },
    "code_math": {
        "description": "code/reasoning heavy: web 55 / code 30 / chat 9 / agent 6",
        "shares": {"web": 0.55, "code": 0.30, "chat": 0.09, "agent": 0.06},
        "epoch_caps": {"web": 2, "code": 2, "chat": 4, "agent": 4},
        "selection": {
            "web": "math/prose quality, exact+MinHash+substring dedup",
            "code": "test-verified code first, then code quality profile",
            "chat": "render_chat, chat quality profile",
            "agent": "checker_passed verified trajectories only",
        },
        "dedup": {"exact": True, "minhash_lsh": True, "substring_min_bytes": 64},
        "decontaminate": {
            "eval_shingle_bytes": 64,
            "eval_min_shared": 1,
            "token_ngram": 13,
        },
    },
    "agentic": {
        "description": "instruction/agent heavy: web 62 / code 14 / chat 14 / agent 10",
        "shares": {"web": 0.62, "code": 0.14, "chat": 0.14, "agent": 0.10},
        "epoch_caps": {"web": 2, "code": 2, "chat": 4, "agent": 4},
        "selection": {
            "web": "prose quality, exact+MinHash+substring dedup",
            "code": "code quality profile, permissive license",
            "chat": "render_chat protocol, teacher traces with think spans",
            "agent": "checker_passed only; supply gate cuts share to web if short",
        },
        "dedup": {"exact": True, "minhash_lsh": True, "substring_min_bytes": 64},
        "decontaminate": {
            "eval_shingle_bytes": 64,
            "eval_min_shared": 1,
            "token_ngram": 13,
        },
    },
}


def allocate_mix(
    recipe: str | dict[str, Any],
    budget_tokens: int,
    pool_tokens: dict[str, int],
) -> dict[str, Any]:
    """Allocate seen tokens by recipe shares, capped by pool x epoch cap, overflow to web."""
    spec = MIX_RECIPES[recipe] if isinstance(recipe, str) else recipe
    shares = spec["shares"]
    caps = spec["epoch_caps"]
    allocations: dict[str, int] = {}
    capped: dict[str, bool] = {}
    for component, share in shares.items():
        target = round(budget_tokens * share)
        pool = max(0, int(pool_tokens.get(component, 0)))
        cap = pool * int(caps.get(component, 1))
        allocations[component] = min(target, cap)
        capped[component] = allocations[component] < target
    shortfall = budget_tokens - sum(allocations.values())
    if shortfall > 0:
        web_pool = max(0, int(pool_tokens.get("web", 0)))
        web_cap = web_pool * int(caps.get("web", 1))
        extra = min(shortfall, max(0, web_cap - allocations.get("web", 0)))
        allocations["web"] = allocations.get("web", 0) + extra
        shortfall -= extra
    total = sum(allocations.values())
    realized = {k: (v / total if total else 0.0) for k, v in allocations.items()}
    return {
        "recipe": recipe if isinstance(recipe, str) else "custom",
        "budget": budget_tokens,
        "allocations": allocations,
        "realized_shares": realized,
        "shortfall": shortfall,
        "capped": capped,
    }


def comparison_protocol(
    tokens_per_arm: int = 50_000_000,
    seeds: tuple[int, ...] = (7, 8),
    *,
    recipes: list[str] | None = None,
    tok_s: float = 24_000.0,
) -> dict[str, Any]:
    """Cheap pre-registered comparison: 50M tokens, equal FLOPs, BPB, paired seeds."""
    arms = recipes or list(MIX_RECIPES)
    steps = tokens_per_arm // 8192
    hours_per_arm = tokens_per_arm / tok_s / 3600.0
    return {
        "schema": "data-foundry-mix-comparison-v1",
        "pipeline_version": PIPELINE_VERSION,
        "arms": arms,
        "tokens_per_arm": tokens_per_arm,
        "seeds": list(seeds),
        "equal_flops": {
            "model": "191M-ternary (same config)",
            "seq_len": 2048,
            "batch_tokens": 8192,
            "steps": steps,
            "tokens_seen": steps * 8192,
            "note": "same architecture, steps, tokens and seed pairing; only data differs",
        },
        "pairing": "same seed => identical window starts; report paired delta BPB per seed",
        "eval": {
            "contract": "data-eval-contract/heldout.bin",
            "metric": "BPB on 64 x 2048 windows, denominator bytes_per_token_scored",
            "scored_tokens": 131072,
        },
        "decontamination": {
            "eval_shingle_bytes": 64,
            "eval_min_shared": 1,
            "token_ngram": 13,
        },
        "decision": {
            "min_delta_bpb": 0.01,
            "require_same_sign_across_seeds": True,
            "no_dedup_credit": "banked multiplier x1.0 until a paired BPB delta proves more",
            "tokens_to_equal_bpb": "only if delta curves interpolate; else delta only",
        },
        "cost": {
            "tok_s": tok_s,
            "hours_per_arm": round(hours_per_arm, 3),
            "total_gpu_hours": round(hours_per_arm * len(arms) * len(seeds), 2),
        },
    }


# ------------------------------------------------------------------------- manifest


MANIFEST_SCHEMA = "data-foundry-manifest-v1"
MANIFEST_SPLITS = {"train", "heldout", "eval-contract", "valid"}
UNVERIFIED_LICENSES = {"", "unknown", "none", "unverified", "unclear", "tbd"}


def build_manifest(
    *,
    name: str,
    split: str,
    kind: str,
    sources: list[dict[str, Any]],
    tokenizer: dict[str, Any],
    counts: dict[str, Any],
    dedup: dict[str, Any],
    quality: dict[str, Any],
    recipe: dict[str, Any] | None = None,
    verified: dict[str, Any] | None = None,
    created_at: str | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """Assemble a foundry manifest; validate with `validate_manifest` before use."""
    return {
        "schema": MANIFEST_SCHEMA,
        "pipeline_version": PIPELINE_VERSION,
        "name": name,
        "created_at": created_at or datetime.now(UTC).isoformat(timespec="seconds"),
        "split": split,
        "kind": kind,
        "sources": sources,
        "tokenizer": tokenizer,
        "counts": counts,
        "dedup": dedup,
        "quality": quality,
        "recipe": recipe,
        "verified": verified,
        "notes": notes,
    }


def _valid_hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX64.match(value))


def validate_manifest(manifest: dict[str, Any]) -> list[str]:
    """Return every schema/invariant violation (empty list = valid)."""
    violations: list[str] = []
    if manifest.get("schema") != MANIFEST_SCHEMA:
        violations.append(f"schema must be {MANIFEST_SCHEMA!r}")
    if not isinstance(manifest.get("pipeline_version"), str) or not manifest["pipeline_version"]:
        violations.append("pipeline_version is required")
    if not isinstance(manifest.get("name"), str) or not manifest["name"]:
        violations.append("name is required")
    if manifest.get("split") not in MANIFEST_SPLITS:
        violations.append(f"split must be one of {sorted(MANIFEST_SPLITS)}")
    if not isinstance(manifest.get("kind"), str) or not manifest["kind"]:
        violations.append("kind is required")

    sources = manifest.get("sources")
    if not isinstance(sources, list) or not sources:
        violations.append("sources must be a non-empty list")
    else:
        shares: list[float] = []
        for i, source in enumerate(sources):
            if not isinstance(source, dict):
                violations.append(f"sources[{i}] is not an object")
                continue
            for key in ("name", "url", "license", "sha256"):
                if not source.get(key):
                    violations.append(f"sources[{i}].{key} is required")
            license_name = str(source.get("license", "")).strip().lower()
            if license_name in UNVERIFIED_LICENSES:
                violations.append(f"sources[{i}].license is unverified")
            if not _valid_hex64(source.get("sha256")):
                violations.append(f"sources[{i}].sha256 must be 64 lowercase hex chars")
            for key in ("docs", "tokens", "bytes"):
                value = source.get(key)
                if not isinstance(value, int) or value < 0:
                    violations.append(f"sources[{i}].{key} must be a non-negative int")
            if "share" in source:
                share = source["share"]
                if not isinstance(share, (int, float)) or not 0 <= share <= 1:
                    violations.append(f"sources[{i}].share must be in [0, 1]")
                else:
                    shares.append(float(share))
        if shares and abs(sum(shares) - 1.0) > 1e-4:
            violations.append(f"source shares sum to {sum(shares):.6f}, not 1")

    counts = manifest.get("counts")
    if not isinstance(counts, dict):
        violations.append("counts must be an object")
    else:
        for key in ("docs", "tokens", "bytes"):
            value = counts.get(key)
            if not isinstance(value, int) or value <= 0:
                violations.append(f"counts.{key} must be a positive int")
        bpt = counts.get("bytes_per_token")
        if not isinstance(bpt, (int, float)) or bpt <= 0:
            violations.append("counts.bytes_per_token must be positive")
        elif (
            isinstance(counts.get("bytes"), int)
            and isinstance(counts.get("tokens"), int)
            and counts["tokens"] > 0
        ):
            recomputed = counts["bytes"] / counts["tokens"]
            if abs(recomputed - bpt) > max(1e-3, 1e-3 * recomputed):
                violations.append(f"counts.bytes_per_token {bpt} != bytes/tokens {recomputed:.6f}")

    tokenizer = manifest.get("tokenizer")
    if not isinstance(tokenizer, dict):
        violations.append("tokenizer must be an object")
    else:
        if not tokenizer.get("name"):
            violations.append("tokenizer.name is required")
        if not _valid_hex64(tokenizer.get("sha256")):
            violations.append("tokenizer.sha256 must be 64 lowercase hex chars")
        vocab = tokenizer.get("vocab")
        if not isinstance(vocab, int) or vocab <= 0:
            violations.append("tokenizer.vocab must be a positive int")

    dedup = manifest.get("dedup")
    if not isinstance(dedup, dict):
        violations.append("dedup must be an object")
    else:
        required = (
            "submitted",
            "kept",
            "exact_dropped",
            "eval_dropped",
            "near_dropped",
            "substring_dropped",
            "thresholds",
        )
        for key in required:
            if key not in dedup:
                violations.append(f"dedup.{key} is required")
        for key in required[:-1]:
            value = dedup.get(key)
            if not isinstance(value, int) or value < 0:
                violations.append(f"dedup.{key} must be a non-negative int")
        if all(isinstance(dedup.get(k), int) for k in required[:-1]):
            drops = sum(
                dedup[k]
                for k in ("exact_dropped", "eval_dropped", "near_dropped", "substring_dropped")
            ) + int(dedup.get("empty_dropped", 0))
            if dedup["kept"] + drops != dedup["submitted"]:
                violations.append("dedup kept + drops != submitted")
            if dedup["kept"] > dedup["submitted"]:
                violations.append("dedup.kept > dedup.submitted")
        thresholds = dedup.get("thresholds")
        if not isinstance(thresholds, dict):
            violations.append("dedup.thresholds must be an object")
        else:
            for key in ("shingle_bytes", "minhash_bands", "minhash_rows", "substring_min_bytes"):
                if key not in thresholds:
                    violations.append(f"dedup.thresholds.{key} is required")
            if thresholds.get("shingle_bytes") != SHINGLE_BYTES:
                violations.append(f"dedup.thresholds.shingle_bytes must be {SHINGLE_BYTES}")

    quality = manifest.get("quality")
    if not isinstance(quality, dict):
        violations.append("quality must be an object")
    else:
        if not quality.get("profile"):
            violations.append("quality.profile is required")
        for key in ("kept", "dropped"):
            value = quality.get(key)
            if not isinstance(value, int) or value < 0:
                violations.append(f"quality.{key} must be a non-negative int")

    recipe = manifest.get("recipe")
    if recipe is not None:
        if not isinstance(recipe, dict):
            violations.append("recipe must be an object")
        else:
            shares = recipe.get("shares")
            if not isinstance(shares, dict) or not shares:
                violations.append("recipe.shares must be a non-empty object")
            elif abs(sum(float(v) for v in shares.values()) - 1.0) > 1e-6:
                violations.append("recipe.shares must sum to 1")
            if not isinstance(recipe.get("decontaminate"), dict):
                violations.append("recipe.decontaminate is required")

    verified = manifest.get("verified")
    if verified is not None:
        if not isinstance(verified, dict):
            violations.append("verified must be an object")
        else:
            records = verified.get("records")
            passed = verified.get("passed")
            if not isinstance(records, int) or records < 0:
                violations.append("verified.records must be a non-negative int")
            if not isinstance(passed, int) or passed < 0:
                violations.append("verified.passed must be a non-negative int")
            elif isinstance(records, int) and passed > records:
                violations.append("verified.passed > verified.records")
            if not _valid_hex64(verified.get("content_sha256")):
                violations.append("verified.content_sha256 must be 64 lowercase hex chars")
    return violations


# ----------------------------------------------------------------------------- selftest


def _prose(seed_text: str) -> str:
    return (
        f"{seed_text} The committee reviewed the proposal carefully and asked whether the "
        "new method would generalize beyond the examples that were used during development. "
        "Several members noted that the measurements were consistent across machines, while "
        "others wanted a second independent replication before drawing any conclusion. "
        "After a long discussion the group agreed to publish the protocol, the raw counts, "
        "and the exact commands so that anyone could repeat the experiment from scratch."
    )


def _alt_prose(seed_text: str) -> str:
    return (
        f"{seed_text} Volunteers planted heirloom tomatoes along the southern fence and kept "
        "daily notes on soil moisture, morning frost, and the first appearance of aphids. "
        "The harvest was smaller than last season, yet every basket was recorded by weight "
        "and shared with the neighborhood kitchen, which published a weekly menu online. "
        "Visitors asked about compost ratios, watering schedules, and seed saving methods. "
    )


def _ocean_prose(seed_text: str) -> str:
    return (
        f"{seed_text} Tide gauges around the harbor recorded unusually warm water throughout "
        "the autumn, and marine biologists compared the readings with samples collected by "
        "fishing boats over the previous decade. Kelp forests near the outer reef thinned "
        "after a storm, while shellfish beds closer to shore recovered faster than expected. "
        "Students measured salinity, counted seabirds, and uploaded photographs to a shared "
        "map that local schools used for their spring field trips."
    )


def _eval_seed_prose() -> str:
    return (
        "The municipal archive digitized land deeds, tax ledgers, and letters from the "
        "nineteenth century so that historians could search the collection from home. "
        "Archivists checked every scan against the original folder, recorded missing pages, "
        "and wrote short summaries for each box. A public reading room reopened after the "
        "renovation with new lamps, wider tables, and a quiet corner for visitors who "
        "wanted to compare handwritten drafts with printed editions of the town newspaper."
    )


def selftest(verbose: bool = True) -> dict[str, Any]:
    """Run all invariant checks; raises AssertionError on the first failure."""
    passed: list[str] = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        if not condition:
            raise AssertionError(f"FAIL {name}: {detail}")
        passed.append(name)
        if verbose:
            print(f"PASS {name}{(' :: ' + detail) if detail else ''}")

    # 1. exact hash: normalized duplicates match, different docs do not
    a = "Hello   World\n"
    b = "hello world"
    c = "hello there"
    check("exact_dup", exact_hash(a) == exact_hash(b), exact_hash(a)[:12])
    check("exact_nondup", exact_hash(a) != exact_hash(c))

    # 2. 64-byte shingles and eval-contract overlap
    eval_doc = _prose("Eval contract document one.")
    contaminated = eval_doc[:400] + " plus a tail that is not in the eval contract."
    clean = _alt_prose("Completely different clean document about gardening.")
    eval_index = EvalShingleIndex([eval_doc])
    shared_bad, frac_bad = eval_index.overlap(contaminated)
    shared_good, _ = eval_index.overlap(clean)
    check("eval_overlap_detected", shared_bad > 0 and frac_bad > 0.0, f"shared={shared_bad}")
    check("eval_overlap_clean", shared_good == 0, f"shared={shared_good}")

    # 3. MinHash LSH near-dup vs unrelated
    near = eval_doc.replace("carefully", "thoroughly").replace("long", "lengthy")
    lsh = MinHashLSH()
    check("minhash_add_first", lsh.add(eval_doc, 0))
    check(
        "minhash_near_dup",
        not lsh.add(near, 1),
        f"est_j={jaccard_estimate(minhash_signature(eval_doc), minhash_signature(near)):.2f}",
    )
    check("minhash_unrelated", lsh.add(clean, 2))
    check("minhash_rates", lsh.kept == 2 and lsh.dropped == 1)

    # 4. SimHash near-dup
    check(
        "simhash_near_dup",
        simhash_near_dup(eval_doc, near),
        f"d={hamming_distance(simhash(eval_doc), simhash(near))}",
    )
    check(
        "simhash_unrelated",
        not simhash_near_dup(eval_doc, clean),
        f"d={hamming_distance(simhash(eval_doc), simhash(clean))}",
    )

    # 5. SA-IS correctness against naive suffix sort, then substring copies
    rng = np.random.default_rng(1234)
    ok_sa = True
    for n in range(0, 35):
        seq = [int(x) for x in rng.integers(0, 4, size=n)]
        if suffix_array(seq) != sorted(range(n), key=lambda i: seq[i:]):
            ok_sa = False
            break
    check("sa_is_matches_naive", ok_sa, "35 random sequences")
    planted = "shared verbatim span " * 8
    doc_x = "alpha " + planted + " omega"
    doc_y = "beta " + planted + " gamma"
    doc_z = _alt_prose("Unrelated document with no shared long span.")
    pairs = substring_duplicates([doc_x, doc_y, doc_z], min_len=64)
    check("substring_dup_pair", (0, 1) in pairs and pairs[(0, 1)] >= len(planted), f"pairs={pairs}")
    check("substring_no_false_pair", all(2 not in pair for pair in pairs))

    # 6. end-to-end dedup pipeline
    docs = [
        eval_doc,
        eval_doc,
        near,
        clean,
        _ocean_prose("Another independent text about marine biology and tides."),
    ]
    result = dedup_documents(docs, eval_docs=[_eval_seed_prose()])
    stats = result.stats
    check(
        "dedup_pipeline",
        stats["submitted"] == 5
        and stats["kept"] == 3
        and stats["exact_dropped"] == 1
        and stats["near_dropped"] == 1
        and stats["eval_dropped"] == 0
        and stats["substring_dropped"] == 0,
        json.dumps(
            {
                k: stats[k]
                for k in ("submitted", "kept", "exact_dropped", "near_dropped", "substring_dropped")
            }
        ),
    )
    contaminated_docs = [contaminated, clean]
    result_eval = dedup_documents(contaminated_docs, eval_docs=[eval_doc])
    check(
        "dedup_eval_drops_contaminated",
        result_eval.stats["eval_dropped"] == 1 and result_eval.stats["kept"] == 1,
        str(result_eval.kept_ids),
    )
    result_seed = dedup_documents([near], seed_docs=[eval_doc])
    check("dedup_seed_near_drop", result_seed.stats["near_dropped"] == 1)

    # 7. quality heuristics + optional classifier
    good = _prose("Scientific article about data curation and reproducible evaluation.")
    bad_short = "Too short."
    bad_repeat = "buy now " * 80
    bad_symbols = "!@#$%^&*()" * 40
    good_ok, good_report = quality_filter(good, profile="prose")
    check("quality_good", good_ok, f"words={good_report['metrics']['words']}")
    for name, bad in (("short", bad_short), ("repeat", bad_repeat), ("symbols", bad_symbols)):
        keep, report = quality_filter(bad, profile="prose")
        check(f"quality_bad_{name}", not keep, ",".join(report["reasons"]))
    clf = HashedLinearClassifier(dim=1 << 10).fit(
        [good, _ocean_prose("History essay about trade routes and cities.")],
        [bad_repeat, "click here now " * 40],
        epochs=25,
        lr=1.0,
    )
    score_good, score_bad = clf.score(good), clf.score(bad_repeat)
    check(
        "classifier_separates", score_good > score_bad, f"good={score_good:.3f} bad={score_bad:.3f}"
    )
    keep_clf, _ = quality_filter(good, profile="prose", classifier=clf.score)
    check("classifier_hook", keep_clf)

    # 8. verified subsets: code / math / agentic, provenance and summary
    prov = {"source": "self-test", "url": "local://selftest", "license": "Apache-2.0"}
    code_ok = verify_code(
        "code-1", "def add(a, b):\n    return a + b\n", "assert add(2, 3) == 5", provenance=prov
    )
    code_bad = verify_code(
        "code-2", "def add(a, b):\n    return a - b\n", "assert add(2, 3) == 5", provenance=prov
    )
    check("verified_code_pass_fail", code_ok.passed and not code_bad.passed, code_bad.detail[:60])
    math_ok = verify_math(
        "math-1", "What is 6*7?", "Thus the answer is \\boxed{42}.", "42", provenance=prov
    )
    math_frac = verify_math("math-2", "Compute 3/4.", "answer: 0.75", "3/4", provenance=prov)
    math_bad = verify_math("math-3", "What is 6*7?", "answer: 41", "42", provenance=prov)
    check("verified_math_exact", math_ok.passed and math_frac.passed and not math_bad.passed)
    agent_ok = verify_agentic(
        "agent-1", {"ok": True}, lambda t: (bool(t["ok"]), "checker saw ok"), provenance=prov
    )
    agent_bad = verify_agentic("agent-2", {"ok": False}, lambda t: bool(t["ok"]), provenance=prov)
    check("verified_agentic", agent_ok.passed and not agent_bad.passed)
    summary = verified_manifest(
        [code_ok, code_bad, math_ok, math_frac, math_bad, agent_ok, agent_bad]
    )
    check(
        "verified_manifest",
        summary["records"] == 7
        and summary["passed"] == 4
        and summary["by_kind"] == {"agentic": 1, "code": 1, "math": 2}
        and _valid_hex64(summary["content_sha256"]),
        json.dumps(summary["by_kind"]),
    )

    # 9. mix recipes, allocation caps/fallback, comparison protocol
    shares_ok = all(abs(sum(r["shares"].values()) - 1.0) < 1e-9 for r in MIX_RECIPES.values())
    check("mix_recipe_shares", shares_ok and len(MIX_RECIPES) >= 3)
    alloc = allocate_mix("balanced", 1000, {"web": 10_000, "code": 100, "chat": 10, "agent": 2})
    check(
        "mix_allocation",
        sum(alloc["allocations"].values()) == 1000
        and alloc["allocations"]["chat"] == 40
        and alloc["allocations"]["agent"] == 8
        and alloc["capped"]["chat"]
        and not alloc["capped"]["web"],
        json.dumps(alloc["allocations"]),
    )
    protocol = comparison_protocol(tokens_per_arm=50_000_000, seeds=(7, 8))
    check(
        "comparison_protocol",
        protocol["tokens_per_arm"] == 50_000_000
        and len(protocol["seeds"]) == 2
        and len(protocol["arms"]) == 3
        and protocol["equal_flops"]["steps"] > 0
        and protocol["eval"]["scored_tokens"] == 131072,
        f"steps={protocol['equal_flops']['steps']} gpu_h={protocol['cost']['total_gpu_hours']}",
    )

    # 10. manifest schema validation: valid passes, tampering fails
    manifest = build_manifest(
        name="selftest-corpus",
        split="train",
        kind="pretrain",
        sources=[
            {
                "name": "selftest",
                "url": "local://selftest",
                "revision": "v0",
                "license": "Apache-2.0",
                "sha256": sha256_bytes(b"selftest-source"),
                "docs": 3,
                "tokens": 1200,
                "bytes": 4800,
                "share": 1.0,
            }
        ],
        tokenizer={
            "name": "tokenizer32k_atomic.json",
            "sha256": sha256_bytes(b"tokenizer"),
            "vocab": 32778,
        },
        counts={"docs": 3, "tokens": 1200, "bytes": 4800, "bytes_per_token": 4.0},
        dedup={
            **stats,
            "submitted": 5,
            "kept": 3,
            "exact_dropped": 1,
            "near_dropped": 1,
            "eval_dropped": 0,
            "substring_dropped": 0,
        },
        quality={"profile": "prose", "kept": 3, "dropped": 0, "classifier": None},
        recipe={
            "shares": MIX_RECIPES["balanced"]["shares"],
            "decontaminate": MIX_RECIPES["balanced"]["decontaminate"],
        },
        verified=summary,
    )
    check("manifest_valid", validate_manifest(manifest) == [], str(validate_manifest(manifest)))
    tampered_license = json.loads(json.dumps(manifest))
    tampered_license["sources"][0]["license"] = "UNVERIFIED"
    check("manifest_bad_license", any("license" in v for v in validate_manifest(tampered_license)))
    tampered_sha = json.loads(json.dumps(manifest))
    tampered_sha["sources"][0]["sha256"] = "not-a-sha"
    check("manifest_bad_sha", any("sha256" in v for v in validate_manifest(tampered_sha)))
    tampered_dedup = json.loads(json.dumps(manifest))
    tampered_dedup["dedup"]["kept"] = 4
    check("manifest_bad_dedup", any("dedup" in v for v in validate_manifest(tampered_dedup)))
    tampered_counts = json.loads(json.dumps(manifest))
    tampered_counts["counts"]["bytes_per_token"] = 9.0
    check(
        "manifest_bad_counts",
        any("bytes_per_token" in v for v in validate_manifest(tampered_counts)),
    )
    tampered_recipe = json.loads(json.dumps(manifest))
    tampered_recipe["recipe"]["shares"]["web"] = 0.99
    check(
        "manifest_bad_recipe", any("recipe.shares" in v for v in validate_manifest(tampered_recipe))
    )

    return {"passed": len(passed), "checks": passed}


# -------------------------------------------------------------------------------- CLI


def _cmd_selftest(_: argparse.Namespace) -> int:
    started = time.time()
    summary = selftest(verbose=True)
    print(f"OK {summary['passed']} checks in {time.time() - started:.2f}s")
    return 0


def _cmd_eval_overlap(args: argparse.Namespace) -> int:
    eval_bytes = Path(args.eval).read_bytes()
    started = time.time()
    eval_hashes = shingle_hashes(eval_bytes, args.k)
    limit = min(
        len(Path(args.train).read_bytes()) if args.limit_mb <= 0 else args.limit_mb * 1024 * 1024,
        Path(args.train).stat().st_size,
    )
    with Path(args.train).open("rb") as handle:
        train_bytes = handle.read(limit)
    windows = 0
    hits = 0
    matched_eval: set[int] = set()
    if len(train_bytes) >= args.k:
        for i in range(len(train_bytes) - args.k + 1):
            digest = hashlib.blake2b(train_bytes[i : i + args.k], digest_size=8).digest()
            value = int.from_bytes(digest, "big")
            windows += 1
            if value in eval_hashes:
                hits += 1
                matched_eval.add(value)
    report = {
        "train": args.train,
        "eval": args.eval,
        "k_bytes": args.k,
        "train_bytes_scanned": len(train_bytes),
        "eval_bytes": len(eval_bytes),
        "eval_shingles": len(eval_hashes),
        "train_windows": windows,
        "matching_windows": hits,
        "matching_window_rate": hits / windows if windows else 0.0,
        "eval_shingles_covered": len(matched_eval),
        "eval_shingle_coverage": len(matched_eval) / len(eval_hashes) if eval_hashes else 0.0,
        "seconds": round(time.time() - started, 2),
    }
    print(json.dumps(report, indent=2))
    return 0


def _cmd_manifest_check(args: argparse.Namespace) -> int:
    manifest = json.loads(Path(args.path).read_text())
    violations = validate_manifest(manifest)
    if violations:
        print(json.dumps({"ok": False, "violations": violations}, indent=2))
        return 1
    print(json.dumps({"ok": True, "name": manifest.get("name")}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    selftest_parser = sub.add_parser("selftest", help="run all invariant checks")
    selftest_parser.set_defaults(func=_cmd_selftest)
    overlap_parser = sub.add_parser("eval-overlap", help="measure 64-byte shingle overlap")
    overlap_parser.add_argument("--train", required=True)
    overlap_parser.add_argument("--eval", required=True)
    overlap_parser.add_argument("--limit-mb", type=int, default=4)
    overlap_parser.add_argument("--k", type=int, default=SHINGLE_BYTES)
    overlap_parser.set_defaults(func=_cmd_eval_overlap)
    check_parser = sub.add_parser("manifest-check", help="validate a manifest JSON")
    check_parser.add_argument("path")
    check_parser.set_defaults(func=_cmd_manifest_check)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

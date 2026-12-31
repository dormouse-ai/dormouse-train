"""The 64k candidate vocabulary: nine markers on top, exactly 65536 ids.

`tokenizer64k_atomic.json` is the measured candidate from
`research/TOKENIZER-64K-DECISION.md`. Corpus bins store ids as uint16, so
the total vocabulary must fit 65536 ids exactly: BPE base 65527 rows plus
the nine `STRUCTURAL_MARKERS` at 65527-65535. Retraining on the final mix
changes this file and must update the pin below consciously, together with
the decision doc's fertility re-check.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "agentic"))

import protocol  # noqa: E402

CANDIDATE = ROOT / "tokenizer64k_atomic.json"
EXPECTED_SHA256 = "bf7a585a9e63e4af537e9a36662a5aadc224361d8392a65fa4b0db93426d4997"
EXPECTED_MARKER_IDS = {
    "<|user|>": 65527,
    "<|assistant|>": 65528,
    "<|end|>": 65529,
    "<|tool|>": 65530,
    "<tool_call>": 65531,
    "</tool_call>": 65532,
    "<|system|>": 65533,
    "<|think|>": 65534,
    "<|/think|>": 65535,
}


@pytest.fixture(scope="module")
def candidate() -> Tokenizer:
    return Tokenizer.from_file(str(CANDIDATE))


def test_candidate_file_sha_is_pinned() -> None:
    assert hashlib.sha256(CANDIDATE.read_bytes()).hexdigest() == EXPECTED_SHA256


def test_candidate_vocab_fits_uint16_exactly(candidate: Tokenizer) -> None:
    assert candidate.get_vocab_size(with_added_tokens=False) == 65527
    assert candidate.get_vocab_size(with_added_tokens=True) == 65536


@pytest.mark.parametrize("marker", protocol.STRUCTURAL_MARKERS)
def test_candidate_marker_ids_are_the_top_nine(marker: str, candidate: Tokenizer) -> None:
    expected = EXPECTED_MARKER_IDS[marker]
    assert candidate.token_to_id(marker) == expected
    ids = candidate.encode(marker, add_special_tokens=False).ids
    assert ids == [expected]
    assert candidate.decode(ids, skip_special_tokens=False) == marker


@pytest.mark.parametrize(
    ("token", "expected"),
    [("<pad>", 0), ("<s>", 1), ("</s>", 2)],
)
def test_candidate_base_specials_keep_their_ids(
    token: str, expected: int, candidate: Tokenizer
) -> None:
    assert candidate.token_to_id(token) == expected
    assert candidate.encode(token, add_special_tokens=False).ids == [expected]


def test_candidate_has_no_dead_result_row(candidate: Tokenizer) -> None:
    """Unlike the 32k atomic file, the fresh 64k vocabulary carries no retired row."""
    assert candidate.token_to_id("<|result|>") is None


def test_candidate_encode_never_exceeds_uint16(candidate: Tokenizer) -> None:
    text = "Hello мир, this is a test 123 <|end|> done " * 64
    ids = candidate.encode(text).ids
    assert max(ids) < 65536


def test_candidate_round_trips_mixed_text(candidate: Tokenizer) -> None:
    text = "Привет, мир! The quick brown fox 0123456789 <|think|>да<|/think|>"
    assert candidate.decode(candidate.encode(text).ids, skip_special_tokens=False) == text

"""Every structural marker is exactly one id, or the turn is a parsing gamble.

The agent corpus was built while `<tool_call>` and `</tool_call>` were six BPE tokens each:
one call needed twelve scaffolding decisions emitted exactly right, and a single wrong merge
makes `parse_tool_call` find nothing. The list lives in `tools/agentic/protocol.py`, beside
the constants the renderer and the parser read, so a new delimiter cannot be added without
this test naming the token it is missing.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "tools" / "agentic" / "protocol.py"
TOKENIZER = ROOT / "tokenizer32k_special.json"

sys.path.insert(0, str(PROTOCOL.parent))

import protocol  # noqa: E402


@pytest.fixture(scope="module")
def tokenizer() -> Tokenizer:
    return Tokenizer.from_file(str(TOKENIZER))


@pytest.mark.parametrize("marker", protocol.STRUCTURAL_MARKERS)
def test_a_structural_marker_is_exactly_one_id(marker: str, tokenizer: Tokenizer) -> None:
    ids = tokenizer.encode(marker, add_special_tokens=False).ids
    assert len(ids) == 1, f"{marker} is {len(ids)} ids {ids}: one marker, one decision"
    assert tokenizer.token_to_id(marker) == ids[0], f"{marker} encodes as a borrowed id"
    assert tokenizer.decode(ids, skip_special_tokens=False) == marker


def test_a_rendered_call_round_trips_through_the_parser(tokenizer: Tokenizer) -> None:
    """The two spellings the parser reads are the two the renderer writes, one id each."""
    text = protocol.serialize_tool_call("shell", {"command": "ls"})
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    assert ids[0] == tokenizer.token_to_id(protocol.TOOL_CALL_OPEN)
    assert ids[-1] == tokenizer.token_to_id(protocol.TOOL_CALL_CLOSE)
    assert protocol.parse_tool_call(text) == ("shell", {"command": "ls"})

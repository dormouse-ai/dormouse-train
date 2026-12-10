"""Every structural marker is exactly one id, or the turn is a parsing gamble.

The agent corpus was built while `<tool_call>` and `</tool_call>` were six BPE tokens each:
one call needed twelve scaffolding decisions emitted exactly right, and a single wrong merge
makes `parse_tool_call` find nothing. The list lives in `tools/agentic/protocol.py`, beside
the constants the renderer and the parser read, so a new delimiter cannot be added without
this test naming the token it is missing.

Two tokenizers are checked on purpose:

* `tokenizer32k_atomic.json` is the next pretrain's vocabulary: all nine markers, one id
  each.
* `tokenizer32k_special.json` is tonight's live vocabulary: the five role/end rows it has
  always carried (including the retired `<|result|>` row at 32772) and nothing new. It is
  asserted unchanged, because a checkpoint and a corpus are already encoded against it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "tools" / "agentic" / "protocol.py"
LIVE = ROOT / "tokenizer32k_special.json"
ATOMIC = ROOT / "tokenizer32k_atomic.json"

sys.path.insert(0, str(PROTOCOL.parent))

import protocol  # noqa: E402

#: The five role/end rows the live tokenizer already reserves. `<|result|>` is retired and
#: dead, but its id stays occupied, so it is still one token in the live file.
LIVE_MARKERS = (
    protocol.ROLE_USER,
    protocol.ROLE_ASSISTANT,
    protocol.ROLE_END,
    protocol.ROLE_TOOL,
    "<|result|>",
)

#: The markers the atomic tokenizer adds on top of the live rows, in id order.
NEW_MARKERS = tuple(m for m in protocol.STRUCTURAL_MARKERS if m not in LIVE_MARKERS)

#: The five ids the atomic tokens are required to land on; a checkpoint expects them.
NEW_IDS = (32773, 32774, 32775, 32776, 32777)


@pytest.fixture(scope="module")
def live() -> Tokenizer:
    return Tokenizer.from_file(str(LIVE))


@pytest.fixture(scope="module")
def atomic() -> Tokenizer:
    return Tokenizer.from_file(str(ATOMIC))


@pytest.mark.parametrize("marker", protocol.STRUCTURAL_MARKERS)
def test_atomic_has_each_marker_as_exactly_one_id(marker: str, atomic: Tokenizer) -> None:
    ids = atomic.encode(marker, add_special_tokens=False).ids
    assert len(ids) == 1, f"{marker} is {len(ids)} ids {ids}: one marker, one decision"
    assert atomic.token_to_id(marker) == ids[0], f"{marker} encodes as a borrowed id"
    assert atomic.decode(ids, skip_special_tokens=False) == marker


def test_atomic_new_ids_are_exactly_the_five_reserved(atomic: Tokenizer) -> None:
    assert [atomic.token_to_id(marker) for marker in NEW_MARKERS] == list(NEW_IDS)
    assert atomic.get_vocab_size(with_added_tokens=True) == 32778


@pytest.mark.parametrize("marker", LIVE_MARKERS)
def test_live_keeps_its_five_role_rows(marker: str, live: Tokenizer) -> None:
    ids = live.encode(marker, add_special_tokens=False).ids
    assert ids == [live.token_to_id(marker)], f"{marker} is not one id in the live file"
    assert live.decode(ids, skip_special_tokens=False) == marker


@pytest.mark.parametrize("marker", NEW_MARKERS)
def test_live_refuses_every_new_marker(marker: str, live: Tokenizer) -> None:
    """The live corpus predates the atomic vocabulary; a new marker must stay multi-id."""
    assert live.token_to_id(marker) is None, f"{marker} already has a live id"
    ids = live.encode(marker, add_special_tokens=False).ids
    assert len(ids) > 1, f"{marker} is one id in the live file: the live rows moved"


def test_live_file_is_the_unchanged_eight_row_vocabulary() -> None:
    added = json.loads(LIVE.read_text())["added_tokens"]
    assert len(added) == 8
    assert max(token["id"] for token in added) == 32772
    assert all(token["content"] != "<tool_call>" for token in added)


def test_a_rendered_call_round_trips_through_the_parser(atomic: Tokenizer) -> None:
    """The two spellings the parser reads are the two the renderer writes, one id each."""
    text = protocol.serialize_tool_call("shell", {"command": "ls"})
    ids = atomic.encode(text, add_special_tokens=False).ids
    assert ids[0] == atomic.token_to_id(protocol.TOOL_CALL_OPEN)
    assert ids[-1] == atomic.token_to_id(protocol.TOOL_CALL_CLOSE)
    assert protocol.parse_tool_call(text) == ("shell", {"command": "ls"})

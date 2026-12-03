"""The grounded-turn format: cite/refuse round-trip, parse, and the refusals."""

from __future__ import annotations

import pytest

from dormouse_train.data.grounding import (
    CITE_CLOSE,
    CITE_OPEN,
    REFUSAL,
    SEPARATOR,
    GroundedTurn,
    grounded,
    is_refusal,
    parse,
    refusal,
)


def test_a_grounded_turn_round_trips_through_parse() -> None:
    text = grounded("The capital is Canberra.", ["Canberra is the capital of Australia."])
    assert text.startswith(CITE_OPEN)
    assert text.endswith("The capital is Canberra.")
    assert parse(text) == GroundedTurn(
        answer="The capital is Canberra.",
        citations=("Canberra is the capital of Australia.",),
    )


def test_several_citation_spans_round_trip_in_order() -> None:
    spans = ["one source", "a second source"]
    turn = parse(grounded("both agree", spans))
    assert turn.citations == tuple(spans)
    assert turn.answer == "both agree"
    assert SEPARATOR in grounded("both agree", spans)


def test_surrounding_whitespace_is_stripped_on_both_sides() -> None:
    turn = parse(f"  {CITE_OPEN} span {CITE_CLOSE}  answer  ")
    assert turn == GroundedTurn(answer="answer", citations=("span",))


def test_the_refusal_is_the_one_fixed_spelling() -> None:
    text = refusal()
    assert text == REFUSAL
    assert is_refusal(text)
    assert is_refusal(f"  {REFUSAL}\n")
    assert parse(text).refused is True
    assert parse(text).answer == ""
    assert parse(text).citations == ()


def test_a_grounded_turn_is_not_a_refusal() -> None:
    assert not is_refusal(grounded("an answer", ["a span"]))


def test_an_empty_answer_is_refused() -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        grounded("   ", ["span"])


def test_a_grounded_turn_needs_a_citation() -> None:
    with pytest.raises(ValueError, match="at least one non-empty citation"):
        grounded("answer", [])
    with pytest.raises(ValueError, match="at least one non-empty citation"):
        grounded("answer", ["   "])


def test_content_cannot_contain_a_reserved_marker() -> None:
    with pytest.raises(ValueError, match="reserved marker"):
        grounded(f"answer {CITE_OPEN}", ["span"])
    with pytest.raises(ValueError, match="reserved marker"):
        grounded(f"answer {CITE_CLOSE}", ["span"])
    with pytest.raises(ValueError, match="reserved marker"):
        grounded(f"answer {REFUSAL}", ["span"])
    with pytest.raises(ValueError, match="reserved marker"):
        grounded("answer", [f"span {CITE_OPEN}"])


def test_a_turn_that_neither_cites_nor_refuses_is_refused() -> None:
    with pytest.raises(ValueError, match="neither a citation nor a refusal"):
        parse("just an answer")


def test_an_unclosed_citation_block_is_refused() -> None:
    with pytest.raises(ValueError, match="not closed"):
        parse(f"{CITE_OPEN}span answer")


def test_an_empty_citation_block_is_refused() -> None:
    with pytest.raises(ValueError, match="citation block is empty"):
        parse(f"{CITE_OPEN}{CITE_CLOSE} answer")
    with pytest.raises(ValueError, match="citation block is empty"):
        parse(f"{CITE_OPEN}a {SEPARATOR} {SEPARATOR} b{CITE_CLOSE} answer")


def test_a_citation_without_an_answer_is_refused() -> None:
    with pytest.raises(ValueError, match="carries no answer"):
        parse(f"{CITE_OPEN}span{CITE_CLOSE}   ")


def test_parse_refuses_markers_inside_the_answer_body() -> None:
    with pytest.raises(ValueError, match="reserved marker"):
        parse(f"{CITE_OPEN}span{CITE_CLOSE} answer {CITE_OPEN}")

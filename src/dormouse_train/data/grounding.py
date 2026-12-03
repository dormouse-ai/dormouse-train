"""Grounded SFT turns: an answer carries a verbatim citation, or the turn refuses.

The template is the training-time half of the anti-hallucination stack. `grounded`
renders `<|cite|>span || span<|/cite|> answer`; `refusal` renders the one fixed
refusal spelling. `parse` is the inverse and rejects any assistant turn that neither
cites nor refuses, so a bad SFT mix fails when it is checked rather than after 20k
steps.

The markers are ordinary text, not reserved tokenizer ids: the SFT stream is a flat
token sequence, so the format survives any tokenizer that can encode ASCII. The mask
in `data/sft.py` already supervises everything between `<|assistant|>` and `<|end|>`;
this module constrains what that span is allowed to contain.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "CITE_CLOSE",
    "CITE_OPEN",
    "REFUSAL",
    "GroundedTurn",
    "grounded",
    "is_refusal",
    "parse",
    "refusal",
]

#: The citation block the assistant writes around the spans it relied on.
CITE_OPEN = "<|cite|>"
CITE_CLOSE = "<|/cite|>"

#: The one refusal spelling; eval compares against it, so there is one answer.
REFUSAL = "<|refuse|>"

#: Separates several quoted spans inside one citation block.
SEPARATOR = " || "


@dataclass(frozen=True)
class GroundedTurn:
    """One parsed assistant turn: cited answer content, or a refusal."""

    answer: str = ""
    citations: tuple[str, ...] = ()
    refused: bool = False


def _refuse_markers(text: str) -> None:
    """Refuse content that would make `parse` ambiguous."""
    for marker in (CITE_OPEN, CITE_CLOSE, REFUSAL):
        if marker in text:
            raise ValueError(f"content contains the reserved marker {marker!r}: {text!r}")


def grounded(answer: str, citations: Sequence[str]) -> str:
    """Render `answer` prefixed by its verbatim citation spans.

    An empty answer or an empty citation is refused: the whole point of the format is
    that an assistant turn never states anything without naming its support.
    """
    text = answer.strip()
    if not text:
        raise ValueError("a grounded answer cannot be empty")
    spans = tuple(span.strip() for span in citations)
    if not spans or any(not span for span in spans):
        raise ValueError("a grounded answer needs at least one non-empty citation")
    for span in spans:
        if not span:
            raise ValueError("a citation span cannot be empty")
        _refuse_markers(span)
    _refuse_markers(text)
    return f"{CITE_OPEN}{SEPARATOR.join(spans)}{CITE_CLOSE} {text}"


def refusal() -> str:
    """Render the fixed refusal turn."""
    return REFUSAL


def is_refusal(text: str) -> bool:
    """True when the assistant turn is exactly the refusal spelling."""
    return text.strip() == REFUSAL


def parse(text: str) -> GroundedTurn:
    """Read a grounded or refusing assistant turn, refusing anything else."""
    body = text.strip()
    if body == REFUSAL:
        return GroundedTurn(refused=True)
    if not body.startswith(CITE_OPEN):
        raise ValueError(f"assistant turn has neither a citation nor a refusal: {text!r}")
    close = body.find(CITE_CLOSE, len(CITE_OPEN))
    if close < 0:
        raise ValueError(f"citation block is not closed: {text!r}")
    inner = body[len(CITE_OPEN) : close].strip()
    answer = body[close + len(CITE_CLOSE) :].strip()
    spans = tuple(span.strip() for span in inner.split(SEPARATOR)) if inner else ()
    if not spans or any(not span for span in spans):
        raise ValueError(f"citation block is empty: {text!r}")
    if not answer:
        raise ValueError(f"citation carries no answer: {text!r}")
    _refuse_markers(inner)
    _refuse_markers(answer)
    return GroundedTurn(answer=answer, citations=spans)

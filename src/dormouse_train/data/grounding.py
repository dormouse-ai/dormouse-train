"""Grounded SFT turns: a cited answer or a refusal, with the parse inverse."""

from collections.abc import Sequence
from dataclasses import dataclass

__all__ = ["CITE_CLOSE", "CITE_OPEN", "REFUSAL", "GroundedTurn", "grounded", "is_refusal", "parse"]

#: The citation block the assistant writes around the spans it relied on.
CITE_OPEN, CITE_CLOSE = "<|cite|>", "<|/cite|>"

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
    for marker in (CITE_OPEN, CITE_CLOSE, REFUSAL):
        if marker in text:
            raise ValueError(f"content contains the reserved marker {marker!r}: {text!r}")


def grounded(answer: str, citations: Sequence[str]) -> str:
    """Render `answer` prefixed by its verbatim citation spans."""
    text = answer.strip()
    if not text:
        raise ValueError("a grounded answer cannot be empty")
    spans = tuple(span.strip() for span in citations)
    if not spans or any(not span for span in spans):
        raise ValueError("a grounded answer needs at least one non-empty citation")
    for span in spans:
        _refuse_markers(span)
    _refuse_markers(text)
    return f"{CITE_OPEN}{SEPARATOR.join(spans)}{CITE_CLOSE} {text}"


def is_refusal(text: str) -> bool:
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

"""A cheap claim check: does the cited context support every word of the answer?

This is the verifier rung of the stack, not an oracle. It compares content tokens and
every number in `answer` against `context`, so a fabricated place, year or quantity is
rejected while a paraphrase that reuses the context's words passes. The known failure
mode is a paraphrase that drops the supporting word: that is a recall loss, and it is
the safe direction for an abstention gate.

The verifier checks *support*, not truth: an omitted or wrong context is its ceiling,
and the report must publish that limit. `claimed` returns the content tokens so eval
can say which words were unsupported instead of only a rate.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..data.grounding import is_refusal

__all__ = ["ClaimVerifier", "Verdict"]

#: Words that carry no factual claim; their absence from context means nothing.
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "here",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "me",
        "might",
        "more",
        "most",
        "my",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "out",
        "she",
        "should",
        "so",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "too",
        "up",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    ]
)

#: A number with optional thousands separators, e.g. `1,000` or `330`.
NUMBER = re.compile(r"\d[\d,]*\d|\d")
WORD = re.compile(r"\d[\d,]*|[^\W_]+", re.UNICODE)


def _tokens(text: str) -> list[str]:
    """Lowercased word tokens with commas removed from numbers."""
    return [token.replace(",", "") for token in WORD.findall(text.lower())]


def _content(text: str) -> list[str]:
    """The tokens that carry a claim: not stopwords, not punctuation."""
    return [token for token in _tokens(text) if token not in STOPWORDS]


def _numbers(text: str) -> set[str]:
    """Every number in `text`, normalised so `1,000` and `1000` compare equal."""
    return {match.replace(",", "") for match in NUMBER.findall(text)}


@dataclass(frozen=True)
class Verdict:
    """One claim check: supported or not, a score, and the words that failed."""

    supported: bool
    score: float
    unsupported: tuple[str, ...]


__concepts__ = ("ClaimVerifier", "Verdict")


class ClaimVerifier:
    """Token-overlap support check with a hard number constraint.

    `threshold` is the fraction of answer content tokens that must appear in the
    context. Numbers are not negotiable: one number absent from the context makes the
    verdict unsupported regardless of the score.
    """

    def __init__(self, threshold: float = 0.8) -> None:
        """Validate the one knob; a threshold outside (0, 1] verifies nothing."""
        if not 0.0 < threshold <= 1.0:
            raise ValueError(f"threshold must be in (0, 1], got {threshold}")
        self.threshold = threshold

    def check(self, answer: str, context: str) -> Verdict:
        """Return whether `context` supports `answer` and which tokens it does not."""
        text = answer.strip()
        if is_refusal(text):
            return Verdict(supported=True, score=1.0, unsupported=())
        if not text or not context.strip():
            return Verdict(supported=False, score=0.0, unsupported=("<empty>",))
        answer_tokens = _content(text)
        context_tokens = set(_content(context))
        missing_numbers = tuple(
            sorted(token for token in _numbers(text) if token not in _numbers(context))
        )
        missing_tokens = {token for token in answer_tokens if token not in context_tokens}
        unsupported = tuple(sorted(missing_tokens | set(missing_numbers)))
        matched = len(answer_tokens) - len(
            [token for token in answer_tokens if token not in context_tokens]
        )
        score = matched / len(answer_tokens) if answer_tokens else 1.0
        supported = score >= self.threshold and not missing_numbers
        return Verdict(supported=supported, score=score, unsupported=unsupported)

    def reward_score(self, answer: str, context: str) -> float:
        """Return the ES reward: +1 supported, 0 refusal, -1 unsupported claim.

        `check` calls a refusal vacuously supported, which is right for an abstention
        report (there is no claim to check) and wrong for a reward: a population that
        is paid 1.0 for the refusal spelling learns to refuse everything. Here the
        refusal earns the same 0.0 as a wrong answer, and only a supported claim pays.
        """
        if is_refusal(answer.strip()):
            return 0.0
        return 1.0 if self.check(answer, context).supported else -1.0

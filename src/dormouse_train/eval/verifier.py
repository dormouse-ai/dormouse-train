"""A cheap claim check: does the cited context support every word of the answer?

Compares content tokens and every number in `answer` against `context`: a fabricated
place, year or quantity is rejected, a paraphrase reusing context words passes. It
checks *support*, not truth.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..data.grounding import is_refusal

__all__ = ["ClaimVerifier", "Verdict"]

#: Words that carry no factual claim; their absence from context means nothing.
STOPWORDS = frozenset(
    """a an and are as at be been being but by can could did do does for from had has have
    he her here him his how i if in into is it its may me might more most my no not of on or
    our out she should so than that the their them then there these they this those to too
    up us was we were what when where which who why will with would you your""".split()  # noqa: SIM905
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
    """Token-overlap support check with a hard number constraint (`threshold` fraction)."""

    def __init__(self, threshold: float = 0.8) -> None:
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
        return Verdict(
            supported=score >= self.threshold and not missing_numbers,
            score=score,
            unsupported=unsupported,
        )

    def reward_score(self, answer: str, context: str) -> float:
        """ES reward: +1 supported, 0 refusal, -1 unsupported claim.

        `check` calls a refusal vacuously supported, right for an abstention report and
        wrong for a reward: a population paid 1.0 for refusals learns to refuse
        everything. Here a refusal earns 0.0 and only a supported claim pays.
        """
        if is_refusal(answer.strip()):
            return 0.0
        return 1.0 if self.check(answer, context).supported else -1.0

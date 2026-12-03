"""Reward plugins: one scalar per `(prompt, completion)`, no benchmark dependency.

A reward is a callable with the `Reward` shape. `RuleReward` is the rule-based arm:
regex matches add or subtract a weight, so a task supplies its own answer pattern,
length penalty or stop-marker check without this module importing the task. A
verifier is the same protocol with more logic, e.g. the callable
`lambda p, c: verifier.reward_score(c, p)`: +1 for a supported claim, 0 for a refusal,
-1 for an unsupported one. `verifier.check(...).supported` must not be wrapped as a
reward, because it calls a refusal supported and the population would learn to refuse.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

__all__ = ["Reward", "Rule", "RuleReward"]

__concepts__ = ("Reward", "Rule", "RuleReward")


class Reward(Protocol):
    """Anything that scores one completion; the ES loop only needs a float."""

    def __call__(self, prompt: str, completion: str) -> float:
        """Return the scalar reward for `completion` under `prompt`."""
        ...


@dataclass(frozen=True)
class Rule:
    """One regex rule: add `weight` when `pattern` matches (or, if `absent`, when it does not)."""

    pattern: str
    weight: float = 1.0
    absent: bool = False


class RuleReward:
    """Sum of weighted regex rules, optionally clipped to a range.

    Patterns are compiled once at construction, so a malformed task rule fails before
    a rollout rather than inside the population loop.
    """

    def __init__(
        self,
        rules: Sequence[Rule],
        *,
        base: float = 0.0,
        clip: tuple[float, float] | None = None,
    ) -> None:
        """Compile the rules and validate the clip interval."""
        if not rules:
            raise ValueError("RuleReward needs at least one rule")
        if clip is not None and clip[0] > clip[1]:
            raise ValueError(f"clip must be (low, high) with low <= high, got {clip}")
        self._rules = tuple((re.compile(rule.pattern), rule) for rule in rules)
        self.base = float(base)
        self.clip = clip

    def __call__(self, prompt: str, completion: str) -> float:
        """Score `completion`; `prompt` is part of the interface, not used by regex rules."""
        del prompt
        score = self.base
        for pattern, rule in self._rules:
            matched = pattern.search(completion) is not None
            if matched != rule.absent:
                score += rule.weight
        if self.clip is not None:
            low, high = self.clip
            score = min(max(score, low), high)
        return score

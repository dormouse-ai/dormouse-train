"""Reward plugins: weighted regex rules, clipping, and a verifier-shaped callable."""

from __future__ import annotations

import re

import pytest

from dormouse_train.data.grounding import REFUSAL
from dormouse_train.eval.verifier import ClaimVerifier
from dormouse_train.posttrain.reward import Reward, Rule, RuleReward


def test_rule_reward_adds_matches_and_penalises_length() -> None:
    reward = RuleReward(
        [
            Rule(r"\b42\b", weight=2.0),
            Rule(r"(?i)\bbecause\b", weight=0.5),
            Rule(r".{40,}", weight=-1.0),
        ]
    )
    assert reward("anything", "42") == 2.0
    assert reward("anything", "42 because the table says so") == 2.5
    assert reward("anything", "7") == 0.0
    assert reward("anything", "42 " + "x" * 60) == 1.0


def test_rule_reward_can_score_an_absent_pattern_and_clip() -> None:
    reward = RuleReward(
        [Rule(r"<\|end\|>", weight=1.0), Rule(r"(?i)maybe", weight=-1.0)],
        base=0.5,
        clip=(0.0, 1.0),
    )
    assert reward("p", "the answer<|end|>") == 1.0
    assert reward("p", "maybe") == 0.0


def test_a_verifier_is_a_reward_plugin() -> None:
    verifier = ClaimVerifier()
    reward: Reward = verifier.reward_score
    assert reward("Paris", "Paris is in France.") == 1.0
    assert reward("Berlin", "Paris is in France.") == -1.0
    assert reward(REFUSAL, "Paris is in France.") == 0.0


def test_a_refusal_is_not_paid_so_es_cannot_learn_to_always_refuse() -> None:
    """`check` calls a refusal supported; rewarding that trains the degenerate policy."""
    verifier = ClaimVerifier()
    assert verifier.check(REFUSAL, "").supported
    assert verifier.reward_score(REFUSAL, "") == 0.0
    supported = verifier.reward_score("Paris", "Paris is in France.")
    refusal = verifier.reward_score(REFUSAL, "Paris is in France.")
    unsupported = verifier.reward_score("Berlin", "Paris is in France.")
    assert supported == 1.0
    assert refusal == 0.0
    assert unsupported == -1.0
    assert supported > refusal > unsupported


def test_bad_rules_fail_before_a_rollout() -> None:
    with pytest.raises(ValueError, match="at least one"):
        RuleReward([])
    with pytest.raises(ValueError, match="clip"):
        RuleReward([Rule("x")], clip=(1.0, 0.0))
    with pytest.raises(re.error, match="unterminated"):
        RuleReward([Rule("(")])

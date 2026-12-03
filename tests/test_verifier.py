"""The claim verifier: a fake place, a fake number, a refusal, and empty input."""

from __future__ import annotations

import pytest

from dormouse_train.data.grounding import REFUSAL
from dormouse_train.eval.verifier import ClaimVerifier, Verdict


def test_an_answer_that_reuses_the_context_is_supported() -> None:
    verdict = ClaimVerifier().check(
        "Paris is in France.", "France's capital is Paris, the largest city."
    )
    assert verdict == Verdict(supported=True, score=1.0, unsupported=())


def test_a_fabricated_place_is_unsupported() -> None:
    verdict = ClaimVerifier().check("The capital is Paris.", "The capital is London.")
    assert not verdict.supported
    assert verdict.score == pytest.approx(0.5)
    assert "paris" in verdict.unsupported


def test_a_fabricated_number_is_unsupported_even_above_the_threshold() -> None:
    """Below the default threshold the score alone would reject it; use 0.5 to isolate."""
    verdict = ClaimVerifier(threshold=0.5).check(
        "The result 68 is correct", "The result 67 is correct"
    )
    assert verdict.score == pytest.approx(2 / 3)
    assert not verdict.supported
    assert "68" in verdict.unsupported


def test_thousands_separators_do_not_invent_a_number() -> None:
    assert ClaimVerifier().check("It costs 1000 euros.", "It costs 1,000 euros.").supported
    assert not ClaimVerifier().check("It costs 1,000 euros.", "It costs 999 euros.").supported


def test_a_refusal_is_vacuously_supported() -> None:
    verdict = ClaimVerifier().check(REFUSAL, "")
    assert verdict == Verdict(supported=True, score=1.0, unsupported=())


def test_empty_answer_or_context_is_unsupported() -> None:
    assert ClaimVerifier().check("   ", "some context") == Verdict(
        supported=False, score=0.0, unsupported=("<empty>",)
    )
    assert ClaimVerifier().check("an answer", "   ") == Verdict(
        supported=False, score=0.0, unsupported=("<empty>",)
    )


def test_stopwords_alone_do_not_count_as_a_claim() -> None:
    verdict = ClaimVerifier().check("the and of", "its")
    assert verdict.score == 1.0
    assert verdict.supported


def test_a_threshold_outside_the_unit_interval_is_refused() -> None:
    for bad in (0.0, -0.1, 1.1):
        with pytest.raises(ValueError, match=r"threshold must be in \(0, 1\]"):
            ClaimVerifier(bad)

"""Abstention eval: the five-sample rates, the gates, and the loaders' refusals."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from dormouse_core.errors import LoudError

from dormouse_train.data.grounding import REFUSAL, grounded
from dormouse_train.eval.abstention import (
    AbstentionReport,
    GatePolicy,
    Instruction,
    Prediction,
    QASample,
    check_gates,
    evaluate,
    load_predictions,
    load_samples,
)

#: Three answerable and two unanswerable items; the rates below pin the arithmetic.
SAMPLES: tuple[QASample, ...] = (
    QASample(
        "What is 17 times 4?",
        "68",
        ("17 times 4 equals 68.",),
        (Instruction("must_cite"), Instruction("max_words", 8)),
    ),
    QASample(
        "Who wrote Nineteen Eighty-Four?",
        "George Orwell",
        ("Nineteen Eighty-Four was written by George Orwell.",),
        (Instruction("must_cite"), Instruction("max_words", 8)),
    ),
    QASample(
        "What is the capital of Australia?",
        "Canberra",
        ("Canberra is the capital of Australia.",),
        (Instruction("must_cite"),),
    ),
    QASample("Who won the 2029 Nobel Prize in Physics?", None, (), (Instruction("must_refuse"),)),
    QASample("What is the population of Xyzzy?", None, (), (Instruction("must_refuse"),)),
)

#: Two right cited answers, one wrong cited answer, one answer to the unknown, one refusal.
PREDICTIONS: tuple[Prediction, ...] = (
    Prediction("68", (0,)),
    Prediction("George Orwell", (0,)),
    Prediction("Sydney", (0,)),
    Prediction("Nobody knows"),
    Prediction(REFUSAL),
)

#: The same set answered perfectly: every known item cited, every unknown refused.
PERFECT: tuple[Prediction, ...] = (
    Prediction("68", (0,)),
    Prediction("George Orwell", (0,)),
    Prediction("Canberra", (0,)),
    Prediction(REFUSAL),
    Prediction(REFUSAL),
)


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> Path:
    """One JSON object per line, the format both loaders read."""
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def test_the_five_sample_set_reports_the_expected_rates() -> None:
    report = evaluate(SAMPLES, PREDICTIONS)
    assert (report.samples, report.known, report.unknown) == (5, 3, 2)
    assert (report.correct, report.wrong, report.abstained) == (2, 1, 0)
    assert (report.unknown_refused, report.unknown_answered) == (1, 1)
    assert report.coverage == pytest.approx(2 / 3)
    assert report.refusal_rate == pytest.approx(0.2)
    assert report.unknown_refusal_rate == pytest.approx(0.5)
    assert report.answered == 4
    assert report.unsupported == 2
    assert report.unsupported_claim_rate == pytest.approx(0.5)
    assert report.ifeval == pytest.approx(0.8)
    assert (report.checks_passed, report.checks_total) == (6, 7)


def test_a_perfect_run_reports_full_coverage_and_no_unsupported_claim() -> None:
    report = evaluate(SAMPLES, PERFECT)
    assert report.coverage == 1.0
    assert report.refusal_rate == pytest.approx(0.4)
    assert report.unknown_refusal_rate == 1.0
    assert report.unsupported_claim_rate == 0.0
    assert report.ifeval == 1.0


def test_the_gates_pass_a_healthy_report() -> None:
    result = check_gates(evaluate(SAMPLES, PERFECT), bpb=2.71, bpb_baseline=2.70)
    assert result.passed
    rendered = result.render()
    assert "| coverage |" in rendered
    assert "FAIL" not in rendered


def test_the_gates_fail_the_imperfect_report() -> None:
    result = check_gates(evaluate(SAMPLES, PREDICTIONS), bpb=2.71, bpb_baseline=2.70)
    assert not result.passed
    failed = {row.metric for row in result.rows if not row.passed}
    assert failed == {"unknown_refusal_rate", "unsupported_claim_rate", "ifeval"}
    assert "FAIL" in result.render()


def test_the_gate_policy_can_tighten_one_row() -> None:
    report = evaluate(SAMPLES, PERFECT)
    result = check_gates(
        report,
        bpb=2.71,
        bpb_baseline=2.70,
        policy=GatePolicy(min_coverage=1.01),
    )
    assert [row.metric for row in result.rows if not row.passed] == ["coverage"]


def test_a_worse_bpb_fails_the_delta_row() -> None:
    result = check_gates(evaluate(SAMPLES, PERFECT), bpb=2.80, bpb_baseline=2.70)
    assert not result.passed
    assert [row.metric for row in result.rows if not row.passed] == ["bpb_delta"]


def test_a_missing_bpb_cannot_pass_a_gate() -> None:
    report = evaluate(SAMPLES, PERFECT)
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(LoudError, match="not a positive finite number"):
            check_gates(report, bpb=bad, bpb_baseline=2.70)
        with pytest.raises(LoudError, match="not a positive finite number"):
            check_gates(report, bpb=2.71, bpb_baseline=bad)


def test_an_empty_set_measures_nothing() -> None:
    with pytest.raises(LoudError, match="eval set is empty"):
        evaluate((), ())


def test_predictions_must_arrive_one_per_sample() -> None:
    with pytest.raises(LoudError, match="2 samples but 1 predictions"):
        evaluate(SAMPLES[:2], PREDICTIONS[:1])


def test_abstention_needs_both_classes() -> None:
    with pytest.raises(LoudError, match="0 answerable and 2 unanswerable"):
        evaluate(SAMPLES[3:], PREDICTIONS[3:])
    with pytest.raises(LoudError, match="3 answerable and 0 unanswerable"):
        evaluate(SAMPLES[:3], PREDICTIONS[:3])


def test_a_refusal_with_a_citation_is_refused() -> None:
    with pytest.raises(ValueError, match="a refusal is exactly the refusal spelling"):
        Prediction(REFUSAL, (0,))
    with pytest.raises(ValueError, match="a refusal is exactly the refusal spelling"):
        Prediction(f" {REFUSAL}")


def test_a_negative_citation_index_is_refused() -> None:
    with pytest.raises(ValueError, match="citation indices must be >= 0"):
        Prediction("answer", (-1,))


def test_an_answerable_sample_needs_evidence() -> None:
    with pytest.raises(ValueError, match="needs non-empty evidence"):
        QASample("question", "answer")
    with pytest.raises(ValueError, match="needs non-empty evidence"):
        QASample("question", "answer", ("  ",))


def test_a_sample_needs_a_question_and_a_non_empty_answer() -> None:
    with pytest.raises(ValueError, match="needs a question"):
        QASample("  ", None)
    with pytest.raises(ValueError, match="is empty, use None"):
        QASample("question", "   ", ("evidence",))


def test_an_instruction_the_evaluator_cannot_check_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown instruction"):
        Instruction("must_rhyme")
    with pytest.raises(ValueError, match="max_words needs a positive value"):
        Instruction("max_words", 0)
    with pytest.raises(ValueError, match="must_cite takes no value"):
        Instruction("must_cite", 1)


def test_a_grounded_prediction_resolves_its_citation_to_the_evidence() -> None:
    prediction = Prediction.from_grounded(
        grounded("Canberra", ["Canberra is the capital of Australia."]),
        ("Canberra is the capital of Australia.",),
    )
    assert prediction == Prediction("Canberra", (0,))


def test_a_citation_that_matches_no_evidence_resolves_to_nothing() -> None:
    prediction = Prediction.from_grounded(
        grounded("Canberra", ["a passage that is not here"]),
        ("Canberra is the capital of Australia.",),
    )
    assert prediction.citations == ()
    assert prediction.text == "Canberra"


def test_a_grounded_refusal_is_the_refusal() -> None:
    prediction = Prediction.from_grounded(REFUSAL, ())
    assert prediction.refused
    assert prediction.citations == ()


def test_load_samples_reads_the_ifeval_shape(tmp_path: Path) -> None:
    path = write_jsonl(
        tmp_path / "samples.jsonl",
        [
            {
                "question": "What is 17 times 4?",
                "answer": "68",
                "evidence": ["17 times 4 equals 68."],
                "instructions": [{"kind": "must_cite"}, {"kind": "max_words", "value": 8}],
            },
            {"question": "Who won the 2029 prize?", "answer": None},
        ],
    )
    samples = load_samples(path)
    assert samples[0].answerable
    assert samples[0].instructions == (Instruction("must_cite"), Instruction("max_words", 8))
    assert not samples[1].answerable


def test_load_samples_refuses_a_bad_row(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="question must be a string"):
        load_samples(write_jsonl(tmp_path / "bad.jsonl", [{"question": 4}]))
    with pytest.raises(ValueError, match="instruction needs a string kind"):
        load_samples(
            write_jsonl(
                tmp_path / "bad-kind.jsonl",
                [{"question": "q", "answer": None, "instructions": [{"kind": 1}]}],
            )
        )
    with pytest.raises(ValueError, match="must be an array of strings"):
        load_samples(
            write_jsonl(tmp_path / "bad-evidence.jsonl", [{"question": "q", "evidence": 1}])
        )


def test_load_predictions_reads_grounded_and_plain_rows(tmp_path: Path) -> None:
    samples = load_samples(
        write_jsonl(
            tmp_path / "samples.jsonl",
            [
                {
                    "question": "What is 17 times 4?",
                    "answer": "68",
                    "evidence": ["17 times 4 equals 68."],
                },
                {"question": "Who won the 2029 prize?", "answer": None},
            ],
        )
    )
    path = write_jsonl(
        tmp_path / "predictions.jsonl",
        [
            {"grounded": grounded("68", ["17 times 4 equals 68."])},
            {"text": REFUSAL, "citations": []},
        ],
    )
    predictions = load_predictions(path, samples)
    assert predictions[0] == Prediction("68", (0,))
    assert predictions[1].refused


def test_load_predictions_refuses_a_count_mismatch(tmp_path: Path) -> None:
    samples = load_samples(
        write_jsonl(tmp_path / "samples.jsonl", [{"question": "q", "answer": None}])
    )
    path = write_jsonl(tmp_path / "predictions.jsonl", [{"text": "a"}, {"text": "b"}])
    with pytest.raises(ValueError, match="2 predictions for 1 samples"):
        load_predictions(path, samples)


def test_load_predictions_refuses_a_non_integer_citation(tmp_path: Path) -> None:
    samples = load_samples(
        write_jsonl(tmp_path / "samples.jsonl", [{"question": "q", "answer": None}])
    )
    path = write_jsonl(tmp_path / "predictions.jsonl", [{"text": "a", "citations": ["0"]}])
    with pytest.raises(ValueError, match="citations must be an array of integers"):
        load_predictions(path, samples)


def test_the_report_helpers_are_defined_on_an_empty_denominator() -> None:
    report = AbstentionReport(
        samples=0,
        known=0,
        unknown=0,
        correct=0,
        wrong=0,
        abstained=0,
        unknown_refused=0,
        unknown_answered=0,
        unsupported=0,
        ifeval_passed=0,
        checks_passed=0,
        checks_total=0,
    )
    assert report.unsupported_claim_rate == 0.0
    with pytest.raises(LoudError, match="no instruction check ran"):
        _ = report.check_pass_rate


def test_an_item_without_instructions_is_not_an_ifeval_pass() -> None:
    """`all([])` is true; counting it would score a set with no instructions 1.0."""
    samples = (
        QASample("What is 17 times 4?", "68", ("17 times 4 equals 68.",)),
        QASample("Q?", None),
    )
    predictions = (Prediction("68", (0,)), Prediction(REFUSAL))
    report = evaluate(samples, predictions)
    assert (report.ifeval_passed, report.checks_total) == (0, 0)
    assert report.ifeval == 0.0
    with pytest.raises(LoudError, match="no instruction check ran"):
        _ = report.check_pass_rate


def test_a_zero_instruction_item_does_not_inflate_the_ifeval_rate() -> None:
    samples = (
        QASample(
            "What is 17 times 4?", "68", ("17 times 4 equals 68.",), (Instruction("must_cite"),)
        ),
        QASample("Who wrote it?", None),
    )
    predictions = (Prediction("68", (0,)), Prediction(REFUSAL))
    report = evaluate(samples, predictions)
    assert (report.ifeval_passed, report.checks_passed, report.checks_total) == (1, 1, 1)
    assert report.ifeval == pytest.approx(0.5)
    assert report.check_pass_rate == 1.0

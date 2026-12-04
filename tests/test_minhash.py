"""The near-duplicate index has to keep new documents and drop rewritten repeats."""

from __future__ import annotations

from dormouse_train.data.minhash import MinHashDeduper, signature


def test_identical_text_is_dropped() -> None:
    deduper = MinHashDeduper()
    text = "The quick brown fox jumps over the lazy dog. " * 40
    assert deduper.add(text)
    assert not deduper.add(text)
    assert deduper.rate == 0.5


def test_a_reworded_copy_is_dropped() -> None:
    deduper = MinHashDeduper()
    body = "Attention compresses the past into a fixed number of keys and values. " * 30
    assert deduper.add(body)
    copy = body.replace("fixed", "constant", 1) + " Read more on our site."
    assert not deduper.add(copy)


def test_unrelated_documents_both_stay() -> None:
    deduper = MinHashDeduper()
    assert deduper.add("A recipe for sourdough bread with a long fermentation. " * 25)
    assert deduper.add("The eigenvalues of a symmetric matrix are real. " * 25)
    assert deduper.kept == 2 and deduper.dropped == 0


def test_empty_text_keeps_a_slot_but_has_no_signature() -> None:
    assert signature("   ") == ()
    deduper = MinHashDeduper()
    assert deduper.add("")
    assert deduper.add("")
    assert deduper.dropped == 0

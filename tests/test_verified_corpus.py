"""Tests for the procedural task corpus: generators, verifiers, and anti-shortcut checks."""

from __future__ import annotations

import argparse
import random
import sys
from dataclasses import replace
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

from verified import KINDS, make_task, verify  # noqa: E402
from verified.audit import copy_report, overlap_report, shape_marginal  # noqa: E402
from verified.verify import VerificationError  # noqa: E402

TRAIN_ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = TRAIN_ROOT.parent / "app" / "data-prep-2h" / "tokenizer32k.json"
KIND_INDEX = {kind: index for index, kind in enumerate(KINDS)}
SPLIT_BIT = 1 << 62


def seed_of(kind: str, split: int, index: int) -> int:
    """The builder's seed layout, repeated here so the test does not import numpy."""
    return (split << 62) | (KIND_INDEX[kind] << 58) | index


def tasks(kind: str, split: int, count: int) -> list:
    return [make_task(kind, seed_of(kind, split, index)) for index in range(count)]


@pytest.mark.parametrize("kind", KINDS)
def test_generated_targets_verify(kind: str) -> None:
    for task in tasks(kind, 0, 300):
        verify(task)


@pytest.mark.parametrize("kind", KINDS)
def test_verifier_rejects_corruption(kind: str) -> None:
    rng = random.Random(0)
    for task in tasks(kind, 0, 40):
        lines = task.target.splitlines()
        corrupted = [
            task.target + "x",
            "\n".join(lines[:-1]),
            "\n".join([lines[0], *lines]),
            "\n".join(reversed(lines)),
        ]
        index = rng.randrange(len(lines))
        line = lines[index]
        changed = "".join(str((int(char) + 1) % 10) if char.isdigit() else char for char in line)
        corrupted.append("\n".join([*lines[:index], changed, *lines[index + 1 :]]))
        for target in corrupted:
            if target == task.target:
                continue
            with pytest.raises(VerificationError):
                verify(replace(task, target=target))


@pytest.mark.parametrize("kind", KINDS)
def test_target_is_not_a_copy_of_the_prompt(kind: str) -> None:
    report = copy_report(tasks(kind, 1, 500))
    assert report["docs"] == 500
    assert report["target_equals_prompt"] == 0
    assert report["target_is_substring_of_prompt"] == 0
    assert report["prompt_is_substring_of_target"] == 0
    assert report["target_equals_last_prompt_word"] == 0


@pytest.mark.parametrize("kind", KINDS)
def test_shape_marginal_memorizer_cannot_answer_heldout(kind: str) -> None:
    """A model that learns one answer per prompt shape must fail on unseen values."""
    train = tasks(kind, 0, 3_000)
    heldout = tasks(kind, 1, 600)
    report = shape_marginal({kind: train}, {kind: heldout})
    assert report["heldout_docs"] == 600
    assert report["bucket_coverage"] > 0.9
    assert report["exact"] == 0, report


def test_binary_verdict_is_not_enough() -> None:
    """Palindrome/balanced verdicts are near 50/50, so the trace is what carries the task."""
    counts = {"palindrome": [0, 0], "balanced": [0, 0]}
    for task in tasks("strings", 1, 2_000):
        if task.subtask in counts:
            verdict = task.target.splitlines()[-1] == "out: true"
            counts[task.subtask][int(verdict)] += 1
    for subtask, (false, true) in counts.items():
        assert false and true, (subtask, false, true)
        assert 0.4 < true / (false + true) < 0.6, (subtask, false, true)


def test_seed_split_is_disjoint() -> None:
    train = [seed_of(kind, 0, index) for kind in KINDS for index in range(5)]
    held = [seed_of(kind, 1, index) for kind in KINDS for index in range(5)]
    assert max(train) < SPLIT_BIT
    assert min(held) >= SPLIT_BIT
    assert not set(train) & set(held)


def test_overlap_report_is_bounded() -> None:
    same = overlap_report({"a": ["abcdefgh"]}, {"a": ["abcdefgh"]}, sizes=(4,))
    assert same["character_ngrams"]["4"]["heldout_fraction_present_in_train"] == 1.0
    different = overlap_report({"a": ["abcdefgh"]}, {"a": ["zzzzzzzz"]}, sizes=(4,))
    assert different["character_ngrams"]["4"]["intersection"] == 0


def test_small_build_hits_its_budget(tmp_path: Path) -> None:
    pytest.importorskip("tokenizers")
    if not TOKENIZER.exists():
        pytest.skip(f"tokenizer is not checked out at {TOKENIZER}")
    from verified.build import build

    args = argparse.Namespace(
        out=tmp_path,
        tokenizer=TOKENIZER,
        tokens=20_000,
        heldout_tokens=2_000,
        audit_sample=200,
        overlap_sample=50,
    )
    manifest = build(args)
    assert manifest["tokens"] >= 20_000
    assert (tmp_path / "train.bin").stat().st_size == 2 * manifest["tokens"]
    assert manifest["bytes_per_token"] > 1.0
    assert manifest["tokenizer_sha"]
    assert sum(source["tokens"] for source in manifest["sources"]) == manifest["tokens"]
    for source in manifest["sources"]:
        assert source["realized_share"] == pytest.approx(0.25, abs=0.03)
    assert manifest["novelty"]["heldout_prompt_hits_in_train"] == 0
    assert manifest["heldout"]["tokens"] >= 2_000
    assert (tmp_path / "heldout.bin").stat().st_size == 2 * manifest["heldout"]["tokens"]
    for kind in KINDS:
        assert manifest["anti_shortcut"]["shape_marginal"]["per_kind"][kind]["exact"] == 0

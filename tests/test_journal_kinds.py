"""Every journal event a source file writes must be in `Journal.KINDS`.

Three names were written before they were registered (`stop`, `gate`, `gate_base`), and
each one raised inside the run before step 0. Scanning the source for literal
`.write("<kind>"` calls turns that class of bug into a test instead of a crash.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import dormouse_core
import pytest
from dormouse_core.errors import LoudError
from dormouse_core.journal import KINDS, Journal

ROOT = Path(__file__).resolve().parents[1]


def _sources() -> list[Path]:
    """The training package plus the installed `dormouse_core` package."""
    core = Path(dormouse_core.__file__).resolve().parent
    return [*list((ROOT / "src").rglob("*.py")), *list(core.rglob("*.py"))]


def _literal_write_kinds(paths: list[Path]) -> set[str]:
    """The first argument of every journal `.write("...")` call.

    Only a receiver whose source text names a journal counts: `out.write("refusals")`
    is a text file, not an event, and including it made this scan red on a valid file.
    """
    found: set[str] = set()
    for path in paths:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr != "write" or not node.args:
                continue
            receiver = ast.get_source_segment(source, node.func.value) or ""
            if "journal" not in receiver.lower():
                continue
            first = node.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                found.add(first.value)
    return found


def test_every_literal_journal_write_is_a_known_kind() -> None:
    found = _literal_write_kinds(_sources())
    assert found, "the scan found no literal write at all; the test is blind"
    unknown = found - KINDS
    assert not unknown, f"journal kinds written but not in KINDS: {sorted(unknown)}"


def test_journal_write_accepts_every_declared_kind(tmp_path: Path) -> None:
    """`Journal.write`'s runtime check must accept everything `KINDS` declares."""
    journal = Journal.open(tmp_path / "run.jsonl")
    for kind in sorted(KINDS):
        record = journal.write(kind)
        assert record["kind"] == kind
    written = [
        json.loads(line)["kind"]
        for line in (tmp_path / "run.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert written == sorted(KINDS)


def test_every_emitted_journal_kind_is_accepted_at_runtime(tmp_path: Path) -> None:
    """The emitters are the ground truth, not `KINDS`: a kind dropped from `KINDS`
    still ships from `trainer.py`, and the source scan alone would not execute the
    write that raises inside the run."""
    emitted = _literal_write_kinds(_sources())
    assert emitted, "the scan found no emitter; the runtime check would be empty"
    journal = Journal.open(tmp_path / "run.jsonl")
    for kind in sorted(emitted):
        assert journal.write(kind)["kind"] == kind


def test_journal_write_refuses_an_unknown_kind(tmp_path: Path) -> None:
    """An unregistered event must fail at the write, not be appended and unread."""
    journal = Journal.open(tmp_path / "run.jsonl")
    with pytest.raises(LoudError, match="unknown journal event"):
        journal.write("not_a_registered_kind")
    assert not (tmp_path / "run.jsonl").exists(), "the refused event reached the file"

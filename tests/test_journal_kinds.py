"""Every journal event a source file writes must be in `Journal.KINDS`.

Three names were written before they were registered (`stop`, `gate`, `gate_base`), and
each one raised inside the run before step 0. Scanning the source for literal
`.write("<kind>"` calls turns that class of bug into a test instead of a crash.
"""

from __future__ import annotations

import ast
from pathlib import Path

import dormouse_core
from dormouse_core.journal import KINDS

ROOT = Path(__file__).resolve().parents[1]


def _sources() -> list[Path]:
    """The training package plus the installed `dormouse_core` package."""
    core = Path(dormouse_core.__file__).resolve().parent
    return [*list((ROOT / "src").rglob("*.py")), *list(core.rglob("*.py"))]


def _literal_write_kinds(paths: list[Path]) -> set[str]:
    """The first argument of every `.write("...")` call, which is how a journal writes."""
    found: set[str] = set()
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr != "write" or not node.args:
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

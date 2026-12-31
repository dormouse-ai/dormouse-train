"""Fail on host-sync and raw-pointer calls in the training path.

`.item()` copies one element to the host and drains the accelerator queue; called
inside a step it serializes every layer. `data_ptr` reaches through the tensor
abstraction to raw memory and breaks under `torch.compile` or a device move. Both
are legitimate in tests and tools, which this script does not scan.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_ROOT = REPO / "src" / "dormouse_train"

#: "path/to/file.py:line" -> why the sync point is legitimate. Add one entry per
#: line with a reason; there is deliberately no blanket skip.
ALLOWED: dict[str, str] = {
    # The fused AdamW8Bit kernel addresses each parameter's own allocations
    # through a host-built pointer table; these reads are host-side metadata
    # (no device sync) and never run inside a captured region.
    "src/dormouse_train/optim/eightbit_triton.py:269": "weight pointer for the fused launch table",
    "src/dormouse_train/optim/eightbit_triton.py:270": "grad pointer for the fused launch table",
    "src/dormouse_train/optim/eightbit_triton.py:271": "m codes pointer for the fused launch table",
    "src/dormouse_train/optim/eightbit_triton.py:272": "v codes pointer for the fused launch table",
    "src/dormouse_train/optim/eightbit_triton.py:273": "m scale pointer for the fused launch table",
    "src/dormouse_train/optim/eightbit_triton.py:274": "v scale pointer for the fused launch table",
}


def offenses(source: str, filename: str) -> list[tuple[int, str]]:
    """Return `(line, banned)` for every `.item()` call and `data_ptr` access."""
    tree = ast.parse(source, filename=filename)
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "item"
        ):
            found.append((node.lineno, ".item()"))
        if isinstance(node, ast.Attribute) and node.attr == "data_ptr":
            found.append((node.lineno, "data_ptr"))
    return sorted(set(found))


def label(path: Path, line: int) -> str:
    """Repo-relative `file:line` when possible, absolute otherwise (scratch trees)."""
    try:
        return f"{path.resolve().relative_to(REPO)}:{line}"
    except ValueError:
        return f"{path}:{line}"


def main(argv: list[str]) -> int:
    """Scan one tree and return 0 when clean, 1 on offenses, 2 on a bad root."""
    root = Path(argv[0]) if argv else DEFAULT_ROOT
    if not root.is_dir():
        print(f"anti-slop: {root} is not a directory", file=sys.stderr)
        return 2
    files = sorted(root.rglob("*.py"))
    violations = 0
    for path in files:
        for line, what in offenses(path.read_text(), str(path)):
            key = label(path, line)
            if key in ALLOWED:
                continue
            print(f"{key}: {what}")
            violations += 1
    print(f"anti-slop: {len(files)} files, {violations} violations")
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

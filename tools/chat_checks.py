"""Judge a reply's Python without a model: does it parse, and does the function sort?

`parses` is `ast.parse` on the largest fenced block (or the whole reply when the prompt
asked for code). `sorts` runs the reply's own functions in an isolated subprocess on
`[3, 1, 2]`; a function that returns `[1, 2, 3]` or sorts its argument in place passes.
The subprocess has a timeout, `-I` isolation and a fresh temporary cwd: model output is
not trusted, and "parses but does not sort" is not an answer.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import tempfile

FENCE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)

_RUNNER = """
import sys, types
src = sys.stdin.read()
ns = {}
try:
    exec(compile(src, "<reply>", "exec"), ns)
except BaseException:
    print(0)
    raise SystemExit

def ok(fn):
    try:
        data = [3, 1, 2]
        out = fn(list(data))
        if isinstance(out, list) and list(out) == [1, 2, 3]:
            return True
        return data == [1, 2, 3]
    except BaseException:
        return False

for name, value in list(ns.items()):
    if isinstance(value, types.FunctionType) and not name.startswith("_"):
        if ok(value):
            print(1)
            raise SystemExit
print(0)
"""


def extract_code(text: str) -> str | None:
    """The largest fenced code block, or None when the reply has no fence."""
    blocks = FENCE.findall(text)
    return max(blocks, key=len).strip() if blocks else None


def parses(code: str | None) -> bool:
    """True when `code` is Python `ast.parse` accepts and is more than a bare word.

    `ast.parse("н")` succeeds: a Cyrillic identifier is a valid expression, so a junk
    single word would score as code. A module whose every top-level statement is a bare
    name or constant is not a snippet; a call, assignment or definition is.
    """
    if code is None or not code.strip():
        return False
    try:
        module = ast.parse(code)
    except (SyntaxError, ValueError):
        return False
    for node in module.body:
        if not isinstance(node, ast.Expr) or not isinstance(node.value, (ast.Name, ast.Constant)):
            return True
    return False


def sorts(code: str | None, timeout: float = 5.0) -> bool:
    """True when a function defined by `code` turns `[3, 1, 2]` into `[1, 2, 3]`."""
    if not parses(code):
        return False
    with tempfile.TemporaryDirectory() as cwd:
        try:
            done = subprocess.run(
                [sys.executable, "-I", "-c", _RUNNER],
                input=code,
                text=True,
                capture_output=True,
                timeout=timeout,
                cwd=cwd,
            )
        except (subprocess.TimeoutExpired, OSError):
            return False
    return done.stdout.strip() == "1"


__all__ = ["extract_code", "parses", "sorts"]

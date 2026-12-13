"""Build the agentic task corpus: 288 small terminal tasks, each with an exact checker.

Every task is a JSON row:

    {"id", "family", "split", "prompt", "files": {path: text}, "checker": shell script,
     "timeout"}

`files` seeds a fresh workspace. `checker` runs with that workspace as its working
directory and must exit 0 only for the exact requested result: byte comparison, JSON
structure equality, an unmodified test file plus passing assertions, or process output.
No LLM judge exists anywhere in this file.

The held-out split is 50 tasks, assigned after a seeded shuffle. Trajectories from those
tasks never enter the SFT bin.

    python tools/agentic/tasks.py --validate
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import random
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

__all__ = ["build", "validate"]

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data-agentic" / "tasks"
COUNT = 26
RENAME_COUNT = 66
TASKS_TOTAL = 288


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def _check_bytes(path: str, expected: bytes) -> str:
    """A checker that compares the file at `path` to `expected` byte for byte."""
    return (
        "python3 - <<'PY'\n"
        "import base64, pathlib, sys\n"
        f"want = base64.b64decode({_b64(expected)!r})\n"
        f"p = pathlib.Path({path!r})\n"
        "sys.exit(0 if p.is_file() and p.read_bytes() == want else 1)\n"
        "PY"
    )


def _check_script(script: str) -> str:
    return "python3 - <<'PY'\n" + script + "\nPY"


# ---------------------------------------------------------------- family: create


CREATE = [
    "hello world",
    "line one\nline two",
    "quote: \"hi\" and 'bye'",
    "unicode: café — naïve",
    '{"a": 1, "b": [2, 3]}',
    "  two leading spaces",
    "tab\tseparated\tvalues",
    "# heading\n\nbody text",
    "def f(x):\n    return x * 2\n",
    "alpha,beta,gamma",
    "price=$19.99; qty=3",
    "a\\backslash",
    "trailing spaces   ",
    "line1\r\nline2",
    "<tag>value</tag>",
    "yes",
    "1234567890",
    "no trailing newline",
    "one\n\nthree",
    "emoji: ✓",
    "semi;colon:colon",
    "brace {nested {x}}",
    "sample text 42",
    "@mention #tag",
    "mixed CASE and lower",
    "end",
]


def create_tasks() -> list[dict]:
    tasks = []
    for i, text in enumerate(CREATE[:COUNT], start=1):
        path = f"out/f{i:02d}.txt"
        prompt = (
            f"Create the file {path} in the current directory. It must contain exactly the "
            "bytes of this JSON string once its escapes are decoded, and nothing else. Do not "
            "add a trailing newline:\n" + json.dumps(text)
        )
        tasks.append(
            {
                "id": f"create-{i:03d}",
                "family": "create",
                "prompt": prompt,
                "files": {},
                "checker": _check_bytes(path, text.encode()),
            }
        )
    return tasks


# -------------------------------------------------------------- family: fix_test


BUGS = [
    ("x + y", "x - y", [(2, 3), (10, -4), (0, 5)]),
    ("x * y", "x + y", [(3, 4), (5, 2), (-2, 7)]),
    ("x % y", "x // y", [(17, 5), (9, 2), (20, 6)]),
    ("max(x, y)", "min(x, y)", [(2, 9), (-1, -5), (7, 7)]),
    ("abs(x - y)", "abs(x + y)", [(3, 4), (-2, 5), (0, 1)]),
    ("x ** 2", "x * 2", [(3, 1), (5, 1), (-4, 1)]),
    ("x // y", "x / y", [(17, 5), (9, 2), (20, 6)]),
    ("(x + y) / 2", "x + y / 2", [(2, 4), (10, 6), (1, 1)]),
    ("x if x > y else y", "x if x < y else y", [(3, 4), (9, 2), (5, 5)]),
    ("len(str(x))", "len(str(y))", [(123, 9), (5, 1000), (0, 77)]),
    ("x % 10", "x // 10", [(123, 1), (47, 1), (9, 1)]),
    ("int(str(x)[::-1])", "int(str(x))", [(123, 1), (40, 1), (7, 1)]),
    ("sum(range(x + 1))", "sum(range(x))", [(5, 1), (10, 1), (1, 1)]),
    ("x * (x + 1) // 2", "x * (x - 1) // 2", [(6, 1), (9, 1), (2, 1)]),
    ("y in range(x)", "x in range(y)", [(5, 3), (10, 9), (4, 8)]),
    ("round(x / y, 2)", "round(x / y, 1)", [(7, 3), (5, 6), (10, 4)]),
    ("sorted([x, y])[0]", "sorted([x, y])[-1]", [(3, 8), (-2, 4), (9, 1)]),
    ("str(x).zfill(3)", "str(x)", [(7, 1), (42, 1), (123, 1)]),
    ("max(0, x - y)", "max(0, y - x)", [(9, 4), (2, 8), (5, 5)]),
    ("x <= y", "x < y", [(5, 5), (7, 7), (9, 2), (3, 7)]),
    (
        "[i for i in range(x) if i % 2 == 0]",
        "[i for i in range(x) if i % 2 == 1]",
        [(6, 1), (9, 1), (2, 1)],
    ),
    ('"".join(sorted(str(x)))', '"".join(sorted(str(y)))', [(314, 271), (907, 123), (42, 24)]),
    ("(x * y) % 7", "(x + y) % 7", [(2, 3), (4, 5), (2, 9)]),
    ("x ^ y", "x | y", [(6, 5), (12, 10), (1, 3)]),
    ("x & y", "x | y", [(6, 5), (12, 10), (1, 3)]),
    ("(x << 1) + y", "x + (y << 1)", [(3, 4), (5, 2), (0, 7)]),
]


_BUG_GLOBALS = {
    "__builtins__": {},
    "abs": abs,
    "int": int,
    "len": len,
    "max": max,
    "min": min,
    "range": range,
    "round": round,
    "sorted": sorted,
    "str": str,
    "sum": sum,
}


def fix_tasks() -> list[dict]:
    tasks = []
    for i, (correct, buggy, pairs) in enumerate(BUGS, start=1):
        chosen = []
        for x, y in pairs:
            try:
                good = eval(correct, {**_BUG_GLOBALS, "x": x, "y": y})
            except Exception:
                good = None
            try:
                bad = eval(buggy, {**_BUG_GLOBALS, "x": x, "y": y})
            except Exception:
                bad = "error"
            if good != bad:
                chosen.append((x, y, good))
        if len(chosen) < 2:
            raise SystemExit(f"bug {i} is not observable")
        calc = f"def solve(x, y):\n    return {buggy}\n"
        verify = (
            "from calc import solve\n\n"
            + "\n".join(f"assert solve({x}, {y}) == {good!r}" for x, y, good in chosen[:3])
            + '\nprint("ok")\n'
        )
        digest = hashlib.sha256(verify.encode()).hexdigest()
        prompt = (
            "The file verify.py in the current directory fails. Fix calc.py so that "
            "`python3 verify.py` prints ok and exits 0. Do not modify verify.py; the checker "
            "compares its hash. Keep the function name and signature."
        )
        checker = (
            f"python3 verify.py && python3 - <<'PY'\n"
            "import hashlib, pathlib, sys\n"
            f"digest = hashlib.sha256(pathlib.Path('verify.py').read_bytes()).hexdigest()\n"
            f"sys.exit(0 if digest == {digest!r} else 1)\n"
            "PY"
        )
        tasks.append(
            {
                "id": f"fix-{i:03d}",
                "family": "fix_test",
                "prompt": prompt,
                "files": {"calc.py": calc, "verify.py": verify},
                "checker": checker,
            }
        )
    return tasks


# ------------------------------------------------------------------- family: csv


def csv_tasks() -> list[dict]:
    rng = random.Random(41)
    tasks = []
    for i in range(1, COUNT + 1):
        rows = []
        qty_total = 0
        value_total = 0.0
        for j in range(4 + i % 9):
            qty = rng.randint(1, 9)
            price = round(rng.uniform(1.0, 99.0), 2)
            qty_total += qty
            value_total += qty * price
            rows.append(f"item{j},{qty},{price:.2f},cat{j % 3}")
        body = "name,qty,price,category\n" + "\n".join(rows) + "\n"
        expected = (f"rows: {len(rows)}\nqty: {qty_total}\nvalue: {value_total:.2f}\n").encode()
        prompt = (
            "The file data.csv in the current directory has columns name,qty,price,category. "
            "Create summary.txt with exactly these three lines and nothing else: the number of "
            "data rows (not counting the header) as `rows: N`, the sum of qty as `qty: N`, and "
            "the sum of qty*price formatted with two decimals as `value: X.XX`. Each line ends "
            "with a newline."
        )
        tasks.append(
            {
                "id": f"csv-{i:03d}",
                "family": "csv",
                "prompt": prompt,
                "files": {"data.csv": body},
                "checker": _check_bytes("summary.txt", expected),
            }
        )
    return tasks


# ----------------------------------------------------------------- family: regex


PATTERNS = [
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
    r"\b\d{4}-\d{2}-\d{2}\b",
    r"#[0-9A-Fa-f]{6}\b",
    r"#[A-Za-z][A-Za-z0-9_]*",
    r"\b\d+\b",
    r"\b\d+\.\d+\b",
    r"\b[A-Za-z]{6,}\b",
    r"\b[A-Z]{2,}\b",
    r'"[^"\n]*"',
    r"https?://[^\s]+",
    r"\+1-\d{3}-\d{3}-\d{4}",
    r"\b\d{2}:\d{2}\b",
    r"\bv\d+\.\d+\.\d+\b",
    r"</?[a-z]+>",
    r"\[[^\]]+\]\([^)]+\)",
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    r"\b[a-z]+_[a-z_]+\b",
    r"\b[A-Z][a-z]+[A-Z][A-Za-z]*\b",
    r"(?<!\d)-\d+\b",
    r"\b\d+%",
    r"\b\w+\.(?:py|js|ts)\b",
    r"@[A-Za-z0-9_]+",
    r"\$\d+\.\d{2}",
    r"\b0x[0-9A-Fa-f]+\b",
    r"\b[A-Fa-f0-9]{8}\b",
]

WORDS = [
    "alpha",
    "beta",
    "gamma",
    "delta",
    "epsilon",
    "zeta",
    "theta",
    "kappa",
    "lambda",
    "omicron",
    "sigma",
    "tau",
    "upsilon",
    "hello",
    "world",
    "sample",
    "token",
    "parser",
    "server",
    "client",
    "model",
    "data",
    "value",
    "number",
    "string",
    "agent",
]

# Extra symbols for the rename family only: appending to WORDS would change the sort
# family's generated values, and existing task ids must keep their content.
MORE_WORDS = [
    "buffer",
    "channel",
    "column",
    "command",
    "config",
    "cursor",
    "dialog",
    "engine",
    "field",
    "filter",
    "folder",
    "handle",
    "header",
    "index",
    "input",
    "kernel",
    "label",
    "layer",
    "matrix",
    "memory",
    "method",
    "module",
    "object",
    "output",
    "packet",
    "pointer",
    "record",
    "request",
    "result",
    "row",
    "schema",
    "session",
    "socket",
    "source",
    "stream",
    "symbol",
    "table",
    "target",
    "thread",
    "ticket",
    "vector",
    "window",
    "worker",
]
RENAME_WORDS = WORDS + MORE_WORDS


def _hidden(rng: random.Random, pattern: str, hits: list[str]) -> str:
    noise = ["plain", "text", "----", "foo", "bar", "123", "ok", "no match here"]
    pieces = []
    for hit in hits:
        pieces.append(hit)
        pieces.append(rng.choice(noise))
    return " ".join(pieces)


def regex_tasks() -> list[dict]:
    rng = random.Random(52)
    tasks = []
    pool = {
        0: [f"user{i}@example.com" for i in range(1, 6)] + ["bad@@x", "no.at.sign"],
        1: ["192.168.1.1", "10.0.0.7", "255.255.255.0", "999.1.2.3x"],
        2: ["2026-12-08", "1999-01-31", "2024-13-40", "2026-1-2"],
        3: ["#ff0000", "#00FFaa", "#12345", "#GGGGGG"],
        4: ["#tag", "#alpha_1", "#9bad", "#ok"],
        5: ["42", "-7", "3.14", "abc12"],
        6: ["3.14", "0.5", "42", "1.2.3"],
        7: ["elephant", "python", "tiny", "agents"],
        8: ["NASA", "OK", "API", "Camel"],
        9: ['"one"', '"two words"', "'single'", "unquoted"],
        10: ["https://example.com/a", "http://x.test", "ftp://nope", "https//bad"],
        11: ["+1-555-123-4567", "+1-555-12-4567", "+44-555-123-4567"],
        12: ["09:30", "23:59", "9:30", "99:99"],
        13: ["v1.2.3", "v10.0.11", "1.2.3", "v1.2"],
        14: ["<div>", "</span>", "<BR>", "<>"],
        15: ["[docs](https://x.test)", "[a](b)", "[no link]", "(x)[y]"],
        16: [
            "123e4567-e89b-12d3-a456-426614174000",
            "123e4567-e89b-12d3-a456",
            "00000000-0000-0000-0000-000000000000",
        ],
        17: ["snake_case", "user_id", "camelCase", "alreadyCamel"],
        18: ["CamelCase", "HTTPServer", "lowercase", "XMLHttp"],
        19: ["-42", "7", "3-4", "x-9"],
        20: ["45%", "100%", "5 %", "x%"],
        21: ["main.py", "app.js", "style.css", "readme.md"],
        22: ["@alice", "@bob_2", "alice@x.com", "@"],
        23: ["$19.99", "$5.00", "$19.9", "$1,000.00"],
        24: ["0xDEADBEEF", "0x1a2b", "0xZZ", "DEADBEEF"],
        25: ["deadbeef", "DEADBEEF", "cafebabe", "xyz"],
    }
    for i, (pattern, hits) in enumerate(
        zip(PATTERNS, [pool[k] for k in range(26)], strict=True), 1
    ):
        text = _hidden(rng, pattern, hits)
        expected_matches = re.findall(pattern, text)
        expected = "".join(match + "\n" for match in expected_matches)
        prompt = (
            "Create extract.py in the current directory. It must read all of stdin as text, "
            f"apply `re.findall(r'''{pattern}''', text)`, and print each match followed by a "
            "newline, in order. Print nothing else. The checker feeds hidden input and "
            "compares stdout exactly."
        )
        checker = (
            "python3 - <<'PY'\n"
            "import base64, subprocess, sys\n"
            f"hidden = base64.b64decode({_b64(text.encode())!r})\n"
            f"want = base64.b64decode({_b64(expected.encode())!r})\n"
            "r = subprocess.run([sys.executable, 'extract.py'], input=hidden, "
            "capture_output=True)\n"
            "sys.exit(0 if r.returncode == 0 and r.stdout == want else 1)\n"
            "PY"
        )
        tasks.append(
            {
                "id": f"regex-{i:03d}",
                "family": "regex",
                "prompt": prompt,
                "files": {},
                "checker": checker,
            }
        )
    return tasks


# ------------------------------------------------------------------ family: sort


def sort_tasks() -> list[dict]:
    rng = random.Random(63)
    modes = ["asc", "desc", "unique", "abs", "words", "length"]
    tasks = []
    for i in range(1, COUNT + 1):
        mode = modes[i % len(modes)]
        if mode in {"words", "length"}:
            values = [rng.choice(WORDS) + str(rng.randint(0, 5)) for _ in range(12 + i % 5)]
        else:
            values = [rng.randint(-40, 60) for _ in range(12 + i % 5)]
        if mode == "asc":
            ordered = sorted(values)
            rule = "ascending numeric order"
        elif mode == "desc":
            ordered = sorted(values, reverse=True)
            rule = "descending numeric order"
        elif mode == "unique":
            ordered = sorted(set(values))
            rule = "ascending numeric order with duplicates removed"
        elif mode == "abs":
            ordered = sorted(values, key=abs)
            rule = "ascending absolute value, keeping duplicates"
        elif mode == "words":
            ordered = sorted(values)
            rule = "ascending lexicographic order"
        else:
            ordered = sorted(values, key=lambda w: (len(w), w))
            rule = "ascending length, then lexicographic order for equal lengths"
        body = "\n".join(str(v) for v in values) + "\n"
        expected = ("\n".join(str(v) for v in ordered) + "\n").encode()
        prompt = (
            "The file numbers.txt in the current directory has one value per line. Create "
            f"sorted.txt with the same values in {rule}, one value per line, and a newline "
            "after every line. Do not print anything else."
        )
        tasks.append(
            {
                "id": f"sort-{i:03d}",
                "family": "sort",
                "prompt": prompt,
                "files": {"numbers.txt": body},
                "checker": _check_bytes("sorted.txt", expected),
            }
        )
    return tasks


# ---------------------------------------------------------------- family: rename


def rename_tasks() -> list[dict]:
    olds = [f"old_{w}" for w in RENAME_WORDS[:RENAME_COUNT]]
    news = [f"new_{w}" for w in RENAME_WORDS[:RENAME_COUNT]]
    tasks = []
    for i, (old, new) in enumerate(zip(olds, news, strict=True), start=1):
        core = f"def {old}(a, b):\n    return a * b + 1\n"
        util = (
            f"from .core import {old}\n\n\ndef run(a, b):\n    return {old}(a, b) + {old}(b, a)\n"
        )
        init = f'from .core import {old}\nfrom .util import run\n\n__all__ = ["{old}", "run"]\n'
        check = (
            f"from pkg import {old}, run\n\n"
            f"assert {old}(2, 3) == 7\n"
            f"assert {old}(4, 5) == 21\n"
            f"assert run(2, 3) == 14\n"
            'print("ok")\n'
        )
        #: `check.py` imports the old name and asserts on it: a rename confined to `pkg/`
        #: cannot pass, so the prompt is unfair unless it names `check.py`. 66 of 66 rename
        #: tasks had this shape and 1% resolved. The oracle already renames both.
        prompt = (
            f"The package pkg/ in the current directory uses the symbol {old}. Rename it to "
            f"{new} in every file under pkg/ and in check.py (its import, its asserts, its "
            "calls), so no occurrence of the old name remains anywhere. check.py must "
            "still pass afterwards. Run `python3 check.py` to verify."
        )
        checker = (
            "python3 check.py && python3 - <<'PY'\n"
            "import pathlib, re, sys\n"
            f"bad = re.compile({('\\b' + old + '\\b')!r})\n"
            "for path in pathlib.Path('pkg').glob('*.py'):\n"
            "    if bad.search(path.read_text()):\n"
            "        sys.exit(1)\n"
            "sys.exit(0)\n"
            "PY"
        )
        tasks.append(
            {
                "id": f"rename-{i:03d}",
                "family": "rename",
                "prompt": prompt,
                "files": {
                    "pkg/__init__.py": init,
                    "pkg/core.py": core,
                    "pkg/util.py": util,
                    "check.py": check,
                },
                "checker": checker,
            }
        )
    return tasks


# ------------------------------------------------------------------ family: json


def json_tasks() -> list[dict]:
    tasks = []
    for i in range(1, COUNT + 1):
        base = {
            "server": {"host": "127.0.0.1", "port": 8000 + i, "tls": False},
            "limits": {"max_conn": 10 + i, "timeout": 30},
            "features": ["alpha", "beta"],
            "name": f"node{i}",
        }
        expected = json.loads(json.dumps(base))
        op = i % 10
        if op == 0:
            expected["server"]["port"] = 9090
            action = "set server.port to the number 9090"
        elif op == 1:
            expected["server"]["tls"] = True
            action = "set server.tls to the boolean true"
        elif op == 2:
            expected["limits"]["timeout"] = 99
            action = "set limits.timeout to the number 99"
        elif op == 3:
            del expected["limits"]["max_conn"]
            action = "remove the key limits.max_conn"
        elif op == 4:
            expected["features"].append("gamma")
            action = "append the string gamma to features"
        elif op == 5:
            expected["server"]["host"] = "0.0.0.0"
            action = "set server.host to the string 0.0.0.0"
        elif op == 6:
            expected["features"] = ["beta", "alpha"]
            action = "reverse the list features"
        elif op == 7:
            expected["limits"]["burst"] = 5
            action = "add limits.burst with the number 5"
        elif op == 8:
            expected["name"] = f"renamed{i}"
            action = f"set name to the string renamed{i}"
        else:
            expected["server"]["port"] = expected["server"]["port"] + 1
            action = "increment server.port by 1"
        prompt = (
            f"Edit config.json in the current directory: {action}. Keep every other value "
            "unchanged and keep the file valid JSON."
        )
        expected_text = json.dumps(expected, sort_keys=True)
        checker = (
            "python3 - <<'PY'\n"
            "import json, pathlib, sys\n"
            f"want = json.loads({expected_text!r})\n"
            "try:\n"
            "    got = json.loads(pathlib.Path('config.json').read_text())\n"
            "except Exception:\n"
            "    sys.exit(1)\n"
            "sys.exit(0 if got == want else 1)\n"
            "PY"
        )
        tasks.append(
            {
                "id": f"json-{i:03d}",
                "family": "json",
                "prompt": prompt,
                "files": {"config.json": json.dumps(base, indent=2) + "\n"},
                "checker": checker,
            }
        )
    return tasks


# ----------------------------------------------------------------- family: shell


def shell_tasks() -> list[dict]:
    rng = random.Random(85)
    paths = ["/index", "/api/users", "/api/orders", "/login", "/static/app.js", "/health"]
    methods = ["GET", "POST", "GET", "GET", "PUT", "DELETE"]
    tasks = []
    for i in range(1, COUNT + 1):
        ips = [f"10.0.0.{rng.randint(1, 40)}" for _ in range(6 + i % 4)]
        lines = []
        counts: dict[str, int] = {}
        errors = 0
        for _ in range(20 + i % 15):
            ip = rng.choice(ips)
            method = rng.choice(methods)
            path = rng.choice(paths)
            status = rng.choice([200, 200, 200, 201, 301, 404, 500])
            size = rng.randint(100, 9000)
            lines.append(f"{ip} {method} {path} {status} {size}")
            counts[path] = counts.get(path, 0) + 1
            errors += int(status >= 400)
        top = min(counts, key=lambda p: (-counts[p], p))
        expected = (
            f"requests: {len(lines)}\nerrors: {errors}\nunique: {len(set(ips))}\ntop: {top}\n"
        ).encode()
        prompt = (
            "The file access.log in the current directory has lines `IP METHOD PATH STATUS "
            "BYTES`. Create report.txt with exactly four lines: `requests: N` (number of log "
            "lines), `errors: N` (lines whose STATUS is 400 or greater), `unique: N` (number "
            "of distinct IPs), and `top: PATH` (the path with the most requests; break ties "
            "by the lexicographically smallest path). Every line ends with a newline. Nothing "
            "else."
        )
        tasks.append(
            {
                "id": f"shell-{i:03d}",
                "family": "shell",
                "prompt": prompt,
                "files": {"access.log": "\n".join(lines) + "\n"},
                "checker": _check_bytes("report.txt", expected),
            }
        )
    tasks.extend(_shell_extra_tasks())
    return tasks


def _shell_extra_tasks() -> list[dict]:
    """40 more shell tasks across pipelines, sed, find, csv, json, hashes and links.

    Each one keeps the same exact-checker contract as the access.log family: the task
    seeds inputs, asks for one output file, and a byte comparison is the verdict. That
    also keeps `oracle.py` able to reconstruct the intended result from the checker.
    """
    rng = random.Random(86)
    extras: list[dict] = []

    def add(prompt: str, files: dict[str, str], expected: str, path: str = "report.txt") -> None:
        extras.append(
            {
                "id": f"shell-{len(extras) + 27:03d}",
                "family": "shell",
                "prompt": prompt,
                "files": files,
                "checker": _check_bytes(path, expected.encode()),
            }
        )

    # 027-031: access.log aggregations.
    for variant in range(5):
        ips = [f"10.1.{variant}.{rng.randint(1, 30)}" for _ in range(8)]
        lines = []
        for _ in range(30 + variant):
            lines.append(
                f"{rng.choice(ips)} {rng.choice(['GET', 'POST', 'PUT', 'DELETE'])} "
                f"{rng.choice(['/a', '/b', '/c', '/d'])} "
                f"{rng.choice([200, 200, 404, 500])} {rng.randint(100, 5000)}"
            )
        rows = [line.split() for line in lines]
        log = {"access.log": "\n".join(lines) + "\n"}
        if variant == 0:
            counts: dict[str, int] = {}
            for _ip, method, _path, _status, _size in rows:
                counts[method] = counts.get(method, 0) + 1
            expected = "".join(f"{key}: {counts[key]}\n" for key in sorted(counts))
            add(
                "The file access.log has lines `IP METHOD PATH STATUS BYTES`. Create "
                "report.txt with one line per HTTP method that appears: `METHOD: N` where N "
                "is the number of requests with that method. Sort lines by method name. "
                "Nothing else.",
                log,
                expected,
            )
        elif variant == 1:
            counts = {}
            for _ip, _method, _path, status, _size in rows:
                counts[status] = counts.get(status, 0) + 1
            expected = "".join(f"{key}: {counts[key]}\n" for key in sorted(counts))
            add(
                "The file access.log has lines `IP METHOD PATH STATUS BYTES`. Create "
                "report.txt with one line per distinct STATUS value: `STATUS: N` where N is "
                "the number of lines with that status. Sort by status code ascending. "
                "Nothing else.",
                log,
                expected,
            )
        elif variant == 2:
            counts = {}
            for _ip, _method, path, _status, _size in rows:
                counts[path] = counts.get(path, 0) + 1
            top = sorted(counts, key=lambda key: (-counts[key], key))[:3]
            expected = "".join(f"{key} {counts[key]}\n" for key in top)
            add(
                "The file access.log has lines `IP METHOD PATH STATUS BYTES`. Create "
                "report.txt with the three most requested paths, one per line as "
                "`PATH COUNT`, most requests first, ties broken by path ascending. "
                "Nothing else.",
                log,
                expected,
            )
        elif variant == 3:
            totals: dict[str, int] = {}
            for _ip, method, _path, _status, size in rows:
                totals[method] = totals.get(method, 0) + int(size)
            expected = "".join(f"{key}: {totals[key]}\n" for key in sorted(totals))
            add(
                "The file access.log has lines `IP METHOD PATH STATUS BYTES`. Create "
                "report.txt with one line per HTTP method: `METHOD: N` where N is the sum "
                "of BYTES for that method. Sort by method name. Nothing else.",
                log,
                expected,
            )
        else:
            expected = "".join(f"{ip}\n" for ip in sorted(set(ips)))
            add(
                "The file access.log has lines `IP METHOD PATH STATUS BYTES`. Create "
                "report.txt listing every distinct client IP exactly once, one per line, "
                "sorted ascending. Nothing else.",
                log,
                expected,
            )

    # 032-036: words.txt pipelines.
    for variant in range(5):
        pool = [
            rng.choice(["apple", "berry", "cedar", "delta", "eagle", "flint", "grape", "hazel"])
            for _ in range(28)
        ]
        lines = [word + (str(rng.randint(0, 9)) if rng.random() < 0.3 else "") for word in pool]
        body = {"words.txt": "\n".join(lines) + "\n"}
        if variant == 0:
            expected = "".join(f"{word}\n" for word in sorted(set(lines)))
            prompt = (
                "The file words.txt has one word per line. Create report.txt with every "
                "distinct word exactly once, one per line, sorted lexicographically. "
                "Nothing else."
            )
        elif variant == 1:
            counts: dict[str, int] = {}
            for word in lines:
                counts[word] = counts.get(word, 0) + 1
            top = sorted(counts, key=lambda key: (-counts[key], key))[:5]
            expected = "".join(f"{word} {counts[word]}\n" for word in top)
            prompt = (
                "The file words.txt has one word per line. Create report.txt with the five "
                "most frequent words, one per line as `WORD COUNT`, most frequent first, "
                "ties broken alphabetically. Nothing else."
            )
        elif variant == 2:
            kept = [word for word in lines if "e" in word]
            expected = "".join(f"{word}\n" for word in kept)
            prompt = (
                "The file words.txt has one word per line. Create report.txt with the lines "
                "that contain the letter e, in their original order. Nothing else."
            )
        elif variant == 3:
            kept = sorted({word for word in lines if len(word) > 5})
            expected = "".join(f"{word}\n" for word in kept)
            prompt = (
                "The file words.txt has one word per line. Create report.txt with the "
                "distinct words longer than five characters, sorted lexicographically, one "
                "per line. Nothing else."
            )
        else:
            expected = "".join(f"{word}\n" for word in reversed(lines))
            prompt = (
                "The file words.txt has one word per line. Create report.txt with the same "
                "lines in reverse order. Nothing else."
            )
        add(prompt, body, expected)

    # 037-041: csv with awk-like aggregation.
    for variant in range(5):
        csv_rows = []
        for j in range(12 + variant):
            name = f"item{j}"
            qty = rng.randint(1, 9)
            price = round(rng.uniform(1.0, 40.0), 2)
            csv_rows.append((name, qty, price))
        body = {
            "data.csv": "name,qty,price\n" + "".join(f"{n},{q},{p:.2f}\n" for n, q, p in csv_rows)
        }
        if variant == 0:
            expected = f"total: {sum(q for _n, q, _p in csv_rows)}\n"
            prompt = (
                "The file data.csv has columns name,qty,price. Create report.txt with one "
                "line `total: N` where N is the sum of the qty column over all data rows. "
                "Nothing else."
            )
        elif variant == 1:
            kept = [row for row in csv_rows if row[1] >= 5]
            expected = "name,qty,price\n" + "".join(f"{n},{q},{p:.2f}\n" for n, q, p in kept)
            prompt = (
                "The file data.csv has columns name,qty,price. Create report.txt with the "
                "header line and only the data rows whose qty is at least 5, preserving the "
                "original order and formatting. Nothing else."
            )
        elif variant == 2:
            expected = "".join(f"{n}\n" for n in sorted({n for n, _q, _p in csv_rows}))
            prompt = (
                "The file data.csv has columns name,qty,price. Create report.txt listing "
                "every distinct name once, sorted lexicographically, one per line. "
                "Nothing else."
            )
        elif variant == 3:
            best = sorted(csv_rows, key=lambda row: (-(row[1] * row[2]), row[0]))[0]
            expected = f"best: {best[0]}\n"
            prompt = (
                "The file data.csv has columns name,qty,price. Create report.txt with one "
                "line `best: NAME` for the row with the largest qty*price product, ties "
                "broken by name ascending. Nothing else."
            )
        else:
            mean = sum(q for _n, q, _p in csv_rows) / len(csv_rows)
            expected = f"average: {mean:.2f}\n"
            prompt = (
                "The file data.csv has columns name,qty,price. Create report.txt with one "
                "line `average: X.XX` where X.XX is the mean qty over all data rows with "
                "exactly two decimals. Nothing else."
            )
        add(prompt, body, expected)

    # 042-046: in-place edits and sed-style rewrites.
    notes = "first TODO item\nsecond line\nthird TODO item\n"
    add(
        "The file notes.txt contains the word TODO. Replace every occurrence of TODO with "
        "DONE in notes.txt, keeping everything else unchanged.",
        {"notes.txt": notes},
        notes.replace("TODO", "DONE"),
        path="notes.txt",
    )
    config = "# global settings\n\nkey=value\n# comment\nother=2\n\n"
    add(
        "The file config.ini has comment lines starting with # and blank lines. Create "
        "clean.ini with those lines removed and every other line unchanged, in order. "
        "Nothing else.",
        {"config.ini": config},
        "key=value\nother=2\n",
        path="clean.ini",
    )
    doc = "the colour red\na colour chart\ncolourless\n"
    add(
        "The file doc.txt uses the word colour. Replace every occurrence of colour with "
        "color in doc.txt, keeping everything else unchanged.",
        {"doc.txt": doc},
        doc.replace("colour", "color"),
        path="doc.txt",
    )
    messy = "alpha   \nbeta\t\ngamma  \n"
    add(
        "The file messy.txt has trailing spaces and tabs at the end of some lines. Remove "
        "all trailing whitespace from every line in messy.txt, keeping the line order and "
        "the text before the whitespace unchanged.",
        {"messy.txt": messy},
        "\n".join(line.rstrip() for line in messy.splitlines()) + "\n",
        path="messy.txt",
    )
    table = "a\tb\tc\n1\t2\t3\n"
    add(
        "The file table.tsv uses tabs as separators. Create table.txt with every tab "
        "replaced by four spaces and every other character unchanged. Nothing else.",
        {"table.tsv": table},
        table.replace("\t", "    "),
        path="table.txt",
    )

    # 047-051: find, merge and directory work.
    tree = {
        "tree/one.log": "a\n",
        "tree/sub/two.log": "b\n",
        "tree/sub/three.txt": "c\n",
        "tree/notes.md": "d\n",
        "tree/sub/deep/four.log": "e\n",
    }
    add(
        "The directory tree/ contains files at several depths. Create logs.txt with the "
        "relative path of every file whose name ends in .log, one per line, sorted "
        "lexicographically. Nothing else.",
        tree,
        "tree/one.log\ntree/sub/deep/four.log\ntree/sub/two.log\n",
        path="logs.txt",
    )
    add(
        "The directory tree/ contains files at several depths. Create counts.txt with one "
        "line per file extension that appears: `EXT: N` where EXT is the extension without "
        "the dot and N is the number of such files. Sort by extension. Nothing else.",
        tree,
        "log: 3\nmd: 1\ntxt: 1\n",
        path="counts.txt",
    )
    parts = {
        "parts/part-02.txt": "second\n",
        "parts/part-01.txt": "first\n",
        "parts/part-03.txt": "third\n",
        "parts/ignore.txt": "no\n",
    }
    add(
        "The directory parts/ contains files part-01.txt through part-03.txt. Create "
        "merged.txt containing their contents concatenated in ascending filename order. "
        "Nothing else.",
        parts,
        "first\nsecond\nthird\n",
        path="merged.txt",
    )
    add(
        "The directory tree/ contains nested directories. Create dirs.txt listing every "
        "directory under tree/ (not tree/ itself), one relative path per line, sorted "
        "lexicographically. Nothing else.",
        tree,
        "tree/sub\ntree/sub/deep\n",
        path="dirs.txt",
    )
    sizes = {
        "tree/a.bin": "x" * 10,
        "tree/b.bin": "x" * 40,
        "tree/sub/c.bin": "x" * 25,
    }
    add(
        "The directory tree/ contains three .bin files of different sizes. Create "
        "largest.txt with the relative path of the largest file only. Nothing else.",
        sizes,
        "tree/b.bin\n",
        path="largest.txt",
    )

    # 052-056: JSON work with any tool (python3 is available).
    cfg = {"server": {"host": "127.0.0.1", "port": 8123}, "name": "demo", "tags": ["a", "b"]}
    add(
        "The file config.json is valid JSON. Create port.txt containing only the value of "
        "server.port followed by a newline. Nothing else.",
        {"config.json": json.dumps(cfg, indent=2) + "\n"},
        "8123\n",
        path="port.txt",
    )
    items = {"items": [{"id": 1}, {"id": 2}, {"id": 3}, {"id": 4}]}
    add(
        "The file config.json is valid JSON with an items array. Create count.txt with one "
        "line `count: N` where N is the number of elements in items. Nothing else.",
        {"config.json": json.dumps(items) + "\n"},
        "count: 4\n",
        path="count.txt",
    )
    orders = {"orders": [{"qty": 2}, {"qty": 5}, {"qty": 7}]}
    add(
        "The file config.json is valid JSON with an orders array of objects that each have "
        "a qty number. Create sum.txt with one line `sum: N` where N is the sum of all qty "
        "values. Nothing else.",
        {"config.json": json.dumps(orders) + "\n"},
        "sum: 14\n",
        path="sum.txt",
    )
    add(
        "The file config.json is valid JSON. Create pretty.json with the same JSON "
        "serialized with keys sorted alphabetically, two-space indentation, and a trailing "
        "newline. Nothing else.",
        {"config.json": json.dumps(cfg) + "\n"},
        json.dumps(cfg, indent=2, sort_keys=True) + "\n",
        path="pretty.json",
    )
    base = {"a": 1, "b": {"x": 1, "y": 2}, "c": 3}
    override = {"b": {"y": 9}, "d": 4}
    merged = {"a": 1, "b": {"y": 9}, "c": 3, "d": 4}
    add(
        "The files base.json and override.json are valid JSON objects. Create merged.json "
        "with the two objects merged: keys from override.json replace keys from base.json, "
        "and a nested object in override replaces the whole value at that key. Serialize "
        "with keys sorted alphabetically, two-space indentation, and a trailing newline. "
        "Nothing else.",
        {"base.json": json.dumps(base), "override.json": json.dumps(override)},
        json.dumps(merged, indent=2, sort_keys=True) + "\n",
        path="merged.json",
    )

    # 057-061: hashes, encodings and column extraction.
    payload = "distillation payload\nsecond line\n"
    add(
        "Create hash.txt containing only the SHA-256 digest of payload.txt as 64 lowercase "
        "hex characters followed by a newline. Nothing else.",
        {"payload.txt": payload},
        hashlib.sha256(payload.encode()).hexdigest() + "\n",
        path="hash.txt",
    )
    secret = "agentic corpus\n"
    add(
        "The file token.txt contains base64 text. Create decoded.txt with the decoded bytes, "
        "nothing else.",
        {"token.txt": base64.b64encode(secret.encode()).decode() + "\n"},
        secret,
        path="decoded.txt",
    )
    prose = "one two three\nfour five\n"
    add(
        "Create stats.txt for prose.txt with exactly three lines: `lines: N`, `words: N`, "
        "`bytes: N` where N counts newline-separated lines, whitespace-separated words and "
        "raw bytes. Every line ends with a newline. Nothing else.",
        {"prose.txt": prose},
        f"lines: {len(prose.splitlines())}\nwords: {len(prose.split())}\n"
        f"bytes: {len(prose.encode())}\n",
        path="stats.txt",
    )
    records = "alice:30:engineer\nbob:25:designer\ncarol:41:manager\n"
    add(
        "The file records.txt has lines `name:age:role`. Create roles.txt with the role field "
        "of every line, in order, one per line. Nothing else.",
        {"records.txt": records},
        "engineer\ndesigner\nmanager\n",
        path="roles.txt",
    )
    hexes = "ff\n1a\n0b\n10\n02\n"
    add(
        "The file hex.txt has one hexadecimal number per line. Create sorted.txt with the "
        "same values sorted by numeric value ascending, keeping two lowercase hex digits per "
        "line. Nothing else.",
        {"hex.txt": hexes},
        "".join(f"{value:02x}\n" for value in sorted(int(line, 16) for line in hexes.split())),
        path="sorted.txt",
    )

    # 062-066: permissions, links and two-file joins.
    add(
        "The file secret.txt exists. Change its permissions to exactly 600, then create "
        "mode.txt containing only the three-digit octal mode followed by a newline. "
        "Nothing else.",
        {"secret.txt": "classified\n"},
        "600\n",
        path="mode.txt",
    )
    add(
        "Create a symlink named link.txt that points to target.txt, then create points.txt "
        "containing only the link target as reported by readlink, followed by a newline. "
        "Nothing else.",
        {"target.txt": "payload\n"},
        "target.txt\n",
        path="points.txt",
    )
    left = ["a", "b", "c"]
    right = ["1", "2", "3"]
    add(
        "The files left.txt and right.txt have the same number of lines. Create joined.txt "
        "by joining corresponding lines with a single colon, one pair per line. Nothing else.",
        {"left.txt": "\n".join(left) + "\n", "right.txt": "\n".join(right) + "\n"},
        "".join(f"{a}:{b}\n" for a, b in zip(left, right, strict=True)),
        path="joined.txt",
    )
    one = ["apple", "banana", "cherry", "date"]
    two = ["banana", "date", "fig"]
    add(
        "The files one.txt and two.txt each contain a sorted list of words, one per line. "
        "Create common.txt with the words present in both files, one per line, sorted. "
        "Nothing else.",
        {"one.txt": "\n".join(one) + "\n", "two.txt": "\n".join(two) + "\n"},
        "banana\ndate\n",
        path="common.txt",
    )
    pairs = "red,3\nblue,5\ngreen,2\n"
    add(
        "The file pairs.csv has two comma-separated columns. Create second.txt with the "
        "second column of every line, in order, one per line. Nothing else.",
        {"pairs.csv": pairs},
        "3\n5\n2\n",
        path="second.txt",
    )

    if len(extras) != 40:
        raise SystemExit(f"expected 40 extra shell tasks, built {len(extras)}")
    return extras


def build() -> list[dict]:
    tasks: list[dict] = []
    for maker in (
        create_tasks,
        fix_tasks,
        csv_tasks,
        regex_tasks,
        sort_tasks,
        rename_tasks,
        json_tasks,
        shell_tasks,
    ):
        tasks.extend(maker())
    if len(tasks) != TASKS_TOTAL:
        raise SystemExit(f"expected {TASKS_TOTAL} tasks, built {len(tasks)}")
    rng = random.Random(11)
    rng.shuffle(tasks)
    for index, task in enumerate(tasks):
        task["split"] = "train" if index < len(tasks) - 50 else "heldout"
        task["timeout"] = 180
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "tasks.jsonl"
    path.write_text("".join(json.dumps(task, ensure_ascii=False) + "\n" for task in tasks))
    return tasks


def _write_files(root: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def validate(tasks: list[dict]) -> int:
    """Every checker must fail on a fresh workspace: a task that can pass untouched is void."""
    failed = 0
    for task in tasks:
        workspace = Path(tempfile.mkdtemp(prefix="agentic-check-", dir="/tmp/opencode"))
        try:
            _write_files(workspace, task["files"])
            result = subprocess.run(
                ["bash", "-c", task["checker"]],
                cwd=workspace,
                capture_output=True,
                timeout=60,
            )
            if result.returncode == 0:
                print(f"PASSES UNTOUCHED: {task['id']}")
                failed += 1
        finally:
            shutil.rmtree(workspace, ignore_errors=True)
    print(f"{len(tasks)} tasks, {failed} checkers pass untouched")
    return 1 if failed else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    tasks = build()
    counts: dict[str, int] = {}
    for task in tasks:
        counts[task["family"]] = counts.get(task["family"], 0) + 1
    held = sum(1 for task in tasks if task["split"] == "heldout")
    print(f"{OUT / 'tasks.jsonl'}: {len(tasks)} tasks, {held} heldout")
    print(" ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    if args.validate:
        raise SystemExit(validate(tasks))


if __name__ == "__main__":
    main()

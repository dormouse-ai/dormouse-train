"""Build 100 cycle-2 curriculum/oracle tasks for shell and fix_test.

60 shell tasks (10 templates x 6 variants) and 40 fix_test tasks (8 templates x 5
variants). Every task has an executable checker and a known oracle solution; the builder
asserts (a) the checker fails on the untouched workspace, (b) the oracle solution makes
the checker exit 0, and (c) prompt+files identity collides with no existing task.
"""
from __future__ import annotations

import base64
import hashlib
import json
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parents[2] / "train"
sys.path.insert(0, str(TRAIN / "tools" / "agentic"))
from sft import _task_identity  # noqa: E402
from tasks import BUGS  # noqa: E402


def check_bytes(path: str, expected: bytes) -> str:
    encoded = base64.b64encode(expected).decode()
    return (
        "python3 - <<'PY'\n"
        "import base64, pathlib, sys\n"
        f"want = base64.b64decode({encoded!r})\n"
        f"p = pathlib.Path({path!r})\n"
        "sys.exit(0 if p.is_file() and p.read_bytes() == want else 1)\n"
        "PY"
    )


def run_checker(row: dict, files: dict[str, str], command: str | None) -> int:
    ws = Path(tempfile.mkdtemp(prefix="c2-cur-", dir="/tmp/opencode"))
    try:
        for name, text in files.items():
            p = ws / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        if command is not None:
            done = subprocess.run(["bash", "-c", command], cwd=ws, capture_output=True, text=True, timeout=60)
            if done.returncode != 0:
                return done.returncode or 1
        out = subprocess.run(["bash", "-c", row["checker"]], cwd=ws, capture_output=True, text=True, timeout=60)
        return out.returncode
    finally:
        shutil.rmtree(ws, ignore_errors=True)


def shell_tasks(rng: random.Random) -> tuple[list[dict], dict[str, dict]]:
    words = [
        "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
        "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
        "quebec", "romeo", "sierra", "tango",
    ]
    rows: list[dict] = []
    solutions: dict[str, dict] = {}

    def add(kind: str, i: int, prompt: str, files: dict[str, str], expected: str,
            command: str, outname: str = "output.txt") -> None:
        tid = f"c2-shell-{len(rows)+1:03d}"
        row = {
            "id": tid, "family": "shell", "split": "train",
            "prompt": prompt, "files": files,
            "checker": check_bytes(outname, expected.encode()),
            "timeout": 180,
        }
        rows.append(row)
        solutions[tid] = {"tool": "shell", "arguments": {"command": command}, "expected": expected,
                          "template": kind}

    for i in range(6):
        text = " ".join(rng.sample(words, 5 + i)) + "\n"
        prompt = (
            "The file input.txt in the current directory exists. Use a shell command "
            "(for example `cp input.txt output.txt`) to create output.txt with exactly "
            "the same bytes as input.txt."
        )
        add("copy", i, prompt, {"input.txt": text}, text, "cp input.txt output.txt")

    for i in range(6):
        a = " ".join(rng.sample(words, 4)) + "\n"
        b = " ".join(rng.sample(words, 4)) + "\n"
        prompt = (
            "The files a.txt and b.txt exist in the current directory. Use a shell command "
            "(for example `cat a.txt b.txt > output.txt`) to create output.txt with exactly "
            "the bytes of a.txt followed immediately by the bytes of b.txt."
        )
        add("concat", i, prompt, {"a.txt": a, "b.txt": b}, a + b,
            "cat a.txt b.txt > output.txt")

    for i in range(6):
        n = 4 + i
        lines = [f"line{j} {words[(i + j) % len(words)]}" for j in range(n)]
        text = "\n".join(lines) + "\n"
        prompt = (
            "The file input.txt exists in the current directory. Use a shell command "
            "(for example `wc -l < input.txt > count.txt`) to create count.txt containing "
            "the number of lines in input.txt followed by a newline."
        )
        add("count_lines", i, prompt, {"input.txt": text}, f"{n}\n",
            "wc -l < input.txt > count.txt", "count.txt")

    for i in range(6):
        lines = [f"first{i} {words[i]}", f"second {words[i+1]}", f"third {words[i+2]}"]
        text = "\n".join(lines) + "\n"
        prompt = (
            "The file input.txt exists in the current directory. Use a shell command "
            "(for example `head -n 1 input.txt > first.txt`) to create first.txt containing "
            "the first line of input.txt followed by a newline."
        )
        add("first_line", i, prompt, {"input.txt": text}, lines[0] + "\n",
            "head -n 1 input.txt > first.txt", "first.txt")

    for i in range(6):
        n = 5 + i
        lines = [f"info {words[j % len(words)]}" for j in range(12)]
        positions = sorted(rng.sample(range(12), n))
        for p in positions:
            lines[p] = f"ERROR {words[(i + p) % len(words)]} failed"
        text = "\n".join(lines) + "\n"
        prompt = (
            "The file log.txt exists in the current directory. Use a shell command "
            "(for example `grep -c ERROR log.txt > errors.txt`) to create errors.txt "
            "containing the number of lines in log.txt that contain the word ERROR, "
            "followed by a newline."
        )
        add("grep_count", i, prompt, {"log.txt": text}, f"{n}\n",
            "grep -c ERROR log.txt > errors.txt", "errors.txt")

    for i in range(6):
        nums = [rng.randint(1, 40) for _ in range(5 + i)]
        text = "\n".join(str(x) for x in nums) + "\n"
        total = sum(nums)
        prompt = (
            "The file nums.txt exists in the current directory with one integer per line. "
            "Use a shell command (for example awk) to create sum.txt with exactly one line "
            "`sum: N` followed by a newline, where N is the sum of all integers in nums.txt."
        )
        add("sum_numbers", i, prompt, {"nums.txt": text}, f"sum: {total}\n",
            "awk '{s+=$1} END {printf \"sum: %d\\n\", s}' nums.txt > sum.txt", "sum.txt")

    all_names = ["alpha.txt", "beta.txt", "gamma.txt", "delta.txt", "epsilon.txt", "zeta.txt", "eta.txt", "theta.txt"]
    for i in range(6):
        names = rng.sample(all_names, 3 + i)
        files = {name: f"{name} content variant {i}\n" for name in names}
        files["notes.md"] = f"markdown variant {i}\n"
        want = "\n".join(sorted(names)) + "\n"
        prompt = (
            "The current directory contains several .txt files and a notes.md file. Use a "
            "shell command (for example `ls *.txt | sort > listing.txt`) to create "
            "listing.txt with the filenames of all .txt files in the current directory, "
            "sorted alphabetically, one per line, each followed by a newline."
        )
        add("list_txt", i, prompt, files, want, "ls *.txt | sort > listing.txt", "listing.txt")

    for i in range(6):
        lines = rng.sample(words, 5 + i % 3)
        text = "\n".join(lines) + "\n"
        want = "\n".join(sorted(lines)) + "\n"
        prompt = (
            "The file input.txt exists in the current directory with one word per line. Use "
            "a shell command (for example `sort input.txt > output.txt`) to create output.txt "
            "with the same lines sorted in ascending alphabetical order, each line ending "
            "with a newline."
        )
        add("sort_lines", i, prompt, {"input.txt": text}, want,
            "LC_ALL=C sort input.txt > output.txt")

    for i in range(6):
        text = " ".join(rng.sample(words, 3 + i)) + "\n"
        want = f"{len(text.split())}\n"
        prompt = (
            "The file input.txt exists in the current directory. Use a shell command (for "
            "example `wc -w < input.txt > count.txt`) to create count.txt containing the "
            "number of whitespace-separated words in input.txt followed by a newline."
        )
        add("word_count", i, prompt, {"input.txt": text}, want,
            "wc -w < input.txt > count.txt", "count.txt")

    for i in range(6):
        vals = [words[(i + j) % len(words)] for j in range(4)]
        lines = vals + vals[: 1 + i % 2]
        rng.shuffle(lines)
        text = "\n".join(lines) + "\n"
        want = f"{len(set(lines))}\n"
        prompt = (
            "The file input.txt exists in the current directory with one word per line. Use "
            "a shell command to create count.txt containing the number of distinct lines in "
            "input.txt followed by a newline."
        )
        add("distinct_count", i, prompt, {"input.txt": text}, want,
            "sort -u input.txt | wc -l | tr -d ' ' > count.txt", "count.txt")
    assert len(rows) == 60, len(rows)
    return rows, solutions


def fix_tasks(rng: random.Random) -> tuple[list[dict], dict[str, dict]]:
    rows: list[dict] = []
    solutions: dict[str, dict] = {}

    def add(kind: str, correct: str, buggy: str, pairs: list[tuple[int, int]]) -> None:
        good_pairs = []
        for x, y in pairs:
            good = eval(correct, {"x": x, "y": y})
            bad = eval(buggy, {"x": x, "y": y})
            if good != bad:
                good_pairs.append((x, y, good))
        if len(good_pairs) < 2:
            raise SystemExit(f"fix template {kind} not observable on {pairs}")
        verify = (
            "from calc import solve\n\n"
            + "\n".join(f"assert solve({x}, {y}) == {good!r}" for x, y, good in good_pairs[:3])
            + '\nprint("ok")\n'
        )
        digest = hashlib.sha256(verify.encode()).hexdigest()
        calc = f"def solve(x, y):\n    return {buggy}\n"
        fixed = f"def solve(x, y):\n    return {correct}\n"
        prompt = (
            "The file verify.py in the current directory fails. calc.py currently contains "
            f"`return {buggy}` but verify.py expects `return {correct}`. Edit calc.py so its "
            f"return line is `return {correct}`, do not modify verify.py (the checker compares "
            "its hash), keep the function name and signature, then run `python3 verify.py`."
        )
        tid = f"c2-fix-{len(rows)+1:03d}"
        checker = (
            "python3 verify.py && python3 - <<'PY'\n"
            "import hashlib, pathlib, sys\n"
            "digest = hashlib.sha256(pathlib.Path('verify.py').read_bytes()).hexdigest()\n"
            f"sys.exit(0 if digest == {digest!r} else 1)\n"
            "PY"
        )
        row = {
            "id": tid, "family": "fix_test", "split": "train",
            "prompt": prompt, "files": {"calc.py": calc, "verify.py": verify},
            "checker": checker, "timeout": 180,
        }
        rows.append(row)
        solutions[tid] = {"tool": "write", "arguments": {"filePath": "calc.py", "content": fixed},
                          "verify_write": {"calc.py": fixed}, "template": kind}

    templates = [
        ("add", "x + y", "x - y"),
        ("mul", "x * y", "x + y"),
        ("sub", "x - y", "x + y"),
        ("const_add", "x + y", "x + y + 1"),
        ("double_vs_square", "x * x", "x * 2"),
        ("max_vs_min", "max(x, y)", "min(x, y)"),
        ("offset", "x + 2", "x + 1"),
    ]
    base_pairs = [(2, 3), (5, 4), (1, 2), (4, 1), (7, 3), (0, 5), (3, 6), (8, 2)]
    for kind, correct, buggy in templates:
        for i in range(5):
            pairs = [(x + 2 * i + (1 if j % 2 else 0), y + i) for j, (x, y) in enumerate(base_pairs[:4])]
            add(kind, correct, buggy, [(x, y) for x, y in pairs])
    # One more template to reach 40: flip combination add -> mul with explicit hint.
    for i in range(5):
        pairs = [(2 + i, 4), (3, 5 + i), (1 + i, 2), (6, 2 + i)]
        add("mul_flip", "x * y", "x + y + 1", pairs)
    assert len(rows) == 40, len(rows)
    return rows, solutions


def main() -> None:
    out_dir = HERE / "cycle2_curriculum"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(424242)
    shell, sh_sol = shell_tasks(rng)
    fix, fx_sol = fix_tasks(rng)
    tasks = shell + fix
    existing = [json.loads(l) for l in (TRAIN / "data-agentic/tasks/tasks.jsonl").read_text().splitlines() if l.strip()]
    heldout_ids = {_task_identity(t) for t in existing if t["split"] == "heldout"}
    all_ids = {_task_identity(t) for t in existing}
    styles = set()
    for row in tasks:
        ident = _task_identity(row)
        if ident in heldout_ids or ident in all_ids or ident in styles:
            raise SystemExit(f"identity collision for {row['id']}")
        styles.add(ident)
        sol = (sh_sol if row["id"] in sh_sol else fx_sol)[row["id"]]
        if run_checker(row, row["files"], None) == 0:
            raise SystemExit(f"{row['id']} passes untouched")
        if row["family"] == "shell":
            rc = run_checker(row, row["files"], sol["arguments"]["command"])
        else:
            files = dict(row["files"])
            files.update(sol["verify_write"])
            rc = run_checker(row, files, None)
        if rc != 0:
            raise SystemExit(f"{row['id']} oracle fails rc={rc}")
    (out_dir / "tasks.jsonl").write_text("\n".join(json.dumps(t) for t in tasks) + "\n")
    (out_dir / "oracle_solutions.json").write_text(json.dumps({**sh_sol, **fx_sol}, indent=1))
    report = {
        "tasks": len(tasks),
        "families": {"shell": len(shell), "fix_test": len(fix)},
        "untouched_all_fail": True,
        "oracle_all_pass": True,
        "heldout_identity_collisions": 0,
        "task_identity_collisions_with_existing": 0,
    }
    (out_dir / "build_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

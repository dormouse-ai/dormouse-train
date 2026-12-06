"""Exact verifiers for the generated tasks.

Each verifier re-derives the answer from the prompt with ordinary Python, then checks
the worked target line by line. A target is accepted only if every step is arithmetically
true and the final value agrees with the independent computation. A corrupted target must
fail, which the test suite checks by mutation.
"""

from __future__ import annotations

import re

from .tasks import BRACKETS, parse_program

NUMBER = re.compile(r"^-?\d+$")


class VerificationError(ValueError):
    """A target that does not follow from its prompt."""


def _fail(message: str) -> None:
    raise VerificationError(message)


def verify(task) -> None:
    """Raise `VerificationError` unless `task.target` is the exact trace of `task.prompt`."""
    try:
        if task.kind == "arithmetic":
            _verify_arithmetic(task)
        elif task.kind == "sorting":
            _verify_sorting(task)
        elif task.kind == "strings":
            _verify_strings(task)
        elif task.kind == "programs":
            _verify_program(task)
        else:
            _fail(f"unknown kind {task.kind!r}")
    except VerificationError:
        raise
    except (IndexError, KeyError, ValueError) as error:
        raise VerificationError(f"malformed target: {error}") from error


# --------------------------------------------------------------------------- arithmetic


def _arithmetic_operands(task) -> tuple[str, int, int]:
    parts = task.prompt.split()
    if len(parts) != 3 or parts[0] != task.subtask:
        _fail(f"bad arithmetic prompt {task.prompt!r}")
    return parts[0], int(parts[1]), int(parts[2])


def _digits(value: int, width: int) -> list[int]:
    return [int(char) for char in str(value).zfill(width)][::-1]


def _verify_arithmetic(task) -> None:
    op, a, b = _arithmetic_operands(task)
    lines = task.target.splitlines()
    if not lines or not lines[-1].startswith("answer: "):
        _fail("arithmetic target has no answer line")
    answer = int(lines[-1].split(": ", 1)[1])
    if op == "add":
        _verify_add(a, b, lines[:-1], answer)
    elif op == "sub":
        _verify_sub(a, b, lines[:-1], answer)
    elif op == "mul":
        _verify_mul(a, b, lines[:-1], answer)
    else:
        _fail(f"unknown arithmetic subtask {op!r}")


def _verify_add(a: int, b: int, body: list[str], answer: int) -> None:
    width = max(len(str(a)), len(str(b)))
    da, db = _digits(a, width), _digits(b, width)
    pattern = re.compile(r"^c(\d+): (\d+)\+(\d+)\+(\d+)=(\d+) -> (\d+) carry (\d+)$")
    if len(body) not in (width, width + 1):
        _fail(f"addition has {len(body)} columns, expected {width} or {width + 1}")
    digits = []
    carry = 0
    for index, line in enumerate(body):
        match = pattern.fullmatch(line)
        if not match:
            _fail(f"bad addition column {line!r}")
        column, top, bottom, entered, total, out, out_carry = (int(x) for x in match.groups())
        if column != index:
            _fail(f"addition column {column} out of order")
        if index < width:
            if (top, bottom) != (da[index], db[index]):
                _fail(f"addition column {index} uses the wrong digits")
        elif (top, bottom) != (0, 0):
            _fail("addition carry column must use zero digits")
        elif entered != 1:
            _fail("addition carry column was not entered with a carry")
        if entered != carry:
            _fail(f"addition column {index} enters with carry {entered}, previous left {carry}")
        if total != top + bottom + entered:
            _fail(f"addition column {index} sum is false")
        if out != total % 10 or out_carry != total // 10:
            _fail(f"addition column {index} digit or carry is false")
        digits.append(out)
        carry = out_carry
    if carry:
        _fail("addition dropped its final carry")
    traced = sum(digit * 10**index for index, digit in enumerate(digits))
    if traced != a + b or answer != a + b:
        _fail(f"addition answer {answer} != {a + b}")


def _verify_sub(a: int, b: int, body: list[str], answer: int) -> None:
    width = max(len(str(a)), len(str(b)))
    da, db = _digits(a, width), _digits(b, width)
    pattern = re.compile(r"^c(\d+): (\d+)-(\d+)-(\d+)=(-?\d+) -> (\d+) borrow ([01])$")
    if a < b:
        _fail("subtraction has a smaller minuend")
    if len(body) != width:
        _fail(f"subtraction has {len(body)} columns, expected {width}")
    digits = []
    borrow = 0
    for index, line in enumerate(body):
        match = pattern.fullmatch(line)
        if not match:
            _fail(f"bad subtraction column {line!r}")
        column, top, bottom, entered, raw, out, out_borrow = (int(x) for x in match.groups())
        if column != index or (top, bottom) != (da[index], db[index]):
            _fail(f"subtraction column {index} is wrong")
        if entered != borrow:
            _fail(
                f"subtraction column {index} enters with borrow {entered}, previous left {borrow}"
            )
        if raw != top - bottom - entered:
            _fail(f"subtraction column {index} expression is false")
        if out != raw % 10 or out_borrow != int(raw < 0):
            _fail(f"subtraction column {index} digit or borrow is false")
        digits.append(out)
        borrow = out_borrow
    if borrow:
        _fail("subtraction left a borrow")
    traced = sum(digit * 10**index for index, digit in enumerate(digits))
    if traced != a - b or answer != a - b:
        _fail(f"subtraction answer {answer} != {a - b}")


def _verify_mul(a: int, b: int, body: list[str], answer: int) -> None:
    da = _digits(a, len(str(a)))
    db = _digits(b, len(str(b)))
    header = re.compile(r"^p(\d+) d(\d+)$")
    micro = re.compile(r"^p(\d+)\.(\d+): (\d+)\*(\d+)\+(\d+)=(\d+) -> (\d+) c(\d+)$")
    partial = re.compile(r"^p(\d+): (\d+)$")
    position = 0
    index = 0
    partials: list[int] = []
    while index < len(body) and header.fullmatch(body[index]):
        match = header.fullmatch(body[index])
        if match is None:
            _fail("bad multiplication header")
        column, digit = int(match.group(1)), int(match.group(2))
        if column != len(partials) or column >= len(db) or db[column] != digit:
            _fail("multiplication header does not match the multiplier digit")
        index += 1
        carry = 0
        digits = []
        while index < len(body) and body[index].startswith(f"p{column}."):
            step = micro.fullmatch(body[index])
            if step is None:
                _fail(f"bad multiplication step {body[index]!r}")
            step_column, place, top, used_digit, entered, total, out, out_carry = (
                int(x) for x in step.groups()
            )
            if step_column != column or place != len(digits) or used_digit != digit:
                _fail(f"multiplication step {place} is out of order")
            if place < len(da):
                if top != da[place]:
                    _fail(f"multiplication step {place} uses the wrong digit")
            elif top != 0 or entered == 0:
                _fail("multiplication carry step must flush a nonzero carry")
            if entered != carry:
                _fail(f"multiplication step {place} enters with carry {entered}")
            if total != top * digit + entered:
                _fail(f"multiplication step {place} product is false")
            if out != total % 10 or out_carry != total // 10:
                _fail(f"multiplication step {place} digit or carry is false")
            digits.append(out)
            carry = out_carry
            index += 1
        if len(digits) not in (len(da), len(da) + 1):
            _fail("multiplication partial has the wrong number of places")
        if carry:
            _fail("multiplication partial dropped its final carry")
        value = sum(digit_value * 10**place for place, digit_value in enumerate(digits))
        if index >= len(body):
            _fail("multiplication partial has no value line")
        value_match = partial.fullmatch(body[index])
        if value_match is None or int(value_match.group(1)) != column:
            _fail("multiplication partial value is out of order")
        if value != a * digit or int(value_match.group(2)) != a * digit * 10**column:
            _fail(f"multiplication partial {column} is not {a}*{digit} shifted")
        partials.append(a * digit * 10**column)
        position = column
        index += 1
    if position != len(db) - 1:
        _fail("multiplication did not cover every multiplier digit")
    if index >= len(body):
        _fail("multiplication has no sum line")
    sum_match = re.fullmatch(r"sum: (.+)=(\d+)", body[index])
    if sum_match is None:
        _fail(f"bad multiplication sum {body[index]!r}")
    summands = [int(part) for part in sum_match.group(1).split("+")]
    if summands != partials:
        _fail("multiplication sum does not use the partials")
    if int(sum_match.group(2)) != sum(partials) or sum(partials) != a * b:
        _fail(f"multiplication sum is not {a * b}")
    if index + 1 != len(body):
        _fail("extra multiplication lines")
    if answer != a * b:
        _fail(f"multiplication answer {answer} != {a * b}")


# --------------------------------------------------------------------------- sorting


def _insertion_trace(values: list[int]) -> list[str]:
    arr = list(values)
    lines = []
    for index in range(1, len(arr)):
        lines.append(f"i={index}")
        j = index - 1
        while j >= 0:
            left, right = arr[j], arr[j + 1]
            greater = left > right
            lines.append(f"cmp {j} {j + 1}: {left}>{right} {int(greater)}")
            if not greater:
                break
            arr[j], arr[j + 1] = arr[j + 1], arr[j]
            lines.append(f"swap {j} {j + 1}")
            j -= 1
    lines.append("sorted: " + " ".join(str(value) for value in arr))
    return lines


def _verify_sorting(task) -> None:
    parts = task.prompt.split()
    if not parts or parts[0] != "insertion-sort" or len(parts) < 6 or len(parts) > 21:
        _fail(f"bad sorting prompt {task.prompt!r}")
    values = [int(part) for part in parts[1:]]
    expected = _insertion_trace(values)
    lines = task.target.splitlines()
    if lines != expected:
        _fail("sorting trace is not the insertion-sort trace of the prompt")
    if lines[-1] != "sorted: " + " ".join(str(value) for value in sorted(values)):
        _fail("sorting trace does not end sorted")


# --------------------------------------------------------------------------- strings


def _verify_reverse(text: str, lines: list[str]) -> None:
    if not lines or not lines[-1].startswith("out: "):
        _fail("reverse has no output line")
    arr = list(text)
    pattern = re.compile(r"^swap (\d+) (\d+) (.)/(.)$")
    swaps = 0
    for index, line in enumerate(lines[:-1]):
        match = pattern.fullmatch(line)
        if not match:
            _fail(f"bad reverse step {line!r}")
        left, right, first, second = (
            int(match.group(1)),
            int(match.group(2)),
            match.group(3),
            match.group(4),
        )
        expected_left = index
        expected_right = len(text) - 1 - index
        if (left, right) != (expected_left, expected_right):
            _fail("reverse swaps the wrong pair")
        if (arr[left], arr[right]) != (first, second):
            _fail("reverse step names the wrong characters")
        arr[left], arr[right] = arr[right], arr[left]
        swaps += 1
    if swaps != len(text) // 2:
        _fail("reverse stopped before the middle")
    if lines[-1] != "out: " + text[::-1] or "".join(arr) != text[::-1]:
        _fail("reverse output is wrong")


def _verify_palindrome(text: str, lines: list[str]) -> None:
    if not lines or not lines[-1].startswith("out: "):
        _fail("palindrome has no output line")
    verdict = True
    comparisons = 0
    middles = 0
    pattern = re.compile(r"^cmp (\d+) (\d+): (.)/(.) (true|false)$")
    for line in lines[:-1]:
        if line.startswith("mid "):
            middles += 1
            middle = line.removeprefix("mid ").split()
            if len(middle) != 2 or int(middle[0]) != len(text) // 2:
                _fail("palindrome middle is wrong")
            if middle[1] != text[len(text) // 2]:
                _fail("palindrome middle names the wrong character")
            continue
        match = pattern.fullmatch(line)
        if match is None:
            _fail(f"bad palindrome step {line!r}")
        left, right, first, second = (
            int(match.group(1)),
            int(match.group(2)),
            match.group(3),
            match.group(4),
        )
        if left + right != len(text) - 1 or left >= right:
            _fail("palindrome compares the wrong pair")
        if (first, second) != (text[left], text[right]):
            _fail("palindrome step names the wrong characters")
        equal = first == second
        if (match.group(5) == "true") != equal:
            _fail("palindrome comparison verdict is false")
        verdict = verdict and equal
        comparisons += 1
    if comparisons != len(text) // 2:
        _fail("palindrome did not compare every pair")
    if middles != len(text) % 2:
        _fail("palindrome has the wrong number of middle lines")
    expected = str(text == text[::-1]).lower()
    if lines[-1] != f"out: {expected}" or str(verdict).lower() != expected:
        _fail("palindrome output is wrong")


def _verify_rle_encode(text: str, lines: list[str]) -> None:
    if not lines or not lines[-1].startswith("out: "):
        _fail("rle-encode has no output line")
    pattern = re.compile(r"^run (\d+) (\d+) (.)\: (\d+)(.)$")
    start = 0
    encoded = []
    for line in lines[:-1]:
        match = pattern.fullmatch(line)
        if match is None:
            _fail(f"bad rle-encode step {line!r}")
        left, right, char, count = (
            int(match.group(1)),
            int(match.group(2)),
            match.group(3),
            int(match.group(4)),
        )
        if left != start or right <= left:
            _fail("rle-encode runs are not contiguous")
        if text[left:right] != char * count or match.group(5) != char:
            _fail("rle-encode run does not match the input")
        encoded.append(f"{count}{char}")
        start = right
    if start != len(text):
        _fail("rle-encode did not cover the input")
    expected = "".join(f"{len(list(group))}{char}" for char, group in _runs(text))
    if lines[-1] != "out: " + expected or "".join(encoded) != expected:
        _fail("rle-encode output is wrong")


def _runs(text: str):
    import itertools

    return itertools.groupby(text)


def _parse_encoded(text: str) -> list[tuple[int, str]]:
    runs = []
    index = 0
    while index < len(text):
        if not text[index].isdigit():
            _fail(f"bad run-length input {text!r}")
        end = index
        while end < len(text) and text[end].isdigit():
            end += 1
        if end == len(text) or not text[end].islower():
            _fail(f"bad run-length input {text!r}")
        count = int(text[index:end])
        if not 1 <= count <= 9:
            _fail("run length outside 1..9")
        runs.append((count, text[end]))
        index = end + 1
    return runs


def _verify_rle_decode(encoded: str, lines: list[str]) -> None:
    if not lines or not lines[-1].startswith("out: "):
        _fail("rle-decode has no output line")
    runs = _parse_encoded(encoded)
    pattern = re.compile(r"^run (\d+) (\w)\: (.+)$")
    if len(lines) - 1 != len(runs):
        _fail("rle-decode has the wrong number of runs")
    expanded = []
    for (count, char), line in zip(runs, lines[:-1], strict=True):
        match = pattern.fullmatch(line)
        if match is None:
            _fail(f"bad rle-decode step {line!r}")
        if (int(match.group(1)), match.group(2)) != (count, char):
            _fail("rle-decode step disagrees with the input")
        if match.group(3) != char * count:
            _fail("rle-decode expansion is wrong")
        expanded.append(char * count)
    text = "".join(expanded)
    expected = "".join(f"{count}{char}" for count, char in runs)
    if expected != encoded or lines[-1] != "out: " + text:
        _fail("rle-decode output is wrong")


def _verify_balanced(text: str, lines: list[str]) -> None:
    if not lines or not lines[-1].startswith("out: "):
        _fail("balanced has no output line")
    stack: list[str] = []
    position = 0
    failed = False
    end_failure = False
    rest_seen = False
    pattern = re.compile(r"^(\d+) (.) (push|pop .+|fail expected .+)$")
    for line in lines[:-1]:
        if line.startswith("rest "):
            if not failed or end_failure or rest_seen:
                _fail("balanced has a rest line out of place")
            if line.removeprefix("rest ") != text[position:]:
                _fail("balanced rest line names the wrong suffix")
            rest_seen = True
            position = len(text)
            continue
        if line.startswith("end fail open "):
            if position != len(text) or failed:
                _fail("balanced reports a trailing failure out of place")
            if line.removeprefix("end fail open ") != "".join(stack):
                _fail("balanced names the wrong open brackets")
            end_failure = True
            failed = True
            stack.clear()
            continue
        match = pattern.fullmatch(line)
        if match is None:
            _fail(f"bad balanced step {line!r}")
        index, char, action = int(match.group(1)), match.group(2), match.group(3)
        if index != position or position >= len(text) or text[position] != char:
            _fail("balanced steps do not follow the input")
        position += 1
        if action == "push":
            if char not in BRACKETS:
                _fail("balanced pushes a non-opening bracket")
            stack.append(char)
        elif action.startswith("pop "):
            opening = action.removeprefix("pop ")
            if not stack or stack[-1] != opening or BRACKETS[opening] != char:
                _fail("balanced pops the wrong bracket")
            stack.pop()
        else:
            expected = action.removeprefix("fail expected ")
            actual = stack[-1] if stack else "none"
            if expected != actual:
                _fail("balanced names the wrong expected bracket")
            position = index + 1
            failed = True
            stack.clear()
    if failed and not end_failure and not rest_seen:
        _fail("balanced failure omitted the unprocessed suffix")
    if position != len(text):
        _fail("balanced did not consume the input")
    if stack and not end_failure:
        _fail("balanced left brackets open without a trailing failure")
    verdict = not failed and not stack
    expected_out = "out: " + str(verdict).lower()
    if str(verdict).lower() != ("true" if _is_balanced(text) else "false"):
        _fail("balanced verdict is wrong")
    if lines[-1] != expected_out:
        _fail("balanced output disagrees with the stack trace")


def _is_balanced(text: str) -> bool:
    stack = []
    for char in text:
        if char in BRACKETS:
            stack.append(char)
        elif not stack or BRACKETS[stack.pop()] != char:
            return False
    return not stack


def _verify_strings(task) -> None:
    parts = task.prompt.split(" ", 1)
    if len(parts) != 2:
        _fail(f"bad string prompt {task.prompt!r}")
    operation, payload = parts
    lines = task.target.splitlines()
    if operation == "reverse":
        _verify_reverse(payload, lines)
    elif operation == "palindrome":
        _verify_palindrome(payload, lines)
    elif operation == "rle-encode":
        _verify_rle_encode(payload, lines)
    elif operation == "rle-decode":
        _verify_rle_decode(payload, lines)
    elif operation == "balanced":
        _verify_balanced(payload, lines)
    else:
        _fail(f"unknown string operation {operation!r}")


# --------------------------------------------------------------------------- programs


def _run(
    statements: list[tuple],
    environment: dict[str, int],
    trace: list[str],
    steps: list[int],
    limit: int,
) -> None:
    for statement in statements:
        steps[0] += 1
        if steps[0] > limit:
            _fail(f"step limit {limit} exceeded")
        tag = statement[0]
        if tag == "assign":
            environment[statement[1]] = _evaluate(statement[2], environment)
            trace.append(f"{statement[1]}={environment[statement[1]]}")
        elif tag == "print":
            if statement[1] not in environment:
                _fail(f"print of unbound variable {statement[1]!r}")
            trace.append(f"out {environment[statement[1]]}")
        else:
            for iteration in range(1, statement[1] + 1):
                steps[0] += 1
                if steps[0] > limit:
                    _fail(f"step limit {limit} exceeded")
                trace.append(f"loop {iteration}")
                _run(statement[2], environment, trace, steps, limit)


def _evaluate(expression: tuple, environment: dict[str, int]) -> int:
    tag = expression[0]
    if tag == "int":
        return expression[1]
    if tag == "var":
        if expression[1] not in environment:
            _fail(f"unbound variable {expression[1]!r}")
        return environment[expression[1]]
    if tag == "neg":
        return -_evaluate(expression[1], environment)
    left = _evaluate(expression[1], environment)
    right = _evaluate(expression[2], environment)
    return {"+": left + right, "-": left - right, "*": left * right}[tag]


def _verify_program(task) -> None:
    try:
        statements = parse_program(task.prompt)
    except ValueError as error:
        _fail(f"program does not parse: {error}")
    trace: list[str] = []
    steps = [0]
    _run(statements, {}, trace, steps, 200)
    if task.target != "\n".join(trace):
        _fail("program target is not the execution trace of the prompt")

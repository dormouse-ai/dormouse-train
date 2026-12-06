"""Four procedural task families: arithmetic, sorting, strings, tiny programs.

A task is a prompt plus a worked target. The target is the *trace* of the rule,
not merely its final value, so a model that only learns the answer distribution
cannot produce it for an unseen instance. Seeds are the split key: the builder
hands this module a seed and nothing else, and every choice is made from it.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

KINDS = ("arithmetic", "sorting", "strings", "programs")

ALPHABET = "abcdefghijklmnopqrstuvwxyz"
BRACKETS = {"(": ")", "[": "]", "{": "}"}


@dataclass(frozen=True)
class Task:
    """One generated instance and its exact target."""

    kind: str
    subtask: str
    seed: int
    prompt: str
    target: str
    schema: str

    @property
    def text(self) -> str:
        """The document the tokenizer sees: prompt, newline, worked target."""
        return f"{self.prompt}\n{self.target}\n"


def make_task(kind: str, seed: int) -> Task:
    """Generate the task `kind` from `seed`; the seed alone fixes every choice."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    rng = random.Random(seed)
    if kind == "arithmetic":
        return _arithmetic(rng, seed)
    if kind == "sorting":
        return _sorting(rng, seed)
    if kind == "strings":
        return _strings(rng, seed)
    return _programs(rng, seed)


# --------------------------------------------------------------------------- arithmetic


def _column_digits(value: int, width: int) -> list[int]:
    """The decimal digits of `value` from least to most significant, zero padded."""
    return [int(char) for char in str(value).zfill(width)][::-1]


def _add_trace(a: int, b: int) -> str:
    width = max(len(str(a)), len(str(b)))
    da, db = _column_digits(a, width), _column_digits(b, width)
    lines = []
    carry = 0
    for column in range(width):
        entered = carry
        total = da[column] + db[column] + entered
        digit, carry = total % 10, total // 10
        lines.append(
            f"c{column}: {da[column]}+{db[column]}+{entered}={total} -> {digit} carry {carry}"
        )
    if carry:
        lines.append(f"c{width}: 0+0+{carry}={carry} -> {carry} carry 0")
    lines.append(f"answer: {a + b}")
    return "\n".join(lines)


def _sub_trace(a: int, b: int) -> str:
    width = max(len(str(a)), len(str(b)))
    da, db = _column_digits(a, width), _column_digits(b, width)
    lines = []
    borrow = 0
    for column in range(width):
        entered = borrow
        raw = da[column] - db[column] - entered
        digit = raw % 10
        borrow = int(raw < 0)
        lines.append(
            f"c{column}: {da[column]}-{db[column]}-{entered}={raw} -> {digit} borrow {borrow}"
        )
    lines.append(f"answer: {a - b}")
    return "\n".join(lines)


def _mul_trace(a: int, b: int) -> str:
    da = _column_digits(a, len(str(a)))
    db = _column_digits(b, len(str(b)))
    lines = []
    partials = []
    for position, digit in enumerate(db):
        lines.append(f"p{position} d{digit}")
        carry = 0
        for index, top in enumerate(da):
            entered = carry
            total = top * digit + entered
            out, carry = total % 10, total // 10
            lines.append(f"p{position}.{index}: {top}*{digit}+{entered}={total} -> {out} c{carry}")
        if carry:
            lines.append(f"p{position}.{len(da)}: 0*{digit}+{carry}={carry} -> {carry} c0")
        partial = a * digit * 10**position
        partials.append(partial)
        lines.append(f"p{position}: {partial}")
    lines.append("sum: " + "+".join(str(part) for part in partials) + f"={sum(partials)}")
    lines.append(f"answer: {a * b}")
    return "\n".join(lines)


def _arithmetic(rng: random.Random, seed: int) -> Task:
    op = rng.choices(("add", "sub", "mul"), weights=(4, 3, 3))[0]
    width_a = rng.randint(1, 6)
    width_b = rng.randint(1, 6)
    a = rng.randint(10 ** (width_a - 1), 10**width_a - 1)
    b = rng.randint(10 ** (width_b - 1), 10**width_b - 1)
    if op == "sub" and b > a:
        a, b = b, a
    if op == "add":
        target = _add_trace(a, b)
    elif op == "sub":
        target = _sub_trace(a, b)
    else:
        target = _mul_trace(a, b)
    return Task(
        kind="arithmetic",
        subtask=op,
        seed=seed,
        prompt=f"{op} {a} {b}",
        target=target,
        schema=f"{op}:{len(str(a))}x{len(str(b))}",
    )


# --------------------------------------------------------------------------- sorting


def _sorting(rng: random.Random, seed: int) -> Task:
    length = rng.randint(5, 20)
    values = [rng.randint(-99, 99) for _ in range(length)]
    arr = list(values)
    lines = []
    for index in range(1, length):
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
    return Task(
        kind="sorting",
        subtask="insertion",
        seed=seed,
        prompt="insertion-sort " + " ".join(str(value) for value in values),
        target="\n".join(lines),
        schema=f"n{length}",
    )


# --------------------------------------------------------------------------- strings


def _random_string(rng: random.Random, length: int) -> str:
    return "".join(rng.choice(ALPHABET) for _ in range(length))


def _reverse(rng: random.Random, seed: int) -> Task:
    length = rng.randint(5, 24)
    text = _random_string(rng, length)
    if text == text[::-1]:
        text = text[: length - 1] + ("a" if text[-1] != "a" else "b")
    arr = list(text)
    lines = []
    for index in range(length // 2):
        other = length - 1 - index
        lines.append(f"swap {index} {other} {arr[index]}/{arr[other]}")
        arr[index], arr[other] = arr[other], arr[index]
    lines.append("out: " + "".join(arr))
    return Task(
        "strings", "reverse", seed, f"reverse {text}", "\n".join(lines), f"reverse:{length}"
    )


def _palindrome(rng: random.Random, seed: int) -> Task:
    length = rng.randint(5, 24)
    if rng.random() < 0.5:
        half = _random_string(rng, length // 2)
        middle = rng.choice(ALPHABET) if length % 2 else ""
        text = half + middle + half[::-1]
    else:
        text = _random_string(rng, length)
        if text == text[::-1]:
            text = text[: length - 1] + ("a" if text[-1] != "a" else "b")
    lines = []
    verdict = True
    for index in range(length // 2):
        other = length - 1 - index
        equal = text[index] == text[other]
        verdict = verdict and equal
        lines.append(f"cmp {index} {other}: {text[index]}/{text[other]} {str(equal).lower()}")
    if length % 2:
        lines.append(f"mid {length // 2} {text[length // 2]}")
    lines.append(f"out: {str(verdict).lower()}")
    return Task(
        "strings",
        "palindrome",
        seed,
        f"palindrome {text}",
        "\n".join(lines),
        f"palindrome:{length}",
    )


def _runs(rng: random.Random) -> list[tuple[int, str]]:
    runs: list[tuple[int, str]] = []
    length = 0
    previous = ""
    while length < 4 or (length < 24 and rng.random() < 0.75):
        char = rng.choice(ALPHABET)
        while char == previous:
            char = rng.choice(ALPHABET)
        count = rng.randint(1, 5)
        if length + count > 24:
            count = 24 - length
        if count <= 0:
            break
        runs.append((count, char))
        previous = char
        length += count
    return runs


def _rle_encode(rng: random.Random, seed: int) -> Task:
    runs = _runs(rng)
    text = "".join(char * count for count, char in runs)
    lines = []
    start = 0
    encoded = []
    for count, char in runs:
        lines.append(f"run {start} {start + count} {char}: {count}{char}")
        encoded.append(f"{count}{char}")
        start += count
    lines.append("out: " + "".join(encoded))
    return Task(
        "strings", "rle-encode", seed, f"rle-encode {text}", "\n".join(lines), f"rle:{len(text)}"
    )


def _rle_decode(rng: random.Random, seed: int) -> Task:
    runs = _runs(rng)
    encoded = "".join(f"{count}{char}" for count, char in runs)
    lines = []
    expanded = []
    for count, char in runs:
        lines.append(f"run {count} {char}: {char * count}")
        expanded.append(char * count)
    lines.append("out: " + "".join(expanded))
    return Task(
        "strings",
        "rle-decode",
        seed,
        f"rle-decode {encoded}",
        "\n".join(lines),
        f"rle-decode:{len(encoded)}",
    )


def _balanced_text(rng: random.Random) -> str:
    stack: list[str] = []
    chars: list[str] = []
    for _ in range(rng.randint(3, 12)):
        if stack and (len(stack) >= 6 or rng.random() < 0.55):
            opening = stack.pop()
            chars.append(BRACKETS[opening])
        else:
            opening = rng.choice(list(BRACKETS))
            stack.append(opening)
            chars.append(opening)
    while stack:
        chars.append(BRACKETS[stack.pop()])
    return "".join(chars)


def _broken(rng: random.Random, text: str) -> str:
    chars = list(text)
    choice = rng.randrange(3)
    if choice == 0 and chars:
        index = rng.randrange(len(chars))
        chars[index] = rng.choice("()[]{}")
    elif choice == 1 and len(chars) > 1:
        del chars[rng.randrange(len(chars))]
    else:
        chars.insert(rng.randrange(len(chars) + 1), rng.choice(")]}"))
    return "".join(chars)


def _balanced_trace(text: str) -> tuple[str, bool]:
    stack: list[str] = []
    lines = []
    for index, char in enumerate(text):
        if char in BRACKETS:
            stack.append(char)
            lines.append(f"{index} {char} push")
        elif not stack:
            lines.append(f"{index} {char} fail expected none")
            lines.append(f"rest {text[index + 1 :]}")
            return "\n".join([*lines, "out: false"]), False
        elif BRACKETS[stack[-1]] == char:
            opening = stack.pop()
            lines.append(f"{index} {char} pop {opening}")
        else:
            lines.append(f"{index} {char} fail expected {stack[-1]}")
            lines.append(f"rest {text[index + 1 :]}")
            return "\n".join([*lines, "out: false"]), False
    if stack:
        lines.append("end fail open " + "".join(stack))
        return "\n".join([*lines, "out: false"]), False
    lines.append("out: true")
    return "\n".join(lines), True


def _balanced(rng: random.Random, seed: int) -> Task:
    text = _balanced_text(rng)
    if rng.random() < 0.5:
        text = _broken(rng, text)
        target, verdict = _balanced_trace(text)
        if verdict:
            #: A mutation can leave the string balanced; append an opener so the
            #: invalid half is genuinely invalid and the verdict split stays at 50/50.
            text += "("
            target, verdict = _balanced_trace(text)
    else:
        target, verdict = _balanced_trace(text)
    return Task(
        "strings",
        "balanced",
        seed,
        f"balanced {text}",
        target,
        f"balanced:{len(text)}:{verdict}",
    )


def _strings(rng: random.Random, seed: int) -> Task:
    builders = (_reverse, _palindrome, _rle_encode, _rle_decode, _balanced)
    return builders[rng.randrange(len(builders))](rng, seed)


# --------------------------------------------------------------------------- tiny programs


def _tokenize(expression: str) -> list[str]:
    tokens = []
    index = 0
    while index < len(expression):
        char = expression[index]
        if char.isspace():
            index += 1
        elif char.isdigit():
            end = index
            while end < len(expression) and expression[end].isdigit():
                end += 1
            tokens.append(expression[index:end])
            index = end
        elif char.isalpha():
            end = index
            while end < len(expression) and expression[end].isalnum():
                end += 1
            tokens.append(expression[index:end])
            index = end
        elif char in "+-*()":
            tokens.append(char)
            index += 1
        else:
            raise ValueError(f"bad character {char!r} in expression {expression!r}")
    return tokens


def _parse_expression(tokens: list[str], position: int) -> tuple[tuple, int]:
    value, position = _parse_term(tokens, position)
    while position < len(tokens) and tokens[position] in "+-":
        operator = tokens[position]
        right, position = _parse_term(tokens, position + 1)
        value = (operator, value, right)
    return value, position


def _parse_term(tokens: list[str], position: int) -> tuple[tuple, int]:
    value, position = _parse_factor(tokens, position)
    while position < len(tokens) and tokens[position] == "*":
        right, position = _parse_factor(tokens, position + 1)
        value = ("*", value, right)
    return value, position


def _parse_factor(tokens: list[str], position: int) -> tuple[tuple, int]:
    if position >= len(tokens):
        raise ValueError("unexpected end of expression")
    token = tokens[position]
    if token == "(":
        value, position = _parse_expression(tokens, position + 1)
        if position >= len(tokens) or tokens[position] != ")":
            raise ValueError("missing closing parenthesis")
        return value, position + 1
    if token == "-":
        value, position = _parse_factor(tokens, position + 1)
        return ("neg", value), position
    if token.isdigit():
        return ("int", int(token)), position + 1
    if token.isalpha():
        return ("var", token), position + 1
    raise ValueError(f"unexpected token {token!r}")


def parse_program(source: str) -> list[tuple]:
    """Parse a program into `(assign, name, expr)`, `(repeat, n, body)`, `(print, name)`."""
    lines = [line.strip() for line in source.splitlines() if line.strip()]
    statements, position = _parse_block(lines, 0, stop_at_end=False)
    if position != len(lines):
        raise ValueError("trailing lines")
    return statements


def _parse_block(lines: list[str], position: int, stop_at_end: bool) -> tuple[list[tuple], int]:
    statements: list[tuple] = []
    while position < len(lines):
        line = lines[position]
        if line == "end":
            if not stop_at_end:
                raise ValueError("unexpected end")
            return statements, position + 1
        if line.startswith("repeat "):
            bound = int(line.split()[1])
            if not 1 <= bound <= 3:
                raise ValueError(f"loop bound {bound} outside 1..3")
            body, position = _parse_block(lines, position + 1, stop_at_end=True)
            statements.append(("repeat", bound, body))
            continue
        if line.startswith("print "):
            statements.append(("print", line.split()[1]))
            position += 1
            continue
        name, equals, expression = line.partition("=")
        if not equals:
            raise ValueError(f"bad statement {line!r}")
        name = name.strip()
        if not name.isidentifier():
            raise ValueError(f"bad variable {name!r}")
        tokens = _tokenize(expression)
        value, end = _parse_expression(tokens, 0)
        if end != len(tokens):
            raise ValueError(f"trailing tokens in {expression!r}")
        statements.append(("assign", name, value))
        position += 1
    if stop_at_end:
        raise ValueError("missing end")
    return statements, position


def _evaluate(expression: tuple, environment: dict[str, int]) -> int:
    tag = expression[0]
    if tag == "int":
        return expression[1]
    if tag == "var":
        if expression[1] not in environment:
            raise ValueError(f"unbound variable {expression[1]!r}")
        return environment[expression[1]]
    if tag == "neg":
        return -_evaluate(expression[1], environment)
    left = _evaluate(expression[1], environment)
    right = _evaluate(expression[2], environment)
    if tag == "+":
        return left + right
    if tag == "-":
        return left - right
    return left * right


def execute_program(
    statements: list[tuple], limit: int = 200
) -> tuple[list[str], dict[str, int], int]:
    """Run a parsed program, returning its trace, final environment, and step count."""
    trace: list[str] = []
    environment: dict[str, int] = {}
    steps = 0

    def run(block: list[tuple]) -> None:
        nonlocal steps
        for statement in block:
            steps += 1
            if steps > limit:
                raise ValueError(f"step limit {limit} exceeded")
            if statement[0] == "assign":
                value = _evaluate(statement[2], environment)
                environment[statement[1]] = value
                trace.append(f"{statement[1]}={value}")
            elif statement[0] == "print":
                trace.append(f"out {environment[statement[1]]}")
            else:
                for iteration in range(1, statement[1] + 1):
                    steps += 1
                    if steps > limit:
                        raise ValueError(f"step limit {limit} exceeded")
                    trace.append(f"loop {iteration}")
                    run(statement[2])

    run(statements)
    return trace, environment, steps


def _render(statements: list[tuple], indent: int = 0) -> list[str]:
    lines = []
    pad = "  " * indent
    for statement in statements:
        if statement[0] == "assign":
            lines.append(f"{pad}{statement[1]} = {_render_expression(statement[2])}")
        elif statement[0] == "print":
            lines.append(f"{pad}print {statement[1]}")
        else:
            lines.append(f"{pad}repeat {statement[1]}")
            lines.extend(_render(statement[2], indent + 1))
            lines.append(f"{pad}end")
    return lines


def _render_expression(expression: tuple) -> str:
    tag = expression[0]
    if tag == "int":
        return str(expression[1])
    if tag == "var":
        return expression[1]
    if tag == "neg":
        return f"-{_render_expression(expression[1])}"
    return f"({_render_expression(expression[1])} {tag} {_render_expression(expression[2])})"


def _program_expression(rng: random.Random, names: list[str], depth: int) -> tuple:
    if depth == 0 or rng.random() < 0.35:
        if names and rng.random() < 0.6:
            return ("var", rng.choice(names))
        return ("int", rng.randint(1, 9))
    operator = rng.choice(("+", "-", "*"))
    return (
        operator,
        _program_expression(rng, names, depth - 1),
        _program_expression(rng, names, depth - 1),
    )


def _programs(rng: random.Random, seed: int) -> Task:
    for _ in range(100):
        variables = ["x", "y"] + (["z"] if rng.random() < 0.4 else [])
        assigned: list[str] = []
        statements: list[tuple] = []
        for _ in range(rng.randint(1, 2)):
            name = rng.choice(variables)
            statements.append(("assign", name, _program_expression(rng, assigned, 2)))
            if name not in assigned:
                assigned.append(name)
        bound = rng.randint(1, 3)
        body = []
        for _ in range(rng.randint(1, 3)):
            name = rng.choice(variables)
            body.append(("assign", name, _program_expression(rng, assigned, 2)))
            if name not in assigned:
                assigned.append(name)
        statements.append(("repeat", bound, body))
        for _ in range(rng.randint(1, 2)):
            name = rng.choice(variables)
            statements.append(("assign", name, _program_expression(rng, assigned, 2)))
            if name not in assigned:
                assigned.append(name)
        printed = rng.choice(assigned)
        statements.append(("print", printed))
        source = "\n".join(_render(statements))
        try:
            trace, environment, steps = execute_program(parse_program(source))
        except ValueError:
            continue
        if steps > 80 or any(abs(value) > 10**7 for value in environment.values()):
            continue
        return Task(
            kind="programs",
            subtask="bounded-loop",
            seed=seed,
            prompt=source,
            target="\n".join(trace),
            schema=f"vars{len(variables)}:loop{bound}:steps{steps}",
        )
    raise RuntimeError("could not generate a bounded program")

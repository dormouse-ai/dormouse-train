"""Exact-match reasoning probe for the verified-value arms.

Long tasks are generated at widths the corpus does not train on (16-digit add/sub,
32-element insertion sort, 64-character brackets and palindrome), plus the largest
in-distribution held-out documents from `verified/heldout.bin`. A task is correct when
the final answer line decoded greedily equals the reference answer. The shuffled key
repeats the score against another task's answer: if it lands near the real number, the
answer field carries no signal.

    python tools/verified_value_reason.py --config runs/verified_value/configs/v2.toml \
        --ckpt runs/verified_value/v2/ckpt.pt --long-tasks 24 --sort32-tasks 8
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from verified.tasks import Task, _add_trace, _balanced_trace, _sub_trace

from dormouse_train.config_load import load_config
from dormouse_train.model.decode import DecodeSession
from dormouse_train.model.kda import KDA
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.checkpoint import load

HELDOUT = Path("/mnt/e43497ab-0ff2-45b4-b45f-28de3339a53e/verified/heldout.bin")
ANSWER = re.compile(r"answer:\s*(-?\d+)")
SORTED = re.compile(r"sorted:\s*(.*)")
OUT = re.compile(r"out:\s*(true|false)")
BRACKETS = {"(": ")", "[": "]", "{": "}"}
ALPHABET = "abcdefghij"


def insertion_trace(values: list[int]) -> str:
    """The reference trace, the same construction as `verified.tasks._sorting`."""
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
    return "\n".join(lines)


def palindrome_trace(text: str) -> str:
    """The reference trace, the same construction as `verified.tasks._palindrome`."""
    lines = []
    verdict = True
    for index in range(len(text) // 2):
        other = len(text) - 1 - index
        equal = text[index] == text[other]
        verdict = verdict and equal
        lines.append(f"cmp {index} {other}: {text[index]}/{text[other]} {str(equal).lower()}")
    if len(text) % 2:
        lines.append(f"mid {len(text) // 2} {text[len(text) // 2]}")
    lines.append(f"out: {str(verdict).lower()}")
    return "\n".join(lines)


def bracket_text(rng: random.Random, length: int, balanced: bool) -> str:
    """A balanced string of `length` characters, or one mutation of it."""
    chars: list[str] = []
    stack: list[str] = []
    while len(chars) < length:
        remaining = length - len(chars)
        if stack and (len(stack) == remaining or rng.random() < 0.55):
            chars.append(BRACKETS[stack.pop()])
        else:
            opening = rng.choice(list(BRACKETS))
            stack.append(opening)
            chars.append(opening)
    text = "".join(chars[:length])
    if balanced:
        return text
    #: One of the three mutations `verified.tasks._broken` uses.
    option = rng.randrange(3)
    if option == 0:
        index = rng.randrange(len(text))
        text = text[:index] + rng.choice("()[]{}") + text[index + 1 :]
    elif option == 1 and len(text) > 1:
        index = rng.randrange(len(text))
        text = text[:index] + text[index + 1 :]
    else:
        index = rng.randrange(len(text) + 1)
        text = text[:index] + rng.choice(")]}") + text[index:]
    if _balanced_trace(text)[1]:
        text += "("
    return text


def long_task(family: str, rng: random.Random, seed: int) -> Task:
    """One task at the requested long width."""
    if family == "arith16":
        a = rng.randint(10**15, 10**16 - 1)
        b = rng.randint(10**15, 10**16 - 1)
        op = "add" if rng.random() < 0.5 else "sub"
        if op == "sub" and b > a:
            a, b = b, a
        return Task(
            "arithmetic",
            op,
            seed,
            f"{op} {a} {b}",
            _add_trace(a, b) if op == "add" else _sub_trace(a, b),
            f"{op}:16",
        )
    if family == "sort32":
        values = [rng.randint(-99, 99) for _ in range(32)]
        return Task(
            "sorting",
            "insertion",
            seed,
            "insertion-sort " + " ".join(str(value) for value in values),
            insertion_trace(values),
            "n32",
        )
    if family == "brackets64":
        text = bracket_text(rng, 64, balanced=rng.random() < 0.5)
        target, _ = _balanced_trace(text)
        return Task("strings", "balanced", seed, f"balanced {text}", target, "balanced:64")
    if family == "palindrome64":
        if rng.random() < 0.5:
            half = "".join(rng.choice(ALPHABET) for _ in range(32))
            text = half + half[::-1]
        else:
            text = "".join(rng.choice(ALPHABET) for _ in range(64))
            if text == text[::-1]:
                text = text[:-1] + ("a" if text[-1] != "a" else "b")
        return Task(
            "strings",
            "palindrome",
            seed,
            f"palindrome {text}",
            palindrome_trace(text),
            "palindrome:64",
        )
    raise ValueError(family)


def expected_answer(family: str, target: str) -> object:
    if family == "arith16":
        return int(ANSWER.findall(target)[-1])
    if family == "sort32":
        return tuple(int(value) for value in SORTED.findall(target)[-1].split())
    return OUT.findall(target)[-1] == "true"


def parsed(family: str, text: str) -> object | None:
    if family == "arith16":
        found = ANSWER.findall(text)
        return int(found[-1]) if found else None
    if family == "sort32":
        found = SORTED.findall(text)
        return tuple(int(value) for value in found[-1].split()) if found else None
    found = OUT.findall(text)
    return found[-1] == "true" if found else None


def heldout_docs(kind: str, size: int) -> list[tuple[str, str]]:
    """`(prompt, target)` pairs from the real held-out split at the requested size."""
    data = np.fromfile(HELDOUT, dtype=np.uint16)
    ends = np.flatnonzero(data == 0) + 1
    starts = np.concatenate(([0], ends[:-1]))
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    rows: list[tuple[str, str]] = []
    for start, end in zip(starts, ends, strict=True):
        text = tokenizer.decode(data[start:end].tolist()).strip()
        if "\n" not in text:
            continue
        prompt, target = text.split("\n", 1)
        head = prompt.split()
        if kind == "arith6" and head[0] in ("add", "sub") and max(len(x) for x in head[1:]) == 6:
            rows.append((prompt, target))
        elif kind == "sort18" and head[0] == "insertion-sort" and len(head) == 19:
            if len(tokenizer.encode(text).ids) <= 2000:
                rows.append((prompt, target))
        elif (kind == "palindrome24" and head[0] == "palindrome" and len(head[1]) == 24) or (
            kind == "brackets18" and head[0] == "balanced" and 16 <= len(head[1]) <= 18
        ):
            rows.append((prompt, target))
        if len(rows) >= size:
            break
    return rows


TOKENIZER = Path("/home/sehaxe/dormouse2/app/data-prep-2h/tokenizer32k.json")


@torch.no_grad()
def generate(
    model: DormouseModel,
    tokenizer: Tokenizer,
    prompt: str,
    max_new: int,
) -> tuple[str, int]:
    """Greedy continuation of `prompt` through the incremental decoder.

    `DecodeSession.prefill` runs one KDA call over the prompt and refuses a length that
    does not tile the trained chunk. The chunk size only decides how the same exact
    recurrence is split, so the prompt is prefilled with the chunk set to its own
    length and restored immediately; the carried state is identical, and no pad token
    ever enters the state.
    """
    device = next(model.parameters()).device
    ids = torch.tensor([tokenizer.encode(prompt + "\n").ids], device=device)
    prompt_len = ids.shape[1]
    window = min(2048, prompt_len + max_new)
    session = DecodeSession(model, max_seq=window)
    if device.type == "cuda":
        session.capture()
    geometry = [
        (block.attn.chunk, block.attn.gamma)
        for block in model.blocks
        if isinstance(block.attn, KDA)
    ]
    for block in model.blocks:
        if isinstance(block.attn, KDA):
            block.attn.chunk = prompt_len
            block.attn.gamma = prompt_len
    try:
        session.prefill(ids)
    finally:
        index = 0
        for block in model.blocks:
            if isinstance(block.attn, KDA):
                block.attn.chunk, block.attn.gamma = geometry[index]
                index += 1
    produced: list[int] = []
    for _ in range(min(max_new, window - prompt_len)):
        token = int(session.token.item())
        if token == 0:
            break
        produced.append(token)
        session.step()
    return tokenizer.decode(produced), len(produced)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--long-tasks", type=int, default=24)
    parser.add_argument("--sort32-tasks", type=int, default=8)
    parser.add_argument("--short-tasks", type=int, default=12)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = load_config(args.config)
    checkpoint = load(args.ckpt)
    device = torch.device(args.device)
    model = DormouseModel(config.model).to(device)
    model.load_state_dict(checkpoint.model)
    model.eval()
    tokenizer = Tokenizer.from_file(str(config.data.tokenizer))

    plan: list[tuple[str, str, str, str, int]] = []
    rng = random.Random(7001)
    for family, count, max_new in (
        ("arith16", args.long_tasks, 420),
        ("sort32", args.sort32_tasks, 2048),
        ("brackets64", args.long_tasks * 2, 520),
        ("palindrome64", args.long_tasks * 2, 620),
    ):
        for index in range(count):
            task = long_task(family, rng, (1 << 62) | (0xB000 << 20) | index)
            plan.append((family, "long", task.prompt, task.target, max_new))
    for kind, max_new in (
        ("arith6", 420),
        ("sort18", 1900),
        ("brackets18", 520),
        ("palindrome24", 620),
    ):
        for prompt, target in heldout_docs(kind, args.short_tasks):
            plan.append((kind, "short", prompt, target, max_new))

    rows: list[dict[str, object]] = []
    for family, band, prompt, target, max_new in plan:
        text, generated = generate(model, tokenizer, prompt, max_new)
        key = "arith16" if family == "arith6" else "sort32" if family == "sort18" else family
        rows.append(
            {
                "family": family,
                "band": band,
                "prompt": prompt,
                "expected": expected_answer(key, target),
                "got": parsed(key, text),
                "generated_tokens": generated,
                "trace_exact": text.strip() == target.strip(),
                "text": text,
            }
        )

    summary: dict[str, object] = {
        "checkpoint": str(args.ckpt),
        "step": int(checkpoint.step),
        "families": {},
    }
    for family in dict.fromkeys(row["family"] for row in rows):
        subset = [row for row in rows if row["family"] == family]
        shuffled = [row["expected"] for row in subset]
        random.Random(99).shuffle(shuffled)
        summary["families"][family] = {
            "tasks": len(subset),
            "answer_exact": sum(row["got"] == row["expected"] for row in subset),
            "trace_exact": sum(bool(row["trace_exact"]) for row in subset),
            "shuffled_exact": sum(
                row["got"] == key for row, key in zip(subset, shuffled, strict=True)
            ),
            "mean_generated_tokens": round(
                sum(int(row["generated_tokens"]) for row in subset) / len(subset), 1
            ),
            "sample": subset[0]["text"][:200],
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

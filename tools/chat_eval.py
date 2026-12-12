"""Greedy chat evaluation of the merged SFT checkpoint.

No judge. The numbers are stop-token rate and the fraction of duplicate 16-grams among
all the 16-grams the replies produced, pooled over the set rather than averaged per
reply; the samples are printed verbatim so a human can read them.
The last block is the same chat prompts after a completed tool episode, because tool SFT
can teach the format and destroy conversation.

A chat result is accepted only as `short_rate`, `repetition_rate_16`,
`any_repeat_rate`, `duplicate_completion_rate` and the median length. Never report the
mean length of a set that contains budget-hits: a loop that hits the token budget is not
a long answer, and averaging it hides the loop inside a plausible number. On Dec 10 the
stop-rows run reported `mean_tokens 62.1` over 12 budget-hits; the median was 96 and 12
of 13 judged replies repeated a 16-gram.

    python tools/chat_eval.py --config configs/sft_merged.toml \
        --checkpoint runs/sft_merged/ckpt.pt --label merged
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "agentic"))

from evaluate import SYSTEM, AgentSession  # noqa: E402
from protocol import serialize_tool_call  # noqa: E402

from dormouse_train.config_load import load_config  # noqa: E402
from dormouse_train.data.sft import render_chat  # noqa: E402
from dormouse_train.model.model import DormouseModel  # noqa: E402
from dormouse_train.train.checkpoint import warm_start  # noqa: E402

K = 16

#: The instructions every held-out prompt is asked under. No terminator and no marker:
#: the model stops by learning `<|end|>`, and a magic string would leak the eval format.
CHAT_SYSTEM = (
    "You are a helpful assistant. Answer the user directly, in the same language as the "
    "question, and stop when the answer is complete."
)


def repetition_counts(ids: list[int]) -> tuple[int, int]:
    """Duplicate 16-gram occurrences and total 16-grams in one reply.

    The pair is what lets the set rate pool grams instead of averaging per-reply rates:
    a 20-token reply offers 5 grams, a 192-token reply offers 177.
    """
    if len(ids) < K:
        return 0, 0
    seen: set[tuple[int, ...]] = set()
    duplicates = 0
    total = 0
    for start in range(len(ids) - K + 1):
        gram = tuple(ids[start : start + K])
        total += 1
        if gram in seen:
            duplicates += 1
        else:
            seen.add(gram)
    return duplicates, total


def repetition(ids: list[int]) -> tuple[float, bool]:
    """Fraction of 16-gram occurrences that repeat an earlier one; any-repeat flag."""
    duplicates, total = repetition_counts(ids)
    return (duplicates / total if total else 0.0, duplicates > 0)


def duplicate_completion_rate(completions: list[list[int]]) -> float | None:
    """Fraction of completions that repeat an earlier completion, or None when empty.

    Set-level, so a 4-token reply counts even though it has no 16-gram to judge.
    """
    seen: set[tuple[int, ...]] = set()
    duplicates = 0
    for ids in completions:
        key = tuple(ids)
        if key in seen:
            duplicates += 1
        else:
            seen.add(key)
    return duplicates / len(completions) if completions else None


def completion_flags(produced: list[int]) -> dict[str, Any]:
    """Per-reply metrics; a reply below one 16-gram is short, not a clean 0.0."""
    short = len(produced) < K
    duplicate, repeated = repetition(produced)
    return {
        "tokens": len(produced),
        "short": short,
        "rep16": None if short else round(duplicate, 4),
        "repeated16": None if short else repeated,
    }


def decode(
    session: AgentSession, logits: torch.Tensor, tok: Any, end_ids: list[int], budget: int
) -> tuple[list[int], bool, bool]:
    """Greedy decode; return (ids, saw_end, saw_user)."""
    produced: list[int] = []
    saw_end = False
    saw_user = False
    for _ in range(budget):
        nxt = int(logits[0, -1].float().argmax())
        produced.append(nxt)
        if len(produced) >= len(end_ids) and produced[-len(end_ids) :] == end_ids:
            saw_end = True
            break
        tail = tok.decode(produced[-12:], skip_special_tokens=False)
        if "<|user|>" in tail or "<|system|>" in tail:
            saw_user = True
            break
        session.token.copy_(torch.tensor([[nxt]], device=logits.device))
        with torch.no_grad():
            logits = session._step()[:, -1:]
        session.pos.add_(1)
    return produced, saw_end, saw_user


def reply(
    model: DormouseModel,
    config: Any,
    tok: Any,
    messages: list[dict[str, str]],
    end_ids: list[int],
    budget: int,
) -> dict[str, Any]:
    prompt = render_chat(messages)
    ids = tok.encode(prompt, add_special_tokens=False).ids[-int(config.model.seq_len) :]
    session = AgentSession(model, max_seq=int(config.model.seq_len), batch=1)
    #: The model's own device, not a literal: the CPU rehearsal runs this file.
    logits = session.prefill(torch.tensor([ids], device=next(model.parameters()).device))
    produced, saw_end, saw_user = decode(session, logits, tok, end_ids, budget)
    text = tok.decode(produced, skip_special_tokens=False)
    for marker in ("<|end|>", "<|user|>", "<|system|>"):
        text = text.split(marker, 1)[0]
    flags = completion_flags(produced)
    return {
        "text": text.strip(),
        "stopped": saw_end,
        "ran_into_role": saw_user,
        "ids": produced,
        **flags,
    }


def _rate(part: int, whole: int) -> float | None:
    """A rate over zero items is unknown, not zero."""
    return round(part / whole, 4) if whole else None


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The gate: short/repeat/duplicate rates plus the median length, never the mean.

    A budget-hit is a loop, not a long answer, so its length is the harness limit and the
    mean rises with the loop count. The median stays at the budget and exposes it.
    """
    judged = [row for row in rows if row["rep16"] is not None]
    #: Pooled grams, not the mean of per-reply rates: a 20-token reply has 5 grams and a
    #: 192-token reply has 177, so averaging replies lets the short one dominate.
    duplicate_grams = sum(repetition_counts(row["ids"])[0] for row in judged)
    grams = sum(repetition_counts(row["ids"])[1] for row in judged)
    duplicate = duplicate_completion_rate([row["ids"] for row in rows])
    return {
        "prompts": len(rows),
        "stop_rate": _rate(sum(row["stopped"] for row in rows), len(rows)),
        "short_rate": _rate(sum(row["short"] for row in rows), len(rows)),
        "duplicate_completion_rate": None if duplicate is None else round(duplicate, 4),
        "repetition_rate_16": _rate(duplicate_grams, grams),
        "any_repeat_rate": _rate(sum(row["repeated16"] for row in judged), len(judged)),
        #: An empty set has no median. 0.0 would claim every reply was zero tokens; a
        #: renderer prints `—` for the absence.
        "median_tokens": (
            round(statistics.median([row["tokens"] for row in rows]), 1) if rows else None
        ),
    }


def summary_lines(summary: dict[str, Any]) -> list[str]:
    """One `key: value` line per metric; a missing median is `—`, not a length."""
    return [f"- {key}: {'—' if value is None else value}" for key, value in summary.items()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "sft_merged.toml")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs/sft_merged/ckpt.pt")
    parser.add_argument("--prompts", type=Path, default=ROOT / "data-chat" / "chat_heldout.jsonl")
    parser.add_argument(
        "--tasks", type=Path, default=ROOT / "data-agentic" / "tasks" / "tasks.jsonl"
    )
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--post-tool", type=int, default=10)
    parser.add_argument("--tokens", type=int, default=192)
    parser.add_argument("--label", default="merged")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "sft_merged")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    config = load_config(args.config)
    #: The optimizer state makes the checkpoint 4.1 GB; only the weights are needed.
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = DormouseModel(config.model)
    #: The base checkpoint has no `head.*`; the format head keeps its zero `up`.
    warm_start(model, checkpoint["model"])
    model.checkpoint_id = str(args.checkpoint)
    del checkpoint
    model.to(args.device)
    model.eval()
    #: One expert and top-1: the capacity slot count is the token count, so decode
    #: avoids materialising an fp32 copy of the whole FFN per step.
    from dormouse_train.model.moe import MoEFFN

    for module in model.modules():
        if isinstance(module, MoEFFN) and module.experts == 1 and module.top_k == 1:
            module._slots = lambda tokens: max(1, tokens)
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(config.data.tokenizer))
    end_ids = tok.encode("<|end|>", add_special_tokens=False).ids

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "chat_eval.partial.jsonl").write_text("")
    rows = [json.loads(line) for line in args.prompts.read_text().splitlines() if line.strip()]
    chat_rows = []
    for row in rows[: args.n]:
        message = row["messages"]
        user = message[0]["content"]
        #: The dataset's own system turns are dropped: the eval asks every prompt the
        #: same way, so a system message in the corpus cannot choose part of the score.
        prompt_messages = [
            {"role": "system", "content": CHAT_SYSTEM},
            {"role": "user", "content": user},
        ]
        result = reply(
            model,
            config,
            tok,
            [*prompt_messages, {"role": "assistant", "content": ""}],
            end_ids,
            args.tokens,
        )
        result["prompt"] = user
        chat_rows.append(result)
        with (out / "chat_eval.partial.jsonl").open("a") as handle:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
        print(
            f"[chat {len(chat_rows)}/{args.n}] stop={result['stopped']} rep={result['rep16']}",
            flush=True,
        )

    tasks = [json.loads(line) for line in args.tasks.read_text().splitlines() if line.strip()]
    task = next(item for item in tasks if item["split"] == "heldout")
    block = serialize_tool_call("shell", {"command": "ls"})
    prefix = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": task["prompt"]},
        {"role": "assistant", "content": "Running the command.\n" + block},
        {"role": "user", "content": "Tool result (exit 0):\nfile.txt"},
        {"role": "assistant", "content": "DONE"},
    ]
    after = []
    for row in rows[args.n : args.n + args.post_tool]:
        user = row["messages"][0]["content"]
        result = reply(
            model,
            config,
            tok,
            [
                *prefix,
                {"role": "user", "content": user},
                {"role": "assistant", "content": ""},
            ],
            end_ids,
            args.tokens,
        )
        result["prompt"] = user
        after.append(result)
        print(f"[after-tool {len(after)}/{args.post_tool}] stop={result['stopped']}", flush=True)

    payload = {
        "label": args.label,
        "checkpoint": str(args.checkpoint),
        "chat": summary(chat_rows),
        "chat_rows": chat_rows,
        "after_tool": summary(after),
        "after_tool_rows": after,
    }
    (out / "chat_eval.json").write_text(json.dumps(payload, indent=1))
    lines = [
        f"# chat eval: {args.label}",
        "",
        "## held-out chat",
        "",
        *summary_lines(payload["chat"]),
        "",
        "## after a tool episode",
        "",
        *summary_lines(payload["after_tool"]),
        "",
    ]
    for group, items in (("chat", chat_rows), ("after-tool", after)):
        lines += [f"## {group} samples", ""]
        for index, item in enumerate(items):
            lines += [
                f"### {index + 1}. stop={item['stopped']} rep16={item['rep16']} "
                f"tokens={item['tokens']}",
                "",
                "**user**",
                "",
                item["prompt"],
                "",
                "**assistant**",
                "",
                "```",
                item["text"],
                "```",
                "",
            ]
    (out / "chat_eval.md").write_text("\n".join(lines))
    print(json.dumps({k: v for k, v in payload.items() if not k.endswith("rows")}, indent=1))


if __name__ == "__main__":
    main()

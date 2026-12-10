"""Greedy chat evaluation of the merged SFT checkpoint.

No judge. The numbers are stop-token rate and the fraction of duplicate 16-grams among
the tokens a reply produced; the samples are printed verbatim so a human can read them.
The last block is the same chat prompts after a completed tool episode, because tool SFT
can teach the format and destroy conversation.

    python tools/chat_eval.py --config configs/sft_merged.toml \
        --checkpoint runs/sft_merged/ckpt.pt --label merged
"""

from __future__ import annotations

import argparse
import json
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

K = 16


def repetition(ids: list[int]) -> tuple[float, bool]:
    """Fraction of 16-gram occurrences that repeat an earlier one; any-repeat flag."""
    if len(ids) < K:
        return 0.0, False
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
    return duplicates / total, duplicates > 0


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
    logits = session.prefill(torch.tensor([ids], device="cuda"))
    produced, saw_end, saw_user = decode(session, logits, tok, end_ids, budget)
    text = tok.decode(produced, skip_special_tokens=False)
    for marker in ("<|end|>", "<|user|>", "<|system|>"):
        text = text.split(marker, 1)[0]
    duplicate, repeated = repetition(produced)
    return {
        "text": text.strip(),
        "tokens": len(produced),
        "stopped": saw_end,
        "ran_into_role": saw_user,
        "rep16": round(duplicate, 4),
        "repeated16": repeated,
    }


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(rows))
    return {
        "prompts": len(rows),
        "stop_rate": round(sum(row["stopped"] for row in rows) / n, 4),
        "repetition_rate_16": round(sum(row["rep16"] for row in rows) / n, 4),
        "any_repeat_rate": round(sum(row["repeated16"] for row in rows) / n, 4),
        "mean_tokens": round(sum(row["tokens"] for row in rows) / n, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "sft_merged.toml")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs/sft_merged/ckpt.pt")
    parser.add_argument("--prompts", type=Path, default=ROOT / "data-merged" / "chat_heldout.jsonl")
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
    model.load_state_dict(checkpoint["model"])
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
        system = next((m["content"] for m in message[:1] if m["role"] == "system"), None)
        prompt_messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": user}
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
        json.dumps(payload["chat"]),
        "",
        "## after a tool episode",
        "",
        json.dumps(payload["after_tool"]),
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

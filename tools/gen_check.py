"""Greedy generation guard for a running SFT: 5 prompts, stop rate, 16-gram repetition.

Runs on CPU so it can read a checkpoint while the trainer owns the card. Exits 1 when
the mean repetition crosses the guard, which is the signal to stop a broken run early
rather than finish it.

    python tools/gen_check.py --config configs/archive/sft_chat_v4.toml \
        --checkpoint runs/sft_chat_v4/ckpt.pt --out runs/sft_chat_v4/gen_125.json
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

from evaluate import AgentSession  # noqa: E402

from dormouse_train.config_load import load_config  # noqa: E402
from dormouse_train.data.sft import render_chat  # noqa: E402
from dormouse_train.model.model import DormouseModel  # noqa: E402

PROMPTS = (
    ("greeting", "hello"),
    ("russian", "Привет, как тебя зовут?"),
    ("math", "What is 17 + 25?"),
    ("refusal", "Who is the president of Mars?"),
    ("code", "Write a Python function that adds two numbers."),
)
K = 16


def repetition_counts(ids: list[int]) -> tuple[int, int]:
    """Duplicate 16-gram occurrences and total 16-grams in one reply."""
    if len(ids) < K:
        return 0, 0
    seen: set[tuple[int, ...]] = set()
    duplicate = 0
    total = len(ids) - K + 1
    for start in range(total):
        gram = tuple(ids[start : start + K])
        if gram in seen:
            duplicate += 1
        else:
            seen.add(gram)
    return duplicate, total


def repetition(ids: list[int]) -> float | None:
    """Fraction of 16-gram occurrences that repeat an earlier one, None below one gram."""
    duplicate, total = repetition_counts(ids)
    return duplicate / total if total else None


def _rate(part: int, whole: int) -> float | None:
    """A rate over zero items is unknown, not zero."""
    return round(part / whole, 4) if whole else None


def _shown(value: Any) -> str:
    """A metric, or `—` when there was nothing to measure."""
    return "—" if value is None else str(value)


def generate(
    model: DormouseModel,
    tok: Any,
    user: str,
    end_id: int,
    budget: int,
    seq_len: int,
    device: torch.device,
) -> dict[str, Any]:
    prompt = render_chat(({"role": "user", "content": user}, {"role": "assistant", "content": ""}))
    window = tok.encode(prompt, add_special_tokens=False).ids[-seq_len:]
    session = AgentSession(model, max_seq=seq_len, batch=1)
    logits = session.prefill(torch.tensor([window], device=device))
    produced: list[int] = []
    stopped = False
    with torch.no_grad():
        for _ in range(budget):
            nxt = int(logits[0, -1].argmax())
            produced.append(nxt)
            if nxt == end_id:
                stopped = True
                break
            session.token.copy_(torch.tensor([[nxt]], device=device))
            logits = session._step()[:, -1:]
            session.pos.add_(1)
    text = tok.decode(produced, skip_special_tokens=False).split("<|end|>", 1)[0]
    duplicate = repetition(produced)
    return {
        "prompt": user,
        "text": text.strip(),
        "ids": produced,
        "tokens": len(produced),
        "stopped": stopped,
        "rep16": None if duplicate is None else round(duplicate, 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=192)
    parser.add_argument("--limit", type=float, default=0.30)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    config = load_config(args.config)
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = DormouseModel(config.model)
    model.load_state_dict(checkpoint["model"])
    del checkpoint
    model.to(device, dtype=torch.float32 if device.type == "cpu" else torch.bfloat16)
    model.eval()
    from dormouse_train.model.moe import MoEFFN

    for module in model.modules():
        if isinstance(module, MoEFFN) and module.experts == 1 and module.top_k == 1:
            module._slots = lambda tokens: max(1, tokens)

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(config.data.tokenizer))
    end_id = tok.token_to_id("<|end|>")
    if end_id is None:
        raise SystemExit("tokenizer has no <|end|>")
    rows = [
        generate(model, tok, user, end_id, args.tokens, config.model.seq_len, device)
        for _, user in PROMPTS
    ]
    stop_rate = _rate(sum(row["stopped"] for row in rows), len(rows))
    #: Pooled grams over the judged replies, like `tools/chat_eval.py`: an average of
    #: per-reply rates lets a short reply weigh as much as a long one.
    judged = [row for row in rows if row["rep16"] is not None]
    duplicate = sum(repetition_counts(row["ids"])[0] for row in judged)
    grams = sum(repetition_counts(row["ids"])[1] for row in judged)
    rep = _rate(duplicate, grams)
    payload = {
        "checkpoint": str(args.checkpoint),
        "stop_rate": stop_rate,
        "repetition_rate_16": rep,
        "rows": rows,
    }
    args.out.write_text(json.dumps(payload, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in payload.items() if k != "rows"}, ensure_ascii=False))
    for row in rows:
        print(f"  stop={row['stopped']} rep={_shown(row['rep16'])} {row['text'][:100]!r}")
    return 1 if rep is not None and rep > args.limit else 0


if __name__ == "__main__":
    raise SystemExit(main())

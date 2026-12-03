"""Score a training checkpoint on the cached benchmark slices, without generating.

Multiple-choice accuracy is read from the log-probability of each option appended to the
prompt, which is one forward per option and needs no sampler. The script is deliberately
small so it can run next to a live training job: batch 1, short context, no gradients.

    python tools/eval_ckpt.py --ckpt runs/flagship_100m_loop2/ckpt.pt \
        --config configs/train_100m_loop2.toml --limit 50
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from dormouse_train.config_load import load_config
from dormouse_train.model.model import DormouseModel

DATA = Path(__file__).resolve().parents[2] / "app" / "eval100m" / "data"
#: HotPotQA is excluded: its only automatic check is a substring match, which scores 1.0
#: for almost any answer and tells us nothing.
BENCHMARKS = {
    "mmlu": "cais__mmlu__all__test__474__100.json",
    "arc_easy": "allenai__ai2_arc__ARC-Easy__test__195__100.json",
}
LETTERS = "ABCD"


def load_rows(name: str) -> list[dict]:
    payload = json.loads((DATA / BENCHMARKS[name]).read_text())
    rows = []
    for row in payload["rows"]:
        item = row["row"]
        if not isinstance(item, dict):
            item = dict(zip([f["name"] for f in payload["features"]], item, strict=False))
        rows.append(item)
    return rows


def build_prompt(bench: str, item: dict) -> str:
    if bench == "hotpotqa":
        question = item.get("question", "")
        context = item.get("context", {})
        titles = context.get("title", []) if isinstance(context, dict) else []
        sentences = context.get("sentences", []) if isinstance(context, dict) else []
        paragraphs = []
        for title, group in zip(titles, sentences, strict=False):
            paragraphs.append(f"{title}: " + " ".join(group))
        body = "\n".join(paragraphs[:4])
        return f"Context:\n{body}\n\nQuestion: {question}\nAnswer:"
    return f"Question: {item['question']}\nAnswer:"


def options_for(bench: str, item: dict) -> list[str]:
    if bench == "hotpotqa":
        return [" " + str(item.get("answer", ""))]
    choices = item["choices"]
    if isinstance(choices, dict):
        choices = choices.get("text") or choices.get("choices") or next(iter(choices.values()))
    return [" " + str(choice) for choice in choices]


def score(model: DormouseModel, prompt: str, option: str, device: str) -> float:
    """Log-probability of `option` given `prompt`, scored on the option's own tokens.

    The prompt and the option are tokenized separately so the boundary is exact: BPE
    joins across a space, and slicing by character length mis-scores every option that
    starts with a multi-character token.
    """
    tok = model.tokenizer  # type: ignore[attr-defined]
    prompt_ids = tok.encode(prompt).ids
    option_ids = tok.encode(option, add_special_tokens=False).ids
    if not option_ids:
        return float("-inf")
    ids = prompt_ids + option_ids
    pad = (-len(ids)) % 64
    padded = torch.tensor([ids + [0] * pad], device=device)
    with torch.no_grad():
        logits = model(padded)
    if not torch.is_tensor(logits):
        logits = logits[0]
    start = len(prompt_ids) - 1
    window = logits[0, start : start + len(option_ids)]
    logp = torch.log_softmax(window, dim=-1)
    targets = torch.tensor(option_ids, device=device)
    return float(logp.gather(1, targets[:, None]).sum())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = load_config(args.config)
    checkpoint = torch.load(args.ckpt, map_location=args.device, weights_only=False)
    model = DormouseModel(config.model).to(args.device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    from tokenizers import Tokenizer

    model.tokenizer = Tokenizer.from_file(str(config.data.tokenizer))  # type: ignore[attr-defined]

    report: dict[str, dict[str, float]] = {}
    for bench in BENCHMARKS:
        rows = load_rows(bench)[: args.limit]
        correct = 0
        for item in rows:
            prompt = build_prompt(bench, item)
            options = options_for(bench, item)
            scores = [score(model, prompt, option, args.device) for option in options]
            picked = int(torch.tensor(scores).argmax())
            gold = item.get("answer", item.get("answerKey"))
            if isinstance(gold, int):
                correct += int(picked == gold)
            elif isinstance(gold, str):
                if bench == "hotpotqa":
                    correct += int(gold.strip().lower() in options[picked].strip().lower())
                else:
                    picked_letter = chr(ord("A") + picked)
                    correct += int(picked_letter == gold.strip().upper())
        report[bench] = {"n": len(rows), "accuracy": round(correct / max(1, len(rows)), 4)}
        print(bench, report[bench], flush=True)
    print(json.dumps({"step": checkpoint.get("step"), "report": report}))


if __name__ == "__main__":
    main()

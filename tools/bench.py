"""One benchmark suite for the checkpoint and for a reference model.

Two kinds of task, scored differently on purpose:

* multiple choice: the option letter with the highest log-probability decides, no
  generation involved, so the number is cheap and stable;
* generative: the model writes an answer and a checker decides, which is the only honest
  way to measure arithmetic or format following.

Every prompt is rendered by one function so our checkpoint and a reference model see the
same text; a comparison is only worth reading when the prompts are identical.

    python tools/bench.py prepare --out data/bench
    python tools/bench.py run --ckpt runs/tsct_scratch/ckpt.pt \
        --config configs/archive/train_100m_tsct.toml --suite data/bench --limit 200
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch

from dormouse_train.config_load import load_config
from dormouse_train.model.model import DormouseModel

#: Hugging Face source, config, split, and the column that holds the answer.
MCQ = {
    "mmlu": ("cais/mmlu", "all", "test", "answer"),
    "arc_easy": ("allenai/ai2_arc", "ARC-Easy", "test", "answerKey"),
    "hellaswag": ("Rowan/hellaswag", "default", "validation", "label"),
    "openbookqa": ("allenai/openbookqa", "main", "test", "answerKey"),
}
LETTERS = "ABCD"

#: Generative suites and how many new tokens each answer may use.
GENERATIVE = {
    "gsm8k": ("openai/gsm8k", "main", "test", 160),
}

INSTRUCTION = "Answer with the letter of the correct option.\n"


def _mcq_prompt(stem: str, options: list[str]) -> str:
    """One format for every multiple-choice task and every model."""
    body = "\n".join(f"{LETTERS[i]}. {text}" for i, text in enumerate(options))
    return f"{INSTRUCTION}{stem}\n{body}\nAnswer:"


def prepare(out: Path, limit: int) -> None:
    """Cache the suites as plain JSON so a run needs no network."""
    from datasets import load_dataset

    out.mkdir(parents=True, exist_ok=True)
    for name, (dataset, config, split, answer_key) in MCQ.items():
        stream = load_dataset(dataset, config, split=split, streaming=True)
        rows = []
        for item in stream:
            if name == "hellaswag":
                stem = item["ctx"]
                options = item["endings"]
                answer = LETTERS[int(item[answer_key])]
            elif name == "openbookqa":
                stem = item["question_stem"]
                options = [text for text in item["choices"]["text"]]
                answer = str(item[answer_key])
            elif name == "arc_easy":
                stem = item["question"]
                options = [text for text in item["choices"]["text"]]
                answer = str(item[answer_key])
            else:
                stem = item["question"]
                options = list(item["choices"])
                answer = LETTERS[int(item[answer_key])]
            rows.append({"stem": stem, "options": options, "answer": answer})
            if len(rows) >= limit:
                break
        (out / f"{name}.json").write_text(json.dumps(rows))
        print(f"{name}: {len(rows)} rows")

    #: The train split is what a self-evolution round samples from; its answers are the
    #: verifier, so the traces are never used as test data.
    stream = load_dataset("openai/gsm8k", "main", split="train", streaming=True)
    train_rows = []
    for item in stream:
        train_rows.append({"question": item["question"], "answer": item["answer"]})
        if len(train_rows) >= limit:
            break
    (out / "gsm8k_train.json").write_text(json.dumps(train_rows))
    print(f"gsm8k_train: {len(train_rows)} rows")

    for name, (dataset, config, split, _tokens) in GENERATIVE.items():
        stream = load_dataset(dataset, config, split=split, streaming=True)
        rows = []
        for item in stream:
            rows.append({"question": item["question"], "answer": item["answer"]})
            if len(rows) >= limit:
                break
        (out / f"{name}.json").write_text(json.dumps(rows))
        print(f"{name}: {len(rows)} rows")


def last_number(text: str) -> str | None:
    """The final number in a completion, commas and currency stripped."""
    found = re.findall(r"-?\d[\d,]*\.?\d*", text.replace("$", ""))
    if not found:
        return None
    return found[-1].replace(",", "").rstrip(".")


def gsm8k_answer(reference: str) -> str | None:
    """Gold answers carry `#### 42`; keep the number that follows it."""
    if "####" not in reference:
        return None
    return last_number(reference.split("####")[-1])


def score_mcq(model: DormouseModel, tokenizer, rows: list[dict], device: str) -> float:
    """Pick the option letter with the highest mean log-probability."""
    correct = 0
    for row in rows:
        prompt = _mcq_prompt(row["stem"], row["options"])
        ids = tokenizer.encode(prompt).ids[-1024:]
        (-len(ids)) % 64
        scores = []
        for letter in LETTERS[: len(row["options"])]:
            seq = ids + list(tokenizer.encode(letter).ids)
            window = seq + [0] * ((-len(seq)) % 64)
            batch = torch.tensor([window], device=device)
            with torch.no_grad():
                logits = model(batch)
            if not torch.is_tensor(logits):
                logits = logits[0]
            #: Score only the letter tokens, at the positions they occupy.
            log_probs = torch.log_softmax(logits[0, len(ids) - 1 : len(seq) - 1].float(), -1)
            targets = torch.tensor(seq[len(ids) :], device=device)
            scores.append(float(log_probs.gather(1, targets[:, None]).mean()))
        pick = LETTERS[max(range(len(scores)), key=lambda i: scores[i])]
        correct += int(pick == row["answer"])
    return correct / len(rows)


def generate(model: DormouseModel, tokenizer, prompt: str, tokens: int, device: str) -> str:
    """Greedy decode with a 64-token tiling window."""
    window = tokenizer.encode(prompt).ids[-2048:]
    eos = tokenizer.token_to_id("<|end|>")
    if eos is None:
        raise SystemExit("tokenizer has no <|end|>")
    out: list[int] = []
    for _ in range(tokens):
        pad = (-len(window)) % 64
        batch = torch.tensor([window + [0] * pad], device=device)
        with torch.no_grad():
            logits = model(batch)
        if not torch.is_tensor(logits):
            logits = logits[0]
        nxt = int(logits[0, len(window) - 1].argmax())
        if nxt == eos:
            break
        out.append(nxt)
        window.append(nxt)
    return tokenizer.decode(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--out", type=Path, default=Path("data/bench"))
    prep.add_argument("--limit", type=int, default=500)
    run = sub.add_parser("run")
    run.add_argument("--ckpt", type=Path, required=True)
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--suite", type=Path, default=Path("data/bench"))
    run.add_argument("--limit", type=int, default=100)
    run.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run.add_argument("--out", type=Path, default=Path("/tmp/opencode/bench.json"))
    args = parser.parse_args()

    if args.command == "prepare":
        prepare(args.out, args.limit)
        return

    config = load_config(args.config)
    checkpoint = torch.load(args.ckpt, map_location=args.device, weights_only=False)
    model = DormouseModel(config.model).to(args.device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(config.data.tokenizer))

    report: dict[str, float] = {}
    for name in MCQ:
        path = args.suite / f"{name}.json"
        if not path.exists():
            continue
        rows = json.loads(path.read_text())[: args.limit]
        report[name] = score_mcq(model, tok, rows, args.device)
    for name, (_d, _c, _s, tokens) in GENERATIVE.items():
        path = args.suite / f"{name}.json"
        if not path.exists():
            continue
        rows = json.loads(path.read_text())[: args.limit]
        hits = 0
        for row in rows:
            text = generate(
                model, tok, f"Question: {row['question']}\nAnswer:", tokens, args.device
            )
            gold = gsm8k_answer(row["answer"])
            hits += int(gold is not None and last_number(text) == gold)
        report[name] = hits / len(rows)

    print(json.dumps({k: round(v, 4) for k, v in report.items()}, indent=1))
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

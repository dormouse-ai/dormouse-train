"""Multiple-choice loglikelihood eval (MMLU-Pro / ARC-Challenge) for a checkpoint.

One forward per option, option log-probability given the prompt (same protocol as
tools/eval_ckpt.py: prompt "Question: ...\\nAnswer:", options scored as text
continuations, no letter prediction, batch 1, no gradients). Model loaded via the
canonical checkpoint.load() with a strict missing/unexpected-key report.

    CUDA_VISIBLE_DEVICES=1 .venv/bin/python tools/eval_mc.py \
        --ckpt runs/sft_posttrain_full_r2/ckpt.pt \
        --config configs/sft_posttrain_full.toml \
        --benchmark mmlu-pro --n 500 --seed 0 --out /tmp/mmlu_pro_full_r2.json
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

from dormouse_train.config_load import load_config
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.checkpoint import load as load_checkpoint


def score_option(model: DormouseModel, prompt: str, option: str, device: str) -> float:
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


def load_items(benchmark: str, n: int, seed: int) -> tuple[list[dict], dict]:
    from datasets import load_dataset

    if benchmark == "mmlu-pro":
        ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
        items = [
            {
                "question": r["question"],
                "options": [str(o) for o in r["options"]],
                "gold": int(r["answer_index"]),
                "category": r["category"],
            }
            for r in ds
        ]
        revision = ds.info.version or "unknown"
    elif benchmark == "arc-challenge":
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        items = []
        for r in ds:
            choices = r["choices"]
            texts = choices["text"]
            labels = choices["label"]
            key = str(r["answerKey"]).strip().upper()
            if key not in labels:
                continue
            items.append(
                {
                    "question": r["question"],
                    "options": [str(t) for t in texts],
                    "gold": labels.index(key),
                    "category": "ARC-Challenge",
                }
            )
        revision = ds.info.version or "unknown"
    else:
        raise ValueError(benchmark)

    rng = random.Random(seed)
    total = len(items)
    if benchmark == "mmlu-pro":
        by_cat: dict[str, list[dict]] = defaultdict(list)
        for it in items:
            by_cat[it["category"]].append(it)
        # proportional stratified allocation, largest-remainder rounding
        quotas = {c: n * len(v) / total for c, v in by_cat.items()}
        alloc = {c: int(q) for c, q in quotas.items()}
        short = n - sum(alloc.values())
        for c in sorted(quotas, key=lambda c: quotas[c] - alloc[c], reverse=True)[:short]:
            alloc[c] += 1
        picked: list[dict] = []
        for cat, pool in sorted(by_cat.items()):
            rng.shuffle(pool)
            picked.extend(pool[: alloc[cat]])
        meta = {"total_pool": total, "allocation": alloc, "dataset_version": revision}
    else:
        rng.shuffle(items)
        picked = items[:n]
        meta = {"total_pool": total, "dataset_version": revision}
    return picked, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--benchmark", choices=["mmlu-pro", "arc-challenge"], required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.time()
    config = load_config(args.config)
    checkpoint = load_checkpoint(args.ckpt)
    model = DormouseModel(config.model).to(args.device)
    incompatible = model.load_state_dict(checkpoint.model, strict=False)
    print(
        f"strict-load report: missing={len(incompatible.missing_keys)} "
        f"unexpected={len(incompatible.unexpected_keys)}",
        flush=True,
    )
    if incompatible.missing_keys:
        print("MISSING:", incompatible.missing_keys[:20])
    if incompatible.unexpected_keys:
        print("UNEXPECTED:", incompatible.unexpected_keys[:20])
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise SystemExit("strict load failed: missing/unexpected keys present")
    model.eval()
    from tokenizers import Tokenizer

    model.tokenizer = Tokenizer.from_file(str(config.data.tokenizer))  # type: ignore[attr-defined]
    dtypes = Counter(str(p.dtype) for p in model.parameters())
    print(f"param dtypes: {dict(dtypes)} device={args.device} ckpt_step={checkpoint.step}", flush=True)

    items, meta = load_items(args.benchmark, args.n, args.seed)
    print(f"benchmark={args.benchmark} n_items={len(items)} meta={meta}", flush=True)

    per_cat: dict[str, list[int]] = defaultdict(list)
    chance_sum = 0.0
    format_failures = 0
    correct = 0
    for i, item in enumerate(items):
        prompt = f"Question: {item['question']}\nAnswer:"
        options = [" " + o for o in item["options"]]
        scores = [score_option(model, prompt, o, args.device) for o in options]
        if all(s == float("-inf") for s in scores):
            format_failures += 1
        picked = int(torch.tensor(scores).argmax())
        hit = int(picked == item["gold"])
        correct += hit
        per_cat[item["category"]].append(hit)
        chance_sum += 1.0 / len(options)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(items)} acc={correct / (i + 1):.4f} "
                  f"wall={time.time() - t0:.1f}s", flush=True)

    n = len(items)
    result = {
        "benchmark": args.benchmark,
        "ckpt": str(args.ckpt),
        "config": str(args.config),
        "ckpt_step": checkpoint.step,
        "n": n,
        "accuracy": correct / max(1, n),
        "chance": chance_sum / max(1, n),
        "format_failures": format_failures,
        "by_category": {
            c: {"n": len(v), "accuracy": sum(v) / len(v)} for c, v in sorted(per_cat.items())
        },
        "meta": meta,
        "device": args.device,
        "param_dtypes": dict(dtypes),
        "wall_s": round(time.time() - t0, 1),
        "seed": args.seed,
    }
    print(json.dumps(result, indent=2))
    if args.out:
        args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

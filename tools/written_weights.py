"""Score the three written-weights arms on one held-out fact set.

A fact is `(entity, attribute, value)`, three token ids drawn from the corpus
vocabulary. The prompt is `[marker, entity, attribute]` and the target is `value`.
The association is random, so no arm can know it from the corpus: the only way to
answer is to read the value the write path put into the addressed slot.

The write is a buffer assignment. `SlotMemory.write` runs under `torch.no_grad` and
touches no parameter, which is why inserting 100k facts here costs one forward per
chunk, not one training run per fact.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dormouse_train.config import Config
from dormouse_train.config_load import load_config
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.checkpoint import FILENAME, load

__all__ = ["build_facts", "evaluate"]

#: The last token id is the prompt marker. The fact vocabulary excludes it.
MARKER = 32767
#: 100k facts is the brief's number. The pairing is unique, so one prompt has one answer.
FACTS = 100_000
#: Ten million corpus positions give the frequency table.
SAMPLE = 10_000_000
#: Fact vocabulary width. Frequent tokens are the only ones with stable embeddings.
VOCAB = 8192


def corpus_vocab(path: str | Path, width: int = VOCAB) -> np.ndarray:
    """The `width` most frequent token ids in a sample spread across the stream."""
    buf = np.memmap(path, dtype=np.uint16, mode="r")
    pieces = 10
    span = len(buf) // pieces
    sample = np.concatenate(
        [np.asarray(buf[i * span : i * span + SAMPLE // pieces]) for i in range(pieces)]
    )
    counts = np.bincount(sample, minlength=32768)
    order = np.argsort(counts)[-width:]
    return order[order != MARKER]


def build_facts(path: str | Path, count: int = FACTS, seed: int = 20261206) -> np.ndarray:
    """`[count, 3]` unique `(entity, attribute, value)` triples from corpus tokens."""
    vocab = corpus_vocab(path)
    rng = np.random.default_rng(seed)
    rows: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int]] = set()
    while len(rows) < count:
        need = (count - len(rows)) * 2
        draw = rng.choice(vocab, size=(need, 3), replace=True)
        for entity, attribute, value in draw.tolist():
            if entity == attribute:
                continue
            key = (int(entity), int(attribute))
            if key in seen:
                continue
            seen.add(key)
            rows.append((int(entity), int(attribute), int(value)))
            if len(rows) == count:
                break
    return np.asarray(rows, dtype=np.int64)


def _prompts(facts: np.ndarray, device: torch.device) -> torch.Tensor:
    """`[marker, entity, attribute]` on the device."""
    x = np.empty((facts.shape[0], 3), dtype=np.int64)
    x[:, 0] = MARKER
    x[:, 1:] = facts[:, :2]
    return torch.from_numpy(x).to(device)


@torch.no_grad()
def evaluate(
    model: DormouseModel,
    facts: np.ndarray,
    device: torch.device,
    *,
    chunk: int = 2048,
) -> dict[str, float | int | list[float]]:
    """Write the facts, then score the completion at the attribute position."""
    model.eval()
    prompts = _prompts(facts, device)
    targets = torch.from_numpy(facts[:, 2]).to(device)
    slots = model.slots
    if slots is not None:
        slots.clear()
        for start in range(0, facts.shape[0], chunk):
            x = prompts[start : start + chunk]
            values = model.embed(targets[start : start + chunk]).detach().unsqueeze(1)
            slots.write(
                x,
                model.embed,
                start=2,
                stop=3,
                values=values,
                token_ids=targets[start : start + chunk],
            )
        hit = torch.zeros(facts.shape[0], dtype=torch.bool, device=device)
        for start in range(0, facts.shape[0], chunk):
            x = prompts[start : start + chunk]
            _, found, _ = slots.lookup(x, model.embed)
            hit[start : start + chunk] = found[:, 2]
        unique = int(hit.sum())
    else:
        hit = torch.ones(facts.shape[0], dtype=torch.bool, device=device)
        unique = facts.shape[0]
    hits = 0
    correct = 0
    top5 = 0
    copy_accuracy = 0.0
    if slots is not None:
        with torch.no_grad():
            ids = torch.arange(model.config.vocab, device=device)
            table = model.embed(ids)
            copy_accuracy = float(
                (model.head(slots.out(table)).argmax(dim=-1) == ids).float().mean()
            )
    with torch.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        for start in range(0, facts.shape[0], chunk):
            logits = model(prompts[start : start + chunk])
            last = logits[:, -1].float()
            target = targets[start : start + chunk]
            correct += int((last.argmax(dim=-1) == target).sum())
            top5 += int((last.topk(5, dim=-1).indices == target[:, None]).any(dim=-1).sum())
            if slots is not None:
                hits += int(hit[start : start + chunk].sum())
    total = int(facts.shape[0])
    return {
        "facts": total,
        "accuracy": correct / total,
        "top5": top5 / total,
        "slot_hit": hits / total,
        "unique_slots": unique,
        "accuracy_on_hit": (correct / hits) if hits else 0.0,
        "copy_accuracy": copy_accuracy,
    }


def _journal(run: Path) -> dict[str, float | int]:
    """Final train loss, best held-out BPB and the last slot exercise from run.jsonl."""
    steps = []
    evals = []
    if not run.exists():
        return {}
    for line in run.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("kind") == "step":
            steps.append(record)
        elif record.get("kind") == "eval":
            evals.append(record)
    out: dict[str, float | int] = {"steps": len(steps)}
    if steps:
        tail = steps[-100:]
        out["train_loss_last100"] = sum(float(s["loss"]) for s in tail) / len(tail)
        out["train_loss_first100"] = sum(float(s["loss"]) for s in steps[:100]) / 100
        out["train_slot_read"] = sum(int(s.get("slot_read") or 0) for s in steps)
        out["train_slot_hit"] = sum(int(s.get("slot_hit") or 0) for s in steps)
        out["train_slot_hit_rate"] = (
            out["train_slot_hit"] / out["train_slot_read"] if out["train_slot_read"] else 0.0
        )
    if evals:
        best = min(float(e["bpb"]) for e in evals)
        out["bpb_best"] = best
        out["bpb_final"] = float(evals[-1]["bpb"])
        out["loss_final"] = float(evals[-1]["loss"])
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="written-weights")
    parser.add_argument("--root", type=Path, default=Path("runs/written_weights"))
    parser.add_argument("--data", type=Path, required=True, help="training token bin")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--facts-out", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    facts = build_facts(args.data)
    facts_out = args.facts_out or args.root / "facts_100k.npz"
    facts_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(facts_out, facts=facts)
    report: dict[str, object] = {"facts": int(facts.shape[0]), "marker": MARKER}
    for arm in ("a", "b", "c", "c_copy"):
        config_path = Path(f"configs/ww_arm_{arm}.toml")
        checkpoint = args.root / f"arm_{arm}" / FILENAME
        if not checkpoint.exists():
            report[arm] = {"missing": str(checkpoint)}
            continue
        config: Config = load_config(config_path)
        model = DormouseModel(config.model).to(device)
        model.load_state_dict(load(checkpoint).model)
        if model.slots is not None:
            model.slots.clear()
        result = evaluate(model, facts, device)
        result.update(_journal(args.root / f"arm_{arm}" / "run.jsonl"))
        report[arm] = result
        print(
            f"arm {arm}: acc={result['accuracy']:.4f} top5={result['top5']:.4f} "
            f"hit={result['slot_hit']:.4f} facts={result['facts']} "
            f"bpb={result.get('bpb_final', float('nan')):.4f}"
        )
        del model
        torch.cuda.empty_cache()
    out = args.out or args.root / "results.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

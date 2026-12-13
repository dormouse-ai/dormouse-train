"""Four-arm test where the masked answer exists only in the slot.

The previous test wrote next-token continuations that were also visible in the
window, so the model could ignore the slot and still be right. This corpus removes
the value from the sentence and leaves a marker in its place. The only way to answer
at the marker is to read the slot.

Arms (all evaluated on the same held-out masked documents, loss only on the answer):

    R1  value in the sentence, no slots        (the copy control)
    R2  value masked, slots empty              (the mask-leak control)
    R3  value masked, slots written, read trained
    R4  value masked, slots written, read calibrated and frozen

The value never appears before the marker in R2-R4, so R2 above its unigram prior is
a leak. `build_facts` in `facts2.py` asserts that the value token sequence occurs
exactly once in the sentence, and the masked document removes that occurrence.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from dormouse_core.counters import Counters
from facts2 import ATTR_BASE, EOS, MARKER, N_ATTR

from dormouse_train.config import Config
from dormouse_train.config_load import load_config
from dormouse_train.model.model import DormouseModel
from dormouse_train.optim.muon import build_optimizer
from dormouse_train.train.step import train_step

__all__ = ["evaluate", "run_arm"]

#: Held-out fraction. The read must generalise to keys it never saw.
EVAL_FRACTION = 0.2
#: Calibration ridge and the scale that puts the read logits above the stream's.
RIDGE = 1e-2
SCALE = 10_000.0


def _config(slots: bool, copy_weight: float) -> Config:
    """The previous arms' stack, with a 96-token document and the two-level table."""
    base = load_config("configs/archive/ww_arm_a.toml")
    model = replace(
        base.model,
        seq_len=96,
        slot_bits=20 if slots else 0,
        slot_scheme="two_level" if slots else "product",
        slot_n_attr=N_ATTR,
        slot_attr_base=ATTR_BASE,
        slot_marker=MARKER,
        slot_copy_weight=copy_weight,
    )
    train = replace(
        base.train,
        batch=8,
        lr=6.0e-4,
        tokens=8 * 96 * 2500,
        warmup=0.02,
        schedule="wsd",
        out=Path("runs/written_weights2/unused"),
    )
    return replace(base, model=model, train=train)


@torch.no_grad()
def calibrate_read(model: DormouseModel, *, scale: float = SCALE, ridge: float = RIDGE) -> float:
    """Install the closed-form read map and return its copy accuracy."""
    assert model.slots is not None
    table = model.embed.weight.float()
    covariance = table.T @ table
    weight = torch.linalg.inv(covariance + ridge * torch.eye(table.shape[1], device=table.device))
    model.slots.out.weight.copy_((weight * scale).to(model.slots.out.weight.dtype))
    return copy_accuracy(model)


@torch.no_grad()
def copy_accuracy(model: DormouseModel) -> float:
    """How often the read alone names the token whose ternary code it was given."""
    assert model.slots is not None
    device = model.slots.out.weight.device
    correct = 0
    for start in range(0, model.config.vocab, 1024):
        ids = torch.arange(start, min(start + 1024, model.config.vocab), device=device)
        table = model.embed(ids).float()
        scale = table.abs().mean(dim=-1, keepdim=True).clamp_min(1e-6)
        codes = torch.sign(table)
        codes = torch.where(table.abs() < 0.5 * scale, torch.zeros_like(codes), codes)
        logits = model.head(model.slots.out(codes))
        correct += int((logits.argmax(dim=-1) == ids).sum())
    return correct / model.config.vocab


@torch.no_grad()
def evaluate(
    model: DormouseModel,
    docs: dict[str, np.ndarray],
    device: torch.device,
    *,
    chunk: int = 64,
    generate: bool = True,
    write_slots: bool = True,
) -> dict[str, float | int]:
    """Answer the held-out masked documents and count the reads that found a key."""
    model.eval()
    slots = model.slots
    count = int(docs["masked"].shape[0])
    if slots is not None:
        slots.clear()
    if slots is not None and write_slots:
        entity = torch.from_numpy(docs["entity"]).to(device)
        attr = torch.from_numpy(docs["attr"]).to(device)
        answer = torch.from_numpy(docs["value"][:, 0]).to(device)
        for start in range(0, count, 4096):
            stop = min(start + 4096, count)
            values = model.embed(answer[start:stop]).detach()
            slots.write_keys(
                entity[start:stop],
                attr[start:stop],
                values,
                token_ids=answer[start:stop],
            )
    counters = Counters()
    correct = 0
    full = 0
    hits = 0
    for start in range(0, count, chunk):
        x = torch.from_numpy(docs["masked"][start : start + chunk]).to(device)
        pos = torch.from_numpy(docs["marker_pos"][start : start + chunk]).to(device)
        row = torch.arange(x.shape[0], device=device)
        hidden = model._hidden(x, counters=counters)
        logits = model.head(hidden[row, pos])
        target = torch.from_numpy(docs["value"][start : start + chunk, 0]).to(device)
        prediction = logits.argmax(dim=-1)
        correct += int((prediction == target).sum())
        if slots is not None:
            _, found, _ = slots.lookup(x, model.embed)
            hits += int(found[row, pos].sum())
        if not generate:
            continue
        cur = x.clone()
        cursor = pos.clone()
        lengths = torch.from_numpy(docs["value_len"][start : start + chunk]).to(device)
        answers = torch.from_numpy(docs["value"][start : start + chunk]).to(device)
        ok = torch.ones(x.shape[0], dtype=torch.bool, device=device)
        for step in range(int(docs["value_len"].max())):
            gather = cursor.clamp(max=x.shape[1] - 1)
            hidden = model._hidden(cur, counters=counters)
            logits = model.head(hidden[row, gather])
            token = logits.argmax(dim=-1)
            if step < answers.shape[1]:
                ok &= (step >= lengths) | (token == answers[:, step])
            writable = cursor + 1 < x.shape[1]
            cur[row[writable], cursor[writable] + 1] = token[writable].to(cur.dtype)
            cursor += 1
        full += int(ok.sum())
    reads = counters.counts.get("slot_read", 0)
    return {
        "facts": count,
        "accuracy": correct / count if count else 0.0,
        "full_accuracy": full / count if count else 0.0,
        "slot_read": reads,
        "slot_hit": int(counters.counts.get("slot_hit", 0)),
        "marker_hit": hits / count if count else 0.0,
    }


def run_arm(
    name: str,
    train: dict[str, np.ndarray],
    held: dict[str, np.ndarray],
    *,
    slots: bool,
    copy_weight: float,
    calibrate: bool,
    steps: int,
    device: torch.device,
    seed: int,
    masked_input: bool = True,
    write_slots: bool = True,
    generate: bool = True,
) -> dict[str, object]:
    """Train one arm and evaluate it on the same held-out masked documents."""
    torch.manual_seed(seed)
    config = _config(slots, copy_weight)
    model = DormouseModel(config.model).to(device)
    read_at_init = 0.0
    if slots:
        assert model.slots is not None
        if calibrate:
            read_at_init = calibrate_read(model)
            for parameter in model.slots.out.parameters():
                parameter.requires_grad_(False)
        else:
            read_at_init = copy_accuracy(model)
    optimizer = build_optimizer(model, config, steps)
    count = int(train["masked"].shape[0])
    source = "masked" if masked_input else "unmasked"
    source_mask = "masked_mask" if masked_input else "unmasked_mask"
    x_all = torch.from_numpy(train[source]).to(device)
    mask_all = torch.from_numpy(train[source_mask]).to(device)
    entity_all = torch.from_numpy(train["entity"]).to(device)
    attr_all = torch.from_numpy(train["attr"]).to(device)
    answer_all = torch.from_numpy(train["value"][:, 0]).to(device)
    started = time.perf_counter()
    log: list[dict[str, float | int]] = []
    for step in range(steps):
        index = torch.randint(0, count, (config.train.batch,), device=device)
        x = x_all[index]
        mask = mask_all[index]
        y = torch.empty_like(x, dtype=torch.long)
        y[:, :-1] = x[:, 1:]
        y[:, -1] = EOS
        if slots and write_slots:
            assert model.slots is not None
            values = model.embed(answer_all[index]).detach()
            model.slots.write_keys(
                entity_all[index],
                attr_all[index],
                values,
                token_ids=answer_all[index],
            )
        fraction = min(1.0, (step + 1) / max(1, int(0.02 * steps)))
        progress = step / max(1, steps - 1)
        lr = config.train.lr * fraction * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for group in optimizer.param_groups:
            group["lr"] = lr
        result = train_step(model, optimizer, x, y, clip=1.0, mask=mask)
        if step % 100 == 0 or step == steps - 1:
            log.append({"step": step, "loss": result.loss, "grad": result.grad_norm})
    train_seconds = time.perf_counter() - started
    metrics = evaluate(model, held, device, write_slots=write_slots, generate=generate)
    metrics["copy_accuracy"] = copy_accuracy(model) if slots else 0.0
    metrics["read_at_init"] = read_at_init
    metrics["train_seconds"] = round(train_seconds, 1)
    metrics["steps"] = steps
    if slots:
        assert model.slots is not None
        metrics["read_norm"] = float(model.slots.out.weight.float().norm())
    else:
        metrics["read_norm"] = 0.0
    metrics["train_loss_first"] = log[0]["loss"] if log else 0.0
    metrics["train_loss_last"] = log[-1]["loss"] if log else 0.0
    print(f"{name}: {json.dumps(metrics, sort_keys=True)}", flush=True)
    if calibrate:
        #: Diagnostic, not the R4 arm: recalibrate the same trained model so a
        #: stale frozen map can be told apart from a calibration that cannot work.
        read = calibrate_read(model)
        refreshed = evaluate(model, held, device, generate=generate)
        refreshed["read_at_refresh"] = read
        refreshed["read_norm"] = float(model.slots.out.weight.float().norm())  # type: ignore[union-attr]
        metrics["refreshed"] = refreshed
        print(f"{name} refreshed: {json.dumps(refreshed, sort_keys=True)}", flush=True)
    del model, optimizer
    torch.cuda.empty_cache()
    return metrics


def product_hits(
    entity: np.ndarray,
    attr: np.ndarray,
    *,
    slot_bits: int = 22,
    device: torch.device,
    chunk: int = 4096,
) -> float:
    """The previous arm's measured hit rate on the same keys, for the before number."""
    from dormouse_train.model.slots import SlotMemory

    slots = SlotMemory(32768, 256, slot_bits=slot_bits, d_slot=64, key_dim=64).to(device)
    embed = torch.nn.Embedding(32768, 256, device=device)
    torch.nn.init.normal_(embed.weight, std=1.0 / math.sqrt(256))
    marker = torch.full((1,), 32734, device=device)
    hits = 0
    with torch.no_grad():
        for start in range(0, len(entity), chunk):
            stop = min(start + chunk, len(entity))
            keys = torch.stack(
                (
                    marker.expand(stop - start),
                    torch.from_numpy(entity[start:stop]).to(device),
                    torch.from_numpy(attr[start:stop]).to(device),
                ),
                dim=1,
            )
            values = embed(torch.from_numpy(entity[start:stop]).to(device))[:, :64].unsqueeze(1)
            slots.write(keys, embed, start=2, stop=3, values=values)
            _, found, _ = slots.lookup(keys, embed)
            hits += int(found[:, 2].sum())
    del slots, embed
    torch.cuda.empty_cache()
    return hits / len(entity)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="written-weights2")
    parser.add_argument("--facts", type=Path, default=Path("runs/written_weights2/facts_real.npz"))
    parser.add_argument("--out", type=Path, default=Path("runs/written_weights2"))
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--arms", default="r1,r2,r3,r4")
    parser.add_argument("--no-generate", action="store_true")
    parser.add_argument("--collide", action="store_true")
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    data = np.load(args.facts, allow_pickle=False)
    facts = {key: data[key] for key in data.files}
    order = np.random.default_rng(20261207).permutation(facts["entity"].shape[0])
    cut = int(facts["entity"].shape[0] * (1.0 - EVAL_FRACTION))
    train_rows, eval_rows = order[:cut], order[cut:]
    train = {key: value[train_rows] for key, value in facts.items()}
    held = {key: value[eval_rows] for key, value in facts.items()}
    print(
        f"facts={facts['entity'].shape[0]} train={len(train_rows)} eval={len(eval_rows)}",
        flush=True,
    )
    report: dict[str, object] = {
        "facts": int(facts["entity"].shape[0]),
        "train": len(train_rows),
        "eval": len(eval_rows),
        "unique_train_keys": len(
            set(zip(train["entity"].tolist(), train["attr"].tolist(), strict=False))
        ),
        "unique_eval_keys": len(
            set(zip(held["entity"].tolist(), held["attr"].tolist(), strict=False))
        ),
        "chance_uniform": 1.0 / 32768,
    }
    #: The mask-leak control is R2 versus what the attribute alone predicts. R2 above
    #: this is context carrying the answer; R2 at this is the prior, not a leak.
    train_answer = train["value"][:, 0]
    held_answer = held["value"][:, 0]
    values, counts = np.unique(train_answer, return_counts=True)
    mode = int(values[counts.argmax()])
    per_attr: dict[int, int] = {}
    for attribute in range(32):
        selected = train_answer[train["attr"] == attribute]
        if selected.size:
            attr_values, attr_counts = np.unique(selected, return_counts=True)
            per_attr[attribute] = int(attr_values[attr_counts.argmax()])
    predicted = np.asarray([per_attr.get(int(a), mode) for a in held["attr"]], dtype=np.int64)
    report["prior_unigram"] = float((held_answer == mode).mean())
    report["prior_attr"] = float((predicted == held_answer).mean())
    arms = set(args.arms.split(","))
    if "r1" in arms:
        report["r1"] = run_arm(
            "r1",
            train,
            held,
            slots=False,
            copy_weight=0.0,
            calibrate=False,
            steps=args.steps,
            device=device,
            seed=7,
            masked_input=False,
            write_slots=False,
            generate=not args.no_generate,
        )
    if "r2" in arms:
        report["r2"] = run_arm(
            "r2",
            train,
            held,
            slots=True,
            copy_weight=0.0,
            calibrate=False,
            steps=args.steps,
            device=device,
            seed=8,
            masked_input=True,
            write_slots=False,
            generate=not args.no_generate,
        )
    if "r3" in arms:
        report["r3"] = run_arm(
            "r3",
            train,
            held,
            slots=True,
            copy_weight=0.0,
            calibrate=False,
            steps=args.steps,
            device=device,
            seed=9,
            masked_input=True,
            write_slots=True,
            generate=not args.no_generate,
        )
    if "r3c" in arms:
        report["r3c"] = run_arm(
            "r3c",
            train,
            held,
            slots=True,
            copy_weight=1.0,
            calibrate=False,
            steps=args.steps,
            device=device,
            seed=11,
            masked_input=True,
            write_slots=True,
            generate=not args.no_generate,
        )
    if "r4" in arms:
        report["r4"] = run_arm(
            "r4",
            train,
            held,
            slots=True,
            copy_weight=0.0,
            calibrate=True,
            steps=args.steps,
            device=device,
            seed=10,
            masked_input=True,
            write_slots=True,
            generate=not args.no_generate,
        )
    if args.collide:
        count = min(100_000, int(facts["entity"].shape[0]))
        entity = facts["entity"][:count]
        attr = facts["attr"][:count]
        million = np.arange(1_048_576)
        report["collision"] = {
            "product_slots": 2**22,
            "product_hit_100k": product_hits(entity, attr, device=device),
            "product_birthday_100k": 1.0 - math.exp(-(100_000**2) / (2 * 2**22)),
            "product_birthday_1m": 1.0 - math.exp(-(1_000_000**2) / (2 * 2**22)),
            "two_level_100k": len(set(zip(entity.tolist(), attr.tolist(), strict=False))),
            "two_level_1m": len(
                set(
                    zip(
                        (million % 32768).tolist(),
                        ((million // 32768) % 32).tolist(),
                        strict=False,
                    )
                )
            ),
            "two_level_rows": 32768 * 32,
            "two_level_bytes": 32768 * 32 * 256,
        }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

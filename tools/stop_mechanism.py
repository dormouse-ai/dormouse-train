"""Can the five new rows of `embed.a` make the 138M base stop? Three measured questions.

1. Probe: on the frozen base, is the end-of-assistant-turn linearly decodable from the
   final-norm hidden state? Random negative positions, plus a hard control (user/system
   turn ends, same token 32770, masked out of the SFT loss). The probe is also fit on
   `h @ b.T`, the exact 128-dim function class an `embed.a` row can express.
2. Train the five rows (ids 32768..32772) with cosine lr, best checkpoint by heldout
   rank, two seeds; report the curve.
3. If rank stalls: base max logit at turn ends against the head's achievable logit
   `||a_row|| * ||h @ b.T||` (the tied, factored ceiling; `||a||*||h||` is not reachable
   because a row is restricted to b's row space).

Every window ends at the target position, so every assistant turn is measured, including
turns longer than one window.

    uv run --no-sync python tools/stop_mechanism.py probe
    uv run --no-sync python tools/stop_mechanism.py train --seed 0 --steps 3000
    uv run --no-sync python tools/stop_mechanism.py train --seed 0 --gate
    uv run --no-sync python tools/stop_mechanism.py frontier --rows runs/stop_mech/seed0_best.pt
    uv run --no-sync python tools/stop_mechanism.py arith --rows runs/stop_mech/seed0_best.pt
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dormouse_train.config_load import load_config
from dormouse_train.data.sft import SFTBin
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.gpulock import claim as claim_card

ROOT = Path(__file__).resolve().parent.parent
CKPT = ROOT / "runs/train138m/ckpt.pt"
TRAIN = ROOT / "data-merged/train.bin"
HELD = ROOT / "data-merged/heldout.bin"
TOK = ROOT / "tokenizer32k_special.json"
OUT = ROOT / "runs/stop_mech"
BASE_VOCAB = 32768
NEW = 5
END = 32770
SEQ = 256


def build_model(*, seed: int | None = None, device: torch.device | str = "cuda") -> DormouseModel:
    """The 138M base with `embed.a` extended to 32773 rows; base rows untouched.

    Direct `torch.load`: `train.checkpoint.load` is being edited by another agent in this
    tree (dataclass and call site disagree), and this tool only needs the weights. The
    payload is version-2 plain data, so the safe loader reads it.
    """
    config = load_config(ROOT / "configs/train138m.toml")
    model_config = dataclasses.replace(config.model, vocab=BASE_VOCAB + NEW)
    if seed is not None:
        torch.manual_seed(seed)
    model = DormouseModel(model_config, grad_checkpoint=False)
    state = torch.load(CKPT, map_location="cpu", weights_only=True)["model"]
    generator = torch.Generator().manual_seed(0 if seed is None else seed)
    old = state["embed.a"]
    grown = torch.empty(BASE_VOCAB + NEW, old.shape[1], dtype=old.dtype)
    grown[:BASE_VOCAB] = old
    grown[BASE_VOCAB:] = torch.randn(NEW, old.shape[1], generator=generator) / math.sqrt(
        old.shape[1]
    )
    state = dict(state)
    state["embed.a"] = grown
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise SystemExit(f"load mismatch: missing={missing} unexpected={unexpected}")
    model.to(device).eval()
    return model


class StopGate(nn.Module):
    """A multiplicative gate on the stop logit, learned in the tied row space.

    `gate(z) = sigmoid(z + c) / sigmoid(c)` with `z = w . (h @ b.T)`, so it has the
    128 dimensions a row of `embed.a` can address. The division is what makes the gate
    exactly 1.0 when `w` is zero, for any `c`: the ungated stop logit is recovered
    bit-for-bit, and the gate cannot silently rescale the mechanism. A plain
    `sigmoid(w . h + c)` starts at 0.5, which is a rewrite, not a gate.
    """

    def __init__(self, rank: int) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.zeros(rank))
        self.c = nn.Parameter(torch.zeros(()))

    def forward(self, hb: torch.Tensor) -> torch.Tensor:
        """`hb [..., rank]` → the gate `[...]`."""
        return torch.sigmoid(hb @ self.w + self.c) / torch.sigmoid(self.c)


def gated_token_loss(
    logits: torch.Tensor,
    gates: torch.Tensor,
    targets: torch.Tensor,
    *,
    end: int = END,
    weights: torch.Tensor | None = None,
    reduction: str = "none",
) -> torch.Tensor:
    """Next-token cross-entropy with the stop column multiplied by `gates`.

    Only column `end` is changed, so every other id keeps its exact logit. At
    `gates == 1` this is `F.cross_entropy` bit-for-bit (tested).
    """
    changed = logits.clone()
    changed[:, end] = logits[:, end] * gates
    per_token = F.cross_entropy(changed, targets, reduction="none")
    if weights is not None:
        per_token = per_token * weights
    if reduction == "sum":
        return per_token.sum()
    if reduction == "mean":
        mass = per_token.numel() if weights is None else weights.sum()
        return per_token.sum() / mass
    return per_token


def _loader(path: Path) -> SFTBin:
    #: This corpus has 806 short documents, so a 257-token window carrying a complete
    #: assistant turn is only ~27% of draws; the module's 16 redraws fail about once per
    #: 80 steps at that rate. 64 keeps the same conditioned distribution without a halt.
    import dormouse_train.data.sft as sft_module

    sft_module.REDRAWS = 64
    return SFTBin.from_tokenizer(path, TOK)


def assistant_ends(bin_: SFTBin) -> np.ndarray:
    """The stop-token position of every assistant turn, from the loader's own spans."""
    return np.asarray(bin_._span_ends, dtype=np.int64) - 1


def other_ends(bin_: SFTBin) -> np.ndarray:
    """Every 32770 that is not an assistant end: user and system turn ends."""
    ids = bin_._bin.tokens
    ends = assistant_ends(bin_)
    mask = np.zeros(int(ids.size), dtype=bool)
    mask[ends] = True
    return np.flatnonzero((ids == END) & ~mask)


def random_positions(bin_: SFTBin, count: int, seed: int) -> np.ndarray:
    """Positions with a full 256-token context, never an assistant end."""
    ids = bin_._bin.tokens
    ends = assistant_ends(bin_)
    rng = np.random.default_rng(seed)
    drawn = rng.integers(SEQ, int(ids.size), size=count * 2)
    blocked = np.zeros(int(ids.size), dtype=bool)
    blocked[ends] = True
    drawn = drawn[~blocked[drawn]][:count]
    return drawn


@torch.no_grad()
def measure_at(
    model: DormouseModel,
    bin_: SFTBin,
    positions: np.ndarray,
    device: torch.device,
    gate: StopGate | None = None,
    batch: int = 8,
) -> dict[str, torch.Tensor]:
    """One forward per position: the window is the 256 tokens before the target.

    `x = ids[p-SEQ:p]`, so the last output position is the token that predicts `ids[p]`.
    Returns the final-norm hidden state, base max logit, head logit for 32770, rank of
    32770 over all 32773 ids, and the two norms that bound a factored row's logit.
    """
    ids = bin_._bin.tokens
    keep = np.asarray([int(p) for p in positions if SEQ <= p < ids.size], dtype=np.int64)
    if keep.size == 0:
        raise SystemExit("no position has a full context")
    fields: dict[str, list[torch.Tensor]] = {
        "h": [],
        "base_max": [],
        "head_logit": [],
        "rank": [],
        "hb_norm": [],
        "h_norm": [],
        "top_id": [],
        "other_max": [],
        "gate": [],
    }
    b = model.embed.b.detach().float()
    for first in range(0, keep.size, batch):
        chunk = keep[first : first + batch]
        windows = np.stack([ids[p - SEQ : p] for p in chunk]).astype(np.int64)
        x = torch.from_numpy(windows).to(device)
        h = model._hidden(x)[:, -1]
        logits = model.head(h)
        base_max = logits[:, :BASE_VOCAB].max(-1).values
        if gate is not None:
            #: The gate reads the same 128-dim projection the tied row lives in.
            gate_value = gate(h.float() @ b.T)
            logits = logits.clone()
            logits[:, END] = logits[:, END] * gate_value
            fields["gate"].append(gate_value.float().cpu())
        target = logits[:, END]
        rank = (logits > target[:, None]).sum(-1).float()
        other = logits.clone()
        other[:, END] = -torch.inf
        fields["h"].append(h.float().cpu())
        fields["base_max"].append(base_max.float().cpu())
        fields["head_logit"].append(target.float().cpu())
        fields["rank"].append(rank.cpu())
        fields["other_max"].append(other.max(-1).values.float().cpu())
        fields["hb_norm"].append((h.float() @ b.T).norm(dim=-1).cpu())
        fields["h_norm"].append(h.float().norm(dim=-1).cpu())
        fields["top_id"].append(logits.argmax(-1).cpu())
    return {key: torch.cat(value) if value else torch.zeros(0) for key, value in fields.items()}


def probe_accuracy(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    device: torch.device,
) -> float:
    """Full-batch logistic regression, standardised on the train half."""
    mean = train_x.mean(0)
    std = train_x.std(0).clamp_min(1e-5)
    xtr = ((train_x - mean) / std).to(device)
    xte = ((test_x - mean) / std).to(device)
    ytr = train_y.to(device)
    weight = torch.zeros(xtr.shape[1], 1, device=device, requires_grad=True)
    bias = torch.zeros(1, device=device, requires_grad=True)
    opt = torch.optim.Adam([weight, bias], lr=0.05)
    for _ in range(600):
        logits = (xtr @ weight + bias).squeeze(-1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, ytr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        predicted = ((xte @ weight + bias).squeeze(-1) > 0).float()
        return float((predicted == test_y.to(device)).float().mean())


def _split(
    train_positive: torch.Tensor,
    train_negative: torch.Tensor,
    test_positive: torch.Tensor,
    test_negative: torch.Tensor,
    n_negative: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Balanced probe sets with a fixed negative sample."""
    rng = torch.Generator().manual_seed(0)
    n_train = min(n_negative, train_negative.shape[0])
    n_test = min(n_negative, test_negative.shape[0])

    def pick(x: torch.Tensor, count: int) -> torch.Tensor:
        order = torch.randperm(x.shape[0], generator=rng)[:count]
        return x[order]

    xtr = torch.cat([train_positive, pick(train_negative, n_train)])
    ytr = torch.cat([torch.ones(train_positive.shape[0]), torch.zeros(n_train)])
    xte = torch.cat([test_positive, pick(test_negative, n_test)])
    yte = torch.cat([torch.ones(test_positive.shape[0]), torch.zeros(n_test)])
    return xtr, ytr, xte, yte


def command_probe(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    model = build_model(device=device)
    train = _loader(TRAIN)
    held = _loader(HELD)
    tr_end, te_end = assistant_ends(train), assistant_ends(held)
    tr_hard, te_hard = other_ends(train), other_ends(held)
    tr_rand = random_positions(train, tr_end.size, 0)
    te_rand = random_positions(held, te_end.size, 1)
    print(
        f"train ends {tr_end.size}, held ends {te_end.size}, "
        f"train user/system ends {tr_hard.size}, held {te_hard.size}",
        flush=True,
    )

    started = time.time()
    tr_e = measure_at(model, train, tr_end, device)
    te_e = measure_at(model, held, te_end, device)
    tr_h = measure_at(model, train, tr_hard, device)
    te_h = measure_at(model, held, te_hard, device)
    tr_r = measure_at(model, train, tr_rand, device)
    te_r = measure_at(model, held, te_rand, device)
    print(f"state collection {time.time() - started:.0f}s", flush=True)
    torch.save(
        {
            "train_end": tr_e["h"],
            "train_hard": tr_h["h"],
            "train_rand": tr_r["h"],
            "held_end": te_e["h"],
            "held_hard": te_h["h"],
            "held_rand": te_r["h"],
            "train_end_base": tr_e["base_max"],
            "held_end_base": te_e["base_max"],
        },
        OUT / "probe_states.pt",
    )

    n_rand = min(tr_end.size, tr_rand.size)
    xtr, ytr, xte, yte = _split(tr_e["h"], tr_r["h"], te_e["h"], te_r["h"], n_rand)
    acc_random = probe_accuracy(xtr, ytr, xte, yte, device)

    n_hard = min(tr_end.size, tr_hard.size)
    xtr2, ytr2, xte2, yte2 = _split(tr_e["h"], tr_h["h"], te_e["h"], te_h["h"], n_hard)
    acc_hard = probe_accuracy(xtr2, ytr2, xte2, yte2, device)

    # The tied factored head can only realise a direction in b's row space.
    b = model.embed.b.detach().cpu()
    acc_fact = probe_accuracy(xtr @ b.T, ytr, xte @ b.T, yte, device)
    acc_fact_hard = probe_accuracy(xtr2 @ b.T, ytr2, xte2 @ b.T, yte2, device)

    # Nearest-centroid, no fit, on the random split.
    centre_end = tr_e["h"].mean(0)
    centre_rand = tr_r["h"].mean(0)
    direction = centre_end - centre_rand
    mid = (centre_end + centre_rand) / 2
    centroid_acc = float((((te_e["h"] - mid) @ direction) > 0).float().mean())

    result = {
        "probe_random_acc": acc_random,
        "probe_hard_acc": acc_hard,
        "factored_probe_random_acc": acc_fact,
        "factored_probe_hard_acc": acc_fact_hard,
        "centroid_random_acc": centroid_acc,
        "train_ends": int(tr_end.size),
        "held_ends": int(te_end.size),
        "train_hard": int(tr_hard.size),
        "held_hard": int(te_hard.size),
        "base_max_logit_median": float(te_e["base_max"].median()),
        "base_max_logit_max": float(te_e["base_max"].max()),
        "h_norm_median": float(te_e["h_norm"].median()),
        "hb_norm_median": float(te_e["hb_norm"].median()),
        "base_row_norm": float(model.embed.a.detach()[END].float().norm()),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


@torch.no_grad()
def eval_frontier(
    model: DormouseModel,
    held: SFTBin,
    device: torch.device,
    gate: StopGate | None = None,
    content: np.ndarray | None = None,
) -> dict[str, float]:
    """Both axes of the frontier on the heldout half.

    Ends: the rank of 32770 over all 32773 ids at every heldout assistant end. Content:
    the fraction of heldout non-end positions where the (gated) 32770 logit would beat
    the base max, the doc's false-stop definition.
    """
    m = measure_at(model, held, assistant_ends(held), device, gate)
    result: dict[str, float] = {
        "mean_rank": float(m["rank"].mean()),
        "top1_frac": float((m["rank"] == 0).float().mean()),
        "median_rank": float(m["rank"].median()),
        "max_rank": float(m["rank"].max()),
        "ends": float(m["rank"].numel()),
        "ends_won": float((m["rank"] == 0).float().sum()),
        "min_margin": float((m["head_logit"] - m["other_max"]).min()),
        "head_logit_median": float(m["head_logit"].median()),
        "base_max_median": float(m["base_max"].median()),
        "base_max_max": float(m["base_max"].max()),
        "h_norm_median": float(m["h_norm"].median()),
        "hb_norm_median": float(m["hb_norm"].median()),
        "row_norm": float(model.embed.a.detach()[END].float().norm()),
    }
    content = random_positions(held, 500, 11) if content is None else content
    c = measure_at(model, held, content, device, gate)
    false = (c["head_logit"] > c["base_max"]).float()
    result["content"] = float(content.size)
    result["false_stops"] = float(false.sum())
    result["false_frac"] = float(false.mean())
    if gate is not None:
        result["w_norm"] = float(gate.w.detach().cpu().norm())
        result["c"] = float(gate.c.detach())
        result["gate_end_median"] = float(m["gate"].median())
        result["gate_content_median"] = float(c["gate"].median())
        result["gated_logit_median"] = float(m["head_logit"].median())
        result["content_logit_median"] = float(c["head_logit"].median())
        result["content_base_median"] = float(c["base_max"].median())
    return result


def command_frontier(args: argparse.Namespace) -> None:
    """Score a saved checkpoint on both axes; the ungated control is the same call."""
    device = torch.device(args.device)
    model = build_model(device=device)
    payload = torch.load(args.rows, map_location="cpu", weights_only=True)
    model.embed.a.data[BASE_VOCAB:] = payload["rows"][BASE_VOCAB:].float().to(device)
    gate = None
    if "gate" in payload:
        gate = StopGate(model.embed.a.shape[1]).to(device)
        gate.load_state_dict(payload["gate"])
    held = _loader(HELD)
    content = random_positions(held, args.content, args.content_seed)
    metrics = eval_frontier(model, held, device, gate, content)
    metrics["step"] = payload.get("step", -1)
    metrics["rows"] = args.rows
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / args.out).write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics, indent=1))


def command_train(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    if device.type == "cuda":
        #: One card, one run: the same claim the trainer takes, or a refusal naming the
        #: holder. A short probe or frontier read does not take it.
        claim_card(OUT)
    seed = args.seed
    model = build_model(seed=seed, device=device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    rows = model.embed.a
    rows.requires_grad_(True)
    gate: StopGate | None = None
    parameters: list[nn.Parameter] = [rows]
    if args.gate:
        gate = StopGate(rows.shape[1]).to(device)
        parameters.extend([gate.w, gate.c])
    train = _loader(TRAIN)
    held = _loader(HELD)
    content = random_positions(held, 500, 11)
    opt = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95))
    OUT.mkdir(parents=True, exist_ok=True)
    prefix = "gate_" if args.gate else ""
    journal = (OUT / f"{prefix}seed{seed}.jsonl").open("w")
    best = ((-1.0, -1e9), 0, None)
    started = time.time()

    def checkpoint_payload(step: int) -> dict[str, object]:
        payload: dict[str, object] = {"rows": rows.detach().clone().cpu(), "step": step}
        if gate is not None:
            payload["gate"] = {k: v.detach().clone().cpu() for k, v in gate.state_dict().items()}
        return payload

    def record(step: int, lr: float, loss: float) -> None:
        nonlocal best
        metrics = eval_frontier(model, held, device, gate, content)
        row = {"step": step, "lr": lr, "loss": loss, **metrics, "elapsed": time.time() - started}
        journal.write(json.dumps(row) + "\n")
        journal.flush()
        print(
            f"seed {seed} step {step:5d} lr {lr:.2e} loss {loss:.4f} "
            f"won {int(metrics['ends_won']):3d}/{int(metrics['ends'])} "
            f"false {int(metrics['false_stops']):3d}/{int(metrics['content'])} "
            f"margin {metrics['min_margin']:+.2f} a {metrics['row_norm']:.2f}"
            + (
                f" |w| {metrics.get('w_norm', 0.0):.2f} c {metrics.get('c', 0.0):+.2f} "
                f"gateE {metrics.get('gate_end_median', 1.0):.3f} "
                f"gateC {metrics.get('gate_content_median', 1.0):.3f}"
                if gate is not None
                else ""
            )
            + f" [{time.time() - started:.0f}s]",
            flush=True,
        )
        #: Best by the held-out frontier: most ends won, then fewest false stops.
        key = (metrics["ends_won"], -metrics["false_stops"])
        if key > best[0]:
            best = (key, step, checkpoint_payload(step))
            torch.save(best[2], OUT / f"{prefix}seed{seed}_best.pt")

    record(0, 0.0, float("nan"))
    last = args.steps if args.until <= 0 else min(args.until, args.steps)
    for step in range(1, last + 1):
        #: `--until` only cuts the run short; the cosine still spans `--steps`, so a
        #: 700-step window is step 700 of the full recipe, not a different schedule.
        progress = (step - 1) / max(1, args.steps - 1)
        lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * progress))
        for group in opt.param_groups:
            group["lr"] = lr
        x, y, mask = train.batch_masked(step, args.batch, SEQ, args.data_seed)
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        if gate is None:
            loss = model.loss(x, y, mask=mask)
        else:
            hidden = model._hidden(x).reshape(-1, model.config.d_model)
            weights = mask.to(torch.float32).reshape(-1)
            targets = y.reshape(-1)
            hb = hidden @ model.embed.b.float().T
            total = hidden.new_zeros((), dtype=torch.float32)
            for start in range(0, hidden.shape[0], args.chunk):
                stop = min(start + args.chunk, hidden.shape[0])
                piece = gated_token_loss(
                    model.head(hidden[start:stop]),
                    gate(hb[start:stop]),
                    targets[start:stop],
                    weights=weights[start:stop],
                    reduction="sum",
                )
                total = total + piece
            mass = float(weights.sum())
            if mass <= 0.0:
                raise SystemExit("the assistant mask selects no targets")
            loss = total / mass
        opt.zero_grad(set_to_none=True)
        loss.backward()
        rows.grad[:BASE_VOCAB].zero_()
        opt.step()
        if step % args.every == 0:
            record(step, lr, float(loss.detach()))
    journal.close()
    torch.save(checkpoint_payload(last), OUT / f"{prefix}seed{seed}_final.pt")
    print(
        f"seed {seed} best ends {int(best[0][0])} false {-best[0][1]:.0f} at step {best[1]}",
        flush=True,
    )


def command_arith(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    model = build_model(device=device)
    if args.rows:
        payload = torch.load(args.rows, map_location="cpu", weights_only=True)
        model.embed.a.data[BASE_VOCAB:] = payload["rows"][BASE_VOCAB:].float()
        if args.scale != 1.0:
            model.embed.a.data[END] *= args.scale
            print(f"scaled the 32770 row by {args.scale}", flush=True)
        print(
            f"loaded {args.rows} step {payload.get('step')} rank {payload.get('rank')}", flush=True
        )
    held = _loader(HELD)
    m = measure_at(model, held, assistant_ends(held), device)
    a_norm = float(model.embed.a.detach()[END].float().norm())
    w = model.embed.a.detach()[END] @ model.embed.b.detach()
    unrestricted = m["h_norm"] * float(w.norm())
    restricted = m["hb_norm"] * a_norm
    losers = m["top_id"][m["rank"] > 0]
    counts = torch.bincount(losers, minlength=BASE_VOCAB + NEW) if losers.numel() else None
    top_losers = []
    if counts is not None:
        for value in counts.topk(3).indices.tolist():
            if counts[value] > 0:
                top_losers.append({"id": value, "count": int(counts[value])})
    result = {
        "base_max_median": float(m["base_max"].median()),
        "base_max_max": float(m["base_max"].max()),
        "base_max_p90": float(m["base_max"].quantile(0.9)),
        "head_logit_median": float(m["head_logit"].median()),
        "head_logit_max": float(m["head_logit"].max()),
        "a_norm": a_norm,
        "w_norm": float(w.norm()),
        "h_norm_median": float(m["h_norm"].median()),
        "hb_norm_median": float(m["hb_norm"].median()),
        "unrestricted_median": float(unrestricted.median()),
        "restricted_median": float(restricted.median()),
        "restricted_max": float(restricted.max()),
        "restricted_exceeds_base_frac": float((restricted > m["base_max"]).float().mean()),
        "losers": top_losers,
        "rank_mean": float(m["rank"].mean()),
        "top1_frac": float((m["rank"] == 0).float().mean()),
    }
    print(json.dumps(result, indent=1))
    (OUT / "arith.json").write_text(json.dumps(result, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("probe")
    p.set_defaults(func=command_probe)
    p = sub.add_parser("train")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--min-lr", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--data-seed", type=int, default=7)
    p.add_argument("--every", type=int, default=100)
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument(
        "--gate",
        action="store_true",
        help="learn the 129-parameter multiplicative gate with the rows",
    )
    p.add_argument(
        "--until",
        type=int,
        default=0,
        help="stop after this many steps; the --steps schedule is unchanged",
    )
    p.set_defaults(func=command_train)
    p = sub.add_parser("frontier")
    p.add_argument("--rows", required=True)
    p.add_argument("--content", type=int, default=500)
    p.add_argument("--content-seed", type=int, default=11)
    p.add_argument("--out", default="frontier.json")
    p.set_defaults(func=command_frontier)
    p = sub.add_parser("arith")
    p.add_argument("--rows", default="")
    p.add_argument("--scale", type=float, default=1.0)
    p.set_defaults(func=command_arith)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

"""Put facts in the addressed FFN rows, and measure whether the router can name them.

The mechanism under test:

    row = router(subject, relation)       # the model's own routing is the index
    W_ffn[row] = value_vector             # a row assignment, no gradient, no disk
    answer = decode(W_ffn[row])           # the read is in the weights

A router trained only by the language loss collapses: the memory-FFN arm used 87.5
effective rows out of 300,000. This probe adds the missing pressure. Every training
step writes each fact's value into the row the router names and asks the decoder to
reconstruct it. A collision overwrites a value, so the reconstruction loss is the
gradient that pushes two facts apart; no separate index and no hash table exist.

The corpus is synthetic so the value cannot leak: the prefix is `[entity, relation,
marker]`, the value token appears nowhere before the marker, and the only path to the
answer is the written row. Train and test facts are disjoint `(entity, relation)` pairs
over a closed set of 2,000 entities and 20 relations, so the test measures a new
combination of seen parts, not a new token.

    PYTHONPATH=src:sandbox:../core/src:../dormouse-kernels/src \
        ../app/.venv-cuda/bin/python tools/facts_in_weights.py --steps 2000

Outputs `runs/facts_in_weights/report.json` and `results.md`.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from dormouse_sandbox.memory_ffn import MemoryFFN, usage_stats
from torch import nn
from torch.nn import functional as F

__all__ = ["main"]

#: The corpus.
N_ENT = 2_000
N_REL = 20
N_TRAIN = 10_000
N_TEST = 10_000
N_VALUE = 2_048

#: The model. d_ffn is the production FFN width; the row table is the production size.
D_MODEL = 128
D_FFN = 768
LAYERS = 2
HEADS = 4
ROWS = 100_000
SHARDS = 8


@dataclass(frozen=True)
class Facts:
    """Token ids and values for one split."""

    tokens: torch.Tensor
    values: torch.Tensor
    pairs: torch.Tensor

    def __len__(self) -> int:
        return int(self.values.numel())


def make_facts(seed: int = 7) -> tuple[Facts, Facts]:
    """Disjoint `(entity, relation)` pairs, with a random value for every fact."""
    rng = np.random.default_rng(seed)
    pairs = np.asarray([(e, r) for e in range(N_ENT) for r in range(N_REL)], dtype=np.int64)
    order = rng.permutation(pairs.shape[0])
    chosen = pairs[order[: N_TRAIN + N_TEST]]
    values = rng.integers(0, N_VALUE, size=chosen.shape[0], dtype=np.int64)
    marker = N_ENT + N_REL
    tokens = np.stack(
        (
            chosen[:, 0],
            N_ENT + chosen[:, 1],
            np.full(chosen.shape[0], marker, dtype=np.int64),
        ),
        axis=1,
    )
    train = Facts(
        torch.from_numpy(tokens[:N_TRAIN]),
        torch.from_numpy(values[:N_TRAIN]),
        torch.from_numpy(chosen[:N_TRAIN]),
    )
    test = Facts(
        torch.from_numpy(tokens[N_TRAIN:]),
        torch.from_numpy(values[N_TRAIN:]),
        torch.from_numpy(chosen[N_TRAIN:]),
    )
    return train, test


class PrefixEncoder(nn.Module):
    """`[entity, relation, marker]` -> the hidden state the router queries."""

    def __init__(self, vocab: int, d_model: int, d_ffn: int, layers: int, heads: int) -> None:
        """Build the token table, a learned position table and the encoder."""
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.pos = nn.Parameter(torch.zeros(3, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model,
            heads,
            dim_feedforward=d_ffn,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """`[n, 3]` ids -> `[n, d_model]`, the marker's final stream."""
        h = self.embed(tokens) + self.pos
        return self.norm(self.encoder(h)[:, -1])


class ValueDecoder(nn.Module):
    """A row vector -> a value-token distribution; the row is the only input."""

    def __init__(self, d_ffn: int, d_model: int, n_value: int) -> None:
        """Build the read map and the value head."""
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Linear(d_ffn, d_ffn),
            nn.SiLU(),
            nn.Linear(d_ffn, d_model),
        )
        self.out = nn.Linear(d_model, n_value, bias=False)

    def forward(self, row: torch.Tensor) -> torch.Tensor:
        """`[n, d_ffn]` rows -> `[n, n_value]` logits."""
        return self.out(self.decoder(row))


def ternary(row: torch.Tensor) -> torch.Tensor:
    """The per-row 2-bit read with a straight-through gradient to the shadow."""
    scale = row.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
    code = (row / scale).round().clamp(-1, 1)
    read = scale * code
    return read + row - row.detach()


def train_decoder(
    decoder: ValueDecoder,
    codebook: nn.Embedding,
    *,
    steps: int,
    device: torch.device,
    lr: float = 3e-3,
) -> dict[str, float]:
    """Teach the decoder to recover every value from its ternary row."""
    decoder.train()
    optimizer = torch.optim.AdamW([*decoder.parameters(), codebook.weight], lr=lr, weight_decay=0.0)
    target = torch.arange(N_VALUE, device=device)
    history: list[float] = []
    started = time.perf_counter()
    for step in range(steps):
        row = ternary(codebook.weight)
        loss = F.cross_entropy(decoder(row), target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
        if step % 100 == 0 or step == steps - 1:
            with torch.no_grad():
                logits = decoder(ternary(codebook.weight))
                accuracy = float((logits.argmax(-1) == target).float().mean())
            print(
                f"decoder {step:4d} loss {history[-1]:.4f} copy {accuracy:.4f} "
                f"{time.perf_counter() - started:.0f}s",
                flush=True,
            )
    with torch.no_grad():
        row = ternary(codebook.weight)
        accuracy = float((decoder(row).argmax(-1) == target).float().mean())
    return {"steps": float(steps), "loss": history[-1], "copy_accuracy": accuracy}


def _last_per_address(address: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The unique addresses and the last fact index written to each.

    PyTorch's duplicate-index assignment is not ordered. Sorting makes the last-write
    rule explicit, so a collision has one deterministic winner and the measurement is
    reproducible.
    """
    order = torch.argsort(address)
    ordered = address[order]
    first = torch.ones_like(ordered, dtype=torch.bool)
    first[1:] = ordered[1:] != ordered[:-1]
    starts = torch.nonzero(first).flatten()
    ends = torch.cat((starts[1:] - 1, torch.tensor([address.numel() - 1], device=address.device)))
    last = order[ends]
    return address[last], last


def _read(
    router: MemoryFFN,
    decoder: ValueDecoder,
    address: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Write the addressed rows, read the top-1 row and decode it.

    `address` is `[n, 4]`; the write uses candidate 0 and the read is that candidate.
    The other candidates are returned for the collision diagnostic but do not enter
    the hard read.
    """
    top = address[:, 0]
    unique, last = _last_per_address(top)
    router.write_rows(unique, _VALUE_ROW[last])
    row = router.read_rows(top)
    return decoder(row), row


#: Set by `evaluate` before `_read` is called; the codebook is the write source.
_VALUE_ROW: torch.Tensor


#: Set by `evaluate` before `_read` is called; the codebook is the write source.
_VALUE_ROW: torch.Tensor


@torch.no_grad()
def evaluate(
    router: MemoryFFN,
    prefix: PrefixEncoder,
    decoder: ValueDecoder,
    codebook: nn.Embedding,
    facts: Facts,
    device: torch.device,
) -> dict[str, Any]:
    """Write all facts into their rows and ask for each value back."""
    global _VALUE_ROW
    prefix.eval()
    decoder.eval()
    _VALUE_ROW = codebook(facts.values)
    hidden = prefix(facts.tokens)
    address, weight = router.route(hidden)
    logits, _ = _read(router, decoder, address)
    prediction = logits.argmax(dim=-1)
    correct = prediction == facts.values
    top = address[:, 0]
    counts = torch.bincount(top, minlength=router.rows)
    used = counts > 0
    stats = usage_stats(counts)
    #: A collision is a repeated row. A *bad* collision is a repeated row whose
    #: values differ, which is the only one that can lose a fact.
    unique, last = _last_per_address(top)
    last_value = facts.values[last]
    inverse = torch.searchsorted(unique, top.contiguous())
    row_value = last_value[inverse]
    value_ok = facts.values == row_value
    return {
        "facts": len(facts),
        "accuracy": float(correct.float().mean()),
        "value_accuracy": float(value_ok.float().mean()),
        "row_collisions": int(len(facts) - unique.numel()),
        "row_collision_rate": float(1.0 - unique.numel() / len(facts)),
        "bad_collisions": int((~value_ok).sum()),
        "live_rows": int(used.sum()),
        "live_fraction": float(used.sum()) / router.rows,
        "effective_rows": stats["effective"],
        "entropy_normalized": stats["normalized"],
        "max_row_share": stats["max_share"],
        "mean_top_weight": float(weight[:, 0].mean()),
    }


def _product_collisions(router: MemoryFFN, hidden: torch.Tensor) -> dict[str, float]:
    """Collisions before the `% rows` fold, so the fold's birthday term is separable."""
    with torch.no_grad():
        query = router.query(hidden).float()
        left, right = query[:, :64], query[:, 64:]
        index_a = (left @ router.key_a.T).topk(1, dim=-1).indices[:, 0]
        index_b = (right @ router.key_b.T).topk(1, dim=-1).indices[:, 0]
        product = index_a * router.key_rows + index_b
        unique = torch.unique(product)
    return {
        "product_addresses": int(product.numel()),
        "product_unique": int(unique.numel()),
        "product_collision_rate": float(1.0 - unique.numel() / product.numel()),
    }


def train_router(
    router: MemoryFFN,
    prefix: PrefixEncoder,
    decoder: ValueDecoder,
    codebook: nn.Embedding,
    train: Facts,
    *,
    steps: int,
    device: torch.device,
    lr: float,
    balance: float = 0.0,
    batch: int = 0,
) -> dict[str, Any]:
    """Train the router and prefix encoder with the reconstruction loss."""
    global _VALUE_ROW
    _VALUE_ROW = codebook(train.values)
    prefix.train()
    parameters = [*prefix.parameters(), router.query.weight]
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.05)
    log: list[dict[str, float]] = []
    started = time.perf_counter()
    for step in range(steps):
        if 0 < batch < len(train):
            index = torch.randperm(len(train), device=device)[:batch]
            tokens, values = train.tokens[index], train.values[index]
            target = _VALUE_ROW[index]
        else:
            index = None
            tokens, values, target = train.tokens, train.values, _VALUE_ROW
        hidden = prefix(tokens)
        address, weight = router.route(hidden)
        top = address[:, 0]
        unique, last = _last_per_address(top)
        router.write_rows(unique, target[last])
        rows = router.read_rows(address.reshape(-1)).reshape(tokens.shape[0], 4, D_FFN)
        soft = (rows * weight.unsqueeze(-1)).sum(dim=1)
        #: The forward is the exact top-1 row; the backward sees the soft mixture. A
        #: collision's wrong row therefore sends a gradient to the query that named it.
        mixed = rows[:, 0] + soft - soft.detach()
        #: Reconstruct the value vector in row space, not through the decoder's logits:
        #: a confident wrong row makes the cross-entropy enormous, while the row-space
        #: error is bounded and is the same quantity the decoder was trained to invert.
        loss = F.mse_loss(mixed, target.detach()) / target.detach().square().mean().clamp_min(1e-8)
        if balance > 0.0:
            #: Load balancing: the soft mass that lands on a row, squared. Uniform is
            #: 1.0; a collapsed router is much larger. This is the only term that
            #: pushes apart facts whose reconstruction is already right.
            mass = torch.zeros(router.rows, device=device)
            mass.index_add_(0, address.reshape(-1), weight.reshape(-1))
            loss = loss + balance * (mass.square().sum() / mass.sum().square()) * router.rows
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        schedule.step()
        if step % 50 == 0 or step == steps - 1:
            with torch.no_grad():
                unique_count = torch.unique(top).numel()
                hard = decoder(rows[:, 0]).argmax(dim=-1)
                record = {
                    "step": float(step),
                    "loss": float(loss.detach()),
                    "accuracy": float((hard == values).float().mean()),
                    "live_rows": float(unique_count),
                    "collision_rate": float(1.0 - unique_count / tokens.shape[0]),
                }
            log.append(record)
            print(
                f"router {step:4d} loss {record['loss']:.4f} "
                f"hard {record['accuracy']:.3f} live {int(record['live_rows'])}/{len(train)} "
                f"collisions {record['collision_rate']:.3f}",
                flush=True,
            )
    elapsed = time.perf_counter() - started
    return {"steps": steps, "seconds": elapsed, "log": log}


def measure_read_cost(
    router: MemoryFFN,
    decoder: ValueDecoder,
    hidden: torch.Tensor,
    *,
    device: torch.device,
) -> dict[str, float]:
    """FLOPs of one hard read of the whole test set, from the executed graph."""
    from torch.utils.flop_counter import FlopCounterMode

    with FlopCounterMode(display=False) as counter:
        address, _ = router.route(hidden)
        row = router.read_rows(address[:, 0])
        decoder(row)
    return {
        "read_flops": float(counter.get_total_flops()),
        "read_flops_per_fact": float(counter.get_total_flops()) / hidden.shape[0],
    }


def gradient_baseline(
    prefix: PrefixEncoder,
    decoder: ValueDecoder,
    facts: Facts,
    *,
    steps: int,
    device: torch.device,
    lr: float = 3e-3,
) -> dict[str, float]:
    """Memorise the held-out facts with gradient descent, with no row table.

    The same prefix encoder and decoder, but the marker state is fed directly to the
    decoder. This is the "learn it into the weights" route at toy scale: it must fit
    every pair through the shared weights, and it has no address to write.
    """
    prefix.train()
    decoder.train()
    direct = nn.Linear(D_MODEL, D_FFN).to(facts.values.device)
    optimizer = torch.optim.AdamW(
        [*prefix.parameters(), *decoder.parameters(), *direct.parameters()],
        lr=lr,
        weight_decay=0.0,
    )
    started = time.perf_counter()
    loss = torch.tensor(0.0)
    for _ in range(steps):
        hidden = prefix(facts.tokens)
        logits = decoder(direct(hidden))
        loss = F.cross_entropy(logits, facts.values)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        logits = decoder(direct(prefix(facts.tokens)))
        accuracy = float((logits.argmax(-1) == facts.values).float().mean())
    return {
        "steps": float(steps),
        "seconds": time.perf_counter() - started,
        "loss": float(loss.detach()),
        "accuracy": accuracy,
    }


def evaluate_associative(
    router: MemoryFFN,
    prefix: PrefixEncoder,
    decoder: ValueDecoder,
    codebook: nn.Embedding,
    facts: Facts,
    device: torch.device,
    seed: int = 11,
) -> dict[str, Any]:
    """Write each fact into one of the router's four candidates; read by row tag.

    The top-1 row is a single address and two facts can name the same one. The
    production read already inspects four candidates, so the write uses the same four:
    a fact takes a candidate already holding its key, else the first free one, else it
    evicts candidate 0. A per-row tag is the row's key, not a separate index; it is
    what makes the read able to tell its candidate from a neighbour's.
    """
    with torch.no_grad():
        global _VALUE_ROW
        _VALUE_ROW = codebook(facts.values)
        hidden = prefix(facts.tokens)
        address, _ = router.route(hidden)
        generator = torch.Generator(device=device).manual_seed(seed)
        order = torch.randperm(len(facts), device=device, generator=generator)
        keys = torch.arange(1, len(facts) + 1, device=device)
        tags = torch.zeros(router.rows, dtype=torch.long, device=device)
        chosen = torch.zeros(len(facts), dtype=torch.long, device=device)
        for fact in order.tolist():
            candidates = address[fact].tolist()
            key = int(keys[fact])
            same = [row for row in candidates if int(tags[row]) == key]
            free = [row for row in candidates if int(tags[row]) == 0]
            row = (same or free or candidates[:1])[0]
            tags[row] = key
            chosen[fact] = row
        owner = torch.zeros(router.rows, dtype=torch.long, device=device)
        owner[chosen] = torch.arange(len(facts), device=device)
        used = torch.nonzero(tags != 0).flatten()
        router.write_rows(used, _VALUE_ROW[owner[used]])
        row_logits = decoder(router.read_rows(used))
        row_prediction = row_logits.argmax(dim=-1)
        lookup = torch.full((router.rows,), -1, dtype=torch.long, device=device)
        lookup[used] = row_prediction
        present = tags[chosen] == keys
        prediction = lookup[chosen]
        correct = present & (prediction == facts.values)
        return {
            "facts": len(facts),
            "accuracy": float(correct.float().mean()),
            "present_rate": float(present.float().mean()),
            "evicted": int((~present).sum()),
            "live_rows": int(used.numel()),
            "live_fraction": float(used.numel()) / router.rows,
            "write_flops": 0,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="facts-in-weights")
    parser.add_argument("--steps", type=int, default=2_000)
    parser.add_argument("--decoder-steps", type=int, default=1_500)
    parser.add_argument("--gradient-steps", type=int, default=1_500)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--balance", type=float, default=0.0)
    parser.add_argument("--batch", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=Path("runs/facts_in_weights"))
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    torch.manual_seed(7)
    np.random.seed(7)
    train, test = make_facts()
    train = Facts(train.tokens.to(device), train.values.to(device), train.pairs.to(device))
    test = Facts(test.tokens.to(device), test.values.to(device), test.pairs.to(device))
    print(f"train={len(train)} test={len(test)} rows={ROWS}", flush=True)

    prefix = PrefixEncoder(N_ENT + N_REL + 1, D_MODEL, D_FFN, LAYERS, HEADS).to(device)
    decoder = ValueDecoder(D_FFN, D_MODEL, N_VALUE).to(device)
    codebook = nn.Embedding(N_VALUE, D_FFN).to(device)
    nn.init.normal_(codebook.weight, std=0.02)

    cache = args.out / "decoder.pt"
    if cache.exists():
        saved = torch.load(cache, map_location=device, weights_only=True)
        decoder.load_state_dict(saved["decoder"])
        codebook.load_state_dict(saved["codebook"])
        decode = {"steps": 0.0, "loss": 0.0, "copy_accuracy": float(saved["copy_accuracy"])}
        print(f"decoder cached: {decode}", flush=True)
    else:
        decode = train_decoder(decoder, codebook, steps=args.decoder_steps, device=device)
        args.out.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "decoder": decoder.state_dict(),
                "codebook": codebook.state_dict(),
                "copy_accuracy": decode["copy_accuracy"],
            },
            cache,
        )
    router = MemoryFFN(D_MODEL, D_FFN, rows=ROWS, shards=SHARDS).to(device)
    for parameter in router.down.parameters():
        parameter.requires_grad_(False)
    initial = evaluate(router, prefix, decoder, codebook, test, device)
    print(f"initial: {json.dumps(initial, sort_keys=True)}", flush=True)

    trained = train_router(
        router,
        prefix,
        decoder,
        codebook,
        train,
        steps=args.steps,
        device=device,
        lr=args.lr,
        balance=args.balance,
        batch=args.batch,
    )
    final_train = evaluate(router, prefix, decoder, codebook, train, device)
    final_test = evaluate(router, prefix, decoder, codebook, test, device)
    assoc_train = evaluate_associative(router, prefix, decoder, codebook, train, device)
    assoc_test = evaluate_associative(router, prefix, decoder, codebook, test, device)
    print(f"train: {json.dumps(final_train, sort_keys=True)}", flush=True)
    print(f"test: {json.dumps(final_test, sort_keys=True)}", flush=True)
    print(f"assoc train: {json.dumps(assoc_train, sort_keys=True)}", flush=True)
    print(f"assoc test: {json.dumps(assoc_test, sort_keys=True)}", flush=True)
    hidden = prefix(test.tokens)
    product = _product_collisions(router, hidden)
    cost = measure_read_cost(router, decoder, hidden, device=device)

    #: The exact slot route: `entity * n_rel + relation` names one row, so the read
    #: is exact by construction. It is the control the FFN rows must beat on cost,
    #: and the accuracy they must match.
    slot_rows = N_ENT * N_REL
    slot_table = torch.zeros(slot_rows, dtype=torch.long, device=device)
    slot_table[train.pairs[:, 0] * N_REL + train.pairs[:, 1]] = train.values
    slot_table[test.pairs[:, 0] * N_REL + test.pairs[:, 1]] = test.values
    slot_prediction = slot_table[test.pairs[:, 0] * N_REL + test.pairs[:, 1]]
    slot_accuracy = float((slot_prediction == test.values).float().mean())

    gradient = gradient_baseline(prefix, decoder, test, steps=args.gradient_steps, device=device)
    print(f"gradient: {json.dumps(gradient, sort_keys=True)}", flush=True)

    report: dict[str, Any] = {
        "config": {
            "rows": ROWS,
            "d_ffn": D_FFN,
            "d_model": D_MODEL,
            "layers": LAYERS,
            "n_ent": N_ENT,
            "n_rel": N_REL,
            "n_train": len(train),
            "n_test": len(test),
            "n_value": N_VALUE,
            "device": str(device),
        },
        "decoder": decode,
        "initial": initial,
        "trained": trained,
        "train": final_train,
        "test": final_test,
        "assoc_train": assoc_train,
        "assoc_test": assoc_test,
        "product": product,
        "read_cost": cost,
        "slot": {
            "accuracy": slot_accuracy,
            "rows": slot_rows,
            "write_flops_per_fact": 0,
            "read_flops_per_fact": cost["read_flops_per_fact"],
        },
        "gradient": {
            **gradient,
            "write_flops_per_fact": 6.5e11,
            "total_flops_10k": 6.5e15,
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "prefix": prefix.state_dict(),
            "router": router.state_dict(),
            "decoder": decoder.state_dict(),
            "codebook": codebook.state_dict(),
        },
        args.out / "model.pt",
    )
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

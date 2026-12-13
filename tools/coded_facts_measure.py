"""Measure the coded-fact store at 10^4, 10^5 and 10^6 held-out facts.

The setup is the one that measured 99.93% for addressed rows: 2,000 entities, 20
relations, 10,000 train pairs and 10,000 disjoint held-out pairs, with values taken from
the real corpus in `runs/written_weights2/facts_real.npz`. The store has no training, so
the train split only fixes which keys are held out; the facts written and read are the
held-out ones. At each scale the entity count grows with the fact count so the key space
stays at 25% occupancy, the baseline's 10,000 held-out keys over 2,000 x 20.

The ablation at 10^6 holds the key space at the baseline's 2,000 x 20 and samples keys
with replacement. It answers what breaks first: the same store, the same values, only the
key space stops growing.

    PYTHONPATH=src:../core/src:../dormouse-kernels/src \
        .venv/bin/python tools/coded_facts_measure.py
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from dormouse_core.counters import Counters
from torch.utils.flop_counter import FlopCounterMode

from dormouse_train.model.coded_facts import CodedFacts

__all__ = ["key_space_ablation", "main", "measure"]

#: The baseline shape from the row measurement.
BASE_ENTITIES = 2_000
BASE_RELATIONS = 20
#: The declared coded-fact tables: 20-bit entity, 10-bit relation, 24-bit value.
DECLARED_ENTITIES = 1_000_000
DECLARED_RELATIONS = 1_000
DECLARED_VALUES = 10_000_000
DECLARED_FACTS = 1_800_000_000
#: The row store's measured cost, for the speedup column.
ROW_BYTES = 200.0


def _corpus_values(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unique value token rows, their lengths, and their corpus frequency."""
    data = np.load(path, allow_pickle=False)
    tokens = data["value"].astype(np.int64)
    lengths = data["value_len"].astype(np.int64)
    counts: Counter[tuple[int, ...]] = Counter()
    for row, length in zip(tokens, lengths, strict=True):
        counts[tuple(row[: int(length)].tolist())] += 1
    unique = np.zeros((len(counts), tokens.shape[1]), dtype=np.int64)
    value_lengths = np.zeros(len(counts), dtype=np.int64)
    frequency = np.zeros(len(counts), dtype=np.float64)
    for index, (key, count) in enumerate(counts.items()):
        unique[index, : len(key)] = key
        value_lengths[index] = len(key)
        frequency[index] = count
    frequency /= frequency.sum()
    return unique, value_lengths, frequency


def _fill_entity_table(store: CodedFacts, entities: int, dim: int, seed: int) -> float:
    """Write random entity rows and return the sampled codebook's relative error."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    sample: torch.Tensor | None = None
    sample_rows: torch.Tensor | None = None
    for start in range(0, entities, 8_192):
        stop = min(start + 8_192, entities)
        rows = torch.randn((stop - start, dim), generator=generator)
        store.entity_table.write(torch.arange(start, stop), rows)
        if start == 0:
            sample = rows[: min(256, rows.shape[0])].clone()
            sample_rows = torch.arange(sample.shape[0])
    assert sample is not None and sample_rows is not None
    store.entity_table.write(sample_rows, sample)
    read = store.entity_table.read(sample_rows)
    return float((read - sample).abs().mean() / sample.abs().mean().clamp_min(1e-8))


def _key_rows(keys: np.ndarray, relations: int) -> tuple[np.ndarray, np.ndarray]:
    """Composite keys -> entity and relation columns."""
    return keys // relations, keys % relations


def measure(
    scale: int,
    unique: np.ndarray,
    value_lengths: np.ndarray,
    frequency: np.ndarray,
    *,
    relations: int = BASE_RELATIONS,
    dim: int = 768,
    seed: int = 7,
    chunk: int = 50_000,
) -> dict[str, float | int | str]:
    """Write `scale` held-out facts and read all of them back exactly."""
    started = time.perf_counter()
    entity_count = max(BASE_ENTITIES, math.ceil(4 * scale / relations))
    if entity_count > DECLARED_ENTITIES:
        raise SystemExit(
            f"scale {scale:,} needs {entity_count:,} entities at {relations} relations, "
            f"over the declared {DECLARED_ENTITIES:,}"
        )
    rng = np.random.default_rng(seed + scale)
    keys = rng.permutation(entity_count * relations)[: 2 * scale]
    held_keys = keys[scale:]
    held_values = rng.choice(len(unique), size=scale, p=frequency)

    store = CodedFacts(
        entity_count,
        relations,
        len(unique),
        dim=dim,
        max_tokens=unique.shape[1],
        value_bits=int(unique.max()).bit_length(),
    )
    entity_error = _fill_entity_table(store, entity_count, dim, seed + scale)
    relation_vectors = torch.randn((relations, dim), generator=torch.Generator().manual_seed(seed))
    store.relation_table.write(torch.arange(relations), relation_vectors)
    relation_error = float(
        (store.relation_table.read(torch.arange(relations)) - relation_vectors).abs().mean()
        / relation_vectors.abs().mean().clamp_min(1e-8)
    )

    pointer = store.intern(torch.from_numpy(unique), torch.from_numpy(value_lengths))
    entity, relation = _key_rows(held_keys, relations)
    facts = torch.stack(
        (
            torch.from_numpy(entity),
            torch.from_numpy(relation),
            pointer[torch.from_numpy(held_values)],
        ),
        dim=1,
    )
    counters = Counters()
    store.enable(counters)
    store.write(facts, counters)
    query = facts[:, :2]
    expected = torch.from_numpy(unique[held_values])
    expected_lengths = torch.from_numpy(value_lengths[held_values])
    correct = 0
    for start in range(0, scale, chunk):
        stop = min(start + chunk, scale)
        tokens, lengths = store.read(query[start:stop], counters)
        live = torch.arange(tokens.shape[1]).unsqueeze(0) < expected_lengths[start:stop].unsqueeze(
            1
        )
        exact = ((tokens == expected[start:stop]) | ~live).all(dim=1)
        correct += int((exact & (lengths == expected_lengths[start:stop])).sum())
    counters.check()

    flop_chunk = min(10_000, scale)
    with FlopCounterMode(display=False) as counter:
        store.read(query[:flop_chunk])
    flops = float(counter.get_total_flops()) / flop_chunk

    budget = store.budget()
    elapsed = time.perf_counter() - started
    return {
        "scale": scale,
        "facts": int(budget["facts"]),
        "entities": entity_count,
        "relations": relations,
        "key_capacity": int(budget["key_capacity"]),
        "occupancy": scale / (entity_count * relations),
        "values": len(unique),
        "accuracy": correct / scale,
        "fact_bytes_per_fact": float(budget["bytes_per_fact"]),
        "total_bytes_per_fact": float(budget["total_bytes_per_fact"]),
        "total_mb": float(budget["total_bytes"]) / 1e6,
        "table_mb": float(budget["table_bytes"]) / 1e6,
        "entry_bytes": int(budget["entry_bytes"]),
        "read_bytes_per_query": int(budget["entry_bytes"]) + 8 + store.value_table.row_bytes,
        "read_flops_per_query": flops,
        "speedup_over_200B": ROW_BYTES / float(budget["total_bytes_per_fact"]),
        "entity_error": entity_error,
        "relation_error": relation_error,
        "seconds": elapsed,
        "counters": counters.line(),
    }


def key_space_ablation(
    scale: int,
    unique: np.ndarray,
    value_lengths: np.ndarray,
    frequency: np.ndarray,
    *,
    relations: int = BASE_RELATIONS,
    dim: int = 768,
    seed: int = 11,
) -> dict[str, float | int]:
    """Write `scale` facts into the baseline's 2,000 x 20 keys, with collisions.

    Accuracy is measured against each fact's own value. Only the last fact written to a
    key can be read back, so this is the share of facts the key space can still hold.
    """
    rng = np.random.default_rng(seed)
    keys = rng.integers(0, BASE_ENTITIES * relations, size=scale)
    values = rng.choice(len(unique), size=scale, p=frequency)
    last: dict[int, int] = {}
    for index, key in enumerate(keys.tolist()):
        last[key] = index
    store = CodedFacts(
        BASE_ENTITIES,
        relations,
        len(unique),
        dim=dim,
        max_tokens=unique.shape[1],
        value_bits=int(unique.max()).bit_length(),
    )
    pointer = store.intern(torch.from_numpy(unique), torch.from_numpy(value_lengths))
    entity, relation = _key_rows(keys, relations)
    facts = torch.stack(
        (
            torch.from_numpy(entity),
            torch.from_numpy(relation),
            pointer[torch.from_numpy(values)],
        ),
        dim=1,
    )
    store.write(facts)
    #: Each query is compared with the value its own fact carried. Only the last fact
    #: written to a key is still readable, so a duplicate key loses the earlier value.
    expected = torch.from_numpy(unique[values])
    expected_lengths = torch.from_numpy(value_lengths[values])
    correct = 0
    for start in range(0, scale, 50_000):
        stop = min(start + 50_000, scale)
        tokens, lengths = store.read(facts[start:stop, :2])
        live = torch.arange(tokens.shape[1]).unsqueeze(0) < expected_lengths[start:stop].unsqueeze(
            1
        )
        exact = ((tokens == expected[start:stop]) | ~live).all(dim=1)
        correct += int((exact & (lengths == expected_lengths[start:stop])).sum())
    return {
        "facts": scale,
        "unique_keys": len(last),
        "key_capacity": BASE_ENTITIES * relations,
        "duplicate_rate": 1.0 - len(last) / scale,
        "accuracy": correct / scale,
        "stored_facts": int(store.budget()["facts"]),
        "fact_bytes_per_fact": float(store.budget()["bytes_per_fact"]),
    }


def declared_arithmetic(values: int) -> dict[str, float | int]:
    """The doc's declared tables against the fact count they are meant to hold."""
    key_capacity = DECLARED_ENTITIES * DECLARED_RELATIONS
    return {
        "declared_facts": DECLARED_FACTS,
        "key_capacity": key_capacity,
        "key_shortfall": DECLARED_FACTS - key_capacity,
        "max_facts_at_20_relations": DECLARED_ENTITIES * BASE_RELATIONS,
        "max_entities_for_declared_facts_at_20_relations": math.ceil(
            DECLARED_FACTS / BASE_RELATIONS
        ),
        "value_pointer_capacity": 1 << 24,
        "value_headroom": (1 << 24) / values,
    }


def main(argv: list[str] | None = None) -> int:
    """Run the three scales, the key-space ablation, and write the report."""
    parser = argparse.ArgumentParser(prog="coded-facts-measure")
    parser.add_argument("--facts", type=Path, default=Path("runs/written_weights2/facts_real.npz"))
    parser.add_argument("--out", type=Path, default=Path("runs/coded_facts"))
    parser.add_argument("--scales", default="10000,100000,1000000")
    parser.add_argument("--relations", type=int, default=BASE_RELATIONS)
    parser.add_argument("--dim", type=int, default=768)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    unique, value_lengths, frequency = _corpus_values(args.facts)
    scales = [int(part) for part in args.scales.split(",")]
    rows = [
        measure(
            scale,
            unique,
            value_lengths,
            frequency,
            relations=args.relations,
            dim=args.dim,
            seed=args.seed,
        )
        for scale in scales
    ]
    ablation = key_space_ablation(
        max(scales),
        unique,
        value_lengths,
        frequency,
        relations=args.relations,
        dim=args.dim,
    )
    report: dict[str, object] = {
        "corpus": str(args.facts),
        "unique_values": len(unique),
        "value_tokens": int(unique.shape[1]),
        "value_bits": int(unique.max()).bit_length(),
        "scales": rows,
        "key_space_ablation": ablation,
        "declared": declared_arithmetic(len(unique)),
    }
    print(
        "facts  accuracy  bytes/fact  total MB  read B/q  read flop/q  speedup",
        flush=True,
    )
    for row in rows:
        print(
            f"{row['scale']:>7,}  {row['accuracy']:8.4%}  {row['fact_bytes_per_fact']:10.2f}  "
            f"{row['total_mb']:8.1f}  {row['read_bytes_per_query']:8d}  "
            f"{row['read_flops_per_query']:11.4f}  {row['speedup_over_200B']:6.2f}x",
            flush=True,
        )
    print(
        f"ablation: {ablation['facts']:,} facts over {ablation['unique_keys']:,} keys "
        f"({ablation['duplicate_rate']:.1%} duplicates) -> {ablation['accuracy']:.2%}",
        flush=True,
    )
    print(json.dumps(report["declared"], indent=2, sort_keys=True), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

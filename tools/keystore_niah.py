"""Compressed key store: train, needle table, collisions, BPB.

The store is one layer's keys for every token, packed at 2, 4 or 8 bits per
dimension. The key is the causal 4-gram of the embedding layer; the value is the
next token's embedding. The address is exact n-gram matching, so the bit width is
tested on the thing the store actually does: distinguishing 256k keys. The readout
is the one trained part: a pseudo-inverse of the value projection, then a gate.

Usage:
    python -m tools.keystore_niah train --bits 2,4,8
    python -m tools.keystore_niah eval --lengths 2048,32768,262144
    python -m tools.keystore_niah collisions
    python -m tools.keystore_niah bpb
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, "/home/sehaxe/dormouse2/train/src")
sys.path.insert(0, "/home/sehaxe/dormouse2/core/src")
sys.path.insert(0, "/home/sehaxe/dormouse2/dormouse-kernels/src")

from dormouse_train.config_load import load_config
from dormouse_train.eval.bpb import heldout_bytes_per_token
from dormouse_train.model.keystore import KeyStore
from dormouse_train.model.loops import pass_stream
from dormouse_train.model.model import DormouseModel

ROOT = Path(__file__).resolve().parent.parent

TOKENIZER = ROOT.parent / "app/data-prep-2h/tokenizer32k.json"
BIN = Path("/mnt/e43497ab-0ff2-45b4-b45f-28de3339a53e/data-token-hard15/train.bin")
HELD = Path("/mnt/e43497ab-0ff2-45b4-b45f-28de3339a53e/data-token-hard15/heldout.bin")
OUT = ROOT / "runs/retrieval"
BASE = ROOT / "runs/long256k/niah_sft.pt"
CONFIG = ROOT / "configs/long256k_eval_3l.toml"
MARGIN = 8
BITS = (2, 4, 8)


def log(*args: object) -> None:
    print(*args, flush=True)


def word_list(tok: Tokenizer, limit: int = 400) -> list[tuple[int, str]]:
    inv = {i: s for s, i in tok.get_vocab().items()}
    out: list[tuple[int, str]] = []
    for i in range(1000, 32768):
        if not inv.get(i, "").startswith("Ġ"):
            continue
        word = tok.decode([i]).strip()
        if word.isalpha() and 4 <= len(word) <= 10 and tok.encode(" " + word).ids == [i]:
            out.append((i, word))
        if len(out) >= limit:
            break
    return out


def filler(n: int, rng: np.random.Generator, buf: np.memmap) -> np.ndarray:
    start = int(rng.integers(0, len(buf) - n - 1))
    return np.asarray(buf[start : start + n], dtype=np.int64)


def niah(
    tok: Tokenizer, buf: np.memmap, rng: np.random.Generator, total: int, depth: float, word: str
) -> tuple[np.ndarray, int, int]:
    fact = tok.encode(f" The secret word is {word}.").ids
    prompt = tok.encode(" The secret word is").ids
    answer = tok.encode(f" {word}").ids
    body = total - len(prompt) - len(answer)
    seq = filler(body, rng, buf)
    pos = int(depth * (body - len(fact) - 1))
    seq[pos : pos + len(fact)] = fact
    x = np.concatenate([seq, np.asarray(prompt), np.asarray(answer)])
    assert len(x) == total
    return x, pos + len(fact) - 2, int(x[-1])


def local_key(e: torch.Tensor, window: int = 4) -> torch.Tensor:
    pad = F.pad(e, (0, 0, window - 1, 0), mode="replicate")
    return sum(pad[:, i : i + e.shape[1]] for i in range(window)) / window


def build_model(length: int, device: torch.device) -> DormouseModel:
    config = load_config(CONFIG)
    model = DormouseModel(
        replace(config.model, loop_passes=length // 1024, seq_len=length)
    ).to(device)
    raw = torch.load(BASE, map_location="cpu", weights_only=True)
    ignored = ("loop_gates.", "pass_mix", "pass_scale", "pass_shift", "mor_router")
    missing, _ = model.load_state_dict(raw["model"], strict=False)
    assert not [n for n in missing if not n.startswith(ignored)], missing
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def run_slices(model: DormouseModel, x: torch.Tensor) -> torch.Tensor:
    h = model.embed(x)
    device = x.device
    length = x.shape[1]
    widest = int(model.config.loop_passes)
    width = length // max(widest, 1)
    carries: list[torch.Tensor | None] = [None] * (model.loop_end - model.loop_start)
    outs: list[torch.Tensor] = []
    for index in range(widest):
        stream = h[:, index * width : (index + 1) * width]
        stream, carries = pass_stream(model, stream, None, index, carries=carries)
        outs.append(stream)
    if not outs:
        return h.to(device)
    return torch.cat(outs, dim=1)


def checkpoint(bits: int) -> Path:
    return OUT / f"ngram_b{bits}.pt"


def load_store(bits: int) -> KeyStore:
    store = KeyStore(768, bits=bits, top_k=8)
    store.load_state_dict(torch.load(checkpoint(bits), map_location="cpu", weights_only=True))
    store.quantize_query = True
    store.eval()
    return store


def init_store(bits: int, seed: int) -> KeyStore:
    torch.manual_seed(seed)
    store = KeyStore(768, bits=bits, top_k=8)
    with torch.no_grad():
        for weight in (store.key_proj.weight, store.value_proj.weight):
            weight.copy_(torch.randn_like(weight) / 16.0)
        store.query_proj.weight.copy_(store.key_proj.weight)
        store.out_proj.weight.copy_(20.0 * torch.linalg.pinv(store.value_proj.weight))
    for param in (store.key_proj.weight, store.value_proj.weight, store.query_proj.weight):
        param.requires_grad_(False)
    store.quantize_query = True
    return store


def train_store(bits: int, steps: int) -> None:
    """Train the readout on 2k NIAH; the address itself is fixed n-gram matching."""
    t0 = time.time()
    device = torch.device("cpu")
    model = build_model(2048, device)
    tok = Tokenizer.from_file(str(TOKENIZER))
    buf = np.memmap(BIN, dtype=np.uint16, mode="r")
    words = word_list(tok)
    order = np.random.default_rng(0).permutation(len(words))
    train_words = [words[i] for i in order[: int(0.85 * len(words))]]
    rng = np.random.default_rng(4)
    cache_file = OUT / "cache_ngram_2k.pt"
    if cache_file.exists():
        cache = torch.load(cache_file, weights_only=True)
    else:
        cache = []
        with torch.no_grad():
            for i in range(80):
                depth = float(rng.uniform(0.02, 0.95))
                word = train_words[i % len(train_words)][1]
                x, needle, target = niah(tok, buf, rng, 2049, depth, word)
                xin = torch.from_numpy(x[:-1])[None]
                e = model.embed(xin)
                keys = local_key(e)
                vals = torch.cat([e[:, 1:], e[:, -1:]], dim=1)
                hq = run_slices(model, xin)[:, -1]
                cache.append((keys.half(), vals.half(), hq.half(), target, needle))
        torch.save(cache, cache_file)
    store = init_store(bits, 100 + bits)
    store.train()
    opt = torch.optim.AdamW(
        [
            {"params": [store.out_proj.weight], "lr": 2e-3},
            {"params": list(store.gate.parameters()), "lr": 1e-2},
        ],
        weight_decay=0.0,
    )

    def step(entry: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        keys, vals, hq, target, _needle = entry
        store.reset(1, device)
        store.write_pair(keys.float(), vals.float())
        out = store.read_soft(keys.float()[:, -1:], exclude_last=MARGIN)
        fin = model._finish(hq.float() + out, torch.zeros(1, 1, dtype=torch.long), None, False)
        model._aux = []
        logits = model.head(fin)[:, -1]
        return F.cross_entropy(logits, torch.tensor([target])), store.last_scores[0, 0], logits

    for index in range(steps):
        batch = [cache[int(rng.integers(0, len(cache)))] for _ in range(3)]
        opt.zero_grad()
        loss = 0.0
        for entry in batch:
            lm, scores, _ = step(entry)
            loss = loss + lm + 0.5 * F.cross_entropy(scores, torch.tensor(entry[4] - 1))
        (loss / len(batch)).backward()
        torch.nn.utils.clip_grad_norm_(
            [store.out_proj.weight, *store.gate.parameters()], 1.0
        )
        opt.step()
        if index % 100 == 99:
            with torch.no_grad():
                hits = sum(
                    int(step(entry)[2].argmax() == torch.tensor(entry[3])) for entry in cache[:16]
                )
            log(
                f"b{bits} step {index + 1} loss {float(loss.detach()) / len(batch):.3f} "
                f"train16 {hits}/16"
            )
    torch.save(store.state_dict(), checkpoint(bits))
    log(f"b{bits} saved {time.time() - t0:.0f}s")


def prepare(
    model: DormouseModel, tok: Tokenizer, buf: np.memmap, length: int, depth: float, s: int,
    word: str, need_forward: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    rng = np.random.default_rng([s, int(depth * 1000), length])
    x, needle, target = niah(tok, buf, rng, length + 1, depth, word)
    xin = torch.from_numpy(x[:-1])[None]
    with torch.no_grad():
        e = model.embed(xin)
        keys = local_key(e)
        vals = torch.cat([e[:, 1:], e[:, -1:]], dim=1)
        hq = run_slices(model, xin)[:, -1] if need_forward else torch.zeros(1, 1, 768)
    return keys, vals, hq, needle, target


def eval_tables(lengths: list[int], samples: int, depths: list[float]) -> list[dict[str, object]]:
    tok = Tokenizer.from_file(str(TOKENIZER))
    buf = np.memmap(BIN, dtype=np.uint16, mode="r")
    words = word_list(tok)
    order = np.random.default_rng(0).permutation(len(words))
    test_words = [words[i] for i in order[int(0.85 * len(words)) :]]
    stores = {bits: load_store(bits) for bits in BITS}
    rows: list[dict[str, object]] = []
    for length in lengths:
        model = build_model(length, torch.device("cpu"))
        for depth in depths:
            hits = {bits: 0 for bits in BITS}
            top1 = {bits: 0 for bits in BITS}
            for s in range(samples):
                word = test_words[s % len(test_words)][1]
                keys, vals, hq, needle, target = prepare(model, tok, buf, length, depth, s, word)
                for bits, store in stores.items():
                    with torch.no_grad():
                        store.reset(1, torch.device("cpu"))
                        store.write_pair(keys, vals)
                        out = store.read(keys[:, -1:], exclude_last=MARGIN)
                        fin = model._finish(
                            hq + out, torch.zeros(1, 1, dtype=torch.long), None, False
                        )
                        model._aux = []
                        hits[bits] += int(model.head(fin)[:, -1].argmax()) == target
                        top1[bits] += int(store.last_scores[0, 0].argmax()) == needle - 1
            row = {"length": length, "depth": depth, "samples": samples}
            for bits in BITS:
                row[f"exact_b{bits}"] = hits[bits]
                row[f"top1_b{bits}"] = top1[bits]
            rows.append(row)
            log(json.dumps(row))
            (OUT / "niah.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return rows


def collisions(length: int = 262144) -> list[dict[str, object]]:
    """Exact duplicate key codes over one 256k filler window."""
    tok = Tokenizer.from_file(str(TOKENIZER))
    del tok
    buf = np.memmap(BIN, dtype=np.uint16, mode="r")
    rng = np.random.default_rng(9)
    x = torch.from_numpy(filler(length, rng, buf))[None]
    stores = {bits: load_store(bits) for bits in BITS}
    with torch.no_grad():
        e = build_embedding(x)
        keys = local_key(e)
    rows: list[dict[str, object]] = []
    for bits, store in stores.items():
        with torch.no_grad():
            codes = store.key_codes(keys)[0].numpy()
        unique, counts = np.unique(codes, axis=0, return_counts=True)
        shared = int((counts > 1).sum())
        duplicate_cells = int(counts[counts > 1].sum())
        row = {
            "length": length,
            "bits": bits,
            "keys": int(codes.shape[0]),
            "unique_codes": int(unique.shape[0]),
            "duplicate_code_groups": shared,
            "cells_in_duplicate_groups": duplicate_cells,
            "duplicate_cell_fraction": duplicate_cells / codes.shape[0],
            "max_bucket": int(counts.max()),
        }
        rows.append(row)
        log(json.dumps(row))
    (OUT / "collisions.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return rows


def build_embedding(x: torch.Tensor) -> torch.Tensor:
    model = build_model(x.shape[1], torch.device("cpu"))
    with torch.no_grad():
        return model.embed(x)


def bpb() -> list[dict[str, object]]:
    """Held-out bits per byte with the store reading at every position, 2k windows."""
    tok = Tokenizer.from_file(str(TOKENIZER))
    del tok
    buf = np.memmap(HELD, dtype=np.uint16, mode="r")
    length, windows = 2048, 8
    model = build_model(length, torch.device("cpu"))
    bytes_per_token = heldout_bytes_per_token(HELD, 3.63578)
    rows: list[dict[str, object]] = []
    total = 0.0
    for w in range(windows):
        x = torch.from_numpy(np.asarray(buf[w * length : (w + 1) * length], dtype=np.int64))[None]
        y = torch.from_numpy(
            np.asarray(buf[w * length + 1 : (w + 1) * length + 1], dtype=np.int64)
        )[None]
        with torch.no_grad():
            total += float(model.loss(x, y)) * x.numel()
    base = total / (windows * length)
    rows.append({"store": "scan-only", "bpb": base / np.log(2) / bytes_per_token, "loss": base})
    log(json.dumps(rows[-1]))
    stores = {bits: load_store(bits) for bits in BITS}
    for bits, store in stores.items():
        total = 0.0
        for w in range(windows):
            x = torch.from_numpy(
                np.asarray(buf[w * length : (w + 1) * length], dtype=np.int64)
            )[None]
            y = torch.from_numpy(
                np.asarray(buf[w * length + 1 : (w + 1) * length + 1], dtype=np.int64)
            )[None]
            with torch.no_grad():
                h = run_slices(model, x)
                e = model.embed(x)
                keys = local_key(e)
                vals = torch.cat([e[:, 1:], e[:, -1:]], dim=1)
                store.reset(1, torch.device("cpu"))
                store.write_pair(keys, vals)
                out = store.read_all(keys)
                fin = model._finish(h + out, x, None, False)
                model._aux = []
                logits = model.head(fin)
                total += (
                    float(
                        F.cross_entropy(
                            logits.reshape(-1, logits.shape[-1]), y.reshape(-1)
                        )
                    )
                    * x.numel()
                )
        loss = total / (windows * length)
        row = {"store": f"ngram-{bits}bit", "bpb": loss / np.log(2) / bytes_per_token, "loss": loss}
        rows.append(row)
        log(json.dumps(row))
        (OUT / "bpb.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("train", "eval", "collisions", "bpb", "all"))
    parser.add_argument("--bits", default="2,4,8")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--lengths", default="2048,32768,262144")
    parser.add_argument("--depths", default="0.05,0.25,0.5,0.9")
    parser.add_argument("--samples", type=int, default=8)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.mode in ("train", "all"):
        for bits in [int(v) for v in args.bits.split(",")]:
            train_store(bits, args.steps)
    if args.mode in ("eval", "all"):
        eval_tables(
            [int(v) for v in args.lengths.split(",")],
            args.samples,
            [float(v) for v in args.depths.split(",")],
        )
    if args.mode in ("collisions", "all"):
        collisions()
    if args.mode in ("bpb", "all"):
        bpb()


if __name__ == "__main__":
    main()

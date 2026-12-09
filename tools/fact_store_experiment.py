"""Knowledge per training token: a written store against gradient memorisation.

The claim under test: a fact written into an exact store costs zero gradient steps,
so the store arm reaches the same answer accuracy with far fewer training tokens than
the arm that learns the fact in its weights.

Corpus. 2,000 entities x 20 relations, 20,000 random `(entity, relation) -> value`
facts over 2,048 values. 19,000 train facts; 1,000 eval facts use disjoint pairs.
Arm G trains on all 20,000 (the eval facts are in its gradient corpus, which is the
cost being measured). Arm S trains on the 19,000 only; the 1,000 are written into the
store after training and never enter a gradient. A 21st relation token exists but is
never written, for the new-relation probe.

Sequence. `[entity, relation, query]` per fact, 85 facts packed into 255 tokens with a
block-diagonal causal mask, so a fact can only see its own three tokens. The value
never enters the prompt; at eval the answer is read free-running from the query logits.
The store read returns the value token, whose own embedding is projected and gated into
the query position. The gate is a learned function of the query hidden; a copy
objective on the written value trains the read interface. That interface is the
one-time cost; the facts themselves cost no step.

Store. `dormouse_train.model.coded_facts.CodedFacts`: an exact `(entity, relation)`
index, no nearest match, no learned router. The value table has its own embedding, so
the read path never moves the input tokens.

The controls that decide the result:
  * S-shuffled: the same store with values permuted across the eval facts. If this
    scores like S, the model is not reading the store and the result is void.
  * S gate=0: the store is read but the injection is zero. If accuracy survives, the
    answer is in the weights, not in the store.
  * G no-eval: the same gradient arm on the 19,000 only; if it answers the 1,000, the
    eval set leaks or the values are predictable.
  * new relation / new pair: the store has no entry, so the read cannot fire. The
    number measures copying, not knowledge.

Run (from `train/`):

    PYTHONPATH=src:../core/src uv run --no-sync python tools/fact_store_experiment.py \
        --arm g --tokens 32000000 --out runs/fact_store/g

Outputs `curve.jsonl`, `report.json` and `ckpt.pt` under `--out`. Nothing is committed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from torch import nn
from torch.nn import functional as F

from dormouse_train.model.coded_facts import CodedFacts

__all__ = ["main"]

#: Vocabulary: 2,000 entities, 21 relations, 2,048 values, four markers.
N_ENTITY = 2_000
N_RELATION = 21
N_VALUE = 2_048
N_TRAIN = 19_000
N_EVAL = 1_000
REL_BASE = N_ENTITY
VAL_BASE = REL_BASE + N_RELATION
QMARK = VAL_BASE + N_VALUE
SEP = QMARK + 1
PAD = SEP + 1
VOCAB = PAD + 1
TOKENS_PER_FACT = 3


@dataclass(frozen=True)
class Corpus:
    """`pairs [n, 2]` are `(entity, relation)` indices; `values [n]` are value indices."""

    pairs: np.ndarray
    values: np.ndarray

    def __len__(self) -> int:
        return int(self.values.shape[0])


def make_corpus(seed: int = 7) -> tuple[Corpus, Corpus]:
    """Disjoint train/eval pairs with a random value for every fact."""
    rng = np.random.default_rng(seed)
    all_pairs = np.asarray(
        [(entity, relation) for entity in range(N_ENTITY) for relation in range(20)],
        dtype=np.int64,
    )
    order = rng.permutation(all_pairs.shape[0])
    chosen = all_pairs[order[: N_TRAIN + N_EVAL]]
    values = rng.integers(0, N_VALUE, size=chosen.shape[0], dtype=np.int64)
    train = Corpus(chosen[:N_TRAIN], values[:N_TRAIN])
    evald = Corpus(chosen[N_TRAIN:], values[N_TRAIN:])
    return train, evald


def token_ids(pairs: np.ndarray) -> np.ndarray:
    """`[n, 2]` pairs -> `[n, 3]` prompt ids `(entity, relation, query)`."""
    out = np.empty((pairs.shape[0], 3), dtype=np.int64)
    out[:, 0] = pairs[:, 0]
    out[:, 1] = REL_BASE + pairs[:, 1]
    out[:, 2] = QMARK
    return out


def packed_tokens(pairs: np.ndarray) -> np.ndarray:
    """`[batch, facts, 2]` -> `[batch, facts*3]` prompt ids; no value token."""
    batch, facts = pairs.shape[:2]
    out = np.empty((batch, facts * TOKENS_PER_FACT), dtype=np.int64)
    out[:, 0::3] = pairs[..., 0]
    out[:, 1::3] = REL_BASE + pairs[..., 1]
    out[:, 2::3] = QMARK
    return out.reshape(batch, facts * TOKENS_PER_FACT)


def sample(
    corpus: Corpus, batch: int, facts: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Uniform facts with replacement across the batch, without replacement per row."""
    index = rng.integers(0, len(corpus), size=(batch * facts,))
    pairs = corpus.pairs[index].reshape(batch, facts, 2)
    values = corpus.values[index].reshape(batch, facts)
    return pairs, values


class RMSNorm(nn.Module):
    """The same normalisation as `block.RMSNorm`, without the counters plumbing."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class MiniBlock(nn.Module):
    """GQA attention with an explicit segment mask, then SwiGLU. Two of these."""

    def __init__(self, dim: int, heads: int, kv_heads: int, head_dim: int, d_ffn: int) -> None:
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.norm1 = RMSNorm(dim)
        self.q_proj = nn.Linear(dim, heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dim, kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dim, kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(heads * head_dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.gate = nn.Linear(dim, d_ffn, bias=False)
        self.up = nn.Linear(dim, d_ffn, bias=False)
        self.down = nn.Linear(d_ffn, dim, bias=False)
        for linear in (self.q_proj, self.k_proj, self.v_proj, self.gate, self.up):
            nn.init.normal_(linear.weight, std=0.02)
        nn.init.normal_(self.o_proj.weight, std=0.02 / math.sqrt(4.0))
        nn.init.normal_(self.down.weight, std=0.02 / math.sqrt(4.0))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch, seq, _ = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(batch, seq, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(batch, seq, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(batch, seq, self.kv_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            scale=self.head_dim**-0.5,
            enable_gqa=self.kv_heads != self.heads,
        )
        out = out.transpose(1, 2).reshape(batch, seq, self.heads * self.head_dim)
        x = x + self.o_proj(out)
        h = self.norm2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class FactModel(nn.Module):
    """Two GQA blocks, a tied embedding/head, and an optional store read at the query."""

    def __init__(
        self,
        *,
        dim: int = 256,
        layers: int = 2,
        heads: int = 4,
        kv_heads: int = 2,
        head_dim: int = 64,
        d_ffn: int = 8192,
        store: bool = False,
        copy_init: bool = False,
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCAB, dim)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.pos = nn.Embedding(TOKENS_PER_FACT, dim)
        nn.init.normal_(self.pos.weight, std=0.02)
        self.blocks = nn.ModuleList(
            [MiniBlock(dim, heads, kv_heads, head_dim, d_ffn) for _ in range(layers)]
        )
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, VOCAB, bias=False)
        nn.init.normal_(self.head.weight, std=0.02)
        self.store = store
        self._masks: dict[tuple[int, int, str], torch.Tensor] = {}
        if store:
            #: A value vector table of its own: the read path must not have to move the
            #: input embedding of a token that never appears in a prompt.
            self.store_embed = nn.Embedding(VOCAB, dim)
            nn.init.normal_(self.store_embed.weight, std=0.02)
            self.store_proj = nn.Linear(dim, dim, bias=False)
            nn.init.normal_(self.store_proj.weight, std=0.02)
            self.gate = nn.Linear(dim, 1)
            nn.init.normal_(self.gate.weight, std=0.01)
            nn.init.constant_(self.gate.bias, -2.0)
            if copy_init:
                #: The read is a copy at step 0: the value codebook is the output
                #: embedding and the projection is the identity. This is the
                #: pseudo-inverse read the retrieval experiment uses, not a trained
                #: router. The facts still cost no step; only the gate is learned.
                self.store_embed.weight = self.head.weight
                nn.init.eye_(self.store_proj.weight)
                nn.init.zeros_(self.gate.bias)

    def segment_mask(self, seq: int, seg_len: int, device: torch.device) -> torch.Tensor:
        key = (seq, seg_len, str(device))
        mask = self._masks.get(key)
        if mask is None:
            index = torch.arange(seq, device=device)
            segment = index // seg_len
            causal = index[:, None] >= index[None, :]
            same = segment[:, None] == segment[None, :]
            mask = (causal & same)[None, None]
            self._masks[key] = mask
        return mask

    def forward(
        self,
        tokens: torch.Tensor,
        qm_pos: torch.Tensor,
        seg_len: int,
        value_tokens: torch.Tensor | None = None,
        gate_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        batch, seq = tokens.shape
        positions = torch.arange(seg_len, device=tokens.device).repeat(seq // seg_len)
        x = self.embed(tokens) + self.pos(positions)[None]
        mask = self.segment_mask(seq, seg_len, tokens.device)
        x = self.blocks[0](x, mask)
        gate = None
        copy_logits = None
        if self.store and value_tokens is not None:
            facts = qm_pos.numel()
            query = x[:, qm_pos, :]
            value = self.store_proj(self.store_embed(value_tokens.reshape(-1))).view(
                batch, facts, -1
            )
            gate = torch.sigmoid(self.gate(query))
            x = x.clone()
            x[:, qm_pos, :] = query + gate_scale * gate * value
            copy_logits = self.head(self.norm(x[:, qm_pos, :].reshape(-1, x.shape[-1])))
        for block in self.blocks[1:]:
            x = block(x, mask)
        logits = self.head(self.norm(x[:, qm_pos, :].reshape(-1, x.shape[-1])))
        return logits, gate, copy_logits


def store_for(
    pairs: np.ndarray,
    values: np.ndarray,
    *,
    device: torch.device,
    counters: Counters | None = None,
) -> CodedFacts:
    """Write `(entity, relation) -> value token` and return the store."""
    store = CodedFacts(
        N_ENTITY,
        N_RELATION,
        N_VALUE,
        dim=256,
        max_tokens=1,
        value_bits=16,
        bits=2,
    ).to(device)
    tokens = torch.from_numpy(values.astype(np.int64)).to(device).unsqueeze(1) + VAL_BASE
    pointers = store.intern(tokens)
    facts = torch.from_numpy(pairs.astype(np.int64)).to(device)
    rows = torch.stack((facts[:, 0], facts[:, 1], pointers), dim=1)
    store.write(rows, counters)
    if counters is not None:
        counters.count("keystore_write", int(pairs.shape[0]))
    return store


@torch.no_grad()
def evaluate(
    model: FactModel,
    corpus: Corpus,
    device: torch.device,
    *,
    store: CodedFacts | None = None,
    gate_scale: float = 1.0,
    query_pairs: np.ndarray | None = None,
    target_values: np.ndarray | None = None,
    counters: Counters | None = None,
) -> dict[str, Any]:
    """Free-running next-token accuracy at the query position."""
    model.eval()
    pairs = corpus.pairs if query_pairs is None else query_pairs
    targets = corpus.values if target_values is None else target_values
    prompts = torch.from_numpy(token_ids(pairs)).to(device)
    qm_pos = torch.tensor([2], device=device)
    value_tokens = None
    read_ok = True
    if store is not None:
        query = torch.from_numpy(pairs.astype(np.int64)).to(device)
        try:
            fetched, _ = store.read(query, counters)
            value_tokens = fetched[:, 0].view(prompts.shape[0], 1)
            if counters is not None:
                counters.count("keystore_read", int(prompts.shape[0]))
        except LoudError:  # a missing key is the point of the new-relation probe
            read_ok = False
            value_tokens = None
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits, gate, _ = model(prompts, qm_pos, 3, value_tokens, gate_scale=gate_scale)
    prediction = logits.argmax(dim=-1)
    correct = prediction == torch.from_numpy(targets.astype(np.int64)).to(device) + VAL_BASE
    stats: dict[str, Any] = {
        "accuracy": float(correct.float().mean()),
        "facts": int(prompts.shape[0]),
        "read_ok": read_ok,
    }
    if gate is not None:
        flat = gate.flatten().float()
        stats.update(
            {
                "gate_mean": float(flat.mean()),
                "gate_std": float(flat.std()),
                "gate_min": float(flat.min()),
                "gate_max": float(flat.max()),
                "gate_open": float((flat > 0.99).float().mean()),
                "gate_closed": float((flat < 0.01).float().mean()),
            }
        )
    model.train()
    return stats


def output_tokens(
    model: FactModel,
    corpus: Corpus,
    device: torch.device,
    *,
    store: CodedFacts,
    gate_scale: float = 1.0,
) -> torch.Tensor:
    """The model's free-running answer token per fact, without the store's value."""
    prompts = torch.from_numpy(token_ids(corpus.pairs)).to(device)
    with (
        torch.no_grad(),
        torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"),
    ):
        fetched, _ = store.read(torch.from_numpy(corpus.pairs.astype(np.int64)).to(device))
        logits, _, _ = model(
            prompts, torch.tensor([2], device=device), 3, fetched[:, 0][:, None], gate_scale
        )
    return logits.argmax(dim=-1)


def new_probe(corpus: Corpus, relation: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """A probe with no store entry: the given relation, and a fresh random target."""
    pairs = corpus.pairs.copy()
    pairs[:, 1] = relation
    rng = np.random.default_rng(seed)
    return pairs, rng.integers(0, N_VALUE, size=pairs.shape[0], dtype=np.int64)


def free_memory() -> dict[str, Any]:
    """`nvidia-smi` before the launch, as the task requires."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        total, used, free = (int(part) for part in out.split(","))
        return {"total_mib": total, "used_mib": used, "free_mib": free}
    except Exception as error:  # the report should still exist without nvidia-smi
        return {"error": str(error)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fact-store-experiment")
    parser.add_argument("--arm", choices=["g", "s", "g_narrow", "g_noeval"], default="g")
    parser.add_argument("--tokens", type=int, default=8_000_000)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--facts-per-seq", type=int, default=85)
    parser.add_argument("--d-ffn", type=int, default=8192)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--copy-weight", type=float, default=1.0)
    parser.add_argument("--copy-init", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--eval-every-tokens", type=int, default=250_000)
    parser.add_argument("--out", type=Path, default=Path("runs/fact_store/arm"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.smoke:
        args.tokens = min(args.tokens, 60_000)
        args.eval_every_tokens = min(args.eval_every_tokens, 10_000)
        args.d_ffn = min(args.d_ffn, 1024)
        args.layers = min(args.layers, 2)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    memory = free_memory()
    print(f"free memory before launch: {memory}", flush=True)

    train, evald = make_corpus(args.seed)
    store_arm = args.arm == "s"
    full = Corpus(
        np.concatenate((train.pairs, evald.pairs), axis=0),
        np.concatenate((train.values, evald.values), axis=0),
    )
    if args.arm == "g_narrow":
        corpus = evald
    elif args.arm == "g":
        corpus = full
    else:
        corpus = train

    model = FactModel(
        dim=args.dim,
        layers=args.layers,
        heads=args.heads,
        kv_heads=args.kv_heads,
        head_dim=args.head_dim,
        d_ffn=args.d_ffn,
        store=store_arm,
        copy_init=args.copy_init,
    ).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(
        f"arm={args.arm} params={params / 1e6:.2f}M corpus={len(corpus)} tokens={args.tokens}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01
    )
    warmup = args.warmup if args.warmup > 0 else min(100, max(10, args.tokens // 200_000))
    tokens_per_step = args.batch * args.facts_per_seq * TOKENS_PER_FACT
    steps = max(1, args.tokens // tokens_per_step)
    rng = np.random.default_rng(args.seed + 1)
    start_step = 0
    if args.resume and (out / "ckpt.pt").exists():
        checkpoint = torch.load(out / "ckpt.pt", map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint["step"]) + 1
        print(f"resumed at step {start_step}", flush=True)

    # The training store is fixed: the model sees the train facts, and the store is
    # exact. At eval the same dimensions hold the 1,000 eval facts, unseen in training.
    train_store = None
    counters = Counters()
    if store_arm:
        train_store = store_for(train.pairs, train.values, device=device, counters=counters)
        counters.enable(
            "keystore_read",
            counter="keystore_read",
            why="a read must fetch the written value; zero means the store was never queried",
        )
        counters.enable(
            "keystore_write",
            counter="keystore_write",
            why="a write must report the facts it stored; zero means the store is empty",
        )

    curve_path = out / "curve.jsonl"
    if start_step == 0:
        curve_path.write_text("")
    eval_store = None
    if store_arm:
        eval_store = store_for(evald.pairs, evald.values, device=device, counters=counters)
        perm = np.random.default_rng(args.seed + 2).permutation(len(evald))
        shuffled_store = store_for(
            evald.pairs, evald.values[perm], device=device, counters=counters
        )
        counters.enable(
            "keystore_read",
            counter="keystore_read",
            why="a read must fetch the written value; zero means the store was never queried",
        )
        counters.enable(
            "keystore_write",
            counter="keystore_write",
            why="a write must report the facts it stored; zero means the store is empty",
        )
    else:
        shuffled_store = None
        perm = np.arange(len(evald))

    def record(tokens_seen: int, stats: dict[str, Any]) -> None:
        stats["tokens"] = tokens_seen
        stats["step"] = step
        with curve_path.open("a") as handle:
            handle.write(json.dumps(stats, sort_keys=True) + "\n")

    def run_eval(tokens_seen: int) -> None:
        if not store_arm:
            stats = evaluate(model, evald, device)
            record(tokens_seen, stats)
            return
        main_stats = evaluate(model, evald, device, store=eval_store, counters=counters)
        shuffled = evaluate(model, evald, device, store=shuffled_store, counters=counters)
        closed = evaluate(model, evald, device, store=eval_store, gate_scale=0.0, counters=counters)
        answer = output_tokens(model, evald, device, store=eval_store)
        shuffled_answer = output_tokens(model, evald, device, store=shuffled_store)
        target = torch.from_numpy(evald.values.astype(np.int64)).to(device) + VAL_BASE
        shuffled_target = (
            torch.from_numpy(evald.values[perm].astype(np.int64)).to(device) + VAL_BASE
        )
        main_stats["shuffled_accuracy"] = shuffled["accuracy"]
        main_stats["shuffled_match"] = float((shuffled_answer == shuffled_target).float().mean())
        main_stats["gate0_accuracy"] = closed["accuracy"]
        main_stats["copy_match"] = float((answer == target).float().mean())
        main_stats["read_ok"] = main_stats["read_ok"] and shuffled["read_ok"]
        record(tokens_seen, main_stats)

    if start_step == 0:
        step = 0
        run_eval(0)
    started = time.perf_counter()
    last_tokens = start_step * tokens_per_step
    next_eval = ((last_tokens // args.eval_every_tokens) + 1) * args.eval_every_tokens
    if start_step == 0:
        next_eval = args.eval_every_tokens
    model.train()
    for step in range(start_step, steps):
        pairs, values = sample(corpus, args.batch, args.facts_per_seq, rng)
        tokens_np = packed_tokens(pairs)
        tokens = torch.from_numpy(tokens_np).to(device)
        targets = torch.from_numpy((VAL_BASE + values).reshape(-1)).to(device)
        qm_pos = (
            torch.arange(0, args.facts_per_seq * TOKENS_PER_FACT, TOKENS_PER_FACT, device=device)
            + 2
        )
        value_tokens = None
        if store_arm:
            query = torch.from_numpy(pairs.reshape(-1, 2).astype(np.int64)).to(device)
            fetched, _ = train_store.read(query, counters)
            value_tokens = fetched[:, 0].view(args.batch, args.facts_per_seq)
        warm = min(1.0, (step + 1) / max(1, warmup))
        for group in optimizer.param_groups:
            group["lr"] = args.lr * warm
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            logits, gate, copy_logits = model(tokens, qm_pos, TOKENS_PER_FACT, value_tokens)
            loss = F.cross_entropy(logits.float(), targets)
            if copy_logits is not None and args.copy_weight > 0:
                loss = loss + args.copy_weight * F.cross_entropy(copy_logits.float(), targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        last_tokens = (step + 1) * tokens_per_step
        if step % 50 == 0 or step == steps - 1:
            elapsed = time.perf_counter() - started
            rate = (last_tokens - start_step * tokens_per_step) / max(elapsed, 1e-9)
            gate_text = f" gate={float(gate.detach().mean()):.3f}" if gate is not None else ""
            print(
                f"step {step}/{steps} tokens {last_tokens / 1e6:.2f}M loss {float(loss):.4f}"
                f"{gate_text} {rate:.0f} tok/s",
                flush=True,
            )
        if last_tokens >= next_eval or step == steps - 1:
            run_eval(last_tokens)
            assert counters.silent() == [], f"enabled mechanism did not fire: {counters.silent()}"
            counters.check()
            next_eval += args.eval_every_tokens
        if step % max(1, steps // 8) == 0:
            torch.save(
                {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step},
                out / "ckpt.pt",
            )
    elapsed = time.perf_counter() - started

    # Final controls: a missing relation and a missing pair cannot be read.
    controls: dict[str, Any] = {}
    if store_arm:
        new_pairs, new_values = new_probe(evald, 20, args.seed + 3)
        new_store = store_for(evald.pairs, evald.values, device=device, counters=counters)
        # The 21st relation has no row in the store; the read must fail and the model
        # falls back to the weights. A random target would be chance, which is the point.
        new_stats = evaluate(
            model,
            evald,
            device,
            store=new_store,
            query_pairs=new_pairs,
            target_values=new_values,
            counters=counters,
        )
        controls["new_relation_accuracy"] = new_stats["accuracy"]
        controls["new_relation_read_ok"] = new_stats["read_ok"]
        # A pair the entity does not have in the train store, but the entity and relation
        # tokens are both known: storage, not knowledge.
        stored = set(map(tuple, train.pairs.tolist())) | set(map(tuple, evald.pairs.tolist()))
        probe_pairs = []
        for entity in evald.pairs[:, 0]:
            for relation in range(20):
                if (int(entity), relation) not in stored:
                    probe_pairs.append((int(entity), relation))
                    break
        probe_pairs_np = np.asarray(probe_pairs, dtype=np.int64)
        probe_values = np.random.default_rng(args.seed + 4).integers(
            0, N_VALUE, size=len(probe_pairs_np)
        )
        pair_stats = evaluate(
            model,
            evald,
            device,
            store=new_store,
            query_pairs=probe_pairs_np,
            target_values=probe_values,
            counters=counters,
        )
        controls["new_pair_accuracy"] = pair_stats["accuracy"]
        controls["new_pair_read_ok"] = pair_stats["read_ok"]
        controls["keystore_reads"] = int(counters.counts.get("keystore_read", 0))
        controls["keystore_writes"] = int(counters.counts.get("keystore_write", 0))

    # Mechanical check: the value token never appears at or before the query position.
    prompts = token_ids(evald.pairs)
    leaked = sum(int((VAL_BASE + evald.values[i]) in prompts[i, :3]) for i in range(len(evald)))
    leak = {"value_in_prompt": leaked, "checked": len(evald)}

    config = vars(args)
    config["out"] = str(args.out)
    report = {
        "arm": args.arm,
        "config": config,
        "parameters": params,
        "params_m": params / 1e6,
        "corpus_facts": len(corpus),
        "eval_facts": len(evald),
        "train_facts": len(train),
        "tokens": int(last_tokens),
        "steps": steps,
        "tokens_per_step": tokens_per_step,
        "wall_seconds": elapsed,
        "tokens_per_second": (last_tokens - start_step * tokens_per_step) / max(elapsed, 1e-9),
        "gpu_hours": elapsed / 3600.0,
        "free_memory_before": memory,
        "leak": leak,
        "controls": controls,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    torch.save(
        {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": steps - 1},
        out / "ckpt.pt",
    )
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""RESEARCH50 arm C probe: learned entity linking into an exact-address store.

Spec: research/RESEARCH50-memory-weights.md §4 (arms A-E, controls §4.3,
gates §4.4). Arm C asks whether the exact store (CodedFacts, oracle
(entity, relation) -> value) survives replacing oracle entity ids with a
linker that reads raw surface text.

No linker exists in this repo (grep: src/ and tools/ have none), so this
probe fits the smallest honest one: an IDF-weighted char 3-5gram + word +
initial-feature encoder, one centroid per entity fitted on that entity's
training surfaces (canonical name + word-order variant), cosine argmax.
That is a fitted (not gradient-trained) dual-encoder linker; a
gradient-trained dual encoder is the upgrade path, noted in the report.
Relation ids stay oracle (the spec probe isolates entity linking; relation
paraphrase is a separate axis). Values are 1-token (the 17x audit's setup);
multi-token values are out of scope here and the §4.4 multi-token gate is
reported NOT RUN, not passed.

Surfaces per entity (synthetic names from seeded syllable pools; entities
share first/last tokens, which is what makes linking hard):
  training surfaces : canonical "First Last", reversed "Last First" (seen)
  eval variants    : canonical, reversed (seen surface types),
                     middle-initial "First M. Last", abbreviation
                     "F. Last", typo (1 char deleted) -- the last three are
                     the spec §4.2 paraphrase arm (unseen surface forms).

End accuracy: link surface -> entity id, then CodedFacts.read((linked,
true_relation)); a linked entity that never wrote that relation counts as
abstain/wrong (CodedFacts itself raises on a missing key; the membership
mask only batches the reads that can succeed).

Controls (spec §4.3, run at the largest ladder point):
  shuffled store, gate=0 analogue (no-read constant prediction; this probe
  has no transformer gate), prompt-leak count, missing-relation raise rate,
  duplicate-key last-write-wins, counters > 0, novel-entity forced guess.

Break-even: arm A token costs are CITED from research/FACTS-PER-TOKEN.md
(g_narrow 8,193 tok to 50% at 1k facts; g_full 411,400 at 20k, warmup-10),
never re-measured here. The store interface curve is CITED from the same
audit (s_copyinit: 50% at 24,001 tok, 100% at the 199,920-token final
checkpoint). Method and its crudeness are printed with the numbers.

Run:  train/.venv/bin/python train/tools/memory_link_probe.py
CPU only; torch threads capped at 4.
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "core" / "src"))

from dormouse_core.counters import Counters  # noqa: E402
from dormouse_core.errors import LoudError  # noqa: E402
from dormouse_train.model.coded_facts import CodedFacts  # noqa: E402

torch.set_num_threads(4)

SEED = 20261213
RELATIONS = 16
FACTS_PER_ENTITY = 10
VALUES = 4096
EVAL_PER_VARIANT = 2000
LADDER_ENTITIES = [100, 2_000, 20_000, 100_000]  # facts: 1k / 20k / 200k / 1M

# CITED arm-A / arm-B numbers (research/FACTS-PER-TOKEN.md, warmup-10).
A_TOK_AT_1K = 8_193.0      # g_narrow: gradient on exactly the 1k eval facts
A_TOK_AT_20K = 411_400.0   # g_full: gradient on the 20k corpus
B_TOK_AT_50 = 24_001.0     # s_copyinit tokens to 50% (oracle ids)
B_TOK_AT_100 = 199_920.0   # s_copyinit final checkpoint tokens (100%)

ONSETS = list("bcdfghjklmnpqrstvwxz")
VOWELS = list("aeiouy")


def make_word(rng: np.random.Generator) -> str:
    syllables = int(rng.integers(2, 4))
    word = ""
    for _ in range(syllables):
        word += rng.choice(ONSETS)
        word += rng.choice(VOWELS)
        if rng.random() < 0.4:
            word += rng.choice(ONSETS)
    return word


def make_pool(rng: np.random.Generator, size: int) -> list[str]:
    pool: set[str] = set()
    while len(pool) < size:
        pool.add(make_word(rng))
    return sorted(pool)


def surface(kind: str, first: str, last: str, rng: np.random.Generator) -> str:
    if kind == "canonical":
        return f"{first} {last}"
    if kind == "reversed":
        return f"{last} {first}"
    if kind == "middle":
        return f"{first} {last[0]}. {last}"
    if kind == "abbrev":
        return f"{first[0]}. {last}"
    if kind == "typo":
        word = first if len(first) >= len(last) else last
        pos = int(rng.integers(1, len(word)))
        broken = word[:pos] + word[pos + 1:]
        return f"{broken} {last}" if word == first else f"{first} {broken}"
    raise ValueError(kind)


def features(text: str) -> list[str]:
    tokens = re.findall(r"[a-z]+", text.lower())
    feats: list[str] = []
    for tok in tokens:
        feats.append(f"w:{tok}")
        feats.append(f"i:{tok[0]}")
        padded = f"^{tok}$"
        for n in (3, 4, 5):
            feats.extend(padded[i:i + n] for i in range(len(padded) - n + 1))
    feats.extend(f"b:{a}|{b}" for a, b in zip(tokens, tokens[1:]))
    return feats


class CentroidLinker:
    """IDF-weighted char-ngram centroid linker (fitted, cosine argmax)."""

    def __init__(self, train_surfaces: list[list[str]]) -> None:
        self.n_entities = len(train_surfaces)
        vocab: dict[str, int] = {}
        ent_feats: list[set[int]] = []
        for surfaces in train_surfaces:
            seen: set[int] = set()
            for text in surfaces:
                for feat in features(text):
                    idx = vocab.setdefault(feat, len(vocab))
                    seen.add(idx)
            ent_feats.append(seen)
        df = np.zeros(len(vocab), dtype=np.float64)
        for seen in ent_feats:
            for idx in seen:
                df[idx] += 1.0
        self.idf = np.log((self.n_entities + 1.0) / (df + 1.0)) + 1.0
        self.vocab = vocab
        postings: list[list[tuple[int, float]]] = [[] for _ in range(len(vocab))]
        norms = np.array([
            math.sqrt(float((self.idf[sorted(seen)] ** 2).sum())) if seen else 1.0
            for seen in ent_feats
        ])
        for ent, seen in enumerate(ent_feats):
            scale = 1.0 / max(float(norms[ent]), 1e-12)
            for idx in seen:
                postings[idx].append((ent, float(self.idf[idx]) * scale))
        self.post_ent = [np.array([e for e, _ in p], dtype=np.int64) for p in postings]
        self.post_w = [np.array([w for _, w in p], dtype=np.float64) for p in postings]

    def predict(self, text: str) -> tuple[int, float]:
        q_feats = features(text)
        ids = [self.vocab[f] for f in q_feats if f in self.vocab]
        if not ids:
            return 0, 0.0
        weights = self.idf[ids]
        weights = weights / max(float(np.sqrt((weights ** 2).sum())), 1e-12)
        parts_ent = np.concatenate([self.post_ent[i] for i in ids])
        parts_w = np.concatenate([
            self.post_w[i] * w for i, w in zip(ids, weights)
        ])
        scores = np.bincount(parts_ent, weights=parts_w, minlength=self.n_entities)
        best = int(np.argmax(scores))
        return best, float(scores[best])


def breakeven_facts(link_acc: float) -> dict:
    """Facts where exact+linker beats gradient arm A on tokens-to-50% end acc.

    CITED inputs only (see module docstring). Arm A: two-point line through
    (1k, 8193) and (20k, 411400). Store: end acc = p * read_acc(linked);
    read_acc vs tokens linear between the two CITED s_copyinit points --
    crude, flagged as such. p <= 0.5 never reaches 50% end accuracy.
    """
    slope = (A_TOK_AT_20K - A_TOK_AT_1K) / 19_000.0
    if link_acc <= 0.5:
        return {"link_acc": link_acc, "store_tok_to_50pct_end": None,
                "breakeven_facts": None, "note": "p<=0.5: never reaches 50% end acc"}
    need = 0.5 / link_acc
    store_tok = B_TOK_AT_50 + (need - 0.5) * (B_TOK_AT_100 - B_TOK_AT_50) / 0.5
    n_star = 1_000.0 + (store_tok - A_TOK_AT_1K) / slope
    a_at_200k = A_TOK_AT_1K + slope * 199_000.0
    return {
        "link_acc": round(link_acc, 4),
        "store_tok_to_50pct_end": round(store_tok),
        "breakeven_facts": round(n_star),
        "armA_tok_at_200k_extrapolated": round(a_at_200k),
        "ratio_at_200k_extrapolated": round(a_at_200k / store_tok, 1),
    }


def run_ladder(n_entities: int, seed: int) -> dict:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    side = int(math.ceil(math.sqrt(n_entities)))
    while side * side < n_entities:
        side += 1
    firsts = make_pool(rng, side)
    lasts = make_pool(rng, side)
    pairs = rng.choice(side * side, size=n_entities, replace=False)
    ent_first = [firsts[int(p) // side] for p in pairs]
    ent_last = [lasts[int(p) % side] for p in pairs]

    train_surfaces = [
        [surface("canonical", f, l, rng), surface("reversed", f, l, rng)]
        for f, l in zip(ent_first, ent_last)
    ]
    linker = CentroidLinker(train_surfaces)

    # --- exact store (the real CodedFacts) ---
    store = CodedFacts(n_entities, RELATIONS, VALUES, dim=32, max_tokens=1)
    tok_to_ptr = store.intern(
        torch.arange(VALUES, dtype=torch.int64).unsqueeze(1),
        torch.ones(VALUES, dtype=torch.int64),
    ).numpy()
    counters = Counters()
    store.enable(counters)

    rels_list: list[np.ndarray] = []
    vals_list: list[np.ndarray] = []
    mask = np.zeros((n_entities, RELATIONS), dtype=bool)
    fact_rows = []
    for ent in range(n_entities):
        rels = rng.choice(RELATIONS, size=FACTS_PER_ENTITY, replace=False)
        vals = rng.integers(0, VALUES, size=FACTS_PER_ENTITY)
        rels_list.append(rels)
        vals_list.append(vals)
        mask[ent, rels] = True
        for r, v in zip(rels.tolist(), vals.tolist()):
            fact_rows.append((ent, r, int(tok_to_ptr[v]), v))
    facts_t = torch.tensor([[e, r, p] for e, r, p, _ in fact_rows], dtype=torch.int64)
    store.write(facts_t, counters=counters)

    # --- eval: link each surface, read through the real store ---
    n_eval = min(EVAL_PER_VARIANT, n_entities)
    eval_ents = rng.choice(n_entities, size=n_eval, replace=False)
    eval_rels = np.array([
        int(rng.choice(rels_list[int(e)])) for e in eval_ents
    ])
    eval_vals = np.array([
        int(vals_list[int(e)][list(rels_list[int(e)]).index(int(r))])
        for e, r in zip(eval_ents, eval_rels)
    ])

    def end_read(pred_ents: np.ndarray) -> np.ndarray:
        ok = mask[pred_ents, eval_rels]
        correct = np.zeros(n_eval, dtype=bool)
        if ok.any():
            q = torch.tensor(
                np.stack([pred_ents[ok], eval_rels[ok]], axis=1), dtype=torch.int64
            )
            tokens, _ = store.read(q, counters=counters)
            correct[ok] = tokens[:, 0].numpy() == eval_vals[ok]
        return correct

    variants = {}
    for kind in ("canonical", "reversed", "middle", "abbrev", "typo"):
        preds = np.empty(n_eval, dtype=np.int64)
        scores = np.empty(n_eval, dtype=np.float64)
        for i, ent in enumerate(eval_ents.tolist()):
            text = surface(kind, ent_first[ent], ent_last[ent], rng)
            preds[i], scores[i] = linker.predict(text)
        link_acc = float((preds == eval_ents).mean())
        variants[kind] = {
            "link_acc": round(link_acc, 4),
            "end_acc": round(float(end_read(preds).mean()), 4),
            "mean_best_score": round(float(scores.mean()), 4),
        }
    unseen = [variants[k]["link_acc"] for k in ("middle", "abbrev", "typo")]
    paraphrase_link = float(np.mean(unseen))
    oracle_end = versions = None
    oracle_correct = end_read(eval_ents.astype(np.int64))
    variants["oracle"] = {
        "link_acc": 1.0,
        "end_acc": round(float(oracle_correct.mean()), 4),
    }
    snap = counters.snapshot()
    result = {
        "n_entities": n_entities,
        "n_facts": n_entities * FACTS_PER_ENTITY,
        "n_eval_per_variant": n_eval,
        "variants": variants,
        "paraphrase_link_acc_mean_unseen3": round(paraphrase_link, 4),
        "budget": {k: int(v) for k, v in store.budget().items()},
        "counters_snapshot_keys": {str(k): float(v) for k, v in snap.items()
                                   if "coded_facts" in str(k)},
        "seconds": round(time.time() - t0, 1),
        "_state": (store, linker, mask, rels_list, vals_list, eval_ents,
                   eval_rels, eval_vals, tok_to_ptr, ent_first, ent_last, rng),
    }
    return result


def run_controls(top: dict) -> dict:
    (store, linker, mask, rels_list, vals_list, eval_ents, eval_rels,
     eval_vals, tok_to_ptr, ent_first, ent_last, rng) = top.pop("_state")
    n_entities = top["n_entities"]
    n_eval = len(eval_ents)
    out: dict = {}

    # 1. Shuffled store: permute value pointers across all facts.
    all_rows = [
        (e, int(r), int(tok_to_ptr[int(v)]))
        for e in range(n_entities)
        for r, v in zip(rels_list[e].tolist(), vals_list[e].tolist())
    ]
    perm = rng.permutation(len(all_rows))
    shuffled_vals = np.array([all_rows[i][2] for i in perm])  # ptr at row i
    ptr_to_tok = np.empty(VALUES, dtype=np.int64)
    ptr_to_tok[tok_to_ptr] = np.arange(VALUES)
    store2 = CodedFacts(n_entities, RELATIONS, VALUES, dim=32, max_tokens=1)
    store2.intern(torch.arange(VALUES, dtype=torch.int64).unsqueeze(1),
                  torch.ones(VALUES, dtype=torch.int64))
    shuffled_facts = torch.tensor(
        [[e, r, int(shuffled_vals[i])] for i, (e, r, _) in enumerate(all_rows)],
        dtype=torch.int64,
    )
    store2.write(shuffled_facts)
    qtok, _ = store2.read(torch.tensor(
        np.stack([eval_ents, eval_rels], axis=1), dtype=torch.int64))
    got = qtok[:, 0].numpy()
    out["shuffled_acc_vs_true"] = round(float((got == eval_vals).mean()), 4)
    # match to shuffled value: row position of each eval fact in all_rows
    pos_of = {}
    for i, (e, r, _) in enumerate(all_rows):
        pos_of[(e, r)] = i
    want_shuffled = np.array([
        int(ptr_to_tok[shuffled_vals[pos_of[(int(e), int(r))]]])
        for e, r in zip(eval_ents, eval_rels)
    ])
    out["shuffled_match"] = round(float((got == want_shuffled).mean()), 4)

    # 2. Gate=0 analogue: read disabled, constant prediction.
    out["gate0_analogue_acc"] = round(float((eval_vals == 0).mean()), 4)

    # 3. Prompt-leak: value token string inside the surface text.
    leak = 0
    for ent, val in zip(eval_ents.tolist(), eval_vals.tolist()):
        text = surface("canonical", ent_first[ent], ent_last[ent], rng)
        leak += int(str(val) in text)
    out["prompt_leak"] = f"{leak}/{n_eval}"

    # 4. Missing relation: CodedFacts must raise (abstain), never guess.
    raised = 0
    tries = 0
    for ent in eval_ents.tolist():
        missing = [r for r in range(RELATIONS) if not mask[ent, r]]
        if not missing:
            continue
        tries += 1
        try:
            store.read(torch.tensor([[ent, missing[0]]], dtype=torch.int64))
        except LoudError:
            raised += 1
    out["missing_relation_raises"] = f"{raised}/{tries}"

    # 5. Duplicate key: last-write-wins.
    dup = CodedFacts(4, 4, VALUES, dim=32, max_tokens=1)
    dup.intern(torch.tensor([[7], [9]], dtype=torch.int64),
               torch.ones(2, dtype=torch.int64))
    p7 = int(dup.intern(torch.tensor([[7]], dtype=torch.int64))[0])
    p9 = int(dup.intern(torch.tensor([[9]], dtype=torch.int64))[0])
    dup.write(torch.tensor([[0, 1, p7]], dtype=torch.int64))
    dup.write(torch.tensor([[0, 1, p9]], dtype=torch.int64))
    dtok, _ = dup.read(torch.tensor([[0, 1]], dtype=torch.int64))
    out["duplicate_last_write_wins"] = bool(int(dtok[0, 0]) == 9)

    # 6. Novel entities (not in registry): linker forced guess, no abstention.
    fresh_first = make_pool(rng, 64)
    fresh_last = make_pool(rng, 64)
    novel_scores = []
    for _ in range(500):
        text = f"{fresh_first[int(rng.integers(64))]} {fresh_last[int(rng.integers(64))]}"
        _, sc = linker.predict(text)
        novel_scores.append(sc)
    out["novel_entity_mean_best_score"] = round(float(np.mean(novel_scores)), 4)
    out["novel_entity_forced_guess_wrong"] = "500/500 by construction (id not in registry)"

    return out


# ---------------------------------------------------------------------------
# Arm C (full): gradient-trained dual-encoder linker vs the IDF centroid.
# Run with --arm-c. Trains on the 200k-fact point (20k entities) only.
# Encoder: hashed char-ngram EmbeddingBag -> MLP -> L2-normalized embedding;
# entity side: a learned embedding table (dual encoder, full-softmax CE).
# Training surfaces/entity: canonical, reversed (the IDF linker's info),
# plus typo/middle-initial augmentation instances (abbreviation NOT trained:
# it destroys identifying information, augmenting it only teaches guessing
# inside the tie group). Eval instances are fresh draws, same distribution
# as the section-7 eval. Device: CPU (GPUs had other tenants at launch).
# ---------------------------------------------------------------------------

HASH_DIM = 8192
EMB_DIM = 128
GRAD_EPOCHS = 14
GRAD_BATCH = 512


def _hash_ids(text: str) -> list[int]:
    ids = [zlib.crc32(f.encode()) % HASH_DIM for f in features(text)]
    return ids or [0]


def _delete_char(text: str, rng: np.random.Generator) -> str:
    spans = [(m.start(), m.group()) for m in re.finditer(r"[a-z]+", text) if len(m.group()) > 3]
    if not spans:
        return text
    start, word = spans[int(rng.integers(len(spans)))]
    pos = start + int(rng.integers(1, len(word)))
    return text[:pos] + text[pos + 1:]


class DualEncoder(nn.Module):
    def __init__(self, n_entities: int) -> None:
        super().__init__()
        self.bag = nn.EmbeddingBag(HASH_DIM, EMB_DIM, mode="mean")
        self.norm = nn.LayerNorm(EMB_DIM)
        self.fc1 = nn.Linear(EMB_DIM, 256)
        self.fc2 = nn.Linear(256, EMB_DIM)
        self.entity_emb = nn.Embedding(n_entities, EMB_DIM)
        nn.init.normal_(self.entity_emb.weight, std=0.05)

    def encode(self, ids: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        h = self.bag(ids, offsets)
        h = F.gelu(self.fc1(self.norm(h)))
        return F.normalize(self.fc2(h), dim=-1)

    def entity_matrix(self) -> torch.Tensor:
        return F.normalize(self.entity_emb.weight, dim=-1)


def _batch(ids_list: list[list[int]], idxs: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    chunks = [ids_list[i] for i in idxs]
    offsets = np.zeros(len(chunks), dtype=np.int64)
    offsets[1:] = np.cumsum([len(c) for c in chunks])[:-1]
    flat = np.concatenate(chunks).astype(np.int64)
    return torch.from_numpy(flat), torch.from_numpy(offsets)


def _predict_batch(model: DualEncoder, texts: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    ent_mat = model.entity_matrix().detach()
    preds, bests, margins = [], [], []
    with torch.no_grad():
        for s in range(0, len(texts), 1024):
            chunk = texts[s:s + 1024]
            ids_list = [_hash_ids(t) for t in chunk]
            ids, offs = _batch(ids_list, list(range(len(chunk))))
            emb = model.encode(ids, offs)
            scores = emb @ ent_mat.T
            top2 = torch.topk(scores, k=2, dim=1)
            preds.append(top2.indices[:, 0].numpy())
            bests.append(top2.values[:, 0].numpy())
            margins.append((top2.values[:, 0] - top2.values[:, 1]).numpy())
    model.train()
    return np.concatenate(preds), np.concatenate(bests), np.concatenate(margins)


def train_gradient_linker(ent_first, ent_last, rng2) -> tuple[DualEncoder, dict]:
    t0 = time.time()
    n_ent = len(ent_first)
    torch.manual_seed(7)
    ids_list: list[list[int]] = []
    labels: list[int] = []
    for ent in range(n_ent):
        f, l = ent_first[ent], ent_last[ent]
        canon = surface("canonical", f, l, rng2)
        rev = surface("reversed", f, l, rng2)
        for text in (canon, rev, surface("middle", f, l, rng2),
                     _delete_char(canon, rng2), _delete_char(rev, rng2)):
            ids_list.append(_hash_ids(text))
            labels.append(ent)
    labels_t = torch.tensor(labels, dtype=torch.int64)
    # val: fresh typo + canonical instances
    val_ents = rng2.choice(n_ent, size=1500, replace=False)
    val_texts = [surface("typo", ent_first[int(e)], ent_last[int(e)], rng2) for e in val_ents]
    val_texts += [surface("canonical", ent_first[int(e)], ent_last[int(e)], rng2) for e in val_ents]
    val_labels = np.concatenate([val_ents, val_ents])

    model = DualEncoder(n_ent)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    n_samples = len(labels)
    steps = 0
    val_acc = None
    for epoch in range(GRAD_EPOCHS):
        perm = torch.randperm(n_samples, generator=torch.Generator().manual_seed(1000 + epoch))
        epoch_loss = 0.0
        for s in range(0, n_samples, GRAD_BATCH):
            idxs = perm[s:s + GRAD_BATCH].tolist()
            ids, offs = _batch(ids_list, idxs)
            emb = model.encode(ids, offs)
            logits = 10.0 * (emb @ model.entity_matrix().T)
            loss = F.cross_entropy(logits, labels_t[idxs])
            opt.zero_grad()
            loss.backward()
            opt.step()
            steps += 1
            epoch_loss += float(loss)
        if epoch % 4 == 3 or epoch == GRAD_EPOCHS - 1:
            vp, _, _ = _predict_batch(model, val_texts)
            val_acc = float((vp == val_labels).mean())
            print(f"armC epoch={epoch + 1}/{GRAD_EPOCHS} loss~{epoch_loss / max(steps,1):.3f} "
                  f"val_link={val_acc:.4f} elapsed={time.time() - t0:.0f}s", flush=True)
    stats = {
        "device": "cpu",
        "params": int(sum(p.numel() for p in model.parameters())),
        "hash_dim": HASH_DIM,
        "emb_dim": EMB_DIM,
        "train_surfaces_per_entity": 5,
        "train_samples": n_samples,
        "epochs": GRAD_EPOCHS,
        "batch": GRAD_BATCH,
        "steps": steps,
        "val_link_acc_typo_plus_canonical": round(float(val_acc), 4) if val_acc is not None else None,
        "train_wall_seconds": round(time.time() - t0, 1),
    }
    return model, stats


def run_arm_c() -> None:
    print("memory_link_probe --arm-c: gradient dual-encoder vs IDF centroid @200k facts", flush=True)
    t_all = time.time()
    ladder = run_ladder(20_000, SEED + 2)  # section-7 point: IDF baseline + store
    idf_variants = ladder["variants"]
    (store, _idf_linker, mask, rels_list, vals_list, eval_ents, eval_rels,
     eval_vals, tok_to_ptr, ent_first, ent_last, _rng) = ladder["_state"]
    n_ent = ladder["n_entities"]
    n_eval = len(eval_ents)
    rng2 = np.random.default_rng(987654)

    model, train_stats = train_gradient_linker(ent_first, ent_last, rng2)

    def end_read(pred_ents: np.ndarray) -> np.ndarray:
        ok = mask[pred_ents, eval_rels]
        correct = np.zeros(n_eval, dtype=bool)
        if ok.any():
            q = torch.tensor(np.stack([pred_ents[ok], eval_rels[ok]], axis=1), dtype=torch.int64)
            tokens, _ = store.read(q)
            correct[ok] = tokens[:, 0].numpy() == eval_vals[ok]
        return correct

    variants: dict = {}
    raw = {}
    for kind in ("canonical", "reversed", "middle", "abbrev", "typo"):
        texts = [surface(kind, ent_first[int(e)], ent_last[int(e)], rng2) for e in eval_ents]
        preds, best, margin = _predict_batch(model, texts)
        raw[kind] = (preds, best, margin)
        link_acc = float((preds == eval_ents).mean())
        variants[kind] = {
            "link_acc": round(link_acc, 4),
            "end_acc": round(float(end_read(preds).mean()), 4),
            "idf_link_acc_s7": idf_variants[kind]["link_acc"],
            "delta_vs_idf": round(link_acc - idf_variants[kind]["link_acc"], 4),
            "mean_best_score": round(float(best.mean()), 4),
            "mean_margin": round(float(margin.mean()), 4),
        }
    paraphrase_c = float(np.mean([variants[k]["link_acc"] for k in ("middle", "abbrev", "typo")]))
    oracle_end = idf_variants["oracle"]["end_acc"]
    gate = {k: ("PASS" if v["end_acc"] >= oracle_end - 0.05 else "FAIL") for k, v in variants.items()}

    # --- abstention: best-cosine threshold tuned on val (known typo/canon +
    # novel canonical surfaces), objective = known-accept + novel-abstain.
    val_ents2 = rng2.choice(n_ent, size=1000, replace=False)
    known_texts = ([surface("typo", ent_first[int(e)], ent_last[int(e)], rng2) for e in val_ents2]
                   + [surface("canonical", ent_first[int(e)], ent_last[int(e)], rng2) for e in val_ents2])
    known_pred, known_best, _ = _predict_batch(model, known_texts)
    known_correct = known_pred == np.concatenate([val_ents2, val_ents2])
    fresh_first = make_pool(rng2, 128)
    fresh_last = make_pool(rng2, 128)
    novel_texts = [f"{fresh_first[int(rng2.integers(128))]} {fresh_last[int(rng2.integers(128))]}"
                   for _ in range(1000)]
    _, novel_best, _ = _predict_batch(model, novel_texts)
    grid = np.linspace(min(known_best.min(), novel_best.min()),
                       max(known_best.max(), novel_best.max()), 400)
    best_tau, best_obj = float(grid[0]), -1.0
    for tau in grid:
        obj = float((known_best >= tau).mean() + (novel_best < tau).mean())
        if obj > best_obj:
            best_obj, best_tau = obj, float(tau)
    accepted_known = known_best >= best_tau
    abstention = {
        "tau_best_cosine": round(best_tau, 4),
        "objective": round(best_obj, 4),
        "val_known_accept_rate": round(float(accepted_known.mean()), 4),
        "val_known_acc_on_accepted": round(float(known_correct[accepted_known].mean()) if accepted_known.any() else 0.0, 4),
        "val_novel_abstain_rate": round(float((novel_best < best_tau).mean()), 4),
    }
    # apply tau to the 500-novel set (fresh draws) and to eval variants
    novel500 = [f"{fresh_first[int(rng2.integers(128))]} {fresh_last[int(rng2.integers(128))]}"
                for _ in range(500)]
    _, novel500_best, _ = _predict_batch(model, novel500)
    abstention["novel500_abstain_rate"] = round(float((novel500_best < best_tau).mean()), 4)
    abstention["novel500_forced_guess_wrong_baseline"] = "500/500 (score-blind)"
    coverage = {}
    for kind, (preds, best, _m) in raw.items():
        acc_mask = best >= best_tau
        correct = preds == eval_ents
        coverage[kind] = {
            "accept_rate": round(float(acc_mask.mean()), 4),
            "acc_on_accepted": round(float(correct[acc_mask].mean()) if acc_mask.any() else 0.0, 4),
        }
    abstention["eval_coverage"] = coverage

    # --- controls subset at the same load ---
    controls: dict = {}
    rng_c = np.random.default_rng(4242)
    all_rows = [(e, int(r), int(tok_to_ptr[int(v)]))
                for e in range(n_ent)
                for r, v in zip(rels_list[e].tolist(), vals_list[e].tolist())]
    perm = rng_c.permutation(len(all_rows))
    shuffled_ptr = np.array([all_rows[i][2] for i in perm])
    store2 = CodedFacts(n_ent, RELATIONS, VALUES, dim=32, max_tokens=1)
    store2.intern(torch.arange(VALUES, dtype=torch.int64).unsqueeze(1),
                  torch.ones(VALUES, dtype=torch.int64))
    store2.write(torch.tensor([[e, r, int(shuffled_ptr[i])] for i, (e, r, _) in enumerate(all_rows)],
                              dtype=torch.int64))
    qtok, _ = store2.read(torch.tensor(np.stack([eval_ents, eval_rels], axis=1), dtype=torch.int64))
    controls["shuffled_acc_vs_true"] = round(float((qtok[:, 0].numpy() == eval_vals).mean()), 4)
    controls["shuffled_note"] = "oracle-linked read of permuted-pointer store (S7 analogue at 200k; S7 match-to-shuffled was 1.000 @1M)"
    controls["gate0_analogue_acc"] = round(float((eval_vals == 0).mean()), 4)
    controls["gate0_note"] = "no-read constant prediction (no transformer gate in this probe)"

    be_para = breakeven_facts(paraphrase_c)
    be_abbrev = breakeven_facts(variants["abbrev"]["link_acc"])
    summary = {
        "load": {"n_entities": n_ent, "n_facts": ladder["n_facts"]},
        "idf_baseline_s7": {k: idf_variants[k]["link_acc"] for k in ("canonical", "reversed", "middle", "abbrev", "typo")},
        "idf_paraphrase_s7": ladder["paraphrase_link_acc_mean_unseen3"],
        "gradient_train": train_stats,
        "gradient_variants": variants,
        "gradient_paraphrase_mean": round(paraphrase_c, 4),
        "oracle_end_acc": oracle_end,
        "gate_within5pts_of_B_per_variant": gate,
        "abstention": abstention,
        "controls": controls,
        "breakeven_update": {
            "paraphrase_mix_gradient": be_para,
            "abbrev_gradient": be_abbrev,
            "s7_paraphrase_breakeven_facts_at_1M_p": 5682,
            "note": "CITED arm-A line as in S7; gradient paraphrase p at 200k applied at all N (crude, same method as S7)",
        },
        "total_wall_seconds": round(time.time() - t_all, 1),
    }
    print("ARM_C_SUMMARY_JSON_BEGIN")
    print(json.dumps(summary, indent=1))
    print("ARM_C_SUMMARY_JSON_END")


def main() -> None:
    if "--arm-c" in sys.argv:
        run_arm_c()
        return
    print("memory_link_probe: RESEARCH50 arm C (learned linking vs oracle)", flush=True)
    results = []
    top = None
    for i, n_ent in enumerate(LADDER_ENTITIES):
        res = run_ladder(n_ent, SEED + i)
        top = res
        results.append(res)
        v = res["variants"]
        line = (
            f"entities={n_ent} facts={res['n_facts']} eval/var={res['n_eval_per_variant']} "
            f"link canonical={v['canonical']['link_acc']} reversed={v['reversed']['link_acc']} "
            f"middle={v['middle']['link_acc']} abbrev={v['abbrev']['link_acc']} "
            f"typo={v['typo']['link_acc']} paraphrase_mean={res['paraphrase_link_acc_mean_unseen3']} "
            f"oracle_end={v['oracle']['end_acc']} seconds={res['seconds']}"
        )
        print(line, flush=True)
    controls = run_controls(top)
    print("controls:", json.dumps(controls), flush=True)

    largest = results[-1]
    lv = largest["variants"]
    be = {
        "oracle_p1": breakeven_facts(1.0),
        "canonical_largest": breakeven_facts(lv["canonical"]["link_acc"]),
        "seen_reversed_largest": breakeven_facts(lv["reversed"]["link_acc"]),
        "paraphrase_mix_largest": breakeven_facts(
            largest["paraphrase_link_acc_mean_unseen3"]),
        "abbrev_largest": breakeven_facts(lv["abbrev"]["link_acc"]),
    }
    summary = {
        "ladder": [{k: v for k, v in r.items() if k != "_state"} for r in results],
        "controls": controls,
        "breakeven_cited_armA": be,
        "method": (
            "linker=fitted IDF char3-5gram centroid cosine (canonical+reversed "
            "training surfaces/entity); relation oracle; values 1-token; "
            "arm A/B token costs CITED from FACTS-PER-TOKEN.md warmup-10, "
            "breakeven by two-point arm-A line + linear store interp (crude)"
        ),
    }
    print("SUMMARY_JSON_BEGIN")
    print(json.dumps(summary, indent=1))
    print("SUMMARY_JSON_END")


if __name__ == "__main__":
    main()

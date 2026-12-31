"""Text-JEPA for rationality: latent inference dynamics over statements (CPU prototype).

Falsifiable operationalisation. Human rationality is treated here as four capabilities,
each with a measurable proxy on a synthetic corpus:

  (a) causal entailment   - a predictor maps premise latents to the latent of the
                            conclusion they entail (arithmetic running-total statements,
                            syllogism answer statements), generalising to longer chains
                            (train hops<=2 / syllogism chain<=2, test hops 3-4 / chain 3);
  (b) counterfactual sim.  - changing a number (or a quantifier) in a premise changes the
                            predicted conclusion to the new correct one (contrastive
                            margin against the old conclusion latent);
  (c) metacognition        - a critic head scores premise-chain + claimed-conclusion
                            pairs, trained on corrupted chains (infeasible shuffle,
                            verb-flipped contradicted premise, non-sequitur conclusion);
  (d) planning             - the predictor rolls step-by-step over premise statements,
                            so chain length at inference is not fixed at train time
                            (JEPA analogue of search over inference steps).

Arms (params matched +-10% by construction search, same steps and same batch-index
stream per seed):
  reactive  small causal transformer LM, next-token loss on the full text incl. answer.
  jepa      statement encoder (mean+attention pool -> K=2 slots x 64, unit-normed per
            slot), inference predictor (one shared block, 2 draft passes, rolled over
            statements), token decoder grounding latents, syllogism label head, critic.
            Losses: free-rollout entailment MSE to stop-grad conclusion latents
            (w=1.0), decoder CE from rolled states (1.5) and encoder
            reconstruction (1.0), syllogism CE (1.0), counterfactual entailment+decoder
            (1.0/0.5) + contrastive margin (1.0) + syllogism negation CE/push-away
            (0.5), distractor-invariance MSE to the true conclusion (1.0),
            critic BCE (0.5), covariance anti-collapse (0.01).
  jepa_nocf identical to jepa minus the counterfactual loss terms ONLY (distractor
            invariance and critic retained, so the delta isolates counterfactual
            pairing; the charge's shorthand "only entailment pairs+decoder" would
            confound three mechanisms at once).

v3 (this revision): cf contrastive margin 0.05 x weight 3.0 (`CF_MARGIN`/`CF_WEIGHT`)
and position-aware critic features (learned position embeddings + successive-position
latent differences in `JepaModel.critic`). On top of v2:
EMA target encoder (momentum 0.99, `JepaModel.ema_update` /
`target_encode`) supplies all JEPA-MSE/contrastive targets, and decoder CE is
digit-weighted (digits x5, operator/negation x2, other x1; `token_weights` /
`ce_weighted`). Unit checks: `--selftest`.

No production code is touched. CPU only (threads capped by --threads, default 4).
Run:  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 .venv/bin/python tools/text_jepa_proto.py \
        --steps 1500 --seeds 0,1 --batch 32 --ema-momentum 0.99
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# ----------------------------------------------------------------------------- corpus
NAMES = [
    "Anna",
    "Ben",
    "Cara",
    "Dan",
    "Eva",
    "Finn",
    "Gia",
    "Hugo",
    "Ivy",
    "Jack",
    "Kate",
    "Leo",
    "Mia",
    "Noah",
    "Ora",
    "Paul",
]
OBJECTS = ["apples", "marbles", "coins", "pencils", "stones", "books"]
CATS = [
    "zip",
    "lon",
    "vex",
    "tak",
    "mur",
    "sol",
    "fen",
    "gar",
    "hil",
    "jop",
    "ked",
    "lum",
    "nor",
    "pel",
    "quil",
    "ras",
    "sun",
    "tor",
    "ulm",
    "vik",
    "wex",
    "yol",
    "zan",
    "mir",
]
WORDS = [
    "has",
    "gives",
    "more",
    "loses",
    "How",
    "many",
    "does",
    "have",
    "now",
    "All",
    "Some",
    "No",
    "are",
    "Is",
    "every",
    "a",
    "there",
    "that",
    "is",
    "Answer",
    "yes",
    "no",
    "unknown",
    ".",
    "?",
    ":",
    "PAD",
    "EOS",
]
DIGITS = [str(i) for i in range(10)]
PAD_ID, EOS_ID = 0, 1
LABEL_WORDS = ["yes", "no", "unknown"]  # id 0,1,2
K_SLOTS, D_LAT = 2, 64
FLAT = K_SLOTS * D_LAT  # 128
# v3 counterfactual contrastive: margin 0.20 -> 0.05 AND weight 1.0 -> 3.0 (both).
# In v1/v2 the term sat pinned at exactly 0.20 for the whole run: the two distances
# stayed nearly equal (d_cf - d_old ~ 0), so relu(d_cf-d_old+0.20) sat at the hinge
# value 0.20 with the model's operating point 0.20 away from the active region in
# the wrong direction to matter at weight 1.0. Margin 0.05 puts the hinge where the
# model actually is; x3 weight makes that gradient compete with the other losses.
CF_MARGIN = 0.05
CF_WEIGHT = 3.0


def num_tokens(n: int) -> list[str]:
    return [str(n // 10), str(n % 10)]


def conclusion_tokens(name: str, obj: str, n: int) -> list[str]:
    return [name, "has", *num_tokens(n), obj, "."]


def give_tokens(giver: str, name: str, obj: str, amt: int) -> list[str]:
    return [giver, "gives", name, *num_tokens(amt), "more", obj, "."]


def lose_tokens(name: str, obj: str, amt: int) -> list[str]:
    return [name, "loses", *num_tokens(amt), obj, "."]


def question_tokens(name: str, obj: str) -> list[str]:
    return ["How", "many", obj, "does", name, "have", "now", "?"]


def arith_item(name: str, obj: str, initial: int, hops: list[tuple[str, str, int]]) -> dict:
    running = [initial]
    for kind, _actor, amt in hops:
        running.append(running[-1] + amt if kind == "give" else running[-1] - amt)
    statements = [conclusion_tokens(name, obj, initial)]
    for kind, actor, amt in hops:
        statements.append(
            give_tokens(actor, name, obj, amt) if kind == "give" else lose_tokens(name, obj, amt)
        )
    return {
        "task": "arith",
        "name": name,
        "obj": obj,
        "initial": initial,
        "hops": hops,
        "running": running,
        "statements": statements,
        "conclusions": [conclusion_tokens(name, obj, r) for r in running],
        "question": question_tokens(name, obj),
        "answer_num": running[-1],
    }


HELDOUT_VALS = [11, 13, 17, 19, 23, 29]  # primes in 11..29, held out as values
HELDOUT_SET = set(HELDOUT_VALS)
TRAIN_POOL = [v for v in range(2, 31) if v not in HELDOUT_SET]


def gen_arith(rng: random.Random, n_hops: int, split: str, seen: set) -> dict:
    """One arithmetic item. Number split: test initial/operand values come ONLY from
    HELDOUT_VALS; train values exclude them. Disjoint as value sets, but every digit
    appears in both tens and ones positions in train, so the split measures value
    composition, not unseen digit tokens. Running totals may hit any value <=99."""
    pool = TRAIN_POOL if split == "train" else HELDOUT_VALS
    for _ in range(500):
        name = rng.choice(NAMES)
        obj = rng.choice(OBJECTS)
        init_pool = [v for v in pool if v >= 5] if split == "train" else pool
        initial = rng.choice(init_pool)
        cur = initial
        hops: list[tuple[str, str, int]] = []
        others = [x for x in NAMES if x != name]
        ok = True
        for _i in range(n_hops):
            kind = "give" if rng.random() < 0.55 else "lose"
            if kind == "give":
                cands = [a for a in pool if a <= 99 - cur]
                if not cands:
                    kind = "lose"
                    cands = [a for a in pool if 2 <= a <= cur]
                amt = rng.choice(cands) if cands else 0
                actor = rng.choice(others)
                cur += amt
            else:
                cands = [a for a in pool if 2 <= a <= cur]
                if not cands:
                    cands = [a for a in pool if a <= 99 - cur]
                    kind = "give"
                amt = rng.choice(cands) if cands else 0
                actor = rng.choice(others) if kind == "give" else name
                cur = cur + amt if kind == "give" else cur - amt
            if amt < 2:
                ok = False
                break
            hops.append((kind, actor, amt))
        if not ok:
            continue
        key = (name, obj, initial, tuple(hops))
        if key in seen:
            continue
        seen.add(key)
        return arith_item(name, obj, initial, hops)
    raise RuntimeError("gen_arith exhausted")


def signed(hops) -> list[int]:
    return [amt if kind == "give" else -amt for kind, _a, amt in hops]


# ---------------------------------------------------------------- syllogism engine
# Brute-force Venn-region semantics: n categories -> 2^n regions (bit i of region r =
# member of category i); a "world" is a non-empty-category assignment of occupied
# regions, encoded as a bitmask over regions. Label = yes/no/unknown by entailment
# over all worlds satisfying the premises (categories assumed non-empty).
_ENGINE_CACHE: dict[int, dict] = {}


def _engine(n: int) -> dict:
    if n not in _ENGINE_CACHE:
        nreg = 1 << n
        assign = np.arange(1 << nreg, dtype=np.uint32)  # all worlds
        cat_mask = []
        for c in range(n):
            m = 0
            for r in range(nreg):
                if r >> c & 1:
                    m |= 1 << r
            cat_mask.append(m)
        _ENGINE_CACHE[n] = {"assign": assign, "cat_mask": cat_mask, "nreg": nreg}
    return _ENGINE_CACHE[n]


def _reg_mask(n: int, src: int, dst: int, mode: str) -> int:
    m = 0
    for r in range(1 << n):
        ins, ind = (r >> src) & 1, (r >> dst) & 1
        hit = (ins and not ind) if mode == "all_bad" else (ins and ind)
        if hit:
            m |= 1 << r
    return m


def syll_label(rules: list[tuple[str, int, int]], query: tuple[str, int, int], n: int):
    """rules: (quant, src_idx, dst_idx) with quant in All/Some/No. query: (type, src, dst)
    type in every/some. Returns yes/no/unknown, or None if premises inconsistent."""
    eng = _engine(n)
    assign = eng["assign"]
    sat = np.ones(len(assign), dtype=bool)
    for c in range(n):
        sat &= (assign & np.uint32(eng["cat_mask"][c])) != 0
    for quant, s, d in rules:
        if quant == "All":
            sat &= (assign & np.uint32(_reg_mask(n, s, d, "all_bad"))) == 0
        elif quant == "No":
            sat &= (assign & np.uint32(_reg_mask(n, s, d, "no_bad"))) == 0
        else:
            sat &= (assign & np.uint32(_reg_mask(n, s, d, "some_good"))) != 0
    if not sat.any():
        return None
    qtype, qs, qd = query
    if qtype == "every":
        qok = (assign & np.uint32(_reg_mask(n, qs, qd, "all_bad"))) == 0
    else:
        qok = (assign & np.uint32(_reg_mask(n, qs, qd, "some_good"))) != 0
    if int((sat & qok).sum()) == int(sat.sum()):
        return "yes"
    if not (sat & qok).any():
        return "no"
    return "unknown"


def rule_tokens(quant: str, x: str, y: str) -> list[str]:
    return [quant, x, "are", y, "."]


def query_tokens(qtype: str, x: str, y: str) -> list[str]:
    if qtype == "every":
        return ["Is", "every", x, "a", y, "?"]
    return ["Is", "there", "a", x, "that", "is", y, "?"]


def syll_item(
    cats: list[str], rules: list[tuple[str, int, int]], query: tuple[str, int, int]
) -> dict:
    label = syll_label(rules, query, len(cats))
    statements = [rule_tokens(q, cats[s], cats[d]) for q, s, d in rules]
    statements.append(query_tokens(query[0], cats[query[1]], cats[query[2]]))
    return {
        "task": "syll",
        "cats": cats,
        "rules": rules,
        "query": query,
        "label": label,
        "statements": statements,
        "question": [],
    }


def gen_syll_set(rng: random.Random, n: int, n_rules: int) -> list[dict]:
    """Random rule sets over n_rules+1 categories, chain-biased, labels balanced by
    rejection quota (yes/no/unknown). Train: 2 rules/3 cats. Test: 3 rules/4 cats."""
    ncat = n_rules + 1
    quota = {w: math.ceil(n / 3) for w in LABEL_WORDS}
    counts = {w: 0 for w in LABEL_WORDS}
    out: list[dict] = []
    attempts = 0
    while len(out) < n and attempts < 60000:
        attempts += 1
        cats = rng.sample(CATS, ncat)
        rules: list[tuple[str, int, int]] = []
        prev_dst = None
        for _i in range(n_rules):
            if prev_dst is not None and rng.random() < 0.7:
                src = prev_dst
                dst = rng.choice([c for c in range(ncat) if c != src])
            else:
                src, dst = rng.sample(range(ncat), 2)
            quant = rng.choices(["All", "Some", "No"], weights=[4, 3, 3])[0]
            rules.append((quant, src, dst))
            prev_dst = dst
        if rng.random() < 0.7:
            qs, qd = 0, ncat - 1
            if qs == qd:
                continue
        else:
            qs, qd = rng.sample(range(ncat), 2)
        query = (rng.choice(["every", "some"]), qs, qd)
        item = syll_item(cats, rules, query)
        lab = item["label"]
        if lab is None or counts[lab] >= quota[lab]:
            continue
        counts[lab] += 1
        out.append(item)
    return out


# ---------------------------------------------------------------- variant generators
def cf_arith_item(item: dict, rng: random.Random) -> dict | None:
    """Number-swap counterfactual: change one hop amount by a feasible delta, rebuild."""
    hops = item["hops"]
    order = list(range(len(hops)))
    rng.shuffle(order)
    for j in order:
        kind, actor, amt = hops[j]
        for delta in rng.sample([3, 4, 5, 6, 7, 8, -3, -4, -5, -6], 6):
            new_hops = list(hops)
            new_hops[j] = (kind, actor, amt + delta)
            if new_hops[j][2] < 1:
                continue
            cand = arith_item(item["name"], item["obj"], item["initial"], new_hops)
            if (
                all(0 <= r <= 99 for r in cand["running"])
                and cand["answer_num"] != item["answer_num"]
            ):
                return cand
    return None


def distractor_item(item: dict, rng: random.Random) -> dict:
    """Same item plus an irrelevant statement about another entity inserted mid-chain."""
    others = [x for x in NAMES if x != item["name"]]
    other = rng.choice(others)
    extra = conclusion_tokens(other, rng.choice(OBJECTS), rng.randint(2, 40))
    stmts = list(item["statements"])
    pos = rng.randint(1, len(stmts) - 1) if len(stmts) > 1 else 1
    stmts.insert(pos, extra)
    out = dict(item)
    out["statements"] = stmts
    return out


def shuffled_item(item: dict, rng: random.Random, keep_initial: bool) -> dict | None:
    """Permuted statement order. keep_initial=False permutes everything (incl. the
    initial 'has' statement); True permutes only hops and requires the permuted
    running total to go negative somewhere (a genuinely infeasible chain)."""
    stmts = list(item["statements"])
    if keep_initial:
        tail = stmts[1:]
        signs = signed(item["hops"])
        for _ in range(40):
            perm = list(range(len(tail)))
            rng.shuffle(perm)
            if perm == sorted(perm):
                continue
            cur, bad = item["initial"], False
            for p in perm:
                cur += signs[p]
                if cur < 0 or cur > 99:
                    bad = True
                    break
            if bad:
                out = dict(item)
                out["statements"] = [stmts[0]] + [tail[p] for p in perm]
                out["perm"] = perm
                return out
        return None
    perm = list(range(len(stmts)))
    rng.shuffle(perm)
    out = dict(item)
    out["statements"] = [stmts[p] for p in perm]
    return out


def flipped_negation_syll(item: dict) -> tuple[dict, str] | None:
    """Flip one All<->No premise quantifier; keep only flips that change the label."""
    len(item["cats"])
    for i, (q, s, d) in enumerate(item["rules"]):
        if q == "Some":
            continue
        rules = list(item["rules"])
        rules[i] = ("No" if q == "All" else "All", s, d)
        cand = syll_item(item["cats"], rules, item["query"])
        if cand["label"] is not None and cand["label"] != item["label"]:
            return cand, cand["label"]
    return None


# ----------------------------------------------------------------------------- vocab
def build_vocab(items: list[dict]) -> tuple[dict[str, int], list[str]]:
    toks: set[str] = set(NAMES) | set(OBJECTS) | set(CATS) | set(WORDS) | set(DIGITS)
    for it in items:
        for st in it["statements"]:
            toks.update(st)
        for st in it.get("conclusions", []):
            toks.update(st)
        toks.update(it.get("question", []))
        if it["task"] == "syll":
            toks.update(["Answer", it["label"], "."])
        else:
            toks.update(it["conclusions"][-1])
    toks.discard("PAD")
    toks.discard("EOS")
    toks.difference_update(DIGITS)
    vocab_list = ["PAD", "EOS", *DIGITS, *sorted(toks)]
    return {t: i for i, t in enumerate(vocab_list)}, vocab_list


def lm_tokens(item: dict) -> list[str]:
    """Full reactive-LM text: premises, question, answer statement, EOS."""
    seq: list[str] = []
    for st in item["statements"]:
        seq.extend(st)
    if item["task"] == "arith":
        seq.extend(item["question"])
        seq.extend(["Answer", ":"])
        seq.extend(item["conclusions"][-1])
    else:
        seq.extend(["Answer", ":"])
        seq.extend([item["label"], "."])
    seq.append("EOS")
    return seq


def lm_prompt(item: dict) -> list[str]:
    seq: list[str] = []
    for st in item["statements"]:
        seq.extend(st)
    if item["task"] == "arith":
        seq.extend(item["question"])
    seq.extend(["Answer", ":"])
    return seq


def tensorize(
    items: list[dict], tok2id: dict[str, int], with_lm: bool = True
) -> dict[str, torch.Tensor]:
    n = len(items)
    smax = max(len(it["statements"]) for it in items)
    lmax = max(len(st) for it in items for st in it["statements"] + it.get("conclusions", []))
    lmax = max(lmax, 3)
    stmt = torch.zeros(n, smax, lmax, dtype=torch.long)
    concl = torch.zeros(n, smax, lmax, dtype=torch.long)
    running = torch.full((n, smax), -1, dtype=torch.long)
    ans_stmt = torch.zeros(n, 3, dtype=torch.long)
    n_stmt = torch.zeros(n, dtype=torch.long)
    task = torch.zeros(n, dtype=torch.long)
    ans_num = torch.full((n,), -1, dtype=torch.long)
    syll_lab = torch.full((n,), -1, dtype=torch.long)
    lm = torch.zeros(n, 1, dtype=torch.long)
    for i, it in enumerate(items):
        n_stmt[i] = len(it["statements"])
        for t, st in enumerate(it["statements"]):
            ids = [tok2id[x] for x in st]
            stmt[i, t, : len(ids)] = torch.tensor(ids)
        if it["task"] == "arith":
            task[i] = 0
            ans_num[i] = it["answer_num"]
            for t, ct in enumerate(it["conclusions"]):
                ids = [tok2id[x] for x in ct]
                concl[i, t, : len(ids)] = torch.tensor(ids)
                running[i, t] = it["running"][t]
            ans_stmt[i] = torch.tensor([tok2id["Answer"], tok2id["unknown"], tok2id["."]])
        else:
            task[i] = 1
            syll_lab[i] = LABEL_WORDS.index(it["label"])
            ans_stmt[i] = torch.tensor([tok2id["Answer"], tok2id[it["label"]], tok2id["."]])
    if with_lm:
        lm_seqs = [[tok2id[x] for x in lm_tokens(it)] for it in items]
        lmlen = max(len(s) for s in lm_seqs)
        lm = torch.zeros(n, lmlen, dtype=torch.long)
        for i, s in enumerate(lm_seqs):
            lm[i, : len(s)] = torch.tensor(s)
    return {
        "stmt": stmt,
        "concl": concl,
        "running": running,
        "ans_stmt": ans_stmt,
        "n_stmt": n_stmt,
        "task": task,
        "ans_num": ans_num,
        "syll_lab": syll_lab,
        "lm": lm,
    }


def batch_of(data: dict[str, torch.Tensor], idx: torch.Tensor) -> dict[str, torch.Tensor]:
    return {k: v[idx] for k, v in data.items()}


# ----------------------------------------------------------------------------- models
class Block(nn.Module):
    def __init__(self, d: int, heads: int, ff: int) -> None:
        super().__init__()
        self.d, self.heads, self.hd = d, heads, d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def forward(
        self, x: torch.Tensor, padmask: torch.Tensor | None = None, causal: bool = False
    ) -> torch.Tensor:
        b, s, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        q = q.view(b, s, self.heads, self.hd).transpose(1, 2)
        k = k.view(b, s, self.heads, self.hd).transpose(1, 2)
        v = v.view(b, s, self.heads, self.hd).transpose(1, 2)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.hd)
        if causal:
            fut = (
                torch.arange(s, device=x.device)[None, :]
                > torch.arange(s, device=x.device)[:, None]
            )
            att = att.masked_fill(fut.unsqueeze(0).unsqueeze(0), -1e4)
        if padmask is not None:
            att = att.masked_fill(padmask.view(b, 1, 1, s), -1e4)
        att = torch.softmax(att, dim=-1)
        out = (att @ v).transpose(1, 2).reshape(b, s, d)
        x = x + self.proj(out)
        return x + self.mlp(self.ln2(x))


def sinusoidal(length: int, d: int) -> torch.Tensor:
    pos = torch.arange(length).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
    pe = torch.zeros(length, d)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
    return pe


class StatementEncoder(nn.Module):
    """Per-statement transformer -> mean+attention pool -> K slots x D_LAT (unit norm)."""

    def __init__(self, vocab: int, d: int = 48, heads: int = 4) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(16, d)
        self.enc_blocks = nn.ModuleList([Block(d, heads, 2 * d) for _ in range(2)])
        self.attn_query = nn.Parameter(torch.randn(d) * 0.02)
        self.pool_proj = nn.Linear(2 * d, FLAT)

    def forward(self, stmt_ids: torch.Tensor) -> torch.Tensor:
        """stmt_ids [..., L] -> slots [..., K, D_LAT] (unit norm per slot)."""
        shape = stmt_ids.shape[:-1]
        flat = stmt_ids.reshape(-1, stmt_ids.shape[-1])
        b, length = flat.shape
        padmask = flat == PAD_ID
        x = self.emb(flat) + self.pos(torch.arange(length, device=flat.device)).unsqueeze(0)
        for blk in self.enc_blocks:
            x = blk(x, padmask=padmask)
        keep = (~padmask).float().unsqueeze(-1)
        denom = keep.sum(dim=1).clamp(min=1.0)
        mean_pool = (x * keep).sum(dim=1) / denom
        scores = (x * self.attn_query).sum(dim=-1).masked_fill(padmask, -1e4)
        w = torch.softmax(scores, dim=-1).unsqueeze(-1)
        attn_pool = (x * w).sum(dim=1)
        slots = self.pool_proj(torch.cat([mean_pool, attn_pool], dim=-1)).view(b, K_SLOTS, D_LAT)
        slots = F.normalize(slots, dim=-1)
        return slots.view(*shape, K_SLOTS, D_LAT)


class JepaModel(nn.Module):
    """Statement encoder -> K=2x64 slots; rolled predictor; token decoder; label head; critic.

    v2 anti-collapse: `target_encoder` is a momentum (EMA) copy of the online encoder,
    stop-grad; all JEPA-MSE/contrastive targets come from it (see `target_encode` and
    `ema_update` below). Without it the online encoder can collapse digit information
    to make its own moving targets trivially predictable (v1 measured cos-dist 0.0008).
    """

    def __init__(self, vocab: int, d: int = 48, heads: int = 4, critic_delta: bool = False) -> None:
        super().__init__()
        self.d = d
        self.critic_delta = critic_delta
        self.encoder = StatementEncoder(vocab, d, heads)
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        # predictor: shared slot-in projection, one shared block x2 draft passes
        self.slot_in = nn.Linear(D_LAT, d)
        self.pred_type = nn.Embedding(2, d)
        self.pred_pos = nn.Embedding(4, d)
        self.pred_block = Block(d, heads, 2 * d)
        self.pred_out = nn.Linear(d, D_LAT)
        # decoder: flat slots -> per-position token logits
        self.dec_in = nn.Linear(FLAT, 64)
        self.dec_pos = nn.Embedding(12, 32)
        self.dec_hidden = nn.Linear(64 + 32, 64)
        self.dec_out = nn.Linear(64, vocab)
        self.label_head = nn.Sequential(nn.Linear(FLAT, 64), nn.GELU(), nn.Linear(64, 3))
        # critic: per-statement projection + learned position embedding (v3) +
        # successive-position latent differences (v3) + final state + claimed conclusion.
        # v2's order-blind pooled features left the shuffle slice below chance (.446);
        # position embeddings make each slot identifiable and diffs expose order breaks.
        self.critic_proj = nn.Linear(FLAT, 32)
        self.critic_pos = nn.Embedding(6, 32)
        critic_in = 6 * 32 + 5 * 32 + 2 * FLAT + ((FLAT + 1) if critic_delta else 0)
        self.critic_head = nn.Sequential(nn.Linear(critic_in, 48), nn.GELU(), nn.Linear(48, 1))

    def encode(self, stmt_ids: torch.Tensor) -> torch.Tensor:
        """Online encoder: stmt_ids [..., L] -> slots [..., K, D_LAT]."""
        return self.encoder(stmt_ids)

    def target_encode(self, stmt_ids: torch.Tensor) -> torch.Tensor:
        """EMA target encoder (stop-grad): conclusion latents for JEPA-MSE targets."""
        with torch.no_grad():
            return self.target_encoder(stmt_ids)

    def ema_update(self, momentum: float = 0.99) -> None:
        """One momentum step: target <- momentum*target + (1-momentum)*online. weights."""
        with torch.no_grad():
            for p_t, p_o in zip(
                self.target_encoder.parameters(), self.encoder.parameters(), strict=True
            ):
                p_t.mul_(momentum).add_(p_o.detach(), alpha=1.0 - momentum)
            for b_t, b_o in zip(self.target_encoder.buffers(), self.encoder.buffers(), strict=True):
                b_t.copy_(b_o)

    def predict(self, state: torch.Tensor, prem: torch.Tensor) -> torch.Tensor:
        """state, prem: [B, K, D_LAT] -> next state slots [B, K, D_LAT] (2 draft passes)."""
        toks = torch.cat(
            [
                self.slot_in(state) + self.pred_type.weight[0] + self.pred_pos.weight[:K_SLOTS],
                self.slot_in(prem) + self.pred_type.weight[1] + self.pred_pos.weight[K_SLOTS:],
            ],
            dim=1,
        )
        for _ in range(2):
            toks = self.pred_block(toks)
        delta = self.pred_out(toks[:, :K_SLOTS]).view(state.shape)
        return F.normalize(state + delta, dim=-1)

    def roll(self, stmt_slots: torch.Tensor, n_stmt: torch.Tensor) -> torch.Tensor:
        """stmt_slots [B, S, K, D] -> states [B, S, K, D]; state0 = first statement latent."""
        b, s = stmt_slots.shape[0], stmt_slots.shape[1]
        state = stmt_slots[:, 0]
        states = [state]
        for t in range(1, s):
            nxt = self.predict(state, stmt_slots[:, t])
            active = (t < n_stmt).view(b, 1, 1)
            state = torch.where(active, nxt, state)
            states.append(state)
        return torch.stack(states, dim=1)

    def decode(self, flat: torch.Tensor, length: int) -> torch.Tensor:
        """flat [N, FLAT] -> logits [N, length, V]."""
        h = F.gelu(self.dec_in(flat)).unsqueeze(1).expand(-1, length, -1)
        p = (
            self.dec_pos(torch.arange(length, device=flat.device))
            .unsqueeze(0)
            .expand(flat.shape[0], -1, -1)
        )
        x = F.gelu(self.dec_hidden(torch.cat([h, p], dim=-1)))
        return self.dec_out(x)

    def critic(
        self, prem_flat: torch.Tensor, final_flat: torch.Tensor, claimed_flat: torch.Tensor
    ) -> torch.Tensor:
        """prem_flat [B, S, FLAT] (S<=6, detached inputs) -> validity logit [B]."""
        b, s = prem_flat.shape[0], prem_flat.shape[1]
        proj = self.critic_proj(prem_flat)  # [B,S,32]
        pooled = torch.zeros(b, 6, proj.shape[-1], device=proj.device, dtype=proj.dtype)
        pooled[:, :s] = proj
        pos = self.critic_pos(torch.arange(6, device=proj.device))  # [6,32]
        diffs = pooled[:, 1:] - pooled[:, :-1]  # [B,5,32] successive-position differences
        parts = [(pooled + pos).reshape(b, -1), diffs.reshape(b, -1), final_flat, claimed_flat]
        if self.critic_delta:
            # v4 fix 3: explicit mismatch vector + cosine (meaningful only same-space claimed)
            parts.append(claimed_flat - final_flat)
            parts.append(F.cosine_similarity(final_flat, claimed_flat, dim=-1).unsqueeze(-1))
        x = torch.cat(parts, dim=-1)
        return self.critic_head(x).squeeze(-1)


class ReactiveLM(nn.Module):
    def __init__(self, vocab: int, d: int, layers: int, heads: int) -> None:
        super().__init__()
        self.d = d
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([Block(d, heads, 4 * d) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(d)
        self.register_buffer("sinus", sinusoidal(256, d), persistent=False)

    def forward(
        self,
        ids: torch.Tensor,
        pos_ids: torch.Tensor | None = None,
        padmask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _b, length = ids.shape
        if pos_ids is None:
            pe = self.sinus[:length].unsqueeze(0)
        else:
            pe = self.sinus[pos_ids.clamp(min=0)]
        x = self.emb(ids) + pe
        for blk in self.blocks:
            x = blk(x, padmask=padmask, causal=True)
        return self.ln_f(x)

    def logits(self, ids: torch.Tensor, **kw) -> torch.Tensor:
        return F.linear(self.forward(ids, **kw), self.emb.weight)  # tied head


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def online_params(model: nn.Module) -> int:
    """Parameter count excluding the EMA target encoder (not trained, not capacity)."""
    return sum(p.numel() for n, p in model.named_parameters() if not n.startswith("target_encoder"))


def match_reactive(vocab: int, target: int) -> tuple[int, int, int, int]:
    """Search (d, layers, heads) for a reactive LM within +-10% of target params."""
    best, best_gap = None, 1e9
    for d in range(64, 224, 8):
        for layers in range(2, 6):
            for heads in (2, 4, 8):
                if d % heads:
                    continue
                gap = abs(count_params(ReactiveLM(vocab, d, layers, heads)) - target) / target
                if gap < best_gap:
                    best_gap, best = (
                        gap,
                        (d, layers, heads, count_params(ReactiveLM(vocab, d, layers, heads))),
                    )
    assert best is not None and best_gap <= 0.10, (
        f"no reactive config within 10%: gap={best_gap:.3f}"
    )
    return (*best[:3], best[3])


# ----------------------------------------------------------------------------- helpers
def to_flat(slots: torch.Tensor) -> torch.Tensor:
    return slots.reshape(*slots.shape[:-2], FLAT)


def to_slots(flat: torch.Tensor) -> torch.Tensor:
    return flat.view(*flat.shape[:-1], K_SLOTS, D_LAT)


def gather_final(x: torch.Tensor, n_stmt: torch.Tensor) -> torch.Tensor:
    """x: [B, S, ...] -> row's last valid entry x[b, n_stmt[b]-1]."""
    if x.dim() == 4:
        idx = (n_stmt - 1).view(-1, 1, 1, 1).expand(-1, 1, x.shape[2], x.shape[3])
        return torch.gather(x, 1, idx.contiguous()).squeeze(1)
    idx = (n_stmt - 1).view(-1, 1, 1).expand(-1, 1, x.shape[2])
    return torch.gather(x, 1, idx.contiguous()).squeeze(1)


def hop_pos_weights(n_pos: int, hop_weights) -> list[float] | None:
    """Per-statement-index lambda: t=0 -> 1.0, t=1 -> hop_weights[0], t>=2 -> last entry.

    hop_weights=[1, 3] therefore means lambda(t=1)=1, lambda(t>=2)=3. None -> uniform.
    """
    if not hop_weights:
        return None
    return [
        1.0 if t == 0 else float(hop_weights[min(t - 1, len(hop_weights) - 1)])
        for t in range(n_pos)
    ]


def slot_mse(
    a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor, hop_weights=None
) -> torch.Tensor:
    """a,b: [B,S,K,D] unit slots; mask: [B,S] bool. Mean squared distance per slot.

    hop_weights, when given, is a per-position vector indexed by statement index t;
    the masked sum and denominator are both lambda-weighted (v4 section 2).
    """
    diff = ((a - b) ** 2).sum(dim=-1)  # [B,S,K]
    m = mask.unsqueeze(-1).to(diff.dtype)
    if hop_weights is not None:
        lam = torch.as_tensor(hop_weights, dtype=diff.dtype, device=diff.device)
        m = m * lam.view(1, -1, 1)
    return (diff * m).sum() / (m.sum() * K_SLOTS).clamp(min=1.0)


def vec_mse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return ((a - b) ** 2).sum(dim=-1).mean()


def ce_masked(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=PAD_ID
    )


# Decoder-CE token classes (v2): digits carry the answer's numeric content but are only
# 2 of ~6 conclusion tokens; v1's unweighted CE let template tokens dominate and the
# encoder dropped digits entirely. Weights: digits x5, operator/quantifier/negation
# tokens x2, everything else x1. (PAD is ignore_index, weight irrelevant.)
OP_TOKENS = {"All", "Some", "No", "gives", "loses", "more", "every", "there", "Is"}


def token_weights(tok2id: dict[str, int], vocab: int | None = None) -> torch.Tensor:
    n = vocab if vocab is not None else max(tok2id.values()) + 1
    w = torch.ones(n)
    for tok, idx in tok2id.items():
        if tok.isdigit():
            w[idx] = 5.0
        elif tok in OP_TOKENS:
            w[idx] = 2.0
    return w


def ce_weighted(logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        weight=weights.to(logits.device),
        ignore_index=PAD_ID,
    )


def ce_weighted_rows(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    row_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Token-weighted CE with an optional per-row (per-position) multiplier.

    logits [N,L,V], targets [N,L]. Denominator is the lambda-weighted sum of token
    weights over non-PAD entries, so uniform row_weights reproduce ce_weighted exactly.
    """
    if row_weights is None or bool((row_weights == 1).all()):
        return ce_weighted(logits, targets, weights)
    losses = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        weight=weights.to(logits.device),
        ignore_index=PAD_ID,
        reduction="none",
    ).view(targets.shape)
    wt = weights.to(logits.device)[targets]
    wt = torch.where(targets == PAD_ID, torch.zeros_like(wt), wt)
    rw = row_weights.to(logits.device, losses.dtype).view(-1, 1)
    return (losses * rw).sum() / (wt * rw).sum().clamp(min=1e-9)


def roll_from_flat(model: JepaModel, prem_flat: torch.Tensor, n_stmt: torch.Tensor) -> torch.Tensor:
    return model.roll(to_slots(prem_flat), n_stmt)


def teacher_forced_hop2(model, concl_slots, enc_slots, concl_tokens, weights, mask):
    """v5 auxiliary: one-step TF hop-2. Gold hop-1 state = EMA conclusion latent at t=1
    (detached); premise at t=2 is detached online encoding. Returns (mse, dec_ce, pred)
    for rows in mask ([B] bool, arith items with n_stmt>=3). Encoder gets no gradient
    from this branch; gradient flows to predictor (and decoder via dec_ce) only.
    MSE teaches the clean one-step transition; CE keeps the TF latent decodable
    (rolled dec_concl already trains the decoder from noisy rolled states).
    """
    gold1 = concl_slots.detach()[mask, 1]
    prem2 = enc_slots.detach()[mask, 2]
    pred = model.predict(gold1, prem2)
    target2 = concl_slots.detach()[mask, 2]
    mse = slot_mse(
        pred.unsqueeze(1), target2.unsqueeze(1), torch.ones(pred.shape[0], 1, dtype=torch.bool)
    )
    dec = ce_weighted(
        model.decode(to_flat(pred), concl_tokens.shape[-1]), concl_tokens[mask, 2], weights
    )
    return mse, dec, pred


def auroc(scores: list[float], labels: list[int]) -> float:
    """Mann-Whitney AUROC (higher score = more valid)."""
    npos = sum(labels)
    nneg = len(labels) - npos
    if npos == 0 or nneg == 0:
        return float("nan")
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    rank_pos = sum(r for r, lab in zip(ranks, labels, strict=False) if lab == 1)
    return (rank_pos - npos * (npos + 1) / 2.0) / (npos * nneg)


# ----------------------------------------------------------------------------- JEPA step
def jepa_step(
    model: JepaModel,
    batch: dict[str, torch.Tensor],
    items: list[dict],
    rng: random.Random,
    tok2id: dict[str, int],
    cf: bool,
    cf_shared_space: bool = False,
    hop_weights=None,
    critic_fix: bool = False,
    tf_hop2_weight: float = 0.0,
) -> tuple[torch.Tensor, dict]:
    stmt, concl = batch["stmt"], batch["concl"]
    n_stmt, task = batch["n_stmt"], batch["task"]
    b, s, length = stmt.shape
    arith = task == 0
    enc_slots = model.encode(stmt)  # [B,S,K,D]
    enc_flat = to_flat(enc_slots)
    concl_slots = torch.zeros_like(enc_slots)
    if arith.any():
        aidx = arith.nonzero().squeeze(1)
        concl_slots = concl_slots.index_put((aidx,), model.target_encode(concl[arith]))
    concl_flat = to_flat(concl_slots)
    roll_slots = model.roll(enc_slots, n_stmt)
    roll_flat = to_flat(roll_slots)
    valid_t = torch.arange(s).unsqueeze(0) < n_stmt.unsqueeze(1)
    hop_t = valid_t & (torch.arange(s).unsqueeze(0) >= 1) & arith.unsqueeze(1)
    logs: dict[str, float] = {}
    loss = torch.zeros(())
    wvec = token_weights(tok2id)

    def add(name: str, term: torch.Tensor, w: float) -> None:
        nonlocal loss
        loss = loss + w * term
        logs[name] = float(term.detach())

    # v4 hop weighting: per-position lambda vector + per-row weights for selected rows
    pos_lam = hop_pos_weights(s, hop_weights)
    pos_lam_t = torch.tensor(pos_lam, dtype=torch.float32) if pos_lam is not None else None

    def row_lam(mask: torch.Tensor):
        if pos_lam_t is None:
            return None
        t_idx = torch.arange(mask.shape[1]).unsqueeze(0).expand_as(mask)
        return pos_lam_t[t_idx[mask]]

    # entailment: free-rollout MSE to stop-grad conclusion latents (arithmetic hops).
    # (Teacher-forced one-step loss was cut for wall time; rollout is the harder loss.)
    add("roll_mse", slot_mse(roll_slots, concl_slots.detach(), hop_t, pos_lam), 1.0)
    # decoder grounding: rolled states -> conclusion tokens; encoder recon -> own tokens
    if hop_t.any():
        add(
            "dec_concl",
            ce_weighted_rows(
                model.decode(roll_flat[hop_t], length), concl[hop_t], wvec, row_lam(hop_t)
            ),
            1.5,
        )
    # v4 diagnostic (detached, no gradient path): unweighted t>=2 slice of the two terms
    h2_t = hop_t & (torch.arange(s).unsqueeze(0) >= 2)
    if bool(h2_t.any()):
        logs["roll_mse_h2"] = float(slot_mse(roll_slots, concl_slots.detach(), h2_t).detach())
        logs["dec_concl_h2"] = float(
            ce_weighted(model.decode(roll_flat[h2_t], length), concl[h2_t], wvec).detach()
        )
    # v5 teacher-forced hop-2 auxiliary (weight 0.0 = exact v4 path, branch skipped):
    # MSE x1.0 (parity roll_mse) + decoder CE x1.5 (parity dec_concl), both scaled by
    # tf_hop2_weight. Rolled roll_mse/dec_concl above are unchanged (no scheduled sampling).
    if tf_hop2_weight > 0:
        tf_mask = arith & (n_stmt >= 3)
        if bool(tf_mask.any()):
            tf_mse, tf_dec, _tf_pred = teacher_forced_hop2(
                model, concl_slots, enc_slots, concl, wvec, tf_mask
            )
            add("tf_hop2_mse", tf_mse, 1.0 * tf_hop2_weight)
            add("tf_hop2_dec", tf_dec, 1.5 * tf_hop2_weight)
    add(
        "dec_recon",
        ce_weighted(
            model.decode(enc_flat.reshape(-1, FLAT), length), stmt.reshape(-1, length), wvec
        ),
        1.0,
    )
    # syllogism label + answer-statement decoding from the final state
    final_slots = gather_final(roll_slots, n_stmt)
    final_flat = to_flat(final_slots)
    syll = ~arith
    if syll.any():
        add(
            "syll_ce",
            F.cross_entropy(model.label_head(final_flat[syll]), batch["syll_lab"][syll]),
            1.0,
        )
        add(
            "dec_ans",
            ce_weighted(model.decode(final_flat[syll], 3), batch["ans_stmt"][syll], wvec),
            0.5,
        )
    # covariance anti-collapse on rolled states
    zsel = roll_flat[valid_t]
    z = zsel - zsel.mean(dim=0, keepdim=True)
    cov = (z.T @ z) / max(z.shape[0] - 1, 1)
    off = cov.pow(2).sum() - cov.diag().pow(2).sum()
    add("cov", off / FLAT, 0.01)

    apos = [i for i in range(b) if int(task[i]) == 0]
    spos = [i for i in range(b) if int(task[i]) == 1]

    # ---- distractor invariance (both JEPA arms): roll with an inserted irrelevant
    # statement latent; final state must still match the true conclusion latent.
    if apos:
        sub = apos[:8]
        extra_toks: list[list[str]] = []
        starts = []
        for p in sub:
            it = items[p]
            other = rng.choice([x for x in NAMES if x != it["name"]])
            extra_toks.append(conclusion_tokens(other, rng.choice(OBJECTS), rng.randint(2, 40)))
            starts.append(it)
        emax = max(len(t) for t in extra_toks)
        et = torch.zeros(len(sub), emax, dtype=torch.long)
        for i, t in enumerate(extra_toks):
            et[i, : len(t)] = torch.tensor([tok2id[x] for x in t])
        extra_slots = model.encode(et)  # [M,K,D] with grad
        seqs, ns = [], []
        for i, p in enumerate(sub):
            n_i = int(n_stmt[p])
            rows = [enc_slots[p, t].detach() for t in range(n_i)]
            ins = rng.randint(1, max(n_i - 1, 1))
            rows.insert(ins, extra_slots[i])
            while len(rows) < s + 1:
                rows.append(rows[-1])
            seqs.append(torch.stack(rows))
            ns.append(n_i + 1)
        dseq = torch.stack(seqs)
        droll = model.roll(dseq, torch.tensor(ns))
        dfinal = gather_final(droll, torch.tensor(ns))
        tgt = gather_final(concl_slots.detach(), n_stmt)[sub]
        add("distractor_mse", vec_mse(dfinal.reshape(len(sub), -1), to_flat(tgt)), 1.0)

    # ---- critic (both JEPA arms): valid vs corrupted arithmetic chains
    if apos:
        sub = apos[:8]
        m = len(sub)
        types = [i % 3 for i in range(m)]
        rng.shuffle(types)
        groups: dict[int, list[int]] = {0: [], 1: [], 2: []}
        for gi, p in enumerate(sub):
            groups[types[gi]].append(p)
        enc_d = enc_flat.detach()
        prem_v = enc_d[sub]
        fin_v = gather_final(roll_flat.detach(), n_stmt)[sub]
        cla_v = gather_final(concl_flat.detach(), n_stmt)[sub]
        prem_c_list, fin_c_list, cla_c_list = [], [], []
        # type 0: infeasible shuffle of hops (premise order permuted, initial kept first)
        g0 = []
        for p in groups[0]:
            sh = shuffled_item(items[p], rng, keep_initial=True)
            if critic_fix and sh is not None:
                g0.append((p, sh))
        if g0:
            prem_rows = []
            for p, sh in g0:
                # v4: use stored perm directly (the recomputed index permuted +1 -> out of range)
                seq = [enc_d[p, 0]] + [enc_d[p, 1 + q] for q in sh["perm"]]
                while len(seq) < s:
                    seq.append(seq[-1])
                prem_rows.append(torch.stack(seq))
            prem0 = torch.stack(prem_rows)
            with torch.no_grad():
                fin0 = gather_final(
                    to_flat(roll_from_flat(model, prem0, n_stmt[[p for p, _ in g0]])),
                    n_stmt[[p for p, _ in g0]],
                )
            prem_c_list.append(prem0)
            fin_c_list.append(fin0)
            cla_c_list.append(gather_final(concl_flat.detach(), n_stmt)[[p for p, _ in g0]])
        # type 1: contradicted premise (verb give<->lose flipped at token position 1)
        g1 = groups[1]
        if g1:
            flip_rows, flip_ts = [], []
            for _gi, p in enumerate(g1):
                t = rng.randint(1, int(n_stmt[p]) - 1)
                row = batch["stmt"][p, t].clone()
                cur = items[p]["statements"][t][1]
                row[1] = tok2id["loses" if cur == "gives" else "gives"]
                flip_rows.append(row)
                flip_ts.append(t)
            with torch.no_grad():
                fflat = to_flat(model.encode(torch.stack(flip_rows))).detach()
            prem1 = enc_d[g1].clone()
            for gi, t in enumerate(flip_ts):
                prem1[gi, t] = fflat[gi]
            prem_c_list.append(prem1)
            with torch.no_grad():
                fin1 = gather_final(to_flat(roll_from_flat(model, prem1, n_stmt[g1])), n_stmt[g1])
            fin_c_list.append(fin1)
            cla_c_list.append(gather_final(concl_flat.detach(), n_stmt)[g1])
        # type 2: non-sequitur claimed conclusion (wrong final number, premises intact)
        g2 = groups[2]
        if g2:
            fin_idx = [int(n_stmt[p]) - 1 for p in g2]
            claimed = batch["concl"][g2, fin_idx].clone()
            for gi, p in enumerate(g2):
                true_n = items[p]["answer_num"]
                wrong = (true_n + rng.choice([3, 5, 7, 11])) % 100
                claimed[gi, 2] = tok2id[str(wrong // 10)]
                claimed[gi, 3] = tok2id[str(wrong % 10)]
            with torch.no_grad():
                # v4 fix 2: claimed latents via target encoder (same space as valid cla_v)
                enc_claimed = model.target_encode(claimed) if critic_fix else model.encode(claimed)
                cla2 = to_flat(enc_claimed).detach()
            prem_c_list.append(enc_d[g2])
            fin_c_list.append(gather_final(roll_flat.detach(), n_stmt)[g2])
            cla_c_list.append(cla2)
        logs["critic_n_shuffle"] = float(len(g0))
        logs["critic_n_contra"] = float(len(groups[1]))
        logs["critic_n_nonseq"] = float(len(groups[2]))
        if prem_c_list:
            prem_c = torch.cat(prem_c_list)
            fin_c = torch.cat(fin_c_list)
            cla_c = torch.cat(cla_c_list)
            prem_all = torch.cat([prem_v, prem_c])
            fin_all = torch.cat([fin_v, fin_c])
            cla_all = torch.cat([cla_v, cla_c])
            labels = torch.cat([torch.ones(len(sub)), torch.zeros(len(fin_c))])
            add(
                "critic_bce",
                F.binary_cross_entropy_with_logits(
                    model.critic(prem_all, fin_all, cla_all), labels
                ),
                0.5,
            )

    # ---- counterfactual loss (full JEPA arm only)
    if cf and apos:
        sub = apos[:8]
        cf_pairs: list[tuple[int, dict]] = []
        for p in sub:
            cand = cf_arith_item(items[p], rng)
            if cand is not None:
                cf_pairs.append((p, cand))
        if cf_pairs:
            cfb = tensorize([c for _, c in cf_pairs], tok2id, with_lm=False)
            # v4 shared space: cf premises EMA-encoded (target_encode, stop-grad)
            cenc = (
                model.target_encode(cfb["stmt"]) if cf_shared_space else model.encode(cfb["stmt"])
            )
            croll = model.roll(cenc, cfb["n_stmt"])
            cconcl = model.target_encode(cfb["concl"])
            cs = cfb["stmt"].shape[1]
            cvalid = torch.arange(cs).unsqueeze(0) < cfb["n_stmt"].unsqueeze(1)
            chop = cvalid & (torch.arange(cs).unsqueeze(0) >= 1)
            cf_pos_lam = hop_pos_weights(cs, hop_weights)
            add("cf_roll_mse", slot_mse(croll, cconcl.detach(), chop, cf_pos_lam), 1.0)
            cf_row_lam = None
            if cf_pos_lam is not None:
                ct_idx = torch.arange(cs).unsqueeze(0).expand_as(chop)
                cf_row_lam = torch.tensor(cf_pos_lam, dtype=torch.float32)[ct_idx[chop]]
            add(
                "cf_dec",
                ce_weighted_rows(
                    model.decode(to_flat(croll)[chop], cfb["concl"].shape[-1]),
                    cfb["concl"][chop],
                    wvec,
                    cf_row_lam,
                ),
                0.5,
            )
            pred_f = F.normalize(to_flat(gather_final(croll, cfb["n_stmt"])), dim=-1)
            tgt_cf = F.normalize(to_flat(gather_final(cconcl.detach(), cfb["n_stmt"])), dim=-1)
            tgt_old = F.normalize(
                to_flat(gather_final(concl_slots.detach(), n_stmt))[[p for p, _ in cf_pairs]],
                dim=-1,
            )
            d_cf = 1 - (pred_f * tgt_cf).sum(dim=-1)
            d_old = 1 - (pred_f * tgt_old).sum(dim=-1)
            add("cf_contrast", F.relu(d_cf - d_old + CF_MARGIN).mean(), CF_WEIGHT)
    if cf and spos:
        flips: list[tuple[int, dict, int, int]] = []
        for p in spos[:8]:
            got = flipped_negation_syll(items[p])
            if got is None:
                continue
            cand, lab = got
            ridx = next(
                i for i in range(len(cand["rules"])) if cand["rules"][i] != items[p]["rules"][i]
            )
            flips.append((p, cand, ridx, LABEL_WORDS.index(lab)))
        if flips:
            fstmt = batch["stmt"][[p for p, *_ in flips]].clone()
            for gi, (_p, cand, ridx, _lab) in enumerate(flips):
                fstmt[gi, ridx, 0] = tok2id[cand["rules"][ridx][0]]
            fenc = model.encode(fstmt)
            froll = model.roll(fenc, batch["n_stmt"][[p for p, *_ in flips]])
            ffin = to_flat(gather_final(froll, batch["n_stmt"][[p for p, *_ in flips]]))
            labs = torch.tensor([lab for *_, lab in flips])
            add("cf_syll_ce", F.cross_entropy(model.label_head(ffin), labs), 0.5)
            ofin = F.normalize(
                gather_final(roll_flat.detach(), n_stmt)[[p for p, *_ in flips]], dim=-1
            )
            cos = (F.normalize(ffin, dim=-1) * ofin).sum(dim=-1)
            add("cf_syll_push", F.relu(cos + 0.2).mean(), 0.5)
    return loss, logs


# ----------------------------------------------------------------------------- eval
def parse_num(words: list[str]) -> int:
    for i, w in enumerate(words[:-2]):
        if w == "has" and words[i + 1].isdigit() and words[i + 2].isdigit():
            return int(words[i + 1]) * 10 + int(words[i + 2])
    return -999


@torch.no_grad()
def eval_jepa(
    model: JepaModel,
    items: list[dict],
    tok2id: dict[str, int],
    id2tok: list[str],
    want_positions: bool = False,
) -> dict:
    model.eval()
    data = tensorize(items, tok2id)
    enc = model.encode(data["stmt"])
    roll = model.roll(enc, data["n_stmt"])
    final_flat = to_flat(gather_final(roll, data["n_stmt"]))
    nums: list[int | None] = [None] * len(items)
    labs: list[str | None] = [None] * len(items)
    b = len(items)
    dec = model.decode(final_flat, data["concl"].shape[-1]).argmax(dim=-1)
    for i in range(b):
        if int(data["task"][i]) == 0:
            words = [id2tok[int(t)] for t in dec[i]]
            nums[i] = parse_num(words)
        else:
            labs[i] = LABEL_WORDS[int(model.label_head(final_flat[i : i + 1]).argmax())]
    out: dict = {"nums": nums, "labs": labs}
    if want_positions:
        pos_nums: list[list[int]] = []
        for t in range(roll.shape[1]):
            st = to_flat(roll[:, t])
            d = model.decode(st, data["concl"].shape[-1]).argmax(dim=-1)
            pos_nums.append([parse_num([id2tok[int(x)] for x in row]) for row in d])
        out["pos_nums"] = pos_nums
    return out


@torch.no_grad()
def eval_reactive(
    model: ReactiveLM, items: list[dict], tok2id: dict[str, int], id2tok: list[str]
) -> dict:
    model.eval()
    nums: list[int | None] = [None] * len(items)
    labs: list[str | None] = [None] * len(items)
    for start in range(0, len(items), 64):
        chunk = items[start : start + 64]
        prompts = [[tok2id[x] for x in lm_prompt(it)] for it in chunk]
        l0 = max(len(p) for p in prompts)
        ids = torch.zeros(len(chunk), l0, dtype=torch.long)
        pos = torch.full((len(chunk), l0), -1, dtype=torch.long)
        lens = torch.tensor([len(p) for p in prompts])
        for i, p in enumerate(prompts):
            ids[i, l0 - len(p) :] = torch.tensor(p)
            pos[i, l0 - len(p) :] = torch.arange(len(p))
        gen = torch.zeros(len(chunk), 0, dtype=torch.long)
        for _step in range(8):
            logits = model.logits(ids, pos_ids=pos, padmask=ids == PAD_ID)
            nxt = logits[:, -1].argmax(dim=-1, keepdim=True)
            gen = torch.cat([gen, nxt], dim=1)
            ids = torch.cat([ids, nxt], dim=1)
            pos = torch.cat([pos, lens.view(-1, 1)], dim=1)
            lens = lens + 1
        for i, it in enumerate(chunk):
            words = [id2tok[int(t)] for t in gen[i]]
            if it["task"] == "arith":
                nums[start + i] = parse_num(words)
            else:
                labs[start + i] = words[0] if words and words[0] in LABEL_WORDS else "unknown"
    return {"nums": nums, "labs": labs}


def acc_preds(items: list[dict], preds: dict, kind: str) -> float:
    if kind == "arith":
        gold = [it["answer_num"] for it in items]
        got = preds["nums"]
    else:
        gold = [it["label"] for it in items]
        got = preds["labs"]
    return sum(1 for g, p in zip(gold, got, strict=False) if g == p) / max(len(gold), 1)


@torch.no_grad()
def critic_scores(
    model: JepaModel,
    prem_items: list[dict],
    claimed: list[list[str]],
    tok2id: dict[str, int],
    critic_fix: bool = False,
) -> list[float]:
    model.eval()
    data = tensorize(prem_items, tok2id)
    enc_flat = to_flat(model.encode(data["stmt"]))
    roll = roll_from_flat(model, enc_flat, data["n_stmt"])
    fin = to_flat(gather_final(roll, data["n_stmt"]))
    lmax = max(len(c) for c in claimed)
    ct = torch.zeros(len(claimed), lmax, dtype=torch.long)
    for i, c in enumerate(claimed):
        ct[i, : len(c)] = torch.tensor([tok2id[x] for x in c])
    # v4 fix 2 (eval): claimed via target encoder when critic_fix, matching training
    cla = to_flat(model.target_encode(ct) if critic_fix else model.encode(ct))
    return [float(x) for x in torch.sigmoid(model.critic(enc_flat, fin, cla))]


def eval_critic(
    model: JepaModel,
    items: list[dict],
    tok2id: dict[str, int],
    rng: random.Random,
    critic_fix: bool = False,
) -> dict:
    valid_claimed = [it["conclusions"][-1] for it in items]
    valid_scores = critic_scores(model, items, valid_claimed, tok2id, critic_fix=critic_fix)
    online_passes: list[tuple[list[dict], list[list[str]]]] = []
    out: dict[str, float] = {}
    all_scores, all_labels = list(valid_scores), [1] * len(valid_scores)
    # shuffled (infeasible permutation)
    sh_items, sh_claimed = [], []
    for it in items:
        sh = shuffled_item(it, rng, keep_initial=True)
        if sh is not None:
            sh_items.append(sh)
            sh_claimed.append(it["conclusions"][-1])
    if sh_items:
        online_passes.append((sh_items, sh_claimed))
        s = critic_scores(model, sh_items, sh_claimed, tok2id, critic_fix=critic_fix)
        out["shuffle"] = auroc(valid_scores + s, [1] * len(valid_scores) + [0] * len(s))
        all_scores += s
        all_labels += [0] * len(s)
    # contradicted premise (verb flip)
    contra_items = []
    for it in items:
        import copy

        cand = copy.deepcopy(it)
        t = rng.randint(1, len(cand["statements"]) - 1)
        cur = cand["statements"][t][1]
        cand["statements"][t][1] = "loses" if cur == "gives" else "gives"
        contra_items.append(cand)
    online_passes.append((contra_items, valid_claimed))
    s = critic_scores(model, contra_items, valid_claimed, tok2id, critic_fix=critic_fix)
    out["contradicted"] = auroc(valid_scores + s, [1] * len(valid_scores) + [0] * len(s))
    all_scores += s
    all_labels += [0] * len(s)
    # non-sequitur conclusion
    wrong_claimed = []
    for it in items:
        wrong = (it["answer_num"] + rng.choice([3, 5, 7, 11])) % 100
        wrong_claimed.append(conclusion_tokens(it["name"], it["obj"], wrong))
    online_passes.append((items, wrong_claimed))
    s = critic_scores(model, items, wrong_claimed, tok2id, critic_fix=critic_fix)
    out["nonsequitur"] = auroc(valid_scores + s, [1] * len(valid_scores) + [0] * len(s))
    all_scores += s
    all_labels += [0] * len(s)
    out["pooled"] = auroc(all_scores, all_labels)
    out["mean_valid_score"] = sum(valid_scores) / len(valid_scores)
    if critic_fix:
        # v3-comparability diagnostic only: same corruptions, online-encoded claimed
        v_on = critic_scores(model, items, valid_claimed, tok2id, critic_fix=False)
        o_scores, o_labels = list(v_on), [1] * len(v_on)
        for p_items, p_claimed in online_passes:
            s_on = critic_scores(model, p_items, p_claimed, tok2id, critic_fix=False)
            o_scores += s_on
            o_labels += [0] * len(s_on)
        out["critic_pooled_onlineclaimed"] = auroc(o_scores, o_labels)
    return out


@torch.no_grad()
def collapse_cosdist(model: JepaModel, tok2id: dict[str, int]) -> float:
    model.eval()
    toks = [conclusion_tokens("Anna", "apples", n) for n in range(100)]
    ct = torch.zeros(100, 6, dtype=torch.long)
    for i, c in enumerate(toks):
        ct[i] = torch.tensor([tok2id[x] for x in c])
    z = F.normalize(to_flat(model.encode(ct)), dim=-1)
    cos = z @ z.T
    dist = 1 - cos
    mask = ~torch.eye(100, dtype=torch.bool)
    return float(dist[mask].mean())


@torch.no_grad()
def ema_gap(model: JepaModel, tok2id: dict[str, int]) -> dict:
    """Online vs EMA encoder distance on the collapse probe set (conclusions n=0..99)."""
    model.eval()
    toks = [conclusion_tokens("Anna", "apples", n) for n in range(100)]
    ct = torch.zeros(100, 6, dtype=torch.long)
    for i, c in enumerate(toks):
        ct[i] = torch.tensor([tok2id[x] for x in c])
    online = model.encode(ct)
    target = model.target_encode(ct)
    cosdist = 1.0 - (online * target).sum(dim=-1)  # slots unit-normalised
    l2 = (to_flat(online) - to_flat(target)).norm(dim=-1)
    return {"ema_gap_cosdist": float(cosdist.mean()), "ema_gap_l2": float(l2.mean())}


@torch.no_grad()
def cf_premise_cosdist(
    model: JepaModel, cf_items: list[dict], base_items: list[dict], tok2id: dict[str, int]
) -> float:
    """Mean 1-cos between EMA encodings of cf vs base final premise statements."""
    if not cf_items:
        return 0.0
    model.eval()

    def final_flat(items: list[dict]) -> torch.Tensor:
        rows = [it["statements"][-1] for it in items]
        width = max(len(r) for r in rows)
        ct = torch.zeros(len(rows), width, dtype=torch.long)
        for i, r in enumerate(rows):
            ct[i, : len(r)] = torch.tensor([tok2id[x] for x in r])
        return F.normalize(to_flat(model.target_encode(ct)), dim=-1)

    z_cf = final_flat(cf_items)
    z_base = final_flat(base_items)
    return float((1.0 - (z_cf * z_base).sum(dim=-1)).mean())


@torch.no_grad()
def jepa_diag(
    model: JepaModel, items: list[dict], tok2id: dict[str, int], id2tok: list[str]
) -> dict:
    """Predictor precision by hop position (hops3 items) + decoder grounding."""
    ev = eval_jepa(model, items, tok2id, id2tok, want_positions=True)
    pos_acc = []
    for t, nums_t in enumerate(ev["pos_nums"]):
        gold = [it["running"][t] if t < len(it["running"]) else -1 for it in items]
        ok = [(g, p) for g, p in zip(gold, nums_t, strict=False) if g >= 0]
        pos_acc.append(sum(1 for g, p in ok if g == p) / max(len(ok), 1))
    data = tensorize(items, tok2id)
    fin_idx = [int(n) - 1 for n in data["n_stmt"]]
    concl_final = data["concl"][torch.arange(len(items)), torch.tensor(fin_idx)]
    enc_tok = model.decode(to_flat(model.encode(concl_final)), concl_final.shape[-1]).argmax(-1)
    keep = concl_final != PAD_ID
    ground_enc = float(((enc_tok == concl_final) & keep).sum() / keep.sum())
    roll = model.roll(model.encode(data["stmt"]), data["n_stmt"])
    pred_tok = model.decode(
        to_flat(gather_final(roll, data["n_stmt"])), concl_final.shape[-1]
    ).argmax(-1)
    ground_pred = float(((pred_tok == concl_final) & keep).sum() / keep.sum())
    # v5 diagnostic: TF pos2 = one-step decode from GOLD hop-1 EMA latent + online
    # premise t=2 (training TF input, detached). Decisive split vs rolled pos2:
    # TF high + rolled low = compounding binding; both low = transition binding.
    pos2_tf = float("nan")
    elig = [i for i, it in enumerate(items) if len(it.get("running", [])) > 2]
    if elig:
        idx_t = torch.tensor(elig)
        gold1 = model.target_encode(data["concl"][idx_t, 1])
        prem2 = model.encode(data["stmt"][idx_t, 2])
        pred2 = model.predict(gold1, prem2)
        d2 = model.decode(to_flat(pred2), data["concl"].shape[-1]).argmax(-1)
        hits = 0
        for j, i in enumerate(elig):
            words = [id2tok[int(x)] for x in d2[j]]
            hits += int(parse_num(words) == items[i]["running"][2])
        pos2_tf = hits / len(elig)
    return {
        "pos_acc_hops3": pos_acc,
        "pos2_rolled_acc_hops3": pos_acc[2] if len(pos_acc) > 2 else float("nan"),
        "pos2_tf_acc_hops3": pos2_tf,
        "decoder_ground_enc_tokacc": ground_enc,
        "decoder_ground_pred_tokacc": ground_pred,
    }


# ----------------------------------------------------------------------------- training
def lr_at(step: int, steps: int, base: float) -> float:
    warm = 40
    if step < warm:
        return base * (step + 1) / warm
    p = (step - warm) / max(steps - warm, 1)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


def train_reactive(
    vocab: int,
    cfg: tuple[int, int, int],
    data: dict[str, torch.Tensor],
    idx_stream: np.ndarray,
    steps: int,
    seed: int,
) -> ReactiveLM:
    torch.manual_seed(seed * 1000 + 17)
    d, layers, heads = cfg
    model = ReactiveLM(vocab, d, layers, heads)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    lm = data["lm"]
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, 3e-3)
        idx = torch.tensor(idx_stream[step])
        ids = lm[idx]
        logits = model.logits(ids, padmask=ids == PAD_ID)
        loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, vocab), ids[:, 1:].reshape(-1), ignore_index=PAD_ID
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 250 == 0 or step == steps - 1:
            print(f"  reactive seed{seed} step {step}/{steps} loss {float(loss):.3f}", flush=True)
    return model


def train_jepa(
    vocab: int,
    train_data: dict[str, torch.Tensor],
    train_items: list[dict],
    idx_stream: np.ndarray,
    steps: int,
    seed: int,
    cf: bool,
    tok2id: dict[str, int],
    tag: str,
    ema_momentum: float = 0.99,
    cf_shared_space: bool = False,
    hop_weights=None,
    critic_fix: bool = False,
    critic_delta: bool = False,
    checkpoints=(),
    hops3_items=None,
    id2tok=None,
    tf_hop2_weight: float = 0.0,
) -> JepaModel:
    torch.manual_seed(seed * 1000 + 29)
    model = JepaModel(vocab, critic_delta=critic_delta)
    online = [p for n, p in model.named_parameters() if not n.startswith("target_encoder")]
    opt = torch.optim.AdamW(online, lr=4e-3, weight_decay=0.01)
    ckpt_set = set(checkpoints)
    cf_ckpt_items: list[dict] = []
    if ckpt_set and hops3_items:
        rng_cf = random.Random(777000 + seed)
        for it in hops3_items:
            cand = cf_arith_item(it, rng_cf)
            if cand is not None:
                cf_ckpt_items.append(cand)
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, 4e-3)
        idx_np = idx_stream[step]
        batch = batch_of(train_data, torch.tensor(idx_np))
        items = [train_items[int(i)] for i in idx_np]
        rng = random.Random(seed * 10**9 + step)
        loss, logs = jepa_step(
            model,
            batch,
            items,
            rng,
            tok2id,
            cf,
            cf_shared_space=cf_shared_space,
            hop_weights=hop_weights,
            critic_fix=critic_fix,
            tf_hop2_weight=tf_hop2_weight,
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(online, 1.0)
        opt.step()
        model.ema_update(ema_momentum)
        if step % 250 == 0 or step == steps - 1:
            keys = [
                "roll_mse",
                "dec_concl",
                "syll_ce",
                "cf_contrast",
                "distractor_mse",
                "critic_bce",
                "tf_hop2_mse",
                "tf_hop2_dec",
            ]
            bits = " ".join(f"{k}={logs[k]:.3f}" for k in keys if k in logs)
            print(
                f"  {tag} seed{seed} step {step}/{steps} loss {float(loss):.3f} {bits}", flush=True
            )
        if ckpt_set and (step + 1) in ckpt_set and hops3_items and id2tok is not None:
            diag = jepa_diag(model, hops3_items, tok2id, id2tok)
            gap = ema_gap(model, tok2id)
            cosd = collapse_cosdist(model, tok2id)
            pos_acc = diag["pos_acc_hops3"]
            pos2 = pos_acc[2] if len(pos_acc) > 2 else float("nan")
            cf_corr = float("nan")
            if cf_ckpt_items:
                cf_nums = eval_jepa(model, cf_ckpt_items, tok2id, id2tok)["nums"]
                cf_corr = sum(
                    1 for c, p in zip(cf_ckpt_items, cf_nums, strict=False) if p == c["answer_num"]
                ) / len(cf_ckpt_items)
            print(
                f"  CKPT {tag} seed{seed} step {step + 1}/{steps} "
                f"pos_acc={[round(float(x), 3) for x in pos_acc]} pos2={pos2:.3f} "
                f"pos2_tf={float(diag.get('pos2_tf_acc_hops3', float('nan'))):.3f} "
                f"tf_mse={logs.get('tf_hop2_mse', float('nan')):.3f} "
                f"hops3_acc={pos_acc[-1]:.3f} cf_correct={cf_corr:.3f} "
                f"ema_gap_cosdist={gap['ema_gap_cosdist']:.4f} ema_gap_l2={gap['ema_gap_l2']:.4f} "
                f"collapse_cosdist={cosd:.4f} "
                f"cf_contrast={logs.get('cf_contrast', float('nan')):.3f}",
                flush=True,
            )
            model.train()
    return model


# ----------------------------------------------------------------------------- main
def evaluate_arm(
    arm: str,
    eval_fn,
    model,
    sets: dict,
    tok2id: dict[str, int],
    id2tok: list[str],
    seed: int,
    critic_fix: bool = False,
) -> dict:
    res: dict = {}
    arith_preds: dict[int, dict] = {}
    for hops, items in sets["arith"].items():
        preds = eval_fn(items)
        arith_preds[hops] = preds
        res[f"acc_hops{hops}"] = acc_preds(items, preds, "arith")
    for name, items in [("syll2", sets["syll2"]), ("syll3", sets["syll3"])]:
        res[f"acc_{name}"] = acc_preds(items, eval_fn(items), "syll")
    if sets.get("trainrange2"):
        res["acc_trainrange_hops2"] = acc_preds(
            sets["trainrange2"], eval_fn(sets["trainrange2"]), "arith"
        )
    rng = random.Random(777000 + seed)
    base3 = arith_preds[3]["nums"]
    # counterfactual number swap (hops3 items)
    cf_items, cf_orig = [], []
    for i, it in enumerate(sets["arith"][3]):
        cand = cf_arith_item(it, rng)
        if cand is not None:
            cf_items.append(cand)
            cf_orig.append(i)
    cf_preds = eval_fn(cf_items)["nums"]
    res["cf_number_correct"] = sum(
        1 for c, p in zip(cf_items, cf_preds, strict=False) if p == c["answer_num"]
    ) / max(len(cf_items), 1)
    res["cf_changed"] = sum(1 for j, p in enumerate(cf_preds) if p != base3[cf_orig[j]]) / max(
        len(cf_items), 1
    )
    # changed-to-correct: answer moved from the model's own base answer AND is the new
    # correct one (v3 headline cf diagnostic; cf_number_correct alone cannot show this)
    res["cf_changed_to_correct"] = sum(
        1
        for j, (c, p) in enumerate(zip(cf_items, cf_preds, strict=False))
        if p == c["answer_num"] and p != base3[cf_orig[j]]
    ) / max(len(cf_items), 1)
    res["cf_n"] = len(cf_items)
    # distractor invariance (hops3 items)
    d_items = [distractor_item(it, rng) for it in sets["arith"][3]]
    d_preds = eval_fn(d_items)["nums"]
    res["distr_unchanged"] = sum(1 for p, b in zip(d_preds, base3, strict=False) if p == b) / max(
        len(d_preds), 1
    )
    res["distr_correct"] = sum(
        1 for it, p in zip(sets["arith"][3], d_preds, strict=False) if p == it["answer_num"]
    ) / max(len(d_preds), 1)
    # negation counterfactual (syllogism chain3)
    neg_items = []
    for it in sets["syll3"]:
        got = flipped_negation_syll(it)
        if got is not None:
            neg_items.append(got[0])
    if neg_items:
        res["cf_negation_syll3"] = acc_preds(neg_items, eval_fn(neg_items), "syll")
        res["cf_negation_n"] = len(neg_items)
    if model is not None:  # JEPA arms only
        res["critic"] = eval_critic(
            model, sets["arith"][3], tok2id, random.Random(555 + seed), critic_fix=critic_fix
        )
        res["collapse_cosdist"] = collapse_cosdist(model, tok2id)
        res["cf_premise_cosdist"] = cf_premise_cosdist(
            model, cf_items, [sets["arith"][3][i] for i in cf_orig], tok2id
        )
        # shuffle-premises ablation over pooled hops2-4 (all statements permuted)
        pooled_items = sets["arith"][2] + sets["arith"][3] + sets["arith"][4]
        pooled_base = arith_preds[2]["nums"] + arith_preds[3]["nums"] + arith_preds[4]["nums"]
        base_acc = sum(
            1 for it, p in zip(pooled_items, pooled_base, strict=False) if p == it["answer_num"]
        ) / len(pooled_items)
        sh_items = [shuffled_item(it, rng, keep_initial=False) for it in pooled_items]
        sh_acc = acc_preds(pooled_items, {"nums": eval_fn(sh_items)["nums"], "labs": []}, "arith")
        res["shuffle_all_acc"] = sh_acc
        res["shuffle_drop"] = base_acc - sh_acc
        hs_items, hs_gold = [], []
        for it in pooled_items:
            sh = shuffled_item(it, rng, keep_initial=True)
            if sh is not None:
                hs_items.append(sh)
                hs_gold.append(it["answer_num"])
        if hs_items:
            hp = eval_fn(hs_items)["nums"]
            res["shuffle_hops_only_acc"] = sum(
                1 for g, p in zip(hs_gold, hp, strict=False) if g == p
            ) / len(hp)
            res["shuffle_hops_only_n"] = len(hp)
        diag = jepa_diag(model, sets["arith"][3], tok2id, id2tok)
        diag.update(ema_gap(model, tok2id))
        res["diag"] = diag
    return res


def mean_seed(results: dict, arm: str, key: str) -> float:
    vals = [
        float(results[arm][str(s)][key])
        for s in results[arm]
        if isinstance(results[arm][s].get(key), (int, float))
    ]
    return sum(vals) / max(len(vals), 1)


def selftest() -> None:
    """Unit checks for the v2 mechanisms (EMA target encoder, weighted decoder CE).

    Run: .venv/bin/python tools/text_jepa_proto.py --selftest --threads 4
    Exits nonzero on the first failed check (plain asserts, no test framework).
    """
    torch.manual_seed(0)
    vocab = 40
    model = JepaModel(vocab)
    # 1) target encoder is stop-grad and starts identical to the online encoder
    assert all(not p.requires_grad for p in model.target_encoder.parameters())
    ids = torch.randint(1, vocab, (3, 2, 7))
    assert torch.allclose(model.encode(ids), model.target_encode(ids))
    print("PASS ema-init-identical-stopgrad")
    # 2) one ema_update(0.99) step moves target exactly 1% toward online weights
    with torch.no_grad():
        p_online = next(model.encoder.parameters())
        before = p_online.detach().clone()
        p_online.add_(1.0)  # perturb online only
        p_target = next(model.target_encoder.parameters())
        t_before = p_target.detach().clone()
        model.ema_update(0.99)
        expect = 0.99 * t_before + 0.01 * (before + 1.0)
        assert torch.allclose(p_target.detach(), expect, atol=1e-6)
        # ema_update(0.0) fully syncs: target_encode == encode afterwards
        model.ema_update(0.0)
        assert torch.allclose(model.encode(ids), model.target_encode(ids))
    print("PASS ema-update-math")
    # 3) token-class weights: digits x5, operator/negation x2, other x1
    tok2id = {"PAD": 0, "EOS": 1, "7": 2, "No": 3, "has": 4, "apples": 5}
    w = token_weights(tok2id, vocab=6)
    assert float(w[2]) == 5.0 and float(w[3]) == 2.0 and float(w[4]) == 1.0
    # 4) ce_weighted finite, and weighting a wrong digit target raises the loss
    logits = torch.zeros(1, 2, 6)
    logits[0, 0, 2] = -3.0  # digit target token made unlikely -> its CE is high
    tgt_digit = torch.tensor([[2, 4]])
    loss_w = ce_weighted(logits, tgt_digit, w)
    loss_u = ce_masked(logits, tgt_digit)
    assert torch.isfinite(loss_w) and float(loss_w) > float(loss_u)
    print("PASS token-weights-ce")
    # 5) online param count excludes the target encoder
    assert online_params(model) < count_params(model)
    assert online_params(model) == count_params(model) - sum(
        p.numel() for p in model.target_encoder.parameters()
    )
    print("PASS online-params-excludes-target")
    # 6) v3 critic positional features: head input dim and order sensitivity
    assert model.critic_head[0].in_features == 6 * 32 + 5 * 32 + 2 * FLAT
    prem = torch.randn(2, 4, FLAT)
    fin = torch.randn(2, FLAT)
    cla = torch.randn(2, FLAT)
    with torch.no_grad():
        logit_fwd = model.critic(prem, fin, cla)
        logit_rev = model.critic(prem.flip(dims=[1]), fin, cla)
    assert not torch.allclose(logit_fwd, logit_rev)
    print("PASS critic-positional-features")
    # 7) v3 cf margin/weight values and their numeric effect at the v2 operating point
    assert CF_MARGIN == 0.05 and CF_WEIGHT == 3.0
    gap = torch.tensor(-0.10)  # typical (d_cf - d_old) observed pinned near 0 in v2
    assert float(F.relu(gap + CF_MARGIN)) == 0.0  # v3 margin: term inactive-but-reachable
    assert float(F.relu(gap + 0.20)) > 0.0  # v2 margin: term stuck positive at hinge
    print("PASS cf-margin-weight")
    # 8) v4 hop-weighted slot_mse: hand-computed value + uniform rollback equivalence
    assert hop_pos_weights(3, [1, 3]) == [1.0, 1.0, 3.0]
    a8 = torch.zeros(1, 3, 2, 2)
    b8 = torch.zeros(1, 3, 2, 2)
    b8[0, 0] = 1.0  # per-slot sq dist 2
    b8[0, 1] = 2.0  # per-slot sq dist 8
    b8[0, 2] = 3.0  # per-slot sq dist 18
    mask8 = torch.ones(1, 3, dtype=torch.bool)
    weighted8 = slot_mse(a8, b8, mask8, hop_pos_weights(3, [1, 3]))
    # numerator 2*(2*1 + 8*1 + 18*3)=128, denominator (1+1+3)*2=10
    assert abs(float(weighted8) - 12.8) < 1e-5
    assert float(slot_mse(a8, b8, mask8, hop_pos_weights(3, [1, 1]))) == float(
        slot_mse(a8, b8, mask8)
    )
    print("PASS hop-weighted-mse")
    # 9) v4 per-row weighted CE: finite; uniform rows reproduce ce_weighted
    logits9 = torch.randn(3, 4, 6)
    tgt9 = torch.randint(0, 6, (3, 4))
    rows9 = ce_weighted_rows(logits9, tgt9, w, torch.tensor([1.0, 3.0, 1.0]))
    assert torch.isfinite(rows9)
    assert float(ce_weighted_rows(logits9, tgt9, w, torch.ones(3))) == float(
        ce_weighted(logits9, tgt9, w)
    )
    print("PASS hop-weighted-ce")
    # 10) v4 critic delta features: 737-d head, claimed perturbation changes logit
    m_delta = JepaModel(vocab, critic_delta=True)
    assert m_delta.critic_head[0].in_features == 737
    assert model.critic_head[0].in_features == 608
    g10 = torch.Generator().manual_seed(7)
    prem10 = torch.randn(2, 4, FLAT, generator=g10)
    fin10 = torch.randn(2, FLAT, generator=g10)
    noise10 = torch.randn(2, FLAT, generator=g10)
    with torch.no_grad():
        logit_same = m_delta.critic(prem10, fin10, fin10.clone())
        logit_noise = m_delta.critic(prem10, fin10, fin10 + noise10)
    assert not torch.allclose(logit_same, logit_noise)
    print("PASS critic-delta-features")
    # 11) v4 ema-gap diagnostic: >0 after online perturbation, 0 after full sync
    probe_tok2id = {
        t: i
        for i, t in enumerate(["PAD", "Anna", "has", "apples", "."] + [str(i) for i in range(10)])
    }
    with torch.no_grad():
        next(model.encoder.parameters()).add_(1.0)
    gap11 = ema_gap(model, probe_tok2id)
    assert gap11["ema_gap_cosdist"] > 0 and gap11["ema_gap_l2"] > 0
    model.ema_update(0.0)
    gap11b = ema_gap(model, probe_tok2id)
    assert gap11b["ema_gap_cosdist"] < 1e-5 and gap11b["ema_gap_l2"] == 0.0
    print("PASS ema-gap-diagnostic")
    # 12) v4 shared-space step smoke: flag-on and flag-off both finite, keys present
    smoke_items = [
        arith_item("Anna", "apples", 20, [("give", "Ben", 5), ("give", "Cara", 7)]),
        arith_item("Ben", "coins", 30, [("lose", "Ben", 4), ("give", "Anna", 9)]),
        arith_item("Cara", "books", 15, [("give", "Dan", 6)]),
        arith_item("Dan", "marbles", 40, [("lose", "Dan", 11), ("lose", "Dan", 3)]),
    ]
    stok2id, _sid2tok = build_vocab(smoke_items)
    smodel = JepaModel(len(_sid2tok), critic_delta=True)
    sbatch = tensorize(smoke_items, stok2id)
    loss_on, logs_on = jepa_step(
        smodel,
        sbatch,
        smoke_items,
        random.Random(0),
        stok2id,
        True,
        cf_shared_space=True,
        critic_fix=True,
        hop_weights=[1, 3],
    )
    assert torch.isfinite(loss_on)
    assert "cf_contrast" in logs_on
    assert all(k in logs_on for k in ("critic_n_shuffle", "critic_n_contra", "critic_n_nonseq"))
    loss_off, _logs_off = jepa_step(
        smodel,
        sbatch,
        smoke_items,
        random.Random(0),
        stok2id,
        True,
        cf_shared_space=False,
        critic_fix=False,
        hop_weights=None,
    )
    assert torch.isfinite(loss_off)
    print("PASS shared-space-step-smoke")
    # 13) v5 TF hop2 grad flow: predictor+decoder nonzero, online/target encoders zero
    torch.manual_seed(13)
    tf_model = JepaModel(len(_sid2tok), critic_delta=True)
    enc13 = tf_model.encode(sbatch["stmt"])
    concl13 = tf_model.target_encode(sbatch["concl"])
    mask13 = torch.tensor([True, True, False, True])
    w13 = token_weights(stok2id)
    tf_mse13, tf_dec13, _pred13 = teacher_forced_hop2(
        tf_model, concl13, enc13, sbatch["concl"], w13, mask13
    )
    assert torch.isfinite(tf_mse13) and torch.isfinite(tf_dec13)
    (tf_mse13 + tf_dec13).backward()

    def _grad_nz(mod):
        return any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in mod.parameters())

    def _grad_zero(mod):
        return all(p.grad is None or float(p.grad.abs().sum()) == 0 for p in mod.parameters())

    assert _grad_nz(tf_model.pred_block) and _grad_nz(tf_model.pred_out)
    assert _grad_nz(tf_model.dec_out)
    assert _grad_zero(tf_model.encoder) and _grad_zero(tf_model.target_encoder)
    print("PASS tf-hop2-grad-flow")
    # 14) v5 TF hop2 numeric effect: MSE finite and decreases under predictor-only steps
    torch.manual_seed(14)
    tf_model2 = JepaModel(len(_sid2tok), critic_delta=True)
    enc14 = tf_model2.encode(sbatch["stmt"]).detach()
    concl14 = tf_model2.target_encode(sbatch["concl"]).detach()
    pred_params = (
        list(tf_model2.slot_in.parameters())
        + list(tf_model2.pred_type.parameters())
        + list(tf_model2.pred_pos.parameters())
        + list(tf_model2.pred_block.parameters())
        + list(tf_model2.pred_out.parameters())
    )
    opt14 = torch.optim.AdamW(pred_params, lr=1e-2)
    first14 = last14 = None
    for _step14 in range(30):
        mse14, _dec14, _p14 = teacher_forced_hop2(
            tf_model2, concl14, enc14, sbatch["concl"], w13, mask13
        )
        assert torch.isfinite(mse14)
        if first14 is None:
            first14 = float(mse14.detach())
        last14 = float(mse14.detach())
        opt14.zero_grad(set_to_none=True)
        mse14.backward()
        opt14.step()
    assert last14 is not None and first14 is not None and last14 < first14
    print("PASS tf-hop2-loss-decreases")
    # 15) v5 flags-off (default and explicit 0.0) reproduce v4 exact loss/logs on smoke;
    # TF on at same init/rng adds finite tf terms and strictly larger total loss
    torch.manual_seed(99)
    m_off_a = JepaModel(len(_sid2tok), critic_delta=True)
    loss_a, logs_a = jepa_step(
        m_off_a,
        sbatch,
        smoke_items,
        random.Random(0),
        stok2id,
        True,
        cf_shared_space=True,
        critic_fix=True,
        hop_weights=[1, 3],
    )
    torch.manual_seed(99)
    m_off_b = JepaModel(len(_sid2tok), critic_delta=True)
    loss_b, logs_b = jepa_step(
        m_off_b,
        sbatch,
        smoke_items,
        random.Random(0),
        stok2id,
        True,
        cf_shared_space=True,
        critic_fix=True,
        hop_weights=[1, 3],
        tf_hop2_weight=0.0,
    )
    assert float(loss_a) == float(loss_b) and logs_a == logs_b
    assert "tf_hop2_mse" not in logs_a and "tf_hop2_dec" not in logs_a
    torch.manual_seed(99)
    m_on = JepaModel(len(_sid2tok), critic_delta=True)
    loss_on5, logs_on5 = jepa_step(
        m_on,
        sbatch,
        smoke_items,
        random.Random(0),
        stok2id,
        True,
        cf_shared_space=True,
        critic_fix=True,
        hop_weights=[1, 3],
        tf_hop2_weight=1.0,
    )
    assert torch.isfinite(loss_on5) and float(loss_on5) > float(loss_a)
    assert "tf_hop2_mse" in logs_on5 and "tf_hop2_dec" in logs_on5
    print("PASS tf-hop2-flag-off-exact-v4")
    print("SELFTEST OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--arms", default="reactive,jepa,jepa_nocf")
    ap.add_argument("--eval-frac", type=float, default=1.0)
    ap.add_argument("--ema-momentum", type=float, default=0.99)
    ap.add_argument("--cf-shared-space", action="store_true")
    ap.add_argument("--hop-weights", default="1,1")
    ap.add_argument("--critic-delta", action="store_true")
    ap.add_argument("--checkpoints", default="")
    ap.add_argument("--tf-hop2-weight", type=float, default=0.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(max(1, min(args.threads, os.cpu_count() or 1)))
    if args.selftest:
        selftest()
        return
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    hop_weights = [float(x) for x in args.hop_weights.split(",") if x.strip()]
    checkpoints = [int(x) for x in args.checkpoints.split(",") if x.strip()]
    critic_fix = args.critic_delta
    t_start = time.time()

    # corpus (deterministic)
    crng = random.Random(12345)
    train_seen: set = set()
    train_items = [gen_arith(crng, 1, "train", train_seen) for _ in range(3000)]
    train_items += [gen_arith(crng, 2, "train", train_seen) for _ in range(3000)]
    train_items += gen_syll_set(crng, 3000, 2)
    crng.shuffle(train_items)
    eval_seen = set(train_seen)
    sets = {
        "arith": {
            1: [gen_arith(crng, 1, "test", eval_seen) for _ in range(120)],
            2: [gen_arith(crng, 2, "test", eval_seen) for _ in range(150)],
            3: [gen_arith(crng, 3, "test", eval_seen) for _ in range(200)],
            4: [gen_arith(crng, 4, "test", eval_seen) for _ in range(200)],
        },
        "syll2": gen_syll_set(crng, 150, 2),
        "syll3": gen_syll_set(crng, 200, 3),
        "trainrange2": [gen_arith(crng, 2, "train", eval_seen) for _ in range(120)],
    }
    if args.eval_frac < 1.0:

        def cut(lst):
            return lst[: max(20, int(len(lst) * args.eval_frac))]

        sets = {
            "arith": {k: cut(v) for k, v in sets["arith"].items()},
            "syll2": cut(sets["syll2"]),
            "syll3": cut(sets["syll3"]),
            "trainrange2": cut(sets["trainrange2"]),
        }
    all_items = (
        train_items
        + [it for v in sets["arith"].values() for it in v]
        + sets["syll2"]
        + sets["syll3"]
    )
    tok2id, id2tok = build_vocab(all_items)
    vocab = len(id2tok)
    train_data = tensorize(train_items, tok2id)
    syll_train_labels = [it["label"] for it in train_items if it["task"] == "syll"]
    print(
        f"corpus train={len(train_items)} (arith 6000 hops1-2, syll 3000 chain2, "
        f"label dist yes={syll_train_labels.count('yes')} no={syll_train_labels.count('no')} "
        f"unknown={syll_train_labels.count('unknown')}) vocab={vocab} "
        f"eval arith={ {k: len(v) for k, v in sets['arith'].items()} } "
        f"syll2={len(sets['syll2'])} syll3={len(sets['syll3'])} "
        f"corpus_s={time.time() - t_start:.1f}",
        flush=True,
    )

    jepa_params = online_params(JepaModel(vocab, critic_delta=args.critic_delta))
    rd, rl, rh, rparams = match_reactive(vocab, jepa_params)
    print(
        f"params jepa={jepa_params} reactive={rparams} cfg d={rd} layers={rl} heads={rh} "
        f"gap={abs(rparams - jepa_params) / jepa_params:.3f}",
        flush=True,
    )

    results: dict = {"reactive": {}, "jepa": {}, "jepa_nocf": {}}
    timings: dict = {}
    for seed in seeds:
        idx_stream = np.random.RandomState(seed * 7919 + 13).randint(
            0, len(train_items), size=(args.steps, args.batch)
        )
        for arm in arms:
            t0 = time.time()
            print(f"== arm={arm} seed={seed}", flush=True)
            torch.manual_seed(seed * 1000 + 7)
            if arm == "reactive":
                model = train_reactive(
                    vocab, (rd, rl, rh), train_data, idx_stream, args.steps, seed
                )

                def eval_fn(items, m=model):
                    return eval_reactive(m, items, tok2id, id2tok)

                res = evaluate_arm(arm, eval_fn, None, sets, tok2id, id2tok, seed)
            else:
                cf = arm == "jepa"
                model = train_jepa(
                    vocab,
                    train_data,
                    train_items,
                    idx_stream,
                    args.steps,
                    seed,
                    cf,
                    tok2id,
                    arm,
                    ema_momentum=args.ema_momentum,
                    cf_shared_space=args.cf_shared_space,
                    hop_weights=hop_weights,
                    critic_fix=critic_fix,
                    critic_delta=args.critic_delta,
                    checkpoints=checkpoints,
                    hops3_items=sets["arith"][3],
                    id2tok=id2tok,
                    tf_hop2_weight=args.tf_hop2_weight,
                )

                def eval_fn(items, m=model):
                    return eval_jepa(m, items, tok2id, id2tok)

                res = evaluate_arm(
                    arm, eval_fn, model, sets, tok2id, id2tok, seed, critic_fix=critic_fix
                )
            res["params"] = rparams if arm == "reactive" else jepa_params
            res["train_s"] = time.time() - t0
            results[arm][str(seed)] = res
            print(
                f"  -> hops3={res['acc_hops3']:.3f} hops4={res['acc_hops4']:.3f} "
                f"cf={res.get('cf_number_correct', float('nan')):.3f} "
                f"distr_unch={res.get('distr_unchanged', float('nan')):.3f} "
                f"syll3={res.get('acc_syll3', float('nan')):.3f} "
                f"wall={res['train_s']:.0f}s",
                flush=True,
            )
            timings[f"{arm}/s{seed}"] = res["train_s"]

    gates = {}
    if "jepa" in arms and "reactive" in arms:
        gates["hops3_ge_reactive+15_and_70"] = bool(
            mean_seed(results, "jepa", "acc_hops3")
            >= mean_seed(results, "reactive", "acc_hops3") + 0.15
            and mean_seed(results, "jepa", "acc_hops3") >= 0.70
        )
        gates["hops4_ge_reactive+15"] = bool(
            mean_seed(results, "jepa", "acc_hops4")
            >= mean_seed(results, "reactive", "acc_hops4") + 0.15
        )
    if "jepa" in arms:
        gates["cf_number_ge_80"] = bool(mean_seed(results, "jepa", "cf_number_correct") >= 0.80)
        # v2 non-vacuous form: unchanged alone passes trivially for a model that
        # ignores premises (v1 measured unchanged=1.000 with correct=0.087).
        gates["distractor_nonvacuous"] = bool(
            mean_seed(results, "jepa", "distr_unchanged") >= 0.90
            and mean_seed(results, "jepa", "distr_correct") >= 0.50
        )
        crit = [results["jepa"][s]["critic"]["pooled"] for s in results["jepa"]]
        gates["critic_auroc_ge_85"] = bool(sum(crit) / len(crit) >= 0.85)
        cosd_seeds = [float(results["jepa"][s]["collapse_cosdist"]) for s in results["jepa"]]
        gates["collapse_cosdist_each_seed_ge_005"] = bool(all(c >= 0.05 for c in cosd_seeds))
        gates["collapse_cosdist_ge_005"] = bool(
            mean_seed(results, "jepa", "collapse_cosdist") >= 0.05
            and all(c >= 0.05 for c in cosd_seeds)
        )
        gates["shuffle_drop_ge_30pts"] = bool(mean_seed(results, "jepa", "shuffle_drop") >= 0.30)
    print("=== SUMMARY (seed means) ===", flush=True)
    for arm in arms:
        print(
            f"{arm}: hops1={mean_seed(results, arm, 'acc_hops1'):.3f} "
            f"hops2={mean_seed(results, arm, 'acc_hops2'):.3f} "
            f"hops3={mean_seed(results, arm, 'acc_hops3'):.3f} "
            f"hops4={mean_seed(results, arm, 'acc_hops4'):.3f} "
            f"syll2={mean_seed(results, arm, 'acc_syll2'):.3f} "
            f"syll3={mean_seed(results, arm, 'acc_syll3'):.3f} "
            f"cf_num={mean_seed(results, arm, 'cf_number_correct'):.3f} "
            f"cf_neg3={mean_seed(results, arm, 'cf_negation_syll3'):.3f} "
            f"distr_unch={mean_seed(results, arm, 'distr_unchanged'):.3f} "
            f"distr_corr={mean_seed(results, arm, 'distr_correct'):.3f}",
            flush=True,
        )
    print(f"GATES {gates}", flush=True)
    print(f"wall_total_s={time.time() - t_start:.1f} timings={timings}", flush=True)
    print("===JSON===")
    print(
        json.dumps(
            {
                "vocab": vocab,
                "params": {"jepa": jepa_params, "reactive": rparams, "reactive_cfg": [rd, rl, rh]},
                "steps": args.steps,
                "batch": args.batch,
                "seeds": seeds,
                "v4_flags": {
                    "ema_momentum": args.ema_momentum,
                    "cf_shared_space": args.cf_shared_space,
                    "hop_weights": hop_weights,
                    "critic_delta": args.critic_delta,
                    "checkpoints": checkpoints,
                    "tf_hop2_weight": args.tf_hop2_weight,
                },
                "results": results,
                "gates": gates,
                "timings": timings,
                "wall_total_s": time.time() - t_start,
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()

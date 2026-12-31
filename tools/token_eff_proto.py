"""Token-efficiency frontier test: token LM vs latent-step vs hybrid curriculum.

Pre-registered claims (see research/TOKEN-EFF.md):
  C1 compute: at equal BACKBONE tokens processed, latent-step model reaches
     better logic accuracy than token LM. Gate: L1 logic@hops3(random split)
     >= T0 + 15pts at 800k backbone-token budget.
  C2 data: at equal UNIQUE bytes seen, latent model reaches comparable
     language quality (decoder BPB). No pass threshold; measure gap.
  C3 curriculum: token-grounding first (20% of backbone budget) then latent
     reasoning beats either alone at equal total backbone tokens.
     Gate: H1 >= max(T0,L1) logic AND decoder BPB <= T0 BPB + 0.1.
  Principle rule (owner amendment): "understands principle" requires
     compositional-split accuracy within 15pts of random-split accuracy for
     that arm AND >=15pts above rote baseline on compositional split.
     Rote baseline (pre-registered) = max(copy-init-value accuracy,
     train-mode-answer accuracy) computed on the compositional set.

Corpus (synthetic, deterministic): arithmetic word-problem chains.
  Doc = initial-state statement, then per hop (update statement + new-state
  statement), then query statement, then answer statement.
  Train names A-H (Ana..Hana), ALL numbers in train text (init, updates,
  totals, answers) in [10,49] / updates [1,9] (totals constrained).
  Random-split heldout: same names/numbers, unseen docs, hops 1-3.
  Compositional heldout: unseen names I-P (Ivy..Pia), numbers 50-99
  (init/totals/answers), same templates/hops 2-3; plus hops4 with
  train names/numbers (unseen hop-count composition).
Tokenization: byte-level (utf-8 byte + 1, PAD=0), vocab 257. Numbers and
names are therefore compositional (digit/letter bytes shared across splits).

Arms (backbone = identical 3-layer d128 CausalStack, sinusoidal positions):
  T0: token LM (emb + stack + LM head), batch 16 docs.
  L1: learned small encoder (emb d64 + 1 transformer layer over a statement's
      bytes, mean-pool -> Linear -> K=2x64 slots, per-slot LayerNorm) ->
      same stack over statement latents. Losses: decoder CE from gold
      latents (position-conditioned MLP decoder, no autoregression) +
      0.5 * decoder CE from predicted next latents + 2.0 * next-latent MSE
      (stop-grad encoder targets). Encoder cost counted separately.
  H1: T0 for first 20% of backbone-token budget, then stack weights copied
      into a fresh L1 (fresh encoder/decoder) for remaining 80%.

Counting rules (both reported everywhere):
  backbone_tokens  = non-pad positions through the CausalStack
                     (T0: byte positions; L1/H1-phase2: statement positions).
  all_module_tokens= T0: backbone (LM head shares positions, not double-counted)
                     L1: backbone + encoder byte positions + decoder positions
                     (gold decode + pred decode each counted).
  unique_bytes     = byte length sum over distinct train-pool docs sampled.
Budgets matched on backbone_tokens: {200k, 800k}. 10%-bytes variants use
only the first 10% of the train pool at the 200k budget (labelled).

CPU only. Run: CUDA_VISIBLE_DEVICES= .venv/bin/python tools/token_eff_proto.py
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PAD = 0
BYTE_OFF = 1
DOT_ID = ord(".") + BYTE_OFF
DIGIT_IDS = [ord(str(d)) + BYTE_OFF for d in range(10)]
TRAIN_NAMES = ["Ana", "Ben", "Cora", "Dan", "Eli", "Fay", "Gus", "Hana"]
TEST_NAMES = ["Ivy", "Jay", "Kim", "Leo", "Mia", "Noa", "Omar", "Pia"]
OBJECTS = ["marbles", "stickers", "coins", "apples", "books", "cards"]
D = 128
LAYERS = 3
SLOT_DIM = 64  # K=2 slots x 64
MAX_STMT = 11  # hops3: 1 + 3*2 + query + answer = 9; hops4 eval = 11
MAX_STMT_LEN = 48
MAX_DOC = 288  # hops4 flat byte length


# --------------------------------------------------------------------- corpus
@dataclass
class Doc:
    stmts: list[str]
    answer: int
    init: int
    hops: int
    nbytes: int
    flat: str
    answer_digit_pos: list[int]  # byte offsets of answer digits in flat text


def _render(owner, obj, init, ops):
    """ops: list of (kind, actor, n). Returns (statements, totals)."""
    total = init
    stmts = [f"{owner} has {total} {obj}."]
    totals = [total]
    for kind, actor, n in ops:
        if kind == "give":
            stmts.append(f"{actor} gives {owner} {n} {obj}.")
            total += n
        elif kind == "take":
            stmts.append(f"{actor} takes {n} {obj} from {owner}.")
            total -= n
        elif kind == "find":
            stmts.append(f"{owner} finds {n} {obj}.")
            total += n
        else:  # lose
            stmts.append(f"{owner} loses {n} {obj}.")
            total -= n
        stmts.append(f"{owner} has {total} {obj}.")
        totals.append(total)
    stmts.append(f"How many {obj} does {owner} have?")
    stmts.append(f"Answer {total}.")
    return stmts, totals


def gen_doc(rng: random.Random, names, lo, hi, hops_choices) -> Doc:
    """Rejection-sample a chain with every total in [lo,hi], updates 1..9."""
    owner = rng.choice(names)
    obj = rng.choice(OBJECTS)
    hops = rng.choice(hops_choices)
    for _ in range(500):
        init = rng.randint(lo + 2, hi - 12)
        ops, total, ok = [], init, True
        for _ in range(hops):
            for _try in range(50):
                kind = rng.choice(["give", "take", "find", "lose"])
                n = rng.randint(1, 9)
                nt = total + n if kind in ("give", "find") else total - n
                if lo <= nt <= hi:
                    break
            else:
                ok = False
                break
            actor = rng.choice([x for x in names if x != owner])
            ops.append((kind, actor, n))
            total = nt
        if ok and lo <= total <= hi:
            stmts, _ = _render(owner, obj, init, ops)
            flat = " ".join(stmts)
            # byte offset of answer digits: last statement "Answer NN."
            ans_stmt = stmts[-1]
            start = len(flat) - len(ans_stmt)
            digit_pos = [start + i for i, c in enumerate(ans_stmt) if c.isdigit()]
            return Doc(stmts, total, init, hops, len(flat.encode()), flat, digit_pos)
    raise RuntimeError("gen_doc rejection failed")


def gen_counterfactual(doc: Doc, rng: random.Random) -> Doc:
    """Change first update number by delta; regenerate states/answer.

    Re-derives ops from the rendered update statement text (templates fixed).
    """
    owner = doc.stmts[0].split(" ")[0]
    obj = doc.stmts[0].split(" ")[-1].rstrip(".")
    init = doc.init
    stmts = doc.stmts
    # parse update statement (index 1)
    upd = stmts[1].split()
    # token layout by kind:
    #   give: [actor, gives, owner, n, obj.]   take: [actor, takes, n, obj, from, owner.]
    #   find: [owner, finds, n, obj.]          lose: [owner, loses, n, obj.]
    kind_tok = upd[1]
    kind = {"gives": "give", "takes": "take", "finds": "find", "loses": "lose"}[kind_tok]
    n_idx = 3 if kind == "give" else 2
    n0 = int(upd[n_idx])
    # delta: try +3,-3,+5,-5,+1,-1 keeping all totals valid by re-rendering chain
    # reconstruct remaining ops too
    ops = []
    for h in range(doc.hops):
        u = doc.stmts[1 + 2 * h].split()
        k = {"gives": "give", "takes": "take", "finds": "find", "loses": "lose"}[u[1]]
        ni = 3 if k == "give" else 2
        actor = u[0] if k in ("give", "take") else owner
        ops.append((k, actor, int(u[ni])))
    lo = 50 if doc.answer >= 50 else 10
    hi = 99 if lo == 50 else 49
    for delta in (3, -3, 5, -5, 1, -1, 7, -7):
        k0, a0, _ = ops[0]
        n1 = n0 + delta
        if not (1 <= n1 <= 15):
            continue
        ops2 = [(k0, a0, n1)] + ops[1:]
        total, ok = init, True
        for k, _a, n in ops2:
            total = total + n if k in ("give", "find") else total - n
            if not (lo <= total <= hi):
                ok = False
                break
        if ok:
            new_stmts, _ = _render(owner, obj, init, ops2)
            flat = " ".join(new_stmts)
            ans_stmt = new_stmts[-1]
            start = len(flat) - len(ans_stmt)
            digit_pos = [start + i for i, c in enumerate(ans_stmt) if c.isdigit()]
            return Doc(new_stmts, total, init, doc.hops, len(flat.encode()), flat, digit_pos)
    return doc  # unchanged (delta kept totals in range for all tries; rare)


def encode_docs(docs: list[Doc]) -> dict:
    n = len(docs)
    stmt_ids = np.zeros((n, MAX_STMT, MAX_STMT_LEN), dtype=np.int64)
    stmt_len = np.zeros((n, MAX_STMT), dtype=np.int64)
    flat_ids = np.zeros((n, MAX_DOC), dtype=np.int64)
    flat_len = np.zeros(n, dtype=np.int64)
    byte_len = np.zeros(n, dtype=np.int64)
    for i, d in enumerate(docs):
        for s, st in enumerate(d.stmts[:MAX_STMT]):
            b = [x + BYTE_OFF for x in st.encode()]
            stmt_ids[i, s, : len(b)] = b
            stmt_len[i, s] = len(b)
        fb = [x + BYTE_OFF for x in d.flat.encode()]
        flat_ids[i, : len(fb)] = fb
        flat_len[i] = len(fb)
        byte_len[i] = d.nbytes
    return {
        "stmt_ids": torch.from_numpy(stmt_ids), "stmt_len": torch.from_numpy(stmt_len),
        "flat_ids": torch.from_numpy(flat_ids), "flat_len": torch.from_numpy(flat_len),
        "byte_len": byte_len,
        "answers": np.array([d.answer for d in docs]),
        "inits": np.array([d.init for d in docs]),
        "hops": np.array([d.hops for d in docs]),
    }


# --------------------------------------------------------------------- models
def sinusoidal(maxlen: int, d: int) -> torch.Tensor:
    pos = torch.arange(maxlen).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
    pe = torch.zeros(maxlen, d)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
    return pe


class CausalStack(nn.Module):
    def __init__(self, d: int = D, layers: int = LAYERS, maxpos: int = MAX_DOC):
        super().__init__()
        self.d = d
        self.register_buffer("pos", sinusoidal(maxpos, d), persistent=False)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d, 4, 4 * d, batch_first=True, activation="gelu", dropout=0.0)
            for _ in range(layers)])
        self.norm = nn.LayerNorm(d)

    def forward(self, x, pad_mask=None):
        n = x.shape[1]
        h = x + self.pos[:n][None]
        causal = torch.full((n, n), float("-inf")).triu(1)
        if pad_mask is not None:
            pad_mask = torch.where(pad_mask, float("-inf"), 0.0).to(x.dtype)
        for layer in self.layers:
            h = layer(h, src_mask=causal, src_key_padding_mask=pad_mask)
        return self.norm(h)


class TokenLM(nn.Module):
    def __init__(self, vocab: int = 257):
        super().__init__()
        self.emb = nn.Embedding(vocab, D, padding_idx=PAD)
        self.stack = CausalStack()
        self.head = nn.Linear(D, vocab)

    def forward(self, ids, valid):
        pad_mask = ~valid
        h = self.stack(self.emb(ids), pad_mask)
        return self.head(h)


class LatentModel(nn.Module):
    def __init__(self, vocab: int = 257):
        super().__init__()
        de = 64
        self.enc_emb = nn.Embedding(vocab, de, padding_idx=PAD)
        self.register_buffer("enc_pos", sinusoidal(MAX_STMT_LEN, de), persistent=False)
        enc_layer = nn.TransformerEncoderLayer(de, 2, 2 * de, batch_first=True,
                                               activation="gelu", dropout=0.0)
        self.enc = nn.TransformerEncoder(enc_layer, 1)
        self.enc_proj = nn.Linear(de, 2 * SLOT_DIM)
        self.slot_norm = nn.LayerNorm(SLOT_DIM)
        self.in_proj = nn.Linear(2 * SLOT_DIM, D)
        self.stack = CausalStack(maxpos=MAX_STMT)
        self.jepa_head = nn.Linear(D, 2 * SLOT_DIM)
        self.dec_in = nn.Linear(2 * SLOT_DIM, D)
        self.dec_pos = nn.Embedding(MAX_STMT_LEN, D)
        self.dec_mlp = nn.Sequential(nn.Linear(D, 256), nn.GELU(), nn.Linear(256, vocab))

    def encode(self, ids, tok_valid):
        # ids [B,S,L]; tok_valid [B,S,L]
        b, s, l = ids.shape
        x = self.enc_emb(ids.reshape(b * s, l)) + self.enc_pos[:l][None]
        ev = tok_valid.reshape(b * s, l).clone()
        ev[:, 0] = True  # pad statements: avoid all-masked rows (latent masked out later)
        pooled = self.enc(x, src_key_padding_mask=~ev)
        w = ev.float().unsqueeze(-1)
        pooled = (pooled * w).sum(1) / w.sum(1).clamp_min(1.0)
        z = self.enc_proj(pooled).reshape(b, s, 2, SLOT_DIM)
        z = self.slot_norm(z)
        return z.reshape(b, s, 2 * SLOT_DIM)

    def backbone(self, z, stmt_valid):
        h = self.stack(self.in_proj(z), pad_mask=~stmt_valid)
        return self.jepa_head(h)

    def decode_logits(self, z, npos):
        # z [...,128]; returns [..., npos, vocab]
        base = self.dec_in(z)  # [..., D]
        pos = self.dec_pos(torch.arange(npos))
        h = base.unsqueeze(-2) + pos  # [..., npos, D]
        shape = h.shape
        return self.dec_mlp(h.reshape(-1, shape[-1])).reshape(*shape[:-1], -1)


def lr_at(progress: float, base: float) -> float:
    p = min(max(progress, 0.0), 1.0)
    return base * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p)))


# ------------------------------------------------------------------- training
def train_t0(data, budget, batch_docs, rng, seed=7, model=None, start_counter=0,
             pool_idx=None):
    torch.manual_seed(seed)
    if model is None:
        model = TokenLM()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    flat, flen = data["flat_ids"], data["flat_len"]
    n_pool = len(flen) if pool_idx is None else len(pool_idx)
    counter, allmod, steps = start_counter, start_counter, 0
    seen: set[int] = set()
    t0 = time.time()
    model.train()
    target = budget
    while counter < target:
        if pool_idx is None:
            idx = [rng.randrange(len(flen)) for _ in range(batch_docs)]
        else:
            idx = [int(pool_idx[rng.randrange(n_pool)]) for _ in range(batch_docs)]
        seen.update(idx)
        ids = flat[idx]
        valid = torch.arange(ids.shape[1])[None] < flen[idx][:, None]
        for g in opt.param_groups:
            g["lr"] = lr_at((counter - start_counter) / max(target - start_counter, 1), 3e-3)
        logits = model(ids, valid)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, 257),
                               ids[:, 1:].reshape(-1), ignore_index=PAD, reduction="sum")
        ntgt = int(((ids[:, 1:] != PAD) & valid[:, 1:]).sum())
        (loss / max(ntgt, 1)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        pos = int(valid.sum())
        counter += pos; allmod += pos; steps += 1
    wall = time.time() - t0
    stats = {"backbone_tokens": counter, "all_module_tokens": allmod, "steps": steps,
             "wall_s": round(wall, 1), "unique_docs": len(seen),
             "unique_bytes": int(data["byte_len"][sorted(seen)].sum()) if seen else 0,
             "_seen": sorted(seen)}
    return model, stats


def train_latent(data, budget, batch_docs, rng, seed=7, model=None, start_counter=0,
                 pool_idx=None):
    torch.manual_seed(seed)
    if model is None:
        model = LatentModel()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    sids, slen = data["stmt_ids"], data["stmt_len"]
    n_pool = sids.shape[0] if pool_idx is None else len(pool_idx)
    counter = start_counter
    enc_tok = dec_tok = 0
    steps = 0
    seen: set[int] = set()
    t0 = time.time()
    model.train()
    _, smax, lmax = sids.shape
    while counter < budget:
        if pool_idx is None:
            idx = [rng.randrange(sids.shape[0]) for _ in range(batch_docs)]
        else:
            idx = [int(pool_idx[rng.randrange(n_pool)]) for _ in range(batch_docs)]
        seen.update(idx)
        ids = sids[idx]                      # [B,S,L]
        lens = slen[idx]                     # [B,S]
        tok_valid = torch.arange(lmax)[None, None] < lens[:, :, None]
        stmt_valid = torch.arange(smax)[None] < (lens > 0).long().sum(1, keepdim=True)
        stmt_valid = lens > 0
        for g in opt.param_groups:
            g["lr"] = lr_at((counter - start_counter) / max(budget - start_counter, 1), 3e-3)
        z = model.encode(ids, tok_valid)
        pred = model.backbone(z, stmt_valid)             # [B,S,128] predicts next latent
        # decoder gold (all statements) + pred (statements 1+)
        lg_gold = model.decode_logits(z, lmax)
        loss_gold = F.cross_entropy(lg_gold.reshape(-1, 257), ids.reshape(-1),
                                    ignore_index=PAD, reduction="sum")
        ng = int(tok_valid.sum())
        lg_pred = model.decode_logits(pred[:, :-1], lmax)
        loss_pred = F.cross_entropy(lg_pred.reshape(-1, 257), ids[:, 1:].reshape(-1),
                                    ignore_index=PAD, reduction="sum")
        npred = int(tok_valid[:, 1:].sum())
        # JEPA MSE on next latent (stop-grad target), masked
        zt = z.detach()
        mse = (((pred[:, :-1] - zt[:, 1:]) ** 2).mean(-1) * stmt_valid[:, 1:].float()).sum() \
            / stmt_valid[:, 1:].float().sum().clamp_min(1.0)
        loss = loss_gold / max(ng, 1) + 0.5 * loss_pred / max(npred, 1) + 2.0 * mse
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        pos = int(stmt_valid.sum())
        counter += pos; enc_tok += int(tok_valid.sum()); dec_tok += ng + npred
        steps += 1
    wall = time.time() - t0
    stats = {"backbone_tokens": counter,
             "all_module_tokens": counter + enc_tok + dec_tok,
             "encoder_tokens": enc_tok, "decoder_tokens": dec_tok, "steps": steps,
             "wall_s": round(wall, 1), "unique_docs": len(seen),
             "unique_bytes": int(data["byte_len"][sorted(seen)].sum()) if seen else 0,
             "_seen": sorted(seen)}
    return model, stats


# ----------------------------------------------------------------------- eval
@torch.no_grad()
def eval_t0(model, data, docs, idxs):
    model.eval()
    flat, flen = data["flat_ids"], data["flat_len"]
    # BPB
    bits = 0.0; byt = 0
    for s in range(0, len(idxs), 32):
        sel = idxs[s:s + 32]
        ids = flat[sel]; valid = torch.arange(ids.shape[1])[None] < flen[sel][:, None]
        logits = model(ids, valid)
        lp = F.log_softmax(logits[:, :-1], -1)
        tgt = ids[:, 1:]
        m = (tgt != PAD) & valid[:, 1:]
        picked = lp.gather(-1, tgt.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        bits += float((-picked * m).sum()) / math.log(2)
        byt += int(m.sum())
    bpb = bits / max(byt, 1)
    # logic: batched greedy digit generation after prompt.
    # prompt length = first answer-digit offset in flat text
    preds = []
    maxd = max(len(docs[i].answer_digit_pos) for i in idxs)
    prompt_lens = [docs[i].answer_digit_pos[0] for i in idxs]
    gen = [[] for _ in idxs]
    cur_ids = flat[idxs].clone()
    cur_len = list(prompt_lens)
    # we generate all digits first by positions: append generated byte at prompt end
    seqs = [flat[idxs[k], :prompt_lens[k]].tolist() for k in range(len(idxs))]
    for _step in range(maxd + 1):
        done = [len(g) >= len(docs[idxs[k]].answer_digit_pos) for k, g in enumerate(gen)]
        if all(done):
            break
        L = max(len(s) for s in seqs)
        ids = torch.zeros(len(seqs), L + 1, dtype=torch.long)
        lens_t = torch.tensor([len(s) for s in seqs])
        for k, s in enumerate(seqs):
            ids[k, :len(s)] = torch.tensor(s)
        valid = torch.arange(L + 1)[None] < lens_t[:, None]
        logits = model(ids, valid)
        nxt = logits[torch.arange(len(seqs)), lens_t - 1].argmax(-1)  # next byte id
        for k in range(len(seqs)):
            if not done[k]:
                t = int(nxt[k])
                gen[k].append(t - BYTE_OFF)
                seqs[k].append(t)
    for k, i in enumerate(idxs):
        ds = [c for c in gen[k] if 48 <= c <= 57]
        preds.append(int("".join(chr(c) for c in ds)) if ds else -1)
    ans = data["answers"][idxs]
    acc = float(np.mean([p == a for p, a in zip(preds, ans)]))
    return {"bpb": bpb, "logic_acc": acc, "n": len(idxs)}


@torch.no_grad()
def eval_latent(model, data, docs, idxs):
    model.eval()
    sids, slen = data["stmt_ids"], data["stmt_len"]
    _, smax, lmax = sids.shape
    bits_g = byt_g = 0.0; bits_gn = byt_gn = 0; bits_p = 0.0; byt_p = 0
    preds = []
    lat_std_acc = []
    for s in range(0, len(idxs), 32):
        sel = idxs[s:s + 32]
        ids = sids[sel]; lens = slen[sel]
        tok_valid = torch.arange(lmax)[None, None] < lens[:, :, None]
        stmt_valid = lens > 0
        z = model.encode(ids, tok_valid)
        lat_std_acc.append(z.reshape(-1, z.shape[-1]).std(0).mean().item())
        lg = model.decode_logits(z, lmax)
        lp = F.log_softmax(lg, -1)
        picked = lp.gather(-1, ids.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        m = tok_valid.clone()
        m[:, 0, 0] = False  # exclude doc-first token (same target set as T0)
        bits_g += float((-picked * m).sum()) / math.log(2); byt_g += int(m.sum())
        m_next = tok_valid.clone(); m_next[:, 0] = False
        bits_gn += float((-picked * m_next).sum()) / math.log(2); byt_gn += int(m_next.sum())
        pred = model.backbone(z, stmt_valid)
        lpp = model.decode_logits(pred[:, :-1], lmax)
        lpp = F.log_softmax(lpp, -1)
        tgt = ids[:, 1:]
        picked_p = lpp.gather(-1, tgt.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        mp = tok_valid[:, 1:]
        bits_p += float((-picked_p * mp).sum()) / math.log(2); byt_p += int(mp.sum())
        # logic: decode predicted answer-statement latent, read digit positions
        logits_ans = model.decode_logits(pred, lmax)  # [B,S,L,V]
        for k, i in enumerate(sel):
            d = docs[i]
            si = len(d.stmts) - 1  # answer statement index; pred latent at si-1 predicts it
            lg_ans = logits_ans[k, si - 1]
            digs = []
            for pos, byt in enumerate(d.stmts[si].encode()):
                if 48 <= byt <= 57:
                    sub = lg_ans[pos, DIGIT_IDS]
                    digs.append(int(sub.argmax()) )  # 0..9
            preds.append(int("".join(str(x) for x in digs)) if digs else -1)
    ans = data["answers"][idxs]
    acc = float(np.mean([p == a for p, a in zip(preds, ans)]))
    return {"bpb_gold": bits_g / max(byt_g, 1), "bpb_gold_nextset": bits_gn / max(byt_gn, 1),
            "bpb_pred": bits_p / max(byt_p, 1), "logic_acc": acc, "n": len(idxs),
            "latent_std": float(np.mean(lat_std_acc))}


def lore_stats(train_docs, comp_docs):
    mode_ans = max(set(d.answer for d in train_docs),
                   key=lambda a: sum(1 for d in train_docs if d.answer == a))
    copy_acc = float(np.mean([d.answer == d.init for d in comp_docs]))
    mode_acc = float(np.mean([d.answer == mode_ans for d in comp_docs]))
    return {"mode_train_answer": mode_ans, "copy_init_acc": copy_acc,
            "mode_acc": mode_acc, "rote_baseline": max(copy_acc, mode_acc)}


def nparams(m):
    return sum(p.numel() for p in m.parameters())


def run_arm(kind, budget, data, pool_idx, rng, eval_sets, batch_t0, batch_l1, seed=7):
    t_start = time.time()
    res = {"arm": kind, "budget_target": budget}
    if kind == "T0":
        model, st = train_t0(data, budget, batch_t0, rng, seed, pool_idx=pool_idx)
        st.pop("_seen", None)
        res.update(st)
        res["params_total"] = nparams(model)
        res["params_backbone_stack"] = nparams(model.stack)
        for name, (docs, edata) in eval_sets.items():
            idxs = list(range(len(docs)))
            te = time.time()
            r = eval_t0(model, edata, docs, idxs)
            r["eval_s"] = round(time.time() - te, 1)
            res[f"eval_{name}"] = r
    elif kind == "L1":
        model, st = train_latent(data, budget, batch_l1, rng, seed, pool_idx=pool_idx)
        st.pop("_seen", None)
        res.update(st)
        res["params_total"] = nparams(model)
        res["params_backbone_stack"] = nparams(model.stack)
        res["params_encoder"] = nparams(model.enc_emb) + nparams(model.enc) + nparams(model.enc_proj)
        res["params_decoder"] = nparams(model.dec_in) + nparams(model.dec_mlp) + nparams(model.dec_pos)
        for name, (docs, edata) in eval_sets.items():
            idxs = list(range(len(docs)))
            te = time.time()
            r = eval_latent(model, edata, docs, idxs)
            r["eval_s"] = round(time.time() - te, 1)
            res[f"eval_{name}"] = r
    elif kind == "H1":
        switch = int(0.2 * budget)
        tm, st1 = train_t0(data, switch, batch_t0, rng, seed, pool_idx=pool_idx)
        torch.manual_seed(seed + 1)
        lm = LatentModel()
        missing, unexpected = lm.stack.load_state_dict(tm.stack.state_dict(), strict=False)
        assert not unexpected, unexpected
        model, st2 = train_latent(data, budget, batch_l1, rng, seed + 1, model=lm,
                                  start_counter=st1["backbone_tokens"], pool_idx=pool_idx)
        seen_union = sorted(set(st1.pop("_seen", [])) | set(st2.pop("_seen", [])))
        st2["unique_docs"] = len(seen_union)
        st2["unique_bytes"] = int(data["byte_len"][seen_union].sum()) if seen_union else 0
        st1.pop("_seen", None)
        res.update(st2)  # st2 backbone counter already includes phase1; all_module=backbone+enc+dec
        res["phase1"] = st1; res["phase2_encoder_tokens"] = st2["encoder_tokens"]
        res["phase2_decoder_tokens"] = st2["decoder_tokens"]
        res["switch_at_backbone_tokens"] = switch
        res["params_total"] = nparams(model)
        res["params_backbone_stack"] = nparams(model.stack)
        for name, (docs, edata) in eval_sets.items():
            idxs = list(range(len(docs)))
            te = time.time()
            r = eval_latent(model, edata, docs, idxs)
            r["eval_s"] = round(time.time() - te, 1)
            res[f"eval_{name}"] = r
    res["total_wall_s"] = round(time.time() - t_start, 1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--budgets", default="200000,800000")
    ap.add_argument("--pool-docs", type=int, default=8000)
    ap.add_argument("--batch-t0", type=int, default=16)
    ap.add_argument("--batch-l1", type=int, default=48)
    ap.add_argument("--include-10pct", action="store_true")
    ap.add_argument("--pct-budget", type=int, default=200000)
    ap.add_argument("--eval-n", type=int, default=400)
    ap.add_argument("--bpb-n", type=int, default=600)
    ap.add_argument("--out", default="/tmp/opencode/token-eff-results.json")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    budgets = [int(x) for x in args.budgets.split(",") if x]

    rng = random.Random(11)
    train_docs = [gen_doc(rng, TRAIN_NAMES, 10, 49, [1, 2, 3]) for _ in range(args.pool_docs)]
    train_bytes = sum(d.nbytes for d in train_docs)

    def make_eval(seed, names, lo, hi, hops, n):
        r = random.Random(seed)
        ds = [gen_doc(r, names, lo, hi, hops) for _ in range(n)]
        return ds, encode_docs(ds)

    held_flat = make_eval(22, TRAIN_NAMES, 10, 49, [1, 2, 3], 900)
    comp_docs_raw, comp_data = make_eval(33, TEST_NAMES, 50, 99, [2, 3], 900)
    h4_docs_raw, h4_data = make_eval(44, TRAIN_NAMES, 10, 49, [4], 300)
    # counterfactual from random-split heldout (hops>=2)
    cf_src = [d for d in held_flat[0] if d.hops >= 2][:400]
    rcf = random.Random(55)
    cf_docs = [gen_counterfactual(d, rcf) for d in cf_src]
    cf_data = encode_docs(cf_docs)

    def hops_subset(docs, edata, h):
        idx = [i for i, d in enumerate(docs) if d.hops == h]
        return docs, edata, idx

    # build eval set bundles: evaluate on subsets via slicing docs/data is wasteful;
    # instead materialise per-hop doc lists
    def subset(docs, idx):
        sub = [docs[i] for i in idx]
        return sub, encode_docs(sub)

    he2 = subset(held_flat[0], [i for i, d in enumerate(held_flat[0]) if d.hops == 2][:args.eval_n])
    he3 = subset(held_flat[0], [i for i, d in enumerate(held_flat[0]) if d.hops == 3][:args.eval_n])
    ce2 = subset(comp_docs_raw, [i for i, d in enumerate(comp_docs_raw) if d.hops == 2][:args.eval_n])
    ce3 = subset(comp_docs_raw, [i for i, d in enumerate(comp_docs_raw) if d.hops == 3][:args.eval_n])
    h4 = subset(h4_docs_raw, list(range(len(h4_docs_raw))))
    cf = (cf_docs, cf_data)
    bpb_held = subset(held_flat[0], list(range(min(args.bpb_n, len(held_flat[0])))))

    eval_sets = {"rand_h2": he2, "rand_h3": he3, "comp_h2": ce2, "comp_h3": ce3,
                 "hops4": h4, "counterfactual": cf, "bpb_heldout": bpb_held}
    rote = lore_stats(train_docs, comp_docs_raw)
    meta = {"device": "cpu", "threads": args.threads,
            "pool_docs": len(train_docs), "pool_bytes": train_bytes,
            "pool_MB": round(train_bytes / 1e6, 3),
            "avg_doc_bytes": round(train_bytes / len(train_docs), 1),
            "vocab": 257, "tokenization": "byte-level (byte+1, PAD=0)",
            "batch_t0": args.batch_t0, "batch_l1": args.batch_l1,
            "rote": rote, "budgets": budgets,
            "cf_changed_answers": int(sum(1 for a, b in zip(cf_docs, cf_src) if a.answer != b.answer)),
            "cf_n": len(cf_docs),
            "counting": "backbone=nonpad stack positions; all-module adds encoder bytes + decoder positions (gold+pred) for latent arms, =backbone for T0"}
    print("META " + json.dumps(meta), flush=True)

    train_data = encode_docs(train_docs)
    results = {"meta": meta, "arms": []}

    def save():
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)

    pct_idx = list(range(max(1, int(0.1 * len(train_docs)))))
    pct_bytes = sum(train_docs[i].nbytes for i in pct_idx)

    jobs = []
    for b in sorted(budgets, reverse=True):  # largest (gate) budget first
        jobs.append(("T0", b, None, "full"))
        jobs.append(("L1", b, None, "full"))
        jobs.append(("H1", b, None, "full"))
    if args.include_10pct:
        for kind in ("T0", "L1", "H1"):
            jobs.append((kind, args.pct_budget, pct_idx, "pct10"))

    for kind, b, pool_idx, regime in jobs:
        rng_train = random.Random(555)
        t0 = time.time()
        res = run_arm(kind, b, train_data, pool_idx, rng_train, eval_sets,
                      args.batch_t0, args.batch_l1)
        res["regime"] = regime
        res["pool_bytes_target"] = pct_bytes if regime == "pct10" else train_bytes
        results["arms"].append(res)
        save()
        print(f"ARM_JSON {json.dumps(res)}", flush=True)
        print(f"[done] {kind} budget={b} regime={regime} wall={time.time()-t0:.0f}s "
              f"backbone={res['backbone_tokens']} allmod={res['all_module_tokens']} "
              f"uniqueB={res['unique_bytes']}", flush=True)
    print("ALL_DONE " + json.dumps({"arms": len(results["arms"]), "out": args.out}), flush=True)


if __name__ == "__main__":
    main()

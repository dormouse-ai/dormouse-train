"""Latent-step compression measurement (Level 1) + optional toy A/B (Level 2). CPU only.

Level 1 (must-do): frozen encoder = runs/cont_v1_init.pt backbone (loaded into
step_jepa_b2_arm config, step_jepa_weight=0) + one freshly seeded production
StepJepaHead (torch.manual_seed(20261211), K=2 slots x 64), mean-pool per raw
paragraph piece (segmentation copied from tools/jepa_para_diag.py). Corpus
data-pretrain-bound/train.bin via TokenBin.batch(step, 4, 1024, seed=7);
data-pretrain-bound/heldout.bin is 0 bytes on disk, so probes are split by
row group (first 70% rows train, last 30% test) -- held-out for the probe,
not for the backbone, which was pretrained on this corpus family.

Probes (torch, no sklearn in the venv):
- next-step: predict next paragraph's top-100 content-token presence from
  (a) current-paragraph latent slots (128d), (b) current-paragraph raw pooled
  hidden (768d, upper-bound diagnostic), (c) last-256-token context pooled
  hidden before the next paragraph (768d), (d) last-256 bag over the top-100.
  Linear and 2-layer MLP probes; macro AP/AUC vs prevalence chance.
  Pre-stated gate: latent LINEAR macro-AP >= 0.80 x ctx256 LINEAR macro-AP
  at >= 20x sequence compression (tokens per slot).
- reconstruction: (i) same-paragraph top-100 bag AP from latent vs pooled;
  (ii) position-conditioned token classifier (latent + position features ->
  top-256 token id, linear and MLP), top1/top5 accuracy. Pre-stated gate in
  the task: token accuracy < 30% => latent level loses too much detail.

Level 2 (optional, --toy-seconds S): equal-wall-clock tiny-model toy.
Arm T: 2L/192 causal transformer, next-token loss on 192-token chunks.
Arm L: 2L/192 causal transformer over paragraph latents (precomputed above,
encoder cost excluded/amortised -- stated), position-conditioned head
predicting next-paragraph tokens. Both restricted to a top-2048 toy vocab
(OOV ignored in loss and in the byte denominator). Held-out BPB-equivalent
= total target NLL (bits) / target-token bytes. Toy scale, not a forecast.

Run: CUDA_VISIBLE_DEVICES= .venv/bin/python tools/latent_compress_proto.py
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

NL_CHAR = "Ċ"
STOP = {
    "the", "and", "for", "that", "this", "with", "are", "was", "were", "has",
    "have", "had", "not", "but", "from", "they", "you", "your", "its", "it",
    "in", "on", "of", "to", "a", "an", "is", "be", "as", "at", "by", "or",
    "he", "she", "we", "his", "her", "their", "them", "then", "than", "when",
    "which", "who", "what", "there", "here", "been", "being", "will", "would",
    "can", "could", "should", "may", "might", "must", "shall", "also", "into",
    "over", "under", "about", "after", "before", "between", "through", "more",
    "most", "other", "some", "such", "only", "very", "just", "like", "known",
    "one", "two", "all", "any", "each", "every", "both", "few", "many", "much",
    "own", "same", "too", "now", "out", "up", "down", "off", "again", "once",
    "while", "because", "until", "per", "via", "these", "those", "she's",
}


# ------------------------------------------------------------ segmentation
# Copied from tools/jepa_para_diag.py (same separator/EOS rules).
def _separators(row: list[int], nl_count: list[int]) -> list[tuple[int, int]]:
    seps: list[tuple[int, int]] = []
    n = len(row)
    i = 0
    while i < n:
        if nl_count[row[i]] > 0:
            j = i
            total = 0
            while j < n and nl_count[row[j]] > 0:
                total += nl_count[row[j]]
                j += 1
            if total >= 2:
                seps.append((i, j))
            i = j
        else:
            i += 1
    return seps


def paragraph_pieces(row: list[int], nl_count: list[int], eos_id: int) -> list[tuple[int, int, int]]:
    seps = _separators(row, nl_count)
    gaps: list[tuple[int, int]] = []
    prev = 0
    for s, e in seps:
        if s > prev:
            gaps.append((prev, s))
        prev = e
    if len(row) > prev:
        gaps.append((prev, len(row)))
    out: list[tuple[int, int, int]] = []
    run = 0
    for s, e in gaps:
        start = s
        for p in range(s, e):
            if row[p] == eos_id:
                if p > start:
                    out.append((start, p, run))
                run += 1
                start = p + 1
        if e > start:
            out.append((start, e, run))
    return out


# ------------------------------------------------------------------ metrics
def _ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def multilabel_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict:
    """Macro AP/AUC/F1 over labels with >=1 pos and >=1 neg in the test split."""
    aps, aucs, f1s, prevs = [], [], [], []
    for k in range(y_true.shape[1]):
        y = y_true[:, k]
        pos = int(y.sum())
        neg = len(y) - pos
        if pos == 0 or neg == 0:
            continue
        prevs.append(pos / len(y))
        s = scores[:, k]
        order = np.argsort(-s, kind="mergesort")
        ys = y[order]
        tp = np.cumsum(ys)
        prec = tp / np.arange(1, len(y) + 1)
        aps.append(float((prec * ys).sum() / pos))
        r = _ranks(s)
        aucs.append(float((r[y > 0].sum() - pos * (pos + 1) / 2) / (pos * neg)))
        pred = (s >= 0.5).astype(float) if s.max() <= 1.0 and s.min() >= 0 else (s >= 0).astype(float)
        tp_h = float(((pred > 0) & (y > 0)).sum())
        fp_h = float(((pred > 0) & (y == 0)).sum())
        fn_h = float(((pred == 0) & (y > 0)).sum())
        f1s.append(0.0 if tp_h == 0 else 2 * tp_h / (2 * tp_h + fp_h + fn_h))
    return {
        "macro_ap": float(np.mean(aps)) if aps else None,
        "macro_auc": float(np.mean(aucs)) if aucs else None,
        "macro_f1_at_thr": float(np.mean(f1s)) if f1s else None,
        "chance_ap_prevalence": float(np.mean(prevs)) if prevs else None,
        "n_labels_scored": len(prevs),
    }


def train_multilabel_probe(xtr, ytr, xte, kind: str, seed: int = 1234, epochs: int = 350):
    torch.manual_seed(seed)
    mu, sd = xtr.mean(0, keepdim=True), xtr.std(0, keepdim=True).clamp_min(1e-6)
    xtr_n, xte_n = (xtr - mu) / sd, (xte - mu) / sd
    d = xtr.shape[1]
    n_out = ytr.shape[1]
    if kind == "linear":
        net: nn.Module = nn.Linear(d, n_out)
    else:
        net = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, n_out))
    opt = torch.optim.AdamW(net.parameters(), lr=0.02 if kind == "linear" else 0.01, weight_decay=1e-3)
    pos = ytr.sum(0)
    neg = ytr.shape[0] - pos
    pw = (neg / pos.clamp_min(1)).clamp(1.0, 10.0)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
    net.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(net(xtr_n), ytr)
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        scores = torch.sigmoid(net(xte_n)).numpy()
    return scores


def train_token_classifier(xtr, ytr, xte, kind: str, seed: int = 4321, epochs: int = 6):
    torch.manual_seed(seed)
    mu, sd = xtr.mean(0, keepdim=True), xtr.std(0, keepdim=True).clamp_min(1e-6)
    xtr_n, xte_n = (xtr - mu) / sd, (xte - mu) / sd
    d, n_cls = xtr.shape[1], int(ytr.max()) + 1
    if kind == "linear":
        net: nn.Module = nn.Linear(d, n_cls)
        lr = 0.01
    else:
        net = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, n_cls))
        lr = 0.005
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    g = torch.Generator().manual_seed(seed)
    n = xtr.shape[0]
    net.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g)
        for s in range(0, n, 1024):
            idx = perm[s : s + 1024]
            opt.zero_grad()
            loss = F.cross_entropy(net(xtr_n[idx]), ytr[idx])
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        logits = []
        for s in range(0, xte.shape[0], 4096):
            logits.append(net(xte_n[s : s + 4096]))
        lg = torch.cat(logits)
    top1 = float((lg.argmax(1) == yte_global).float().mean()) if False else None
    return lg


def pos_features(pos: int, length: int) -> np.ndarray:
    bucket = min(pos // 8, 15)
    v = np.zeros(17, dtype=np.float32)
    v[0] = pos / max(length, 1)
    v[1 + bucket] = 1.0
    return v


# ------------------------------------------------------------------ collect
def collect(n_steps: int, batch: int, seq_len: int, data_seed: int) -> dict:
    from dormouse_train.config_load import load_config
    from dormouse_train.data.bin import TokenBin
    from dormouse_train.data.tokenizer import Tokenizer
    from dormouse_train.model.model import DormouseModel
    from dormouse_train.model.step_jepa import StepJepaHead

    tok = Tokenizer.from_json("tokenizer32k_special.json")
    eos_id = tok.token_to_id("<|end|>")
    vocab = 32773
    nl_count = [0] * vocab
    for i in range(vocab):
        t = tok.id_to_token(i)
        if t:
            nl_count[i] = t.count(NL_CHAR)

    cfg = load_config("configs/step_jepa_b2_arm.toml")
    model_cfg = dataclasses.replace(cfg.model, step_jepa_weight=0.0)
    torch.manual_seed(7)
    model = DormouseModel(model_cfg)
    ckpt = torch.load("runs/cont_v1_init.pt", map_location="cpu", weights_only=True)
    missing, _ = model.load_state_dict(ckpt["model"], strict=False)
    del ckpt
    model.eval()
    torch.manual_seed(20261211)
    head = StepJepaHead(model_cfg.d_model).eval()
    tb = TokenBin("data-pretrain-bound/train.bin")
    print(f"[collect] backbone=runs/cont_v1_init.pt missing={len(missing)} tokens={len(tb)} "
          f"heldout_bytes={os.path.getsize('data-pretrain-bound/heldout.bin')} "
          f"train_bytes={os.path.getsize('data-pretrain-bound/train.bin')}", flush=True)

    total_rows = n_steps * batch
    split_row = int(0.7 * total_rows)
    pieces: list[dict] = []
    row_tokens: dict[int, list[int]] = {}
    raw_lens: list[int] = []
    t0 = time.time()
    row_global = 0
    with torch.no_grad():
        for step in range(n_steps):
            x, _y = tb.batch(step, batch, seq_len, data_seed)
            hidden = model._hidden(x)
            for r in range(batch):
                row = x[r].tolist()
                row_tokens[row_global] = row
                spans = paragraph_pieces(row, nl_count, eos_id)
                for s, e, run in spans:
                    raw_lens.append(e - s)
                    pooled = hidden[r, s:e].mean(dim=0)
                    ctx_start = max(0, s - 256)
                    ctx = hidden[r, ctx_start:s].mean(dim=0) if s > ctx_start else pooled.new_zeros(pooled.shape)
                    pieces.append({
                        "row": row_global, "start": s, "end": e, "run": run,
                        "len": e - s, "train": row_global < split_row,
                        "tokens": row[s:e],
                        "pooled": pooled.numpy().astype(np.float32),
                        "ctx256": ctx.numpy().astype(np.float32),
                    })
                row_global += 1
            if (step + 1) % 10 == 0:
                print(f"[collect] steps={step + 1}/{n_steps} pieces={len(pieces)} {time.time() - t0:.0f}s", flush=True)
    # slots for all pieces in one encode call
    pooled_all = torch.from_numpy(np.stack([p["pooled"] for p in pieces]))
    with torch.no_grad():
        slots = head.encode(pooled_all).numpy().astype(np.float32)  # [N,2,64]
    for i, p in enumerate(pieces):
        p["slots"] = slots[i].reshape(-1)
    return {
        "tok": tok, "eos_id": eos_id, "pieces": pieces, "row_tokens": row_tokens,
        "raw_lens": raw_lens, "corpus_tokens": len(tb), "total_rows": total_rows,
        "split_row": split_row, "missing_keys": len(missing), "seconds": time.time() - t0,
    }


def is_content(tok, tid: int) -> bool:
    t = tok.id_to_token(tid)
    if not t:
        return False
    s = t.replace("Ġ", " ").replace(NL_CHAR, "\n").strip()
    return s.isalpha() and len(s) >= 3 and s.lower() not in STOP


# ------------------------------------------------------------------- probes
def run_probes(coll: dict) -> dict:
    tok = coll["tok"]
    pieces = coll["pieces"]
    row_tokens = coll["row_tokens"]
    filt = [p for p in pieces if p["len"] >= 8]
    # top-100 content ids from TRAIN pieces only
    cnt: Counter = Counter()
    freq: Counter = Counter()
    for p in filt:
        freq.update(p["tokens"])
        if p["train"]:
            for t in p["tokens"]:
                if is_content(tok, t):
                    cnt[t] += 1
    top100 = [tid for tid, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:100]]
    top100_idx = {tid: i for i, tid in enumerate(top100)}
    top256 = [tid for tid, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0])) if True]
    # top256 by train-split frequency
    ftr: Counter = Counter()
    for p in filt:
        if p["train"]:
            ftr.update(p["tokens"])
    top256 = [tid for tid, _ in sorted(ftr.items(), key=lambda kv: (-kv[1], kv[0]))[:256]]
    top256_idx = {tid: i for i, tid in enumerate(top256)}
    print(f"[probes] filtered={len(filt)} top100={top100[:5]}... top256vocab={len(top256)}", flush=True)

    def bag_vec(tokens: list[int]) -> np.ndarray:
        v = np.zeros(100, dtype=np.float32)
        for t in tokens:
            j = top100_idx.get(t)
            if j is not None:
                v[j] = 1.0
        return v

    # pairs: consecutive filtered pieces, same row+run
    by_key: dict[tuple[int, int], list[dict]] = {}
    for p in filt:
        by_key.setdefault((p["row"], p["run"]), []).append(p)
    pair_cur, pair_next = [], []
    for plist in by_key.values():
        plist.sort(key=lambda p: p["start"])
        for a, b in zip(plist, plist[1:], strict=False):
            pair_cur.append(a)
            pair_next.append(b)
    print(f"[probes] pairs={len(pair_cur)}", flush=True)

    def feats(reps, plist_cur, plist_next):
        if reps == "latent128":
            return np.stack([p["slots"] for p in plist_cur]).astype(np.float32)
        if reps == "pooled768":
            return np.stack([p["pooled"] for p in plist_cur]).astype(np.float32)
        if reps == "ctx256_768":
            return np.stack([p["ctx256"] for p in plist_next]).astype(np.float32)
        if reps == "bag256":
            out = []
            for p in plist_next:
                row = row_tokens[p["row"]]
                out.append(bag_vec(row[max(0, p["start"] - 256) : p["start"]]))
            return np.stack(out).astype(np.float32)
        raise ValueError(reps)

    labels_next = np.stack([bag_vec(p["tokens"]) for p in pair_next])
    tr = np.array([p["train"] for p in pair_cur])
    te = ~tr
    results_next: dict = {}
    for rep in ("latent128", "pooled768", "ctx256_768", "bag256"):
        X = torch.from_numpy(feats(rep, pair_cur, pair_next))
        Y = torch.from_numpy(labels_next)
        for kind in ("linear", "mlp"):
            t0 = time.time()
            scores = train_multilabel_probe(X[tr], Y[tr], X[te], kind)
            m = multilabel_metrics(labels_next[te], scores)
            results_next[f"{rep}|{kind}"] = {**m, "seconds": round(time.time() - t0, 1)}
            print(f"[next] {rep}|{kind} AP={m['macro_ap']:.4f} AUC={m['macro_auc']:.4f} "
                  f"F1={m['macro_f1_at_thr']:.4f} chanceAP={m['chance_ap_prevalence']:.4f}", flush=True)
    # persistence baseline: bag256 itself as the score
    Xbag_te = feats("bag256", pair_cur, pair_next)[te]
    results_next["persist256|raw"] = multilabel_metrics(labels_next[te], Xbag_te.astype(float))

    # reconstruction bag (same paragraph)
    labels_same = np.stack([bag_vec(p["tokens"]) for p in filt])
    tr_f = np.array([p["train"] for p in filt])
    results_rec: dict = {}
    for rep in ("latent128", "pooled768"):
        X = torch.from_numpy(feats(rep, filt, filt))
        Y = torch.from_numpy(labels_same)
        for kind in ("linear", "mlp"):
            scores = train_multilabel_probe(X[tr_f], Y[tr_f], X[~tr_f], kind)
            m = multilabel_metrics(labels_same[~tr_f], scores)
            results_rec[f"{rep}|{kind}"] = m
            print(f"[rec-bag] {rep}|{kind} AP={m['macro_ap']:.4f} AUC={m['macro_auc']:.4f}", flush=True)

    # reconstruction token classifier (position-conditioned)
    def token_dataset(rep: str):
        xs, ys, trs = [], [], []
        for p in filt:
            base = p["slots"] if rep == "latent128" else p["pooled"]
            for pos, t in enumerate(p["tokens"]):
                j = top256_idx.get(t)
                if j is None:
                    continue
                xs.append(np.concatenate([base, pos_features(pos, p["len"])]))
                ys.append(j)
                trs.append(p["train"])
        return np.stack(xs).astype(np.float32), np.array(ys), np.array(trs)

    results_tok: dict = {}
    global yte_global
    for rep in ("latent128", "pooled768"):
        X, y, trm = token_dataset(rep)
        for kind in ("linear", "mlp"):
            t0 = time.time()
            yte_global = torch.from_numpy(y[~trm])
            lg = train_token_classifier(
                torch.from_numpy(X[trm]), torch.from_numpy(y[trm]).long(),
                torch.from_numpy(X[~trm]), kind)
            top1 = float((lg.argmax(1) == yte_global).float().mean())
            top5 = float((lg.topk(5, dim=1).indices == yte_global[:, None]).any(1).float().mean())
            # majority-class baseline on test
            maj = float((yte_global == int(torch.bincount(torch.from_numpy(y[trm]), minlength=256).argmax())).float().mean())
            results_tok[f"{rep}|{kind}"] = {"top1": top1, "top5": top5, "majority_baseline": maj,
                                            "n_train": int(trm.sum()), "n_test": int((~trm).sum()),
                                            "seconds": round(time.time() - t0, 1)}
            print(f"[rec-tok] {rep}|{kind} top1={top1:.4f} top5={top5:.4f} maj={maj:.4f}", flush=True)

    # compression stats
    raw = np.asarray(coll["raw_lens"], dtype=float)
    fl = np.asarray([p["len"] for p in filt], dtype=float)
    pair_lens = np.asarray([p["len"] for p in pair_cur], dtype=float)
    byte_lens = []
    for p in filt:
        byte_lens.append(len(tok.decode(p["tokens"]).encode("utf-8")))
    byte_lens = np.asarray(byte_lens, dtype=float)
    # geometry on filtered consecutive slots
    rng = random.Random(99)
    cur_slots = np.stack([p["slots"] for p in pair_cur]).astype(np.float64)
    nxt_slots = np.stack([p["slots"] for p in pair_next]).astype(np.float64)
    def cosdist(a, b):
        return float(1 - (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)).mean() if False else \
            float((1 - (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)).mean())
    consec = cosdist(cur_slots, nxt_slots)
    idx_a = [rng.randrange(len(cur_slots)) for _ in range(1000)]
    idx_b = [rng.randrange(len(cur_slots)) for _ in range(1000)]
    randd = cosdist(cur_slots[idx_a], cur_slots[idx_b])

    latent_lin_ap = results_next["latent128|linear"]["macro_ap"]
    ctx_lin_ap = results_next["ctx256_768|linear"]["macro_ap"]
    ratio_ap = latent_lin_ap / ctx_lin_ap if ctx_lin_ap else None
    lat_auc_n = (results_next["latent128|linear"]["macro_auc"] - 0.5)
    ctx_auc_n = (results_next["ctx256_768|linear"]["macro_auc"] - 0.5)
    comp = {
        "n_raw_pieces": int(raw.size),
        "raw_len_mean": float(raw.mean()), "raw_len_median": float(np.median(raw)),
        "filtered_n": int(fl.size), "filtered_len_mean": float(fl.mean()),
        "filtered_len_median": float(np.median(fl)),
        "pair_current_len_mean": float(pair_lens.mean()),
        "tokens_per_slot_raw_mean": float(raw.mean() / 2),
        "tokens_per_slot_filtered_mean": float(fl.mean() / 2),
        "tokens_per_slot_pair_mean": float(pair_lens.mean() / 2),
        "bytes_per_filtered_para_mean": float(byte_lens.mean()),
        "bytes_per_slot_mean": float(byte_lens.mean() / 2),
        "slot_bytes_fp16_per_para": 256, "slot_bytes_int8_per_para": 128,
        "text_bytes_per_para_mean": float(byte_lens.mean()),
        "ctx256_to_2slots_seq_ratio": 128.0,
        "consecutive_slot_cosdist_filtered": consec,
        "random_slot_cosdist_filtered": randd,
    }
    gate = {
        "rule": "latent LINEAR macro-AP >= 0.80*ctx256 LINEAR macro-AP AND tokens_per_slot(filtered or raw) >= 20",
        "latent_linear_ap": latent_lin_ap, "ctx256_linear_ap": ctx_lin_ap,
        "ap_ratio_latent_over_ctx": ratio_ap,
        "auc_excess_ratio_latent_over_ctx": (lat_auc_n / ctx_auc_n if ctx_auc_n else None),
        "tokens_per_slot_filtered": comp["tokens_per_slot_filtered_mean"],
        "compression_gate_pass": bool(ratio_ap is not None and ratio_ap >= 0.80
                                      and comp["tokens_per_slot_filtered_mean"] >= 20),
        "recon_token_top1_latent_mlp": results_tok["latent128|mlp"]["top1"],
        "recon_token_gate_lt30pct": bool(results_tok["latent128|mlp"]["top1"] < 0.30),
    }
    print("[gate] " + json.dumps(gate), flush=True)
    return {
        "top100_content_ids": top100,
        "top100_decoded": [tok.id_to_token(t) for t in top100],
        "n_pairs": int(len(pair_cur)), "n_pairs_train": int(tr.sum()), "n_pairs_test": int(te.sum()),
        "next_step": results_next, "reconstruction_bag": results_rec,
        "reconstruction_token": results_tok, "compression": comp, "gate": gate,
        "split": "first 70% rows train probe, last 30% test (by row group)",
    }


# ------------------------------------------------------------------ toy A/B
def run_toy(coll: dict, budget_s: float) -> dict:
    tok = coll["tok"]
    pieces = coll["pieces"]
    row_tokens = coll["row_tokens"]
    filt = [p for p in pieces if p["len"] >= 8]
    ftr: Counter = Counter()
    for p in filt:
        if p["train"]:
            ftr.update(p["tokens"])
    toy_ids = [tid for tid, _ in sorted(ftr.items(), key=lambda kv: (-kv[1], kv[0]))[:2048]]
    toy_idx = {tid: i + 1 for i, tid in enumerate(toy_ids)}  # 0 = OOV/pad
    byte_len = {tid: max(1, len(tok.decode([tid]).encode("utf-8"))) for tid in toy_ids}
    by_key: dict[tuple[int, int], list[dict]] = {}
    for p in filt:
        by_key.setdefault((p["row"], p["run"]), []).append(p)
    seqs_tr, seqs_te = [], []
    for plist in by_key.values():
        plist.sort(key=lambda p: p["start"])
        if len(plist) < 3:
            continue
        (seqs_tr if plist[0]["train"] else seqs_te).append(plist)
    # token chunks (192) within runs
    chunks_tr, chunks_te = [], []
    for plist in (seqs_tr + seqs_te):
        row = row_tokens[plist[0]["row"]]
        toks = row[plist[0]["start"] : plist[-1]["end"]]
        for s in range(0, len(toks) - 63, 192):
            chunk = toks[s : s + 192]
            if len(chunk) >= 64:
                (chunks_tr if plist[0]["train"] else chunks_te).append(chunk)
    print(f"[toy] seqs tr/te={len(seqs_tr)}/{len(seqs_te)} chunks tr/te={len(chunks_tr)}/{len(chunks_te)}", flush=True)

    def enc_tokens(toks):
        return [toy_idx.get(t, 0) for t in toks]

    class Tiny(nn.Module):
        def __init__(self, d=192):
            super().__init__()
            self.d = d
            layer = nn.TransformerEncoderLayer(d, 4, 384, batch_first=True, activation="gelu", dropout=0.0)
            self.tr = nn.TransformerEncoder(layer, 2)
            self.pos = nn.Embedding(512, d)
            self.tok_pos = nn.Embedding(256, d)

        def causal(self, n):
            return torch.full((n, n), float("-inf")).triu(1)

    rng = random.Random(7)
    # ----- arm T
    torch.manual_seed(11)
    d = 192
    emb_t = nn.Embedding(2049, d, padding_idx=0)
    net_t = Tiny(d)
    head_t = nn.Linear(d, 2049)
    params_t = list(emb_t.parameters()) + list(net_t.parameters()) + list(head_t.parameters())
    opt_t = torch.optim.AdamW(params_t, lr=3e-3, weight_decay=0.01)
    t0 = time.time()
    steps_t, tgt_t = 0, 0
    while time.time() - t0 < budget_s:
        batch = [chunks_tr[rng.randrange(len(chunks_tr))] for _ in range(16)]
        L = max(len(b) for b in batch)
        x = torch.zeros(16, L, dtype=torch.long)
        for i, b in enumerate(batch):
            x[i, : len(b)] = torch.tensor(enc_tokens(b))
        h = emb_t(x) + net_t.pos(torch.arange(L))[None]
        h = net_t.tr(h, mask=net_t.causal(L))
        logits = head_t(h[:, :-1])
        y = x[:, 1:].clone()
        y[y == 0] = -100
        loss = F.cross_entropy(logits.reshape(-1, 2049), y.reshape(-1), ignore_index=-100)
        opt_t.zero_grad(); loss.backward(); opt_t.step()
        steps_t += 1
        tgt_t += int((y != -100).sum())
    wall_t = time.time() - t0
    # eval T
    net_t.eval(); emb_t.eval(); head_t.eval()
    nll_t, byt_t, ntok_t = 0.0, 0, 0
    with torch.no_grad():
        for i in range(0, len(chunks_te), 16):
            batch = chunks_te[i : i + 16]
            L = max(len(b) for b in batch)
            x = torch.zeros(len(batch), L, dtype=torch.long)
            for j, b in enumerate(batch):
                x[j, : len(b)] = torch.tensor(enc_tokens(b))
            h = emb_t(x) + net_t.pos(torch.arange(L))[None]
            h = net_t.tr(h, mask=net_t.causal(L))
            logits = head_t(h[:, :-1])
            lp = F.log_softmax(logits, dim=-1)
            for j, b in enumerate(batch):
                enc = enc_tokens(b)
                for pos in range(len(enc) - 1):
                    if enc[pos + 1] > 0:
                        nll_t += float(-lp[j, pos, enc[pos + 1]])
                        byt_t += byte_len[b[pos + 1]]
                        ntok_t += 1
    bpb_t = (nll_t / math.log(2)) / byt_t if byt_t else None

    # ----- arm L
    torch.manual_seed(12)
    in_proj = nn.Linear(128, d)
    net_l = Tiny(d)
    head_l = nn.Linear(d, 2049)
    params_l = list(in_proj.parameters()) + list(net_l.parameters()) + list(head_l.parameters())
    opt_l = torch.optim.AdamW(params_l, lr=3e-3, weight_decay=0.01)
    t0 = time.time()
    steps_l, tgt_l = 0, 0
    while time.time() - t0 < budget_s:
        batch = [seqs_tr[rng.randrange(len(seqs_tr))] for _ in range(32)]
        S = max(len(s) for s in batch)
        x = torch.zeros(32, S, 128)
        pad = torch.ones(32, S, dtype=torch.bool)
        for i, s in enumerate(batch):
            for j, p in enumerate(s):
                x[i, j] = torch.from_numpy(p["slots"])
                pad[i, j] = False
        h = in_proj(x) + net_l.pos(torch.arange(S))[None]
        h = net_l.tr(h, mask=net_l.causal(S), src_key_padding_mask=pad)
        losses = []
        for i, s in enumerate(batch):
            tt = rng.randrange(len(s) - 1)
            ctx = h[i, tt]
            cand = [(pos, tok_) for pos, tok_ in enumerate(s[tt + 1]["tokens"]) if tok_ in toy_idx]
            if not cand:
                continue
            pick = cand if len(cand) <= 24 else rng.sample(cand, 24)
            pos_e = net_l.tok_pos(torch.tensor([min(p, 255) for p, _ in pick]))
            lg = head_l(ctx[None] + pos_e)
            yy = torch.tensor([toy_idx[t] for _, t in pick])
            losses.append(F.cross_entropy(lg, yy, reduction="sum"))
            tgt_l += len(pick)
        if not losses:
            continue
        loss = torch.stack(losses).mean()
        opt_l.zero_grad(); loss.backward(); opt_l.step()
        steps_l += 1
    wall_l = time.time() - t0
    net_l.eval(); in_proj.eval(); head_l.eval()
    nll_l, byt_l, ntok_l = 0.0, 0, 0
    with torch.no_grad():
        for s in seqs_te:
            S = len(s)
            x = torch.from_numpy(np.stack([p["slots"] for p in s]))[0] if False else \
                torch.tensor(np.stack([p["slots"] for p in s]))
            h = in_proj(x[None]) + net_l.pos(torch.arange(S))[None]
            h = net_l.tr(h[0], mask=net_l.causal(S))
            for tt in range(S - 1):
                ctx = h[tt]
                cand = [(pos, t_) for pos, t_ in enumerate(s[tt + 1]["tokens"][:64]) if t_ in toy_idx]
                if not cand:
                    continue
                pos_e = net_l.tok_pos(torch.tensor([min(p, 255) for p, _ in cand]))
                lp = F.log_softmax(head_l(ctx[None] + pos_e), dim=-1)
                for k, (_, t_) in enumerate(cand):
                    nll_l += float(-lp[k, toy_idx[t_]])
                    byt_l += byte_len[t_]
                    ntok_l += 1
    bpb_l = (nll_l / math.log(2)) / byt_l if byt_l else None
    out = {
        "budget_s_per_arm": budget_s, "device": "cpu", "toy_vocab": 2048,
        "arm_T": {"wall_s": round(wall_t, 1), "steps": steps_t, "target_tokens": tgt_t,
                  "heldout_bpb_equiv": bpb_t, "heldout_nll_per_token": nll_t / max(ntok_t, 1),
                  "heldout_target_tokens": ntok_t, "heldout_target_bytes": byt_t},
        "arm_L": {"wall_s": round(wall_l, 1), "steps": steps_l, "target_tokens": tgt_l,
                  "heldout_bpb_equiv": bpb_l, "heldout_nll_per_token": nll_l / max(ntok_l, 1),
                  "heldout_target_tokens": ntok_l, "heldout_target_bytes": byt_l},
        "note": "L reuses precomputed Level-1 latents (encoder cost excluded, amortisation in LATENT-COMPRESS.md); "
                "L predicts next-paragraph tokens capped at first 64 tokens/para at eval; both arms ignore OOV targets.",
    }
    print("[toy] " + json.dumps(out), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--data-seed", type=int, default=7)
    ap.add_argument("--toy-seconds", type=float, default=0.0)
    ap.add_argument("--out", default="research/latent-compress-results.json")
    args = ap.parse_args()
    torch.set_num_threads(min(10, torch.get_num_threads()))
    print(f"device=cpu threads={torch.get_num_threads()} steps={args.steps} batch={args.batch}", flush=True)
    glob_t0 = time.time()
    coll = collect(args.steps, args.batch, args.seq_len, args.data_seed)
    probes = run_probes(coll)
    res = {
        "device": "cpu (CUDA_VISIBLE_DEVICES unset by caller; GPU busy per nvidia-smi at start)",
        "threads": torch.get_num_threads(),
        "backbone": "runs/cont_v1_init.pt in step_jepa_b2_arm config, step_jepa_weight=0",
        "head": "StepJepaHead fresh torch.manual_seed(20261211), K=2x64, encode=mean-pool->slots",
        "tokenizer": "tokenizer32k_special.json",
        "corpus": "data-pretrain-bound/train.bin",
        "corpus_tokens": coll["corpus_tokens"],
        "rows_seen": coll["total_rows"], "tokens_seen_slice": coll["total_rows"] * args.seq_len,
        "data_seed": args.data_seed, "missing_keys": coll["missing_keys"],
        "collect_seconds": round(coll["seconds"], 1),
        "level1": probes,
    }
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"[level1] wrote {args.out} total={time.time() - glob_t0:.0f}s", flush=True)
    if args.toy_seconds > 0:
        try:
            res["level2_toy"] = run_toy(coll, args.toy_seconds)
        except Exception as e:  # Level 1 result already saved; record, do not lose it
            res["level2_toy_error"] = f"{type(e).__name__}: {e}"
            print(f"[toy] FAILED {e}", flush=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
    print("LATENT_JSON " + json.dumps({
        "compression": probes["compression"], "gate": probes["gate"],
        "next_step_latent_linear": probes["next_step"]["latent128|linear"],
        "next_step_ctx256_linear": probes["next_step"]["ctx256_768|linear"],
        "recon_token_latent_mlp": probes["reconstruction_token"]["latent128|mlp"],
        "total_seconds": round(time.time() - glob_t0, 1),
        **({"level2_toy": res.get("level2_toy")} if args.toy_seconds > 0 else {}),
    }), flush=True)


yte_global = None

if __name__ == "__main__":
    main()

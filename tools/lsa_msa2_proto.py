#!/usr/bin/env python
"""LSA-MSA2 experiment #1: does a cluster tree descend to the needle block?

Implements section 5 of research/INFINITE-CONTEXT-LSA-MSA2.md on one real GQA
layer (L11) of runs/sft_posttrain_full_r2/ckpt.pt:

- capture. GQA.max_seq refuses windows longer than the trained 1,024
  (src/dormouse_train/model/gqa.py:146-151), so per-token q/k/v are captured
  offline by wrapping GQA._project (gqa.py:189-207) and streaming a
  262,144-token slice of data-pretrain-bound/train.bin in 1,024-token windows
  (the GQA-SHARP protocol, tools/gqa_sharp_proto.py). Read-only: the model is
  in eval and nothing is written back.
- stream and needle. Filler keys are the real captured K; one 64-token needle
  block sits at depth 0.5 and its keys are synthetic, aligned with the real
  end-position query (cosine 0.9) plus small per-token noise. 20 episodes per
  span, fresh needle per episode, spans 32k/64k/128k/256k.
- tree. Fanout-8 tree over 64-token blocks (Ward-style centroid/radius,
  detached), round-synchronous best-first branch and bound with the
  Cauchy-Schwarz bound, causal filter (a node is scorable only if max_end <= t)
  and the T1 rule (blocks end before the exact window).
- arms. E0 exact-window (GQA over the last 8,192 tokens, no index);
  E1 oracle tree (real K members, H_I=4 fixed orthonormal projections, no
  training); E2 distilled indexer (only W_q^I, W_k^I train, 500 steps, the
  section 3.1 KL + LSE objective on the real layer).
- experiment 2 addendum: per-head radii and three bound variants with per-level
  prune fractions, end-to-end output error against exact attention, and the same
  needle test at the design's 64-token selection cadence.
- gates (section 5, all at 256k): needle >=18/20, needle-block recall@32
  >=19/20, captured needle mass >=0.90, index scan <=10% of past tokens,
  VRAM (state+window+index workspace) <=2 GB, wall vs E0 <=1.5x, controls
  needle deleted <=1/20 and shuffled position <=2/20. Kill: wall >2x,
  recall <16/20, causality bit-identity failure.

Run from the repo root (GPU 1 verified free; capture and distillation use it,
the arm wall is measured on CPU 4 threads because no LSMQA kernel exists and
the wall gate needs one like-for-like device):

  CUDA_VISIBLE_DEVICES=1 DORMOUSE_KDA_FLA=0 .venv/bin/python tools/lsa_msa2_proto.py \
    --ckpt runs/sft_posttrain_full_r2/ckpt.pt --layer 11 \
    --stream data-pretrain-bound/train.bin --offset 200000000 \
    --spans 32768,65536,131072,262144 --needles 20 --block 64 \
    --index-heads 4 --fanout 8 --m 32 --window 8192 \
    --distill-steps 500 --out runs/lsa_msa2/exp1.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

BLOCK = 64  # KV block B
SUB = 16  # index sub-block (documented, not materialised in this proxy)


# --------------------------------------------------------------------------
# extraction
# --------------------------------------------------------------------------


def build_model(args):
    import torch

    from dormouse_train.config_load import load_config
    from dormouse_train.model.model import DormouseModel

    cfg = load_config(str(ROOT / args.config))
    model = DormouseModel(cfg.model)
    ckpt = torch.load(str(ROOT / args.ckpt), map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    if missing or unexpected:
        raise SystemExit(f"load mismatch missing={missing[:5]} unexpected={unexpected[:5]}")
    del ckpt
    model.eval()
    return cfg, model


def capture(args) -> dict:
    """Stream 262k tokens through L11 and record raw q/k/v (GQA-SHARP protocol)."""
    import torch

    cache = Path(args.cache)
    if cache.exists():
        pack = torch.load(cache, map_location="cpu", weights_only=True)
        out = {}
        for k in ("raw_k", "raw_v", "raw_q", "qpos", "win", "verify_maxdiff"):
            vv = pack[k]
            out[k] = vv.numpy() if hasattr(vv, "numpy") else vv
        out["source"] = f"cache {cache}"
        return out

    cfg, model = build_model(args)
    win = int(cfg.model.seq_len)
    total = args.tokens
    span_ends = [s - 1 for s in args.span_list] + [args.causality_t]
    span_ends += [s - 1 - (BLOCK - 1) for s in args.span_list]
    rng = np.random.default_rng(args.seed)
    extra = rng.choice(
        np.arange(args.window + BLOCK, total), size=args.extra_queries, replace=False
    )
    qpos = np.unique(np.concatenate([np.asarray(span_ends), extra])).astype(np.int64)
    qpos = qpos[(qpos >= 0) & (qpos < total)]
    qpos_set = {int(p): i for i, p in enumerate(qpos)}

    attn = model.blocks[args.layer].attn
    entry = {
        "raw_k": [],
        "raw_v": [],
        "raw_q": np.zeros((len(qpos), attn.n_heads, attn.head_dim), dtype=np.float16),
        "calls": 0,
        "verify_maxdiff": None,
    }
    orig = attn._project

    def wrapped(x, positions=None):
        q_rot, k_rot, v = orig(x, positions)
        entry["calls"] += 1
        b, s, _ = x.shape
        assert b == 1 and s == win, (b, s)
        q_raw = attn.q_proj(x).view(b, s, attn.n_heads, attn.head_dim)
        k_raw = attn.k_proj(x).view(b, s, attn.n_kv_heads, attn.head_dim)
        if entry["verify_maxdiff"] is None:
            cos, sin = attn._tables(x.dtype)
            cos, sin = cos[:s], sin[:s]

            def rot(t):
                t = t.transpose(1, 2)
                e, o = t[..., 0::2], t[..., 1::2]
                return torch.stack((e * cos - o * sin, e * sin + o * cos), dim=-1).flatten(-2)

            dq = float((rot(q_raw) - q_rot).abs().max())
            dk = float((rot(k_raw) - k_rot).abs().max())
            entry["verify_maxdiff"] = max(dq, dk)
        entry["raw_k"].append(k_raw[0].detach().to("cpu", torch.float16).numpy())
        entry["raw_v"].append(v[0].transpose(0, 1).detach().to("cpu", torch.float16).numpy())
        start = state["w"] * win
        for local in range(s):
            qi = qpos_set.get(start + local)
            if qi is not None:
                entry["raw_q"][qi] = q_raw[0, local].detach().to("cpu", torch.float16).numpy()
        return q_rot, k_rot, v

    attn._project = wrapped
    buf = np.memmap(str(ROOT / args.stream), dtype=np.uint16, mode="r")
    if args.offset + total > len(buf):
        raise SystemExit("stream runs past end of bin")
    seg = np.asarray(buf[args.offset : args.offset + total])
    if int(seg.max()) >= int(cfg.model.vocab):
        raise SystemExit(f"token id >= vocab: {int(seg.max())} >= {int(cfg.model.vocab)}")
    n_win = total // win
    state = {"w": 0}
    dev = torch.device(args.capture_device)
    if dev.type == "cuda":
        model = model.to(dev)
    t0 = time.time()
    with torch.no_grad():
        for w in range(n_win):
            state["w"] = w
            x = torch.from_numpy(seg[w * win : (w + 1) * win].astype(np.int64))[None].to(dev)
            model._hidden(x)
            if (w + 1) % 64 == 0 or w == 0:
                print(f"[capture] window {w + 1}/{n_win} {time.time() - t0:.1f}s", flush=True)
    attn._project = orig
    assert entry["calls"] == n_win
    assert entry["verify_maxdiff"] is not None and entry["verify_maxdiff"] < 1e-4
    out = {
        "raw_k": np.concatenate(entry["raw_k"], axis=0),
        "raw_v": np.concatenate(entry["raw_v"], axis=0),
        "raw_q": entry["raw_q"],
        "qpos": qpos,
        "win": win,
        "verify_maxdiff": entry["verify_maxdiff"],
        "source": f"captured {args.tokens} tok from {args.stream}@{args.offset} "
        f"in {win}-tok windows, device {args.capture_device}",
    }
    torch.save(
        {
            "raw_k": torch.as_tensor(out["raw_k"]),
            "raw_v": torch.as_tensor(out["raw_v"]),
            "raw_q": torch.as_tensor(out["raw_q"]),
            "qpos": torch.as_tensor(out["qpos"]),
            "win": win,
            "verify_maxdiff": out["verify_maxdiff"],
        },
        str(cache),
    )
    print(f"[capture] done {time.time() - t0:.1f}s -> {cache}", flush=True)
    return out


# --------------------------------------------------------------------------
# member space, projections, tree
# --------------------------------------------------------------------------


def member_keys(raw_k: np.ndarray) -> np.ndarray:
    """[T, nkv, d] -> [T, nkv*d]: one member vector per token (raw, rotary-free)."""
    t, nkv, d = raw_k.shape
    return raw_k.astype(np.float32).reshape(t, nkv * d)


def member_query(q: np.ndarray) -> np.ndarray:
    """[H, d] real query -> [nkv*d]: per KV head, the mean of its query heads."""
    h, d = q.shape
    nkv = 2
    g = h // nkv
    return q.astype(np.float32).reshape(nkv, g, d).mean(axis=1).reshape(nkv * d)


def fixed_projections(n_heads: int, c: int, d: int, seed: int) -> np.ndarray:
    """[H_I, c, d] fixed orthonormal projections: rows of the first c of each Q."""
    rng = np.random.default_rng(seed)
    out = np.empty((n_heads, c, d), dtype=np.float32)
    for h in range(n_heads):
        a = rng.standard_normal((d, d)).astype(np.float32)
        q, r = np.linalg.qr(a)
        q = q * np.sign(np.diag(r)).astype(np.float32)  # deterministic sign
        out[h] = q[:, :c].T  # rows orthonormal
    return out


def proj_keys(proj, x: np.ndarray, n_heads: int) -> np.ndarray:
    """proj: [H, c, d] (E1) or (Wq, Wk) (E2); x [..., d] -> [..., H, c]."""
    if isinstance(proj, tuple):
        y = x @ proj[1].T
        return y.reshape(*y.shape[:-1], n_heads, -1)
    return np.einsum("hcd,...d->...hc", proj, x)


def proj_query(proj, x: np.ndarray, n_heads: int) -> np.ndarray:
    if isinstance(proj, tuple):
        y = x @ proj[0].T
        return y.reshape(*y.shape[:-1], n_heads, -1)
    return np.einsum("hcd,...d->...hc", proj, x)


def block_leaf(proj, keys: np.ndarray, n_heads: int) -> tuple[np.ndarray, np.ndarray]:
    """[64, d] token members -> (leaf centroid [H, c], per-head max member radius [H])."""
    em = proj_keys(proj, keys, n_heads)
    mu = em.mean(axis=0)
    if len(em) > 1:
        r = np.max(np.linalg.norm(em - mu, axis=2), axis=0)
    else:
        r = np.zeros(n_heads, dtype=np.float32)
    return mu, r.astype(np.float32)


class Tree:
    """Flat arrays: MU [N,H,C], R [N,H] per-head radii, CH [N,f] (-1 padded).

    Arrays, not node objects: the descent then costs a handful of numpy ops per
    round instead of one Python call per node, so the wall measures the algorithm.
    """

    def __init__(self, mu, r, ch, start, end, leaf, par, count, level, root):
        self.MU = mu
        self.R = r
        self.RMAX = r.max(axis=1)
        self.R2: np.ndarray | None = None
        self.CH = ch
        self.START = start
        self.END = end
        self.LEAF = leaf
        self.PAR = par
        self.COUNT = count
        self.LEVEL = level
        self.root = root

    def head_scores(self, q: np.ndarray, ids: np.ndarray) -> np.ndarray:
        n = ids.size
        flat = self.MU[ids].reshape(n, q.shape[0], -1)
        return (flat * q).sum(axis=2)

    def bounds(self, q: np.ndarray, ids: np.ndarray, mode: str) -> np.ndarray:
        """Upper bounds on the node's best member score.

        perhead:  max_h ( q_h.mu_h + ||q_h|| * r_h )     r_h = token radius per head
        global:   max_h q_h.mu_h + ||q|| * max_h r_h      (section 2.3 formula)
        leafspace: same as perhead with r_h = max distance of descendant leaf centroids
                  (the selection only ranks leaf centroids, so leaf radius is 0)
        All are sound: max_h q_h.k_h <= max_h (q_h.mu_h + ||q_h|| ||k_h-mu_h||).
        """
        sc = self.head_scores(q, ids)
        qn = np.linalg.norm(q, axis=1)[None, :]
        if mode == "global":
            return sc.max(axis=1) + np.linalg.norm(q) * self.RMAX[ids]
        r = self.R[ids] if mode == "perhead" else self.R2[ids]
        return np.max(sc + qn * r, axis=1)

    def refresh(self, i: int) -> None:
        """Recompute centroid and per-head radii up the parent chain after a leaf change."""
        while self.PAR[i] >= 0:
            p = int(self.PAR[i])
            kids = self.CH[p]
            kids = kids[kids >= 0]
            tot = self.COUNT[kids].sum()
            mu = (self.COUNT[kids, None, None] * self.MU[kids]).sum(0) / tot
            dist = np.linalg.norm(self.MU[kids] - mu[None], axis=2)
            r = np.max(dist + self.R[kids], axis=0)
            self.MU[p] = mu
            self.R[p] = r
            self.RMAX[p] = r.max()
            if self.R2 is not None:
                self.R2[p] = np.max(dist + self.R2[kids], axis=0)
            i = p

    def recompute_leafspace(self) -> None:
        """Radii that bound descendant leaf centroids (selection space)."""
        r2 = np.zeros_like(self.R)
        for i in range(len(self.LEAF) - 1, -1, -1):
            if self.LEAF[i]:
                continue
            kids = self.CH[i]
            kids = kids[kids >= 0]
            dist = np.linalg.norm(self.MU[kids] - self.MU[i][None], axis=2)
            r2[i] = np.max(dist + r2[kids], axis=0)
        self.R2 = r2

    def leaf_scores(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ids = np.flatnonzero(self.LEAF)
        sc = self.head_scores(q, ids).max(axis=1)
        order = np.lexsort((ids, -sc))
        return ids[order], sc[order]


def build_tree(leaf_mu: np.ndarray, leaf_r: np.ndarray, starts: np.ndarray, f: int) -> Tree:
    """Fanout-f tree over ordered leaves (detached, deterministic).

    Groups are consecutive in stream order (locality is what a semantic tree over a
    stream wants); centroids are count-weighted means and radii the exact max member
    distance per index head. The doc's Ward overflow policy collapses to a nearly
    binary tree (measured 761 nodes for 384 leaves), so it is not used for the shape.
    """
    mus = [leaf_mu[i].copy() for i in range(len(leaf_mu))]
    rs = [np.asarray(leaf_r[i], dtype=np.float32) for i in range(len(leaf_mu))]
    starts_l = [int(s) for s in starts]
    ends = [s + BLOCK for s in starts_l]
    counts = [BLOCK] * len(leaf_mu)
    leaf = [True] * len(leaf_mu)
    par = [-1] * len(leaf_mu)
    levels = [0] * len(leaf_mu)
    ch: list[list[int]] = [[] for _ in range(len(leaf_mu))]
    cur = list(range(len(leaf_mu)))
    while len(cur) > 1:
        nxt = []
        for i in range(0, len(cur), f):
            group = cur[i : i + f]
            if len(group) == 1:
                nxt.append(group[0])
                continue
            idx = len(mus)
            tot = sum(counts[c] for c in group)
            mu = sum(counts[c] * mus[c] for c in group) / tot
            r = np.max([np.linalg.norm(mus[c] - mu) + rs[c] for c in group], axis=0).astype(
                np.float32
            )
            mus.append(mu)
            rs.append(r)
            counts.append(tot)
            starts_l.append(min(starts_l[c] for c in group))
            ends.append(max(ends[c] for c in group))
            leaf.append(False)
            par.append(-1)
            levels.append(max(levels[c] for c in group) + 1)
            ch.append(group)
            for c in group:
                par[c] = idx
            nxt.append(idx)
        cur = nxt
    n = len(mus)
    ch_arr = np.full((n, f), -1, dtype=np.int32)
    for i, c in enumerate(ch):
        ch_arr[i, : len(c)] = c
    tree = Tree(
        mu=np.stack(mus).astype(np.float32),
        r=np.stack(rs).astype(np.float32),
        ch=ch_arr,
        start=np.asarray(starts_l, dtype=np.int64),
        end=np.asarray(ends, dtype=np.int64),
        leaf=np.asarray(leaf),
        par=np.asarray(par, dtype=np.int64),
        count=np.asarray(counts, dtype=np.int64),
        level=np.asarray(levels, dtype=np.int64),
        root=cur[0],
    )
    tree.recompute_leafspace()
    return tree


def descend(
    tree: Tree, q: np.ndarray, t: int, eff_start: int, m: int, mode: str = "perhead"
) -> tuple[np.ndarray, int, np.ndarray]:
    """Exact top-m over T1 blocks by round-synchronous BnB (no false prune, I4).

    Each round scores the whole frontier in one batched op and drops nodes whose
    Cauchy-Schwarz bound is below the current m-th best leaf score. Expansion order
    does not affect the result, only the visit count. Returns selected leaf ids
    (best score first), node visits and expanded nodes per tree level.
    """
    n_levels = int(tree.LEVEL.max()) + 1
    expanded = np.zeros(n_levels, dtype=np.int64)
    frontier = np.asarray([tree.root], dtype=np.int64)
    fs = tree.head_scores(q, frontier).max(axis=1)
    fb = tree.bounds(q, frontier, mode)
    cand_s = np.empty(0, dtype=np.float32)
    cand_i = np.empty(0, dtype=np.int64)
    visits = 0
    while frontier.size:
        visits += frontier.size
        if cand_s.size >= m:
            thr = float(np.partition(cand_s, cand_s.size - m)[cand_s.size - m])
        else:
            thr = -math.inf
        keep = fb >= thr
        if not keep.any():
            break
        ids = frontier[keep]
        expanded += np.bincount(tree.LEVEL[ids], minlength=n_levels)
        lf = tree.LEAF[ids] & (tree.END[ids] <= eff_start) & (tree.END[ids] <= t)
        if lf.any():
            cand_s = np.concatenate([cand_s, fs[keep][lf]])
            cand_i = np.concatenate([cand_i, ids[lf]])
            if cand_s.size > 2 * m:
                kth = np.partition(cand_s, cand_s.size - m)[cand_s.size - m]
                k = cand_s >= kth
                cand_s, cand_i = cand_s[k], cand_i[k]
        inn = ~tree.LEAF[ids]
        child = tree.CH[ids[inn]].ravel() if inn.any() else np.empty(0, dtype=np.int32)
        child = child[child >= 0]
        child = child[tree.START[child] <= t]
        if child.size:
            fs = tree.head_scores(q, child).max(axis=1)
            frontier = child.astype(np.int64)
            fb = tree.bounds(q, frontier, mode)
        else:
            frontier = np.empty(0, dtype=np.int64)
    order = np.lexsort((cand_i, -cand_s))[:m]
    return cand_i[order], visits, expanded


# --------------------------------------------------------------------------
# needle episodes
# --------------------------------------------------------------------------


def needle_base(qm: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Unit vector at cosine 0.9 with qm: 0.9*qhat + sqrt(1-0.81)*n_perp."""
    qhat = qm / np.linalg.norm(qm)
    n = rng.standard_normal(qm.shape)
    n -= (n @ qhat) * qhat
    n /= np.linalg.norm(n)
    return 0.9 * qhat + math.sqrt(1.0 - 0.81) * n


def needle_tokens(
    base: np.ndarray, rng: np.random.Generator, noise: float, scale=1.0
) -> np.ndarray:
    """64 needle tokens: direction at cosine 0.9 with the query, norm = median key norm.

    The doc says "unit vector"; on L11 a unit needle ranks last among keys whose block
    means have norm ~75 (measured), which would make the test vacuous, so the norm is
    the stream's median block-mean key norm and the direction is unchanged.
    """
    eps = rng.standard_normal((BLOCK, base.size)) / math.sqrt(base.size)
    return scale * (base[None, :] + noise * eps)


def window_attention(q, k_win, v_win, dev):
    """Exact GQA over the window, the model's own SDPA path; returns [H, d]."""
    import torch
    import torch.nn.functional as F

    q4 = torch.from_numpy(q).to(dev)[None, :, None, :]
    k4 = torch.from_numpy(k_win).permute(1, 0, 2)[None].to(dev)
    v4 = torch.from_numpy(v_win).permute(1, 0, 2)[None].to(dev)
    o = F.scaled_dot_product_attention(q4, k4, v4, enable_gqa=True)
    return o[0, :, 0, :].cpu().numpy()


def _softmax_out(logits, v, needle_rows):
    import torch

    p = torch.softmax(logits * (64**-0.5), dim=0)
    out = torch.empty(12, 64)
    nc = torch.empty(12, 64)
    for j in range(2):
        out[j * 6 : (j + 1) * 6] = p[:, j * 6 : (j + 1) * 6].T @ v[:, j * 64 : (j + 1) * 64]
        if needle_rows is not None:
            nc[j * 6 : (j + 1) * 6] = (
                p[needle_rows, j * 6 : (j + 1) * 6].T @ v[needle_rows, j * 64 : (j + 1) * 64]
            )
    nm = float(p[needle_rows].sum(0).mean()) if needle_rows is not None else 0.0
    return nm, out.numpy(), nc.numpy(), p


def full_softmax(q, km, vv, ntok, b0) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Exact causal attention over all past tokens with the needle inserted.

    Returns (needle mass, output [12,64], needle contribution [12,64], full softmax p).
    """
    import torch

    kt = torch.from_numpy(km.copy())
    kt[b0 * BLOCK : (b0 + 1) * BLOCK] = torch.from_numpy(ntok.astype(np.float32))
    q2 = torch.from_numpy(q)
    t = kt.shape[0]
    logits = torch.empty(t, q2.shape[0])
    for j in range(2):
        logits[:, j * 6 : (j + 1) * 6] = kt[:, j * 64 : (j + 1) * 64] @ q2[j * 6 : (j + 1) * 6].T
    rows = torch.arange(b0 * BLOCK, (b0 + 1) * BLOCK)
    nm, out, nc, p = _softmax_out(logits, torch.from_numpy(vv), rows)
    return nm, out, nc, p.numpy()


def selected_softmax(
    q, km, vv, sel, eff_start, b0, ntok
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Same, restricted to the exact window plus the selected blocks (renormalised).

    The fourth return is the selected token index into the full stream, so the caller
    can read the captured mass M = sum of the full-softmax probability over the set
    (section 2.6), which grows with m; the needle mass is the needle's share inside
    the set and shrinks with m.
    """
    import torch

    idx = np.concatenate(
        [np.arange(eff_start, km.shape[0])] + [np.arange(b * BLOCK, (b + 1) * BLOCK) for b in sel]
    )
    kl = km[idx].copy()
    nb = np.isin(idx, np.arange(b0 * BLOCK, (b0 + 1) * BLOCK))
    if nb.any():
        kl[nb] = ntok[np.searchsorted(np.arange(b0 * BLOCK, (b0 + 1) * BLOCK), idx[nb])]
    q2 = torch.from_numpy(q)
    t = kl.shape[0]
    logits = torch.empty(t, q2.shape[0])
    kt = torch.from_numpy(kl)
    for j in range(2):
        logits[:, j * 6 : (j + 1) * 6] = kt[:, j * 64 : (j + 1) * 64] @ q2[j * 6 : (j + 1) * 6].T
    nrows = torch.from_numpy(np.flatnonzero(nb)) if nb.any() else None
    nm, out, nc, _ = _softmax_out(logits, torch.from_numpy(vv[idx]), nrows)
    return nm, out, nc, idx


def rel_out_err(o_sel: np.ndarray, o_full: np.ndarray) -> float:
    num = np.linalg.norm(o_sel - o_full, axis=1)
    den = np.linalg.norm(o_full, axis=1)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def run_span(span, cap, proj_sets, dev, args) -> dict:
    """All arms at one span; paired needles across arms (same rng per episode)."""
    t0 = time.time()
    T = span
    tq = T - 1
    t_stale = tq - (BLOCK - 1)
    eff_start = ((T - args.window) // BLOCK) * BLOCK
    n_dist = eff_start // BLOCK
    b0 = (T // 2) // BLOCK
    assert 0 <= b0 < n_dist, (b0, n_dist)
    km = cap["k_mem"][:T]
    q = cap["q_at"][tq]
    q_stale = cap["q_at"][t_stale]
    qm = member_query(q)
    kmean = km[:eff_start].reshape(n_dist, BLOCK, km.shape[1]).mean(1)
    nscale = float(np.median(np.linalg.norm(kmean, axis=1)))
    k_win = cap["raw_k"][eff_start:T]
    v_win = cap["raw_v"][eff_start:T]
    vv = cap["raw_v"][:T].astype(np.float32).reshape(T, -1)
    scale = 64**-0.5
    out = {"T": T, "n_dist_blocks": int(n_dist), "needle_block": int(b0), "arms": {}}
    full_cache: dict[int, tuple] = {}

    for arm in ("E0", "E1", "E2"):
        seed = args.seed + span * 10
        proj = proj_sets.get(arm)
        arm_out = {
            "needle_hits": 0,
            "needle_hits_cadence": 0,
            "mass_sum": 0.0,
            "mass_sel_sum": 0.0,
            "mass_sel_n": 0,
            "mass_cap_sum": 0.0,
            "rel_err_sum": 0.0,
            "needle_contrib_sum": 0.0,
            "pops": 0,
            "bnb_mismatch": 0,
            "wall_attn": 0.0,
            "wall_desc": 0.0,
            "wall_desc_cadence": 0.0,
            "wall_block": 0.0,
            "tree_build": 0.0,
            "controls": {"deleted": 0, "shuffled": 0},
        }
        if arm != "E0":
            q_idx = proj_query(proj, qm, args.index_heads)
            q_idx_stale = proj_query(proj, member_query(q_stale), args.index_heads)
            tb = time.time()
            leaf_mu = proj_keys(proj, kmean, args.index_heads)
            leaf_r = np.empty((n_dist, args.index_heads), dtype=np.float32)
            for b in range(n_dist):
                x = km[b * BLOCK : (b + 1) * BLOCK] - kmean[b]
                em = proj_keys(proj, x, args.index_heads)
                leaf_r[b] = np.max(np.linalg.norm(em, axis=2), axis=0)
            root = build_tree(leaf_mu, leaf_r, np.arange(n_dist) * BLOCK, args.fanout)
            arm_out["tree_build"] = time.time() - tb
            levels_total = np.bincount(root.LEVEL)
            expanded = {
                m_: np.zeros_like(levels_total) for m_ in ("perhead", "global", "leafspace")
            }
        # warmup
        window_attention(q, k_win, v_win, dev)
        if arm != "E0":
            descend(root, q_idx, tq, eff_start, args.m)
        for ep in range(args.needles):
            rng = np.random.default_rng([seed, ep])
            base = needle_base(qm, rng)
            ntok = needle_tokens(base, rng, args.needle_noise, nscale)
            if ep not in full_cache:
                full_cache[ep] = full_softmax(q, km, vv, ntok, b0)
            mass_full, o_full, _, p_full = full_cache[ep]
            if arm == "E0":
                ta = time.time()
                o_win = window_attention(q, k_win, v_win, dev)
                arm_out["wall_attn"] += time.time() - ta
                arm_out["rel_err_sum"] += rel_out_err(o_win, o_full)
                continue
            mu, r = block_leaf(proj, ntok, args.index_heads)
            old = (root.MU[b0].copy(), root.R[b0].copy())
            root.MU[b0], root.R[b0] = mu, r
            root.refresh(b0)
            ta = time.time()
            window_attention(q, k_win, v_win, dev)
            arm_out["wall_attn"] += time.time() - ta
            td = time.time()
            sel, pops, exp_h = descend(root, q_idx, tq, eff_start, args.m, "perhead")
            arm_out["wall_desc"] += time.time() - td
            _, _, exp_g = descend(root, q_idx, tq, eff_start, args.m, "global")
            _, _, exp_l = descend(root, q_idx, tq, eff_start, args.m, "leafspace")
            expanded["perhead"] += exp_h
            expanded["global"] += exp_g
            expanded["leafspace"] += exp_l
            td = time.time()
            sel_c, _, _ = descend(root, q_idx_stale, tq, eff_start, args.m, "perhead")
            arm_out["wall_desc_cadence"] += time.time() - td
            arm_out["pops"] += pops
            # I4: BnB == exhaustive top-m over the same scorable leaves (ties by id)
            ids, _ = root.leaf_scores(q_idx)
            ref = ids[root.END[ids] <= eff_start][: args.m]
            if not np.array_equal(np.sort(sel), np.sort(ref)):
                arm_out["bnb_mismatch"] += 1
            hit = bool(b0 in sel)
            arm_out["needle_hits"] += int(hit)
            arm_out["needle_hits_cadence"] += int(b0 in sel_c)
            tb = time.time()
            sb = cap["v_blocks_mean"][:n_dist][sel]
            bl = (q @ sb.T) * scale
            w = np.exp(bl - bl.max(axis=1, keepdims=True))
            w /= w.sum(axis=1, keepdims=True)
            w @ sb
            arm_out["wall_block"] += time.time() - tb
            mass_sel, o_sel, nc_sel, sel_idx = selected_softmax(q, km, vv, sel, eff_start, b0, ntok)
            arm_out["mass_sum"] += mass_full
            arm_out["mass_sel_sum"] += mass_sel
            arm_out["mass_cap_sum"] += float(p_full[sel_idx].sum(0).mean())
            if hit:
                arm_out["mass_sel_n"] += 1
            arm_out["rel_err_sum"] += rel_out_err(o_sel, o_full)
            arm_out["needle_contrib_sum"] += float(
                np.mean(
                    np.linalg.norm(nc_sel, axis=1)
                    / np.maximum(np.linalg.norm(o_full, axis=1), 1e-12)
                )
            )
            # control: needle deleted (real key stays)
            root.MU[b0], root.R[b0] = old
            root.refresh(b0)
            sel_d, _, _ = descend(root, q_idx, tq, eff_start, args.m)
            arm_out["controls"]["deleted"] += int(b0 in sel_d)
            # control: shuffled position (query taken from another position)
            rng2 = np.random.default_rng([seed, ep, 7])
            qpos_pool = cap["qpos"][cap["qpos"] >= args.window + BLOCK]
            qo = cap["q_at"][int(qpos_pool[rng2.integers(len(qpos_pool))])]
            qo_idx = proj_query(proj, member_query(qo), args.index_heads)
            sel_s, _, _ = descend(root, qo_idx, tq, eff_start, args.m)
            arm_out["controls"]["shuffled"] += int(b0 in sel_s)
            root.MU[b0], root.R[b0] = old
            root.refresh(b0)
        if arm != "E0":
            for m_ in ("perhead", "global", "leafspace"):
                tot = levels_total * args.needles
                frac = 1.0 - expanded[m_] / np.maximum(tot, 1)
                arm_out[f"prune_frac_{m_}"] = float(1.0 - expanded[m_].sum() / tot.sum())
                arm_out[f"prune_by_level_{m_}"] = [float(x) for x in frac]
                arm_out[f"expanded_{m_}"] = int(expanded[m_].sum())
                arm_out[f"nodes_{m_}"] = int(tot.sum())
        out["arms"][arm] = arm_out
    e0 = out["arms"]["E0"]["wall_attn"]
    n_ep = args.needles
    for arm in ("E0", "E1", "E2"):
        a = out["arms"][arm]
        attn_mean = a["wall_attn"] / n_ep
        inc = a["wall_desc"] + a["wall_block"]
        # one selection serves 64 tokens (section 2.3, 4.2)
        a["wall_ratio_vs_E0"] = (e0 + inc) / e0
        a["wall_ratio_cadence"] = (64 * attn_mean + inc / n_ep) / (64 * attn_mean)
        a["wall_ratio_incl_build"] = (e0 + inc + a["tree_build"]) / e0
        a["scan_frac_doc"] = (
            (
                args.window
                + args.m * BLOCK
                + BLOCK * args.fanout * math.ceil(math.log(n_dist) / math.log(args.fanout))
            )
            / T
            if arm != "E0"
            else args.window / T
        )
        a["scan_frac_measured"] = (
            (
                args.window
                + args.m * BLOCK
                + (a["pops"] / n_ep)
                * (args.index_heads * args.index_dim)
                / (q.shape[0] * q.shape[1])
            )
            / T
            if arm != "E0"
            else args.window / T
        )
        a["recall"] = a["needle_hits"] / n_ep
        a["recall_cadence"] = a["needle_hits_cadence"] / n_ep
        a["mass_mean"] = a["mass_sum"] / n_ep
        a["mass_sel_renorm"] = a["mass_sel_sum"] / max(a["mass_sel_n"], 1)
        a["mass_captured"] = a["mass_cap_sum"] / n_ep if arm != "E0" else 0.0
        a["rel_err"] = a["rel_err_sum"] / n_ep
        a["needle_contrib_frac"] = a["needle_contrib_sum"] / max(a["mass_sel_n"], 1)
        a["controls_frac"] = (
            {k: v / n_ep for k, v in a["controls"].items()} if arm != "E0" else None
        )
    out["wall_s"] = time.time() - t0
    return out


# --------------------------------------------------------------------------
# experiment 3: alternative searches (beam, whitened space, beam + re-rank)
# --------------------------------------------------------------------------


def whiten_estimate(keys: np.ndarray, shrink: float) -> np.ndarray:
    """[N, D] index keys -> W = Sigma^{-1/2} [D, D], empirical cov + shrinkage.

    Sigma_hat = (1-lam) * empirical covariance + lam * (tr/d) * I, lam = shrink.
    """
    x = keys.astype(np.float64)
    x = x - x.mean(0)
    cov = x.T @ x / max(len(x) - 1, 1)
    d = cov.shape[0]
    cov = (1 - shrink) * cov + shrink * (np.trace(cov) / d) * np.eye(d)
    w, v = np.linalg.eigh(cov)
    w = np.maximum(w, 1e-8 * float(w.max()))
    return (v / np.sqrt(w)) @ v.T


def beam_descend(tree: Tree, q: np.ndarray, t: int, eff_start: int, m: int, b: int):
    """Heuristic beam: frontier capped at b internal nodes by centroid score.

    Returns (top-m leaf ids, node visits, surviving frontier ids).
    """
    root = tree.root
    ids = np.asarray([root])
    sc = tree.head_scores(q, ids).max(axis=1)
    frontier = list(zip(sc.tolist(), ids.tolist(), strict=True))
    leaves: list[tuple[float, int]] = []
    visits = 0
    while frontier:
        frontier.sort(key=lambda x: -x[0])
        if len(leaves) >= m:
            best = sorted((s for s, _ in leaves), reverse=True)[m - 1]
            if frontier[0][0] < best:
                break
        s, i = frontier.pop(0)
        visits += 1
        if tree.LEAF[i]:
            if tree.END[i] <= eff_start and tree.END[i] <= t:
                leaves.append((s, i))
            continue
        kids = tree.CH[i]
        kids = kids[kids >= 0]
        kids = kids[tree.START[kids] <= t]
        if kids.size:
            ks = tree.head_scores(q, kids).max(axis=1)
            frontier.extend(zip(ks.tolist(), kids.tolist(), strict=True))
            frontier = frontier[:b]
    leaves.sort(key=lambda x: (-x[0], x[1]))
    sel = np.asarray([i for _, i in leaves[:m]], dtype=np.int64)
    surv = np.asarray([i for _, i in frontier], dtype=np.int64)
    return sel, visits, surv


def leaves_under(tree: Tree, ids: np.ndarray) -> np.ndarray:
    out: list[int] = []
    stack = [int(i) for i in ids]
    while stack:
        i = stack.pop()
        if tree.LEAF[i]:
            out.append(i)
        else:
            stack.extend(int(c) for c in tree.CH[i] if c >= 0)
    return np.asarray(out, dtype=np.int64)


def rerank(tree: Tree, q: np.ndarray, eff_start: int, cand: np.ndarray, m: int) -> np.ndarray:
    cand = cand[(tree.END[cand] <= eff_start) & tree.LEAF[cand]]
    if not cand.size:
        return np.empty(0, dtype=np.int64)
    sc = tree.head_scores(q, cand).max(axis=1)
    order = np.lexsort((cand, -sc))
    return cand[order][:m]


def run_variants(span, cap, proj, args, dev) -> dict:
    """V1 beam (b=2,4,8, fanout 4), V2 whitened exact descent, V3 beam4 + re-rank."""
    t0 = time.time()
    T = span
    tq = T - 1
    eff_start = ((T - args.window) // BLOCK) * BLOCK
    n_dist = eff_start // BLOCK
    b0 = (T // 2) // BLOCK
    km = cap["k_mem"][:T]
    q = cap["q_at"][tq]
    qm = member_query(q)
    kmean = km[:eff_start].reshape(n_dist, BLOCK, km.shape[1]).mean(1)
    nscale = float(np.median(np.linalg.norm(kmean, axis=1)))
    vv = cap["raw_v"][:T].astype(np.float32).reshape(T, -1)
    q_idx = proj_query(proj, qm, args.index_heads)

    # fanout-4 tree on the E1 index keys (V1, V3)
    mu4 = proj_keys(proj, kmean, args.index_heads)
    r4 = np.empty((n_dist, args.index_heads), dtype=np.float32)
    for b in range(n_dist):
        x = km[b * BLOCK : (b + 1) * BLOCK] - kmean[b]
        em = proj_keys(proj, x, args.index_heads)
        r4[b] = np.max(np.linalg.norm(em, axis=2), axis=0)
    tree4 = build_tree(mu4, r4, np.arange(n_dist) * BLOCK, 4)
    n4 = len(tree4.LEAF)

    # whitened tree (V2): one 256-dim head, empirical cov of the leaf index keys
    flat = mu4.reshape(n_dist, -1)
    wmat = whiten_estimate(flat, args.whiten_shrink)
    wmean = flat @ wmat
    wr = np.empty((n_dist, 1), dtype=np.float32)
    for b in range(n_dist):
        x = km[b * BLOCK : (b + 1) * BLOCK] - kmean[b]
        em = proj_keys(proj, x, args.index_heads).reshape(BLOCK, -1)
        wr[b, 0] = float(np.max(np.linalg.norm(em @ wmat - wmean[b], axis=1)))
    treew = build_tree(wmean[:, None, :], wr, np.arange(n_dist) * BLOCK, args.fanout)
    nw = len(treew.LEAF)
    qw = (q_idx.reshape(-1) @ wmat)[None, :]

    variants = {f"V1_b{b}": {"tree": "4", "b": b} for b in (2, 4, 8)}
    variants["V2_whitened"] = {"tree": "w", "b": None}
    variants["V3_beam4_rerank"] = {"tree": "4", "b": 4}
    res = {
        name: {
            "hits": 0,
            "mass_sum": 0.0,
            "mass_n": 0,
            "rel_sum": 0.0,
            "visits": 0,
            "wall": 0.0,
            "controls": {"deleted": 0, "shuffled": 0},
        }
        for name in variants
    }
    attn_t = 0.0
    for ep in range(args.needles):
        rng = np.random.default_rng([args.seed + span * 10, ep])
        base = needle_base(qm, rng)
        ntok = needle_tokens(base, rng, args.needle_noise, nscale)
        _, o_full, _, _ = full_softmax(q, km, vv, ntok, b0)
        for name, spec in variants.items():
            if spec["tree"] == "4":
                tree, query = tree4, q_idx
            else:
                tree, query = treew, qw
            mu, r = block_leaf(proj, ntok, args.index_heads)
            if spec["tree"] == "w":
                muw = mu.reshape(-1) @ wmat
                em = proj_keys(proj, ntok, args.index_heads).reshape(BLOCK, -1) @ wmat
                rw = np.max(np.linalg.norm(em - muw[None], axis=1))
                old = (tree.MU[b0].copy(), tree.R[b0].copy())
                tree.MU[b0], tree.R[b0] = muw[None, :], np.asarray([rw], dtype=np.float32)
            else:
                old = (tree.MU[b0].copy(), tree.R[b0].copy())
                tree.MU[b0], tree.R[b0] = mu, r
            tree.refresh(b0)
            ta = time.time()
            window_attention(q, cap["raw_k"][eff_start:T], cap["raw_v"][eff_start:T], dev)
            attn_t += time.time() - ta
            t1 = time.time()
            if spec["b"] is None:
                sel, visits, _ = descend(tree, query, tq, eff_start, args.m, "perhead")
            else:
                pool_m = 4 * args.m if name == "V3_beam4_rerank" else args.m
                sel, visits, surv = beam_descend(tree, query, tq, eff_start, pool_m, spec["b"])
                if name == "V3_beam4_rerank":
                    cand = np.union1d(leaves_under(tree, surv), sel)
                    sel = rerank(tree, query, eff_start, cand, args.m)
                    res[name]["pool"] = res[name].get("pool", 0) + int(cand.size)
            res[name]["wall"] += time.time() - t1
            res[name]["visits"] += visits
            hit = bool(b0 in sel)
            res[name]["hits"] += int(hit)
            mass_sel, o_sel, _, _ = selected_softmax(q, km, vv, sel, eff_start, b0, ntok)
            res[name]["mass_sum"] += mass_sel
            res[name]["rel_sum"] += rel_out_err(o_sel, o_full)
            res[name]["mass_n"] += 1
            # controls for every variant (cheap); the best one is highlighted
            if True:
                tree.MU[b0], tree.R[b0] = old
                tree.refresh(b0)
                sel_d, _, _ = beam_descend(tree, query, tq, eff_start, args.m, spec["b"])
                res[name]["controls"]["deleted"] += int(b0 in sel_d)
                qo = cap["q_at"][int(cap["qpos"][cap["qpos"] >= args.window + BLOCK][ep % 200])]
                sel_s, _, _ = beam_descend(
                    tree,
                    proj_query(proj, member_query(qo), args.index_heads),
                    tq,
                    eff_start,
                    args.m,
                    spec["b"],
                )
                res[name]["controls"]["shuffled"] += int(b0 in sel_s)
            tree.MU[b0], tree.R[b0] = old
            tree.refresh(b0)
    attn_mean = attn_t / (args.needles * len(variants))
    out = {
        "span": T,
        "n_dist_blocks": int(n_dist),
        "whiten_shrink": args.whiten_shrink,
        "indexer": "E1 fixed orthonormal projections (E2 Wq/Wk are not persisted)",
        "variants": {},
        "wall_s": time.time() - t0,
    }
    for name, r in res.items():
        ntot = n4 if variants[name]["tree"] == "4" else nw
        wall = r["wall"] / args.needles
        out["variants"][name] = {
            "fanout": 4 if variants[name]["tree"] == "4" else args.fanout,
            "beam": variants[name]["b"],
            "visited_frac": r["visits"] / (args.needles * ntot),
            "recall": r["hits"] / args.needles,
            "mass_sel": r["mass_sum"] / max(r["mass_n"], 1),
            "rel_err": r["rel_sum"] / max(r["mass_n"], 1),
            "wall_per_query": wall,
            "cadence_wall": (64 * attn_mean + wall) / (64 * attn_mean),
            "controls_frac": ({k: v / args.needles for k, v in r["controls"].items()}),
        }
    best = None
    for name, r in out["variants"].items():
        ctl = r["controls_frac"] or {"deleted": 1.0, "shuffled": 1.0}
        ok = (
            r["visited_frac"] <= 0.50
            and r["recall"] >= 0.90
            and r["mass_sel"] >= 0.90
            and r["rel_err"] <= 0.05
            and ctl["deleted"] <= 0.05
            and ctl["shuffled"] <= 0.10
        )
        r["gates_pass"] = bool(ok)
        if ok and (best is None or r["visited_frac"] < out["variants"][best]["visited_frac"]):
            best = name
    out["best"] = best
    out["verdict"] = (
        "PROCEED (design update: " + best + ")"
        if best
        else "CLOSE (no variant reaches visited<=50% with recall>=18/20, mass>=0.90, relerr<=5%)"
    )
    return out


# --------------------------------------------------------------------------
# D-LSA distillation (E2), section 3.1 objective: KL over the selected union
# plus the LSE constraint; only W_q^I and W_k^I train.
# --------------------------------------------------------------------------


def distill(args, km, qh_pool, qm_pool, pool_pos, dev) -> dict:
    import torch

    torch.manual_seed(args.seed)
    Ttr = args.distill_tokens
    K = torch.from_numpy(km[:Ttr]).to(dev)
    Qh = torch.from_numpy(qh_pool).to(dev)  # [P, 12, 64] full queries (teacher)
    Q = torch.from_numpy(qm_pool).to(dev)  # [P, DM] member queries (student)
    hi, ci, dm = args.index_heads, args.index_dim, K.shape[1]
    Wq = torch.nn.Parameter(torch.randn(hi * ci, dm, device=dev) / math.sqrt(dm))
    Wk = torch.nn.Parameter(torch.randn(hi * ci, dm, device=dev) / math.sqrt(dm))
    opt = torch.optim.Adam([Wq, Wk], lr=args.distill_lr)
    rng = np.random.default_rng(args.seed + 1)
    losses: list[float] = []
    t0 = time.time()
    for step in range(args.distill_steps):
        picks = rng.choice(len(pool_pos), size=args.distill_batch, replace=False)
        loss = 0.0
        for pi in picks:
            t = int(pool_pos[pi])
            nb = (t + 1) // BLOCK
            qt = Q[pi]
            qth = Qh[pi]
            Kp = K[: t + 1]
            logits = torch.empty(t + 1, 12, device=dev)
            for j in range(2):
                logits[:, j * 6 : (j + 1) * 6] = (
                    Kp[:, j * 64 : (j + 1) * 64] @ qth[j * 6 : (j + 1) * 6].T
                )
            p = torch.softmax(logits * (64**-0.5), dim=0)[: nb * BLOCK]
            pg = p.view(nb, BLOCK, 12).sum(1)  # [nb, 12]
            P = torch.stack([pg[:, 3 * g : 3 * g + 3].sum(1) for g in range(hi)], 1)  # [nb, 4]
            P = P / P.sum(0, keepdim=True)
            qi = (qt @ Wq.T).view(hi, ci)
            ki = (Kp @ Wk.T).view(t + 1, hi, ci)
            s = torch.einsum("hc,thc->th", qi, ki)
            sb = s[: nb * BLOCK].view(nb, BLOCK, hi).max(1).values
            for g in range(hi):
                kk = min(64, nb)
                S = torch.unique(
                    torch.cat([torch.topk(P[:, g], kk).indices, torch.topk(sb[:, g], kk).indices])
                )
                praw = P[S, g]
                ps = praw / praw.sum()
                logqs = torch.log_softmax(sb[S, g], 0)
                loss = loss + (ps * (torch.log(ps.clamp_min(1e-30)) - logqs)).sum()
                loss = (
                    loss
                    + args.lambda_lse * (torch.logsumexp(sb[S, g], 0) - torch.log(praw.sum())) ** 2
                )
        loss = loss / len(picks)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 100 == 0:
            print(
                f"[distill] step {step + 1}/{args.distill_steps} loss={losses[-1]:.4f}", flush=True
            )
    return {
        "Wq": Wq.detach().cpu().numpy(),
        "Wk": Wk.detach().cpu().numpy(),
        "loss_first": float(np.mean(losses[:20])),
        "loss_last": float(np.mean(losses[-20:])),
        "wall_s": time.time() - t0,
        "tokens": Ttr,
        "steps": args.distill_steps,
    }


# --------------------------------------------------------------------------
# causality (I2): flip every token after t, selection and output bit-identical
# --------------------------------------------------------------------------


def causality_check(args, cap, proj, dev, mode="exact", fanout=None) -> dict:
    T = 2 * args.causality_t
    t = args.causality_t
    eff_start = ((t + 1 - args.window) // BLOCK) * BLOCK
    km = cap["k_mem"][:T].copy()
    vv = cap["raw_v"][:T].astype(np.float32).reshape(T, -1)
    q = cap["q_at"][t]
    q_idx = proj_query(proj, member_query(q), args.index_heads)

    def tree_for(keys):
        means = keys.reshape(T // BLOCK, BLOCK, keys.shape[1]).mean(1)
        mu = proj_keys(proj, means, args.index_heads)
        rs = np.empty((len(means), args.index_heads), dtype=np.float32)
        for b in range(len(means)):
            x = keys[b * BLOCK : (b + 1) * BLOCK] - means[b]
            em = proj_keys(proj, x, args.index_heads)
            rs[b] = np.max(np.linalg.norm(em, axis=2), axis=0)
        return build_tree(mu, rs, np.arange(len(means)) * BLOCK, fanout or args.fanout)

    def union_out(keys, v, sel):
        toks = [np.arange(eff_start, t + 1)]
        for b in sel:
            toks.append(np.arange(b * BLOCK, (b + 1) * BLOCK))
        idx = np.concatenate(toks)
        kl = keys[idx]
        logits = np.empty((len(idx), 12), dtype=np.float32)
        for j in range(2):
            logits[:, j * 6 : (j + 1) * 6] = kl[:, j * 64 : (j + 1) * 64] @ q[j * 6 : (j + 1) * 6].T
        logits *= 64**-0.5
        p = np.exp(logits - logits.max(0, keepdims=True))
        p /= p.sum(0, keepdims=True)
        out = np.empty((12, 64), dtype=np.float32)
        for j in range(2):
            out[j * 6 : (j + 1) * 6] = p[:, j * 6 : (j + 1) * 6].T @ v[idx, j * 64 : (j + 1) * 64]
        return p, out

    def run_desc(tree, query):
        if mode == "beam":
            sel, _, _ = beam_descend(tree, query, t, eff_start, args.m, 4)
            return sel
        sel, _, _ = descend(tree, query, t, eff_start, args.m)
        return sel

    root1 = tree_for(km)
    sel1 = run_desc(root1, q_idx)
    p1, o1 = union_out(km, vv, sel1)
    rng = np.random.default_rng(args.seed + 99)
    km2 = km.copy()
    vv2 = vv.copy()
    km2[t + 1 :] = rng.standard_normal(km2[t + 1 :].shape).astype(np.float32) * 0.5
    vv2[t + 1 :] = rng.standard_normal(vv2[t + 1 :].shape).astype(np.float32) * 0.5
    root2 = tree_for(km2)
    sel2 = run_desc(root2, q_idx)
    p2, o2 = union_out(km2, vv2, sel2)
    return {
        "T": T,
        "t": t,
        "selected_equal": bool(np.array_equal(sel1, sel2)),
        "probabilities_equal": bool(np.array_equal(p1, p2)),
        "output_equal": bool(np.array_equal(o1, o2)),
        "n_selected": len(sel1),
        "pass": bool(
            np.array_equal(sel1, sel2) and np.array_equal(p1, p2) and np.array_equal(o1, o2)
        ),
    }


# --------------------------------------------------------------------------
# VRAM resident set (state + window + index workspace), 256k
# --------------------------------------------------------------------------


def vram_check(cap, args, dev) -> dict:
    T = max(args.span_list)
    eff_start = ((T - args.window) // BLOCK) * BLOCK
    n_dist = eff_start // BLOCK
    hi, ci = args.index_heads, args.index_dim
    resident = {
        "window_kv_fp32": args.window * 2 * 64 * 4 * 2,
        "index_leaf_keys_fp32": n_dist * hi * ci * 4,
        "tree_nodes": int(n_dist * (1 + 1 / (args.fanout - 1))) * (hi * ci * 4 + 17),
        "selected_vectors": args.m * 64 * 4,
        "workspace": 8 * hi * ci * 4 + args.window * 12 * 4 * 2,
    }
    out = {
        "resident_bytes": resident,
        "resident_gib": sum(resident.values()) / 2**30,
        "device": "cpu",
    }
    if dev.type == "cuda":
        import torch

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        base = torch.cuda.memory_allocated(dev)
        keep = []
        keep.append(torch.zeros(args.window, 2, 64, device=dev))
        keep.append(torch.zeros(args.window, 2, 64, device=dev))
        keep.append(torch.zeros(n_dist, hi, ci, device=dev))
        keep.append(torch.zeros(int(n_dist * 1.15), hi * ci + 5, device=dev))
        keep.append(torch.zeros(args.m, 64, device=dev))
        keep.append(torch.zeros(args.window, 12, device=dev))
        torch.cuda.synchronize(dev)
        peak = torch.cuda.max_memory_allocated(dev) - base
        out.update(
            {
                "device": "cuda",
                "peak_gib": peak / 2**30,
                "gpu": torch.cuda.get_device_name(dev),
            }
        )
        del keep
        torch.cuda.empty_cache()
    else:
        out["peak_gib"] = out["resident_gib"]
    out["gate_pass"] = out["peak_gib"] <= 2.0
    return out


# --------------------------------------------------------------------------
# SGF field experiment (research/SGF-LONGCTX-SPEC.md section 5; proto only)
#
# DESIGN pins where the paper is undisclosed (labelled in every artifact):
# - merge pair cost = pre-RoPE key distance only (no read-protection, topic,
#   heavy-last or stale-replace terms); per bridge batch of 64, the excess
#   wells are removed by merging disjoint lowest-distance pairs taken greedily
#   from the 16384 smallest candidate pairs (total order cost, lo, hi), not by
#   recomputing the global argmin after every single merge.
# - mass bias = log(1+M) added to the scaled logit of a well (no bias on exact
#   window/oracle tokens).
# - no anchor tier, no sink filter, no frame rotation: the exp1-4 replay space
#   is raw pre-RoPE q/k with no RoPE applied (kappa = raw_k), so representative
#   positions p are tracked and checked for mass conservation but are not
#   presented to the attention. Bridge = 64-token absorb batches.
# - provenance: each well carries prov = number of its member tokens that came
#   from the 64-token needle block positions; merges sum prov and mass.
# --------------------------------------------------------------------------


def sgf_gpu_poll(args) -> dict:
    """One nvidia-smi sample before capture; >2 GiB used => fall back to CPU."""
    import subprocess

    poll = {"samples": [], "capture_device_requested": args.capture_device}
    if not args.capture_device.startswith("cuda"):
        poll["note"] = "capture device is CPU by request; GPU not polled"
        return poll
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        poll["samples"] = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
        used_mib = int(poll["samples"][0].split(",")[1]) if poll["samples"] else 999999
    except Exception as exc:  # poll failure must not crash capture
        poll["error"] = repr(exc)
        used_mib = 999999
    poll["gpu0_used_mib_at_poll"] = used_mib
    poll["foreign_lt_2gib"] = used_mib < 2048
    if not poll["foreign_lt_2gib"]:
        poll["note"] = "GPU0 foreign use >=2 GiB at poll; capture falls back to CPU"
        args.capture_device = "cpu"
    return poll


def sgf_new_state() -> list[dict]:
    def head():
        return {
            "k": np.empty((0, 64), dtype=np.float32),
            "v": np.empty((0, 64), dtype=np.float32),
            "m": np.empty(0, dtype=np.float32),
            "p": np.empty(0, dtype=np.float32),
            "prov": np.empty(0, dtype=np.float32),
        }

    return [head(), head()]


def sgf_copy_state(state: list[dict]) -> list[dict]:
    return [{kk: vv.copy() for kk, vv in h.items()} for h in state]


def sgf_merge_down(h: dict, excess: int, heavy_lambda: float = 0.0) -> None:
    """Merge `excess` disjoint lowest-cost pairs (DESIGN pin, see above).

    heavy_lambda=0 is the exp_sgf cost (squared key distance only), bit-identical.
    heavy_lambda>0 (real-segments variant, lambda pinned 1.0) adds ONE protective
    term: cost = dist/mean(||k||^2) + lambda*max(m_i,m_j)/mean(m) (normalised:
    distance by mean squared key norm, mass by mean well mass), so merging a
    heavy well last is penalised scale-free.
    """
    n = len(h["k"])
    if excess <= 0 or n < 2:
        return
    k = h["k"]
    norms = np.einsum("ij,ij->i", k, k)
    dist = norms[:, None] + norms[None, :] - 2.0 * (k @ k.T)
    np.fill_diagonal(dist, np.inf)
    if heavy_lambda > 0.0:
        dscale = float(np.mean(norms)) or 1.0
        mscale = float(np.mean(h["m"])) or 1.0
        heavy = np.maximum(h["m"][:, None], h["m"][None, :]) / mscale
        cmat = dist / dscale + heavy_lambda * heavy
        np.fill_diagonal(cmat, np.inf)
    else:
        cmat = dist
    flat = cmat.ravel()
    cand_n = min(flat.size, max(16384, excess * 256))
    cand = np.argpartition(flat, cand_n - 1)[:cand_n]
    ci, cj = cand // n, cand % n
    lo = np.minimum(ci, cj)
    hi = np.maximum(ci, cj)
    vals = flat[cand]
    order = np.lexsort((hi, lo, vals))
    used = np.zeros(n, dtype=bool)
    pairs: list[tuple[int, int]] = []
    for a, b in zip(lo[order].tolist(), hi[order].tolist(), strict=True):
        if a == b or used[a] or used[b]:
            continue
        used[a] = used[b] = True
        pairs.append((a, b))
        if len(pairs) >= excess:
            break
    if len(pairs) < excess:  # fallback: full upper-triangle order
        iu = np.triu_indices(n, 1)
        v2 = cmat[iu]
        order2 = np.lexsort((iu[1], iu[0], v2))
        lo2 = iu[0][order2].tolist()
        hi2 = iu[1][order2].tolist()
        for a, b in zip(lo2, hi2, strict=True):
            if used[a] or used[b]:
                continue
            used[a] = used[b] = True
            pairs.append((a, b))
            if len(pairs) >= excess:
                break
    pa = np.fromiter((a for a, _ in pairs), dtype=np.int64, count=len(pairs))
    pb = np.fromiter((b for _, b in pairs), dtype=np.int64, count=len(pairs))
    ma = h["m"][pa][:, None]
    mb = h["m"][pb][:, None]
    tot = ma + mb
    h["k"][pa] = (ma * h["k"][pa] + mb * h["k"][pb]) / tot
    h["v"][pa] = (ma * h["v"][pa] + mb * h["v"][pb]) / tot
    h["p"][pa] = ((ma[:, 0] * h["p"][pa] + mb[:, 0] * h["p"][pb]) / tot[:, 0]).astype(np.float32)
    h["prov"][pa] += h["prov"][pb]
    h["m"][pa] = tot[:, 0]
    keep = np.ones(n, dtype=bool)
    keep[pb] = False
    for kk in h:
        h[kk] = h[kk][keep]


def sgf_absorb(
    state, kb_mem, vb_mem, positions, prov, budget: int, heavy_lambda: float = 0.0
) -> None:
    for j in range(2):
        h = state[j]
        sl = slice(j * 64, (j + 1) * 64)
        h["k"] = np.concatenate([h["k"], kb_mem[:, sl].astype(np.float32, copy=False)])
        h["v"] = np.concatenate([h["v"], vb_mem[:, sl].astype(np.float32, copy=False)])
        bsz = len(positions)
        h["m"] = np.concatenate([h["m"], np.ones(bsz, dtype=np.float32)])
        h["p"] = np.concatenate([h["p"], positions.astype(np.float32)])
        h["prov"] = np.concatenate([h["prov"], prov.astype(np.float32)])
        sgf_merge_down(h, len(h["k"]) - budget, heavy_lambda)


def sgf_build_range(
    km, vv, state, start, end, budget, needle_tok=None, needle_start=None, heavy_lambda: float = 0.0
):
    """Absorb tokens [start, end) in bridge batches of 64; returns build seconds."""
    t0 = time.time()
    pos = int(start)
    while pos < end:
        bsz = min(BLOCK, end - pos)
        kb = km[pos : pos + bsz]
        prov = np.zeros(bsz, dtype=np.float32)
        if needle_start is not None and pos == int(needle_start) and bsz == BLOCK:
            prov[:] = 1.0
            if needle_tok is not None:
                kb = needle_tok
        positions = np.arange(pos, pos + bsz)
        sgf_absorb(state, kb, vv[pos : pos + bsz], positions, prov, budget, heavy_lambda)
        pos += bsz
    return time.time() - t0


def sgf_read(q, k_win, v_win, win_pos, state=None, oracle_k=None, oracle_v=None, interval=None):
    """Exact attention over window tokens + well centroids (+ optional oracle KV).

    k_win/v_win: [W, 2, 64] raw; state: per-KV-head wells; oracle_*: [64, 128]
    member-space exact needle KV. Returns output [12,64] and needle shares:
    containing = prob mass on entries with prov>0 (wells) / oracle / window
    needle tokens; frac = prob weighted by prov/mass (1.0 for exact tokens).
    """
    import torch

    scale = 64**-0.5
    qt = torch.from_numpy(np.asarray(q, dtype=np.float32))
    wpos = np.asarray(win_pos)
    win_needle = np.zeros(len(wpos), dtype=bool)
    if interval is not None:
        win_needle = (wpos >= interval[0]) & (wpos < interval[1])
    out = np.empty((12, 64), dtype=np.float32)
    share_cont_h: list[float] = []
    share_frac_h: list[float] = []
    rank32_kv: list[bool] = []
    for j in range(2):
        k_parts = [k_win[:, j, :].astype(np.float32, copy=False)]
        v_parts = [v_win[:, j, :].astype(np.float32, copy=False)]
        bias_parts = [np.zeros(len(wpos), dtype=np.float32)]
        cont_parts = [win_needle]
        frac_parts = [win_needle.astype(np.float32)]
        if state is not None:
            hj = state[j]
            k_parts.append(hj["k"])
            v_parts.append(hj["v"])
            bias_parts.append(np.log1p(np.maximum(hj["m"], 0.0)))
            cont_parts.append(hj["prov"] > 0)
            safe_m = np.maximum(hj["m"], 1e-12)
            frac_parts.append((hj["prov"] / safe_m).astype(np.float32))
        if oracle_k is not None:
            sl = slice(j * 64, (j + 1) * 64)
            k_parts.append(oracle_k[:, sl].astype(np.float32, copy=False))
            v_parts.append(oracle_v[:, sl].astype(np.float32, copy=False))
            nb = oracle_k.shape[0]
            bias_parts.append(np.zeros(nb, dtype=np.float32))
            cont_parts.append(np.ones(nb, dtype=bool))
            frac_parts.append(np.ones(nb, dtype=np.float32))
        kt = torch.from_numpy(np.concatenate(k_parts, axis=0))
        vt = torch.from_numpy(np.concatenate(v_parts, axis=0))
        bias = torch.from_numpy(np.concatenate(bias_parts, axis=0))
        cont = np.concatenate(cont_parts)
        frac = np.concatenate(frac_parts)
        logits = (kt @ qt[j * 6 : (j + 1) * 6].T) * scale + bias[:, None]
        p = torch.softmax(logits, dim=0)
        out[j * 6 : (j + 1) * 6] = (p.T @ vt).numpy()
        pn = p.numpy()
        share_cont_h.extend(pn[cont].sum(0).tolist())
        share_frac_h.extend(((pn * frac[:, None]).sum(0)).tolist())
        p_mean = pn.mean(axis=1)
        order = np.argsort(-p_mean, kind="stable")
        hits_at = np.flatnonzero(cont[order])
        rank32_kv.append(bool(hits_at.size and int(hits_at[0]) < 32))
    return {
        "out": out,
        "share_cont": float(np.mean(share_cont_h)) if share_cont_h else 0.0,
        "share_frac": float(np.mean(share_frac_h)) if share_frac_h else 0.0,
        "recall32_kv": rank32_kv,
    }


def sgf_resident(args) -> dict:
    # bf16 deployment arithmetic (paper/spec convention); replay tensors are fp32.
    win_bf16_layer = args.sgfs_window * 2 * 64 * 2 * 2  # tokens x kvheads x d x (k+v) x 2B
    well_bf16_layer = args.sgfs_wells * 2 * ((64 + 64) * 2 + 12)  # kappa+nu bf16 + m/p/prov fp32
    oracle_bf16_layer = BLOCK * 2 * 64 * 2 * 2
    e0_bf16_layer = args.window * 2 * 64 * 2 * 2
    per_layer = win_bf16_layer + well_bf16_layer
    cache = Path(args.cache)
    return {
        "basis": "bf16 KV bytes, wells+window only for SGF (task); fp32 replay excluded",
        "sgf_window_bf16_per_layer": int(win_bf16_layer),
        "sgf_wells_bf16_per_layer": int(well_bf16_layer),
        "sgf_oracle_pool_bf16_per_layer": int(oracle_bf16_layer),
        "sgf_resident_1layer_bytes": int(per_layer),
        "sgf_resident_4layer_bytes": int(4 * per_layer),
        "sgf_resident_4layer_gib": 4 * per_layer / 2**30,
        "e0_window_bf16_4layer_bytes": int(4 * e0_bf16_layer),
        "disk_capture_cache_bytes": int(cache.stat().st_size) if cache.exists() else None,
        "disk_note": "capture cache on disk/tmpfs reported separately, never in resident",
        "gate_le_2gb_4layer": bool(4 * per_layer <= 2 * 10**9),
    }


def sgf_causality(cap, args, heavy_lambda: float = 0.0) -> dict:
    """Flip every token after t; wells + read output at t must be bit-identical."""
    tq = int(args.causality_t)
    win_start = tq + 1 - args.sgfs_window
    q = cap["q_at"][tq]

    def build_and_read(km_, vv_):
        st = sgf_new_state()
        sgf_build_range(km_, vv_, st, 0, win_start, args.sgfs_wells, heavy_lambda=heavy_lambda)
        k_win = cap["raw_k"][win_start : tq + 1]
        v_win = cap["raw_v"][win_start : tq + 1]
        # flipped arrays differ only after tq; slices used here end at tq
        r = sgf_read(q, k_win, v_win, np.arange(win_start, tq + 1), state=st)
        return st, r["out"]

    km1, vv1 = cap["k_mem"], cap["vv"]
    st1, o1 = build_and_read(km1, vv1)
    rng = np.random.default_rng(args.seed + 1234)
    km2 = km1.copy()
    vv2 = vv1.copy()
    if tq + 1 < len(km2):
        km2[tq + 1 :] = (rng.standard_normal(km2[tq + 1 :].shape) * 0.5).astype(np.float32)
        vv2[tq + 1 :] = (rng.standard_normal(vv2[tq + 1 :].shape) * 0.5).astype(np.float32)
    st2, o2 = build_and_read(km2, vv2)
    wells_equal = all(
        bool(np.array_equal(st1[j][kk], st2[j][kk])) for j in range(2) for kk in st1[j]
    )
    out_equal = bool(np.array_equal(o1, o2))
    return {
        "t": tq,
        "absorbed_end": int(win_start),
        "wells_per_head": len(st1[0]["k"]),
        "wells_bit_identical": wells_equal,
        "output_bit_identical": out_equal,
        "pass": bool(wells_equal and out_equal),
    }


def sgf_run_span(span, cap, args) -> dict:
    T = int(span)
    tq = T - 1
    b0 = (T // 2) // BLOCK
    needle_start, needle_end = b0 * BLOCK, (b0 + 1) * BLOCK
    interval = (needle_start, needle_end)
    win_start = T - args.sgfs_window
    e0_start = ((T - args.window) // BLOCK) * BLOCK
    if not (0 < needle_end < win_start < T):
        raise SystemExit(f"SGF span {T}: needle/window geometry invalid")
    km = cap["k_mem"][:T]
    vv = cap["vv"][:T]
    q = cap["q_at"][tq]
    qm = member_query(q)
    n_dist_e0 = e0_start // BLOCK
    kmean = km[:e0_start].reshape(n_dist_e0, BLOCK, km.shape[1]).mean(1)
    nscale = float(np.median(np.linalg.norm(kmean, axis=1)))
    # shared filler prefix before the needle (episode-independent)
    prefix = sgf_new_state()
    prefix_time = sgf_build_range(km, vv, prefix, 0, needle_start, args.sgfs_wells)
    # needle-deleted field: real filler keys at needle positions, prov marks them
    deleted_state = sgf_copy_state(prefix)
    deleted_build_s = sgf_build_range(
        km,
        vv,
        deleted_state,
        needle_start,
        win_start,
        args.sgfs_wells,
        needle_tok=None,
        needle_start=needle_start,
    )
    arm_names = ("E0", "E0b", "SGF", "SGF_ORACLE")
    acc = {
        a: {
            "hits": 0,
            "recall32_kv_sum": 0.0,
            "share_cont": 0.0,
            "share_frac": 0.0,
            "captured_total": 0.0,
            "rel_err": 0.0,
            "read_s": 0.0,
        }
        for a in arm_names
    }
    mass_full_sum = 0.0
    cont_s_sum = 0.0
    wells_seen: list[int] = []
    mass_err_max = 0.0
    ctl_deleted = 0
    ctl_shuffled = 0
    qpool = cap["qpos"][cap["qpos"] >= args.window + BLOCK]
    # warmup (untimed) so first-call costs do not skew arm reads
    sgf_read(q, cap["raw_k"][e0_start:T], cap["raw_v"][e0_start:T], np.arange(e0_start, T))
    sgf_read(
        q,
        cap["raw_k"][win_start:T],
        cap["raw_v"][win_start:T],
        np.arange(win_start, T),
        state=prefix,
    )
    for ep in range(args.needles):
        rng = np.random.default_rng([args.seed + T * 10, ep])
        base = needle_base(qm, rng)
        ntok = needle_tokens(base, rng, args.needle_noise, nscale)
        mass_full, o_full, _, p_full = full_softmax(q, km, vv, ntok, b0)
        mass_full_sum += float(mass_full)
        oracle_v = vv[needle_start:needle_end]
        # E0 / E0b exact windows
        for arm, wstart in (("E0", e0_start), ("E0b", win_start)):
            ta = time.time()
            r = sgf_read(
                q,
                cap["raw_k"][wstart:T],
                cap["raw_v"][wstart:T],
                np.arange(wstart, T),
                interval=interval,
            )
            acc[arm]["read_s"] += time.time() - ta
            acc[arm]["hits"] += int(r["share_cont"] >= 0.5)
            acc[arm]["recall32_kv_sum"] += float(np.mean(r["recall32_kv"]))
            acc[arm]["share_cont"] += r["share_cont"]
            acc[arm]["share_frac"] += r["share_frac"]
            acc[arm]["captured_total"] += float(p_full[wstart:T].sum(0).mean())
            acc[arm]["rel_err"] += rel_out_err(r["out"], o_full)
        # SGF field for this episode (branch from shared prefix)
        state_ep = sgf_copy_state(prefix)
        tcont = time.time()
        sgf_build_range(
            km,
            vv,
            state_ep,
            needle_start,
            win_start,
            args.sgfs_wells,
            needle_tok=ntok,
            needle_start=needle_start,
        )
        cont_s = time.time() - tcont
        cont_s_sum += cont_s
        wells_seen.append(len(state_ep[0]["k"]))
        for j in range(2):
            mass_err_max = max(mass_err_max, abs(float(state_ep[j]["m"].sum()) - win_start))
        ta = time.time()
        r_sgf = sgf_read(
            q,
            cap["raw_k"][win_start:T],
            cap["raw_v"][win_start:T],
            np.arange(win_start, T),
            state=state_ep,
            interval=interval,
        )
        acc["SGF"]["read_s"] += time.time() - ta
        ta = time.time()
        r_ora = sgf_read(
            q,
            cap["raw_k"][win_start:T],
            cap["raw_v"][win_start:T],
            np.arange(win_start, T),
            state=state_ep,
            oracle_k=ntok,
            oracle_v=oracle_v,
            interval=interval,
        )
        acc["SGF_ORACLE"]["read_s"] += time.time() - ta
        for arm, r in (("SGF", r_sgf), ("SGF_ORACLE", r_ora)):
            acc[arm]["hits"] += int(r["share_cont"] >= 0.5)
            acc[arm]["recall32_kv_sum"] += float(np.mean(r["recall32_kv"]))
            acc[arm]["share_cont"] += r["share_cont"]
            acc[arm]["share_frac"] += r["share_frac"]
            acc[arm]["captured_total"] += 1.0  # wells+window cover every token once
            acc[arm]["rel_err"] += rel_out_err(r["out"], o_full)
        # control: needle deleted (single deleted field, per-episode query)
        r_del = sgf_read(
            q,
            cap["raw_k"][win_start:T],
            cap["raw_v"][win_start:T],
            np.arange(win_start, T),
            state=deleted_state,
            interval=interval,
        )
        ctl_deleted += int(r_del["share_cont"] >= 0.5)
        # control: shuffled query (real q from another captured position)
        rng2 = np.random.default_rng([args.seed + T * 10, ep, 7])
        qo = cap["q_at"][int(qpool[rng2.integers(len(qpool))])]
        r_sh = sgf_read(
            qo,
            cap["raw_k"][win_start:T],
            cap["raw_v"][win_start:T],
            np.arange(win_start, T),
            state=state_ep,
            interval=interval,
        )
        ctl_shuffled += int(r_sh["share_cont"] >= 0.5)
    nep = args.needles
    e0_read_mean = acc["E0"]["read_s"] / nep
    absorb_total_mean = prefix_time + cont_s_sum / nep
    absorb_per_token = absorb_total_mean / win_start
    absorb_per_batch = absorb_per_token * BLOCK
    wells_mean = float(np.mean(wells_seen)) if wells_seen else 0.0
    arms: dict = {}
    for arm in arm_names:
        a = acc[arm]
        read_mean = a["read_s"] / nep
        if arm in ("SGF", "SGF_ORACLE"):
            entries = args.sgfs_window + wells_mean + (BLOCK if arm == "SGF_ORACLE" else 0)
            cadence = (BLOCK * read_mean + absorb_per_batch) / (BLOCK * e0_read_mean)
            per_token_total = cadence
            worst = (read_mean + absorb_per_batch) / e0_read_mean
        else:
            entries = float(args.window if arm == "E0" else args.sgfs_window)
            cadence = read_mean / e0_read_mean
            per_token_total = cadence
            worst = cadence
        arms[arm] = {
            "needle_hits_share50": int(a["hits"]),
            "recall_at_32_kvhead_frac": a["recall32_kv_sum"] / nep,
            "needle_share_containing": a["share_cont"] / nep,
            "needle_share_frac": a["share_frac"] / nep,
            "needle_mass_full": mass_full_sum / nep,
            "captured_mass_total": a["captured_total"] / nep,
            "rel_err": a["rel_err"] / nep,
            "read_s_mean": read_mean,
            "wall_ratio_read_vs_E0": read_mean / e0_read_mean,
            "wall_ratio_cadence64_vs_E0": cadence,
            "wall_ratio_per_token_total_vs_E0": per_token_total,
            "wall_ratio_per_query_worst_vs_E0": worst,
            "read_entries_per_kvhead": entries,
            "scanned_frac_read": entries / T,
            "absorbed_tokens": int(win_start) if arm in ("SGF", "SGF_ORACLE") else 0,
            "wells_per_kvhead": wells_mean if arm in ("SGF", "SGF_ORACLE") else 0,
        }
    return {
        "T": T,
        "needle_block": int(b0),
        "window_start_sgf": int(win_start),
        "absorbed_tokens": int(win_start),
        "prefix_build_s": prefix_time,
        "deleted_build_s": deleted_build_s,
        "absorb_total_est_s_mean": absorb_total_mean,
        "absorb_per_token_s": absorb_per_token,
        "absorb_per_batch64_s": absorb_per_batch,
        "mass_conservation_err_max": mass_err_max,
        "controls_sgf": {"deleted_hits": int(ctl_deleted), "shuffled_hits": int(ctl_shuffled)},
        "arms": arms,
    }


def sgf_gates_and_verdict(results, args) -> tuple[dict, str]:
    r256 = results["spans"][str(max(args.span_list))]
    sgf = r256["arms"]["SGF"]
    ora = r256["arms"]["SGF_ORACLE"]
    gates = {
        "needle_ge_18_20": sgf["needle_hits_share50"] >= 18,
        "mass_needle_containing_ge_0.95": sgf["needle_share_containing"] >= 0.95,
        "relerr_le_0.05": sgf["rel_err"] <= 0.05,
        "wall_read_le_1.5x_E0": sgf["wall_ratio_read_vs_E0"] <= 1.5,
        "wall_cadence_le_1.5x_E0": sgf["wall_ratio_cadence64_vs_E0"] <= 1.5,
        "wall_per_token_total_le_1.5x_E0": sgf["wall_ratio_per_token_total_vs_E0"] <= 1.5,
        "resident_le_2gb_4layer": bool(results["resident"]["gate_le_2gb_4layer"]),
        "deleted_le_1_20": r256["controls_sgf"]["deleted_hits"] <= 1,
        "shuffled_le_2_20": r256["controls_sgf"]["shuffled_hits"] <= 2,
        "causality_bit_identical": bool(results["causality"]["pass"]),
        "mass_conservation": r256["mass_conservation_err_max"] < 1.0,
    }
    gates["PASS_ALL"] = all(gates.values())
    if not gates["causality_bit_identical"] or not gates["deleted_le_1_20"]:
        verdict = "KILL"
    elif gates["PASS_ALL"]:
        verdict = "FIELD-PASS"
    elif ora["needle_hits_share50"] < 18:
        verdict = "KILL"
    else:
        verdict = "FIELD-DEAD-RECALL-ONLY"
    return gates, verdict


def sgf_fmt_report(results, args) -> str:
    cap_src = results["capture"]["source"]
    verify = results["capture"]["verify_maxdiff"]
    lines = [
        f"capture: {cap_src}; verify_maxdiff={verify:.2e}",
        "SGF DESIGN pins: key-distance-only merges (greedy disjoint, 16384-candidate pool), "
        "log(1+M) well bias, bridge-64 absorb, no anchor/sink/frame rotation "
        "(raw pre-RoPE replay).",
        "span arm hit rec@32kv share_cont share_frac mass_full cap_total "
        "relerr readx cadx worstx scan%",
    ]
    for T in sorted(results["spans"], key=int):
        r = results["spans"][T]
        for arm in ("E0", "E0b", "SGF", "SGF_ORACLE"):
            a = r["arms"][arm]
            lines.append(
                f"{int(T) // 1024:>4}k {arm:<10} {a['needle_hits_share50']:>2}/20 "
                f"{a['recall_at_32_kvhead_frac']:.3f}    {a['needle_share_containing']:.4f}    "
                f"{a['needle_share_frac']:.4f}     {a['needle_mass_full']:.4f}    "
                f"{a['captured_mass_total']:.4f}    {a['rel_err']:.4f}  "
                f"{a['wall_ratio_read_vs_E0']:.2f}  {a['wall_ratio_cadence64_vs_E0']:.2f}  "
                f"{a['wall_ratio_per_query_worst_vs_E0']:.2f}  {100 * a['scanned_frac_read']:.2f}%"
            )
        c = r["controls_sgf"]
        lines.append(
            f"     controls SGF deleted={c['deleted_hits']}/20 shuffled={c['shuffled_hits']}/20"
        )
    g = results["gates"]
    lines.append(
        f"gates@256k PASS_ALL={g['PASS_ALL']}: "
        + " ".join(f"{k}={v}" for k, v in g.items() if k != "PASS_ALL")
    )
    ca = results["causality"]
    lines.append(
        f"causality: wells={ca['wells_bit_identical']} "
        f"out={ca['output_bit_identical']} pass={ca['pass']} t={ca['t']}"
    )
    res = results["resident"]
    lines.append(
        f"resident SGF 1layer={res['sgf_resident_1layer_bytes']}B "
        f"4layer={res['sgf_resident_4layer_bytes']}B "
        f"({res['sgf_resident_4layer_gib']:.5f} GiB) "
        f"disk_cache={res['disk_capture_cache_bytes']}B (separate)"
    )
    lines.append(f"verdict: {results['verdict']}")
    return "\n".join(lines)


def run_sgf(args) -> None:
    import torch

    torch.set_num_threads(args.threads)
    np.random.seed(args.seed)
    poll = sgf_gpu_poll(args)
    if args.capture_device.startswith("cuda") and not torch.cuda.is_available():
        args.capture_device = "cpu"
    dev = torch.device(args.compute_device)
    t_all = time.time()
    # CPU capture runs at <=2 threads; arm wall below uses args.threads (4 like exp1-4)
    torch.set_num_threads(min(2, args.threads))
    cap_raw = capture(args)
    torch.set_num_threads(args.threads)
    km = member_keys(cap_raw["raw_k"])
    q_at = {int(p): cap_raw["raw_q"][i].astype(np.float32) for i, p in enumerate(cap_raw["qpos"])}
    v = cap_raw["raw_v"].astype(np.float32)
    cap = {
        "k_mem": km,
        "vv": v.reshape(len(v), -1),
        "q_at": q_at,
        "qpos": cap_raw["qpos"],
        "raw_k": cap_raw["raw_k"].astype(np.float32),
        "raw_v": cap_raw["raw_v"].astype(np.float32),
    }
    results = {
        "meta": {
            "experiment": "SGF field vs exact window, L11 replay (SGF-LONGCTX-SPEC section 5)",
            "ckpt": args.ckpt,
            "layer": args.layer,
            "stream": args.stream,
            "offset": args.offset,
            "spans": args.span_list,
            "needles": args.needles,
            "block": BLOCK,
            "sgf_window": args.sgfs_window,
            "sgf_wells_per_kvhead": args.sgfs_wells,
            "bridge": BLOCK,
            "e0_window": args.window,
            "compute_device": str(dev),
            "torch_threads": args.threads,
            "gpu_poll": poll,
            "capture_device_used": args.capture_device,
            "wall_note": "CPU torch, threads=args.threads. read = one query read; cadence64 = "
            "(64*read + one bridge-64 absorb batch)/(64*E0 read); per_token_total equals cadence "
            "by construction; worst = read + one full absorb batch. Absorb estimate = shared "
            "prefix build + mean per-episode continuation build, over absorbed tokens.",
            "metric_note": "hit = mean-head needle share (containing wells/oracle/window "
            "needle) >=0.5; "
            "recall@32kv = fraction of (episode,KV-head) with a needle entry in top-32 entries; "
            "captured_mass_total for SGF = 1.0 by construction (wells+window cover all tokens).",
            "deviations": [
                "key-distance-only merge cost (paper protective terms undisclosed)",
                "log(1+M) mass bias (paper form undisclosed)",
                "no anchor tier, no sink filter, no frame rotation in raw pre-RoPE replay",
                "greedy disjoint merges from 16384 smallest candidate pairs per batch",
                "oracle arm wall excludes text-store selection/rehydration cost",
            ],
            "wall_s_total": 0.0,
        },
        "capture": {
            "source": cap_raw["source"],
            "verify_maxdiff": cap_raw["verify_maxdiff"],
            "tokens": len(km),
        },
        "spans": {},
        "causality": {},
        "resident": {},
        "gates": {},
        "verdict": "",
    }
    for span in args.span_list:
        res = sgf_run_span(span, cap, args)
        results["spans"][str(span)] = res
        s = res["arms"]["SGF"]
        print(
            f"[sgf span {span}] SGF hit={s['needle_hits_share50']}/20 "
            f"relerr={s['rel_err']:.4f} "
            f"share_cont={s['needle_share_containing']:.4f} "
            f"cad={s['wall_ratio_cadence64_vs_E0']:.2f} "
            f"absorb/tok={res['absorb_per_token_s'] * 1e3:.3f}ms "
            f"ctl={res['controls_sgf']}",
            flush=True,
        )
    results["causality"] = sgf_causality(cap, args)
    results["resident"] = sgf_resident(args)
    gates, verdict_str = sgf_gates_and_verdict(results, args)
    results["gates"] = gates
    results["verdict"] = verdict_str
    results["meta"]["wall_s_total"] = time.time() - t_all
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1) + "\n")
    rep = sgf_fmt_report(results, args)
    print(rep, flush=True)
    out.with_suffix(".md").write_text(
        "```\n" + rep + "\n```\n```json\n" + json.dumps(gates, indent=1) + "\n```\n"
    )


# --------------------------------------------------------------------------
# SGF real-segments mode (--real-segments): far segment from exact attention
# on real captured q/k/v, not a synthetic needle (proto only).
#
# Pins (DESIGN, fixed before any arm result): candidates per span = captured
# queries in the last 4096 tokens; exact full attention over [0, p] in the
# harness raw pre-RoPE fp32 space (as exp_sgf); top far segment = argmax mean-
# head mass over contiguous 64-token windows fully outside the 8192 window;
# qualify iff mass >= args.real_min_mass (0.20). Evaluated set = all qualifying
# if <= args.real_cap (32), else 32 evenly spaced in position order (runtime
# cap, stated in artifacts; medians are over the evaluated set). SGF read at
# p: bridge-64 absorbs up to the last complete batch before the 2048 window
# [p-2047, p], bridge remainder read exact, log(1+M) bias as exp_sgf.
# Captured share = SGF frac-weighted segment mass / exact segment mass
# (mean over 12 heads); share_cont/share_frac recorded too. Deleted control:
# rebuild from the pre-segment snapshot with segment k/v zeroed pre-absorb,
# prov=1 on those tokens; accidental hit iff deleted ratio >= 0.5.
# SGF_HEAVY adds heavy_lambda=1.0 (see sgf_merge_down); SGF is exp_sgf's cost.
# --------------------------------------------------------------------------


def sgf_real_exact(q, p, kt, vt):
    """Exact attention over [0,p]; top far 64-segment by mean-head mass.

    kt/vt: torch member tensors [T,128]. Returns (seg_start, seg_mass, far_mass,
    out[12,64]); far region = positions [0, p-8191), i.e. outside the 8192
    window [p-8191, p].
    """
    import torch

    scale = 64**-0.5
    logits = torch.empty(p + 1, 12)
    qt = torch.from_numpy(np.asarray(q, dtype=np.float32))
    for j in range(2):
        logits[:, j * 6 : (j + 1) * 6] = (
            kt[: p + 1, j * 64 : (j + 1) * 64] @ qt[j * 6 : (j + 1) * 6].T
        )
    probs = torch.softmax(logits * scale, dim=0)
    out = np.empty((12, 64), dtype=np.float32)
    for j in range(2):
        cols = slice(j * 6, (j + 1) * 6)
        kcols = slice(j * 64, (j + 1) * 64)
        out[cols] = (probs[:, cols].T @ vt[: p + 1, kcols]).numpy()
    m = probs.numpy().mean(axis=1)
    far_len = p - 8191
    cs = np.concatenate([[0.0], np.cumsum(m[:far_len])])
    sums = cs[64:] - cs[:-64]  # sums[s] for s = 0..far_len-64
    s = int(np.argmax(sums))
    return s, float(sums[s]), float(m[:far_len].sum()), out


def sgf_real_absorb_span(
    state, km, vv, start, end, budget, heavy_lambda, prov_fn, zero_interval=None
):
    """Absorb [start,end) in 64 batches from `start` (start % 64 == 0 required
    by the callers' snapshot logic). prov_fn(positions) -> [bsz] or [bsz,Q].
    zero_interval=(a,b): k/v for positions in [a,b) zeroed pre-absorb."""
    pos = int(start)
    while pos < end:
        bsz = min(BLOCK, end - pos)
        positions = np.arange(pos, pos + bsz)
        kb = km[pos : pos + bsz]
        vb = vv[pos : pos + bsz]
        if zero_interval is not None:
            lo, hi = zero_interval
            mask = (positions >= lo) & (positions < hi)
            if mask.any():
                kb = kb.copy()
                vb = vb.copy()
                kb[mask] = 0.0
                vb[mask] = 0.0
        sgf_absorb(state, kb, vb, positions, prov_fn(positions), budget, heavy_lambda)
        pos += bsz


def sgf_real_eval_variant(cap, args, run_q, heavy_lambda):
    """One incremental field build; per-query reads + deleted controls.

    run_q sorted by p; prov tracked as a [n_wells, Q] matrix during the shared
    build (merges sum rows), narrowed to one column per read. Deleted builds
    restart from the snapshot taken before the segment's batch was absorbed.
    """
    nq = len(run_q)
    segs = [(r["seg"], r["seg"] + BLOCK) for r in run_q]

    def prov_matrix(positions):
        pm = np.zeros((len(positions), nq), dtype=np.float32)
        for jj, (a, b) in enumerate(segs):
            pm[:, jj] = ((positions >= a) & (positions < b)).astype(np.float32)
        return pm

    state = sgf_new_state()
    for h in state:
        h["prov"] = np.empty((0, nq), dtype=np.float32)
    pending = {i: (r["seg"] // BLOCK) * BLOCK for i, r in enumerate(run_q)}
    snapshots: dict[int, list[dict]] = {}
    cur = 0
    build_s = 0.0
    records = []
    # warmup (untimed)
    sgf_read(run_q[0]["q"], cap["raw_k"][:2048], cap["raw_v"][:2048], np.arange(2048))

    def advance(to_end):
        nonlocal cur, build_s
        while cur < to_end:
            for i, sb in list(pending.items()):
                if sb == cur:
                    snap = sgf_copy_state(state)
                    for j in range(2):
                        snap[j]["prov"] = snap[j]["prov"][:, i].copy()
                    snapshots[i] = snap
                    del pending[i]
            batch_end = min(cur + BLOCK, to_end)
            t0 = time.time()
            sgf_real_absorb_span(
                state,
                cap["k_mem"],
                cap["vv"],
                cur,
                batch_end,
                args.sgfs_wells,
                heavy_lambda,
                prov_matrix,
            )
            build_s += time.time() - t0
            cur = batch_end

    for i, r0 in enumerate(run_q):
        p = int(r0["p"])
        seg = segs[i]
        abs_end = ((p - (args.sgfs_window - 1)) // BLOCK) * BLOCK
        advance(abs_end)
        view = [
            {
                "k": h["k"],
                "v": h["v"],
                "m": h["m"],
                "p": h["p"],
                "prov": h["prov"][:, i].copy(),
            }
            for h in state
        ]
        ta = time.time()
        r = sgf_read(
            r0["q"],
            cap["raw_k"][abs_end : p + 1],
            cap["raw_v"][abs_end : p + 1],
            np.arange(abs_end, p + 1),
            state=view,
            interval=seg,
        )
        read_s = time.time() - ta
        exact_mass = float(r0["exact_mass"])
        rec = {
            "p": p,
            "seg_start": int(seg[0]),
            "exact_seg_mass": exact_mass,
            "far_mass": float(r0["far_mass"]),
            "captured_ratio": float(r["share_frac"] / exact_mass) if exact_mass > 0 else 0.0,
            "share_cont": float(r["share_cont"]),
            "share_frac": float(r["share_frac"]),
            "rel_err": float(rel_out_err(r["out"], r0["o_full"])),
            "read_s": float(read_s),
            "absorbed_end": int(abs_end),
        }
        # deleted control: zero segment k/v pre-absorb from pre-segment snapshot
        a, b = seg

        def prov_del(positions, a=a, b=b):
            return ((positions >= a) & (positions < b)).astype(np.float32)

        dstate = sgf_copy_state(snapshots[i])
        seg_batch = (a // BLOCK) * BLOCK
        sgf_real_absorb_span(
            dstate,
            cap["k_mem"],
            cap["vv"],
            seg_batch,
            abs_end,
            args.sgfs_wells,
            heavy_lambda,
            prov_del,
            zero_interval=seg,
        )
        r_del = sgf_read(
            r0["q"],
            cap["raw_k"][abs_end : p + 1],
            cap["raw_v"][abs_end : p + 1],
            np.arange(abs_end, p + 1),
            state=dstate,
            interval=seg,
        )
        del_ratio = float(r_del["share_frac"] / exact_mass) if exact_mass > 0 else 0.0
        rec["deleted_ratio"] = del_ratio
        rec["deleted_share_cont"] = float(r_del["share_cont"])
        rec["deleted_hit"] = int(del_ratio >= 0.5)
        records.append(rec)
    assert not pending, f"snapshots missing for {sorted(pending)}"
    well_stats = []
    mass_err = 0.0
    for j in range(2):
        mm = state[j]["m"]
        well_stats.append(
            {
                "kv_head": j,
                "n_wells": len(mm),
                "mass_median": float(np.median(mm)) if len(mm) else 0.0,
                "mass_mean": float(mm.mean()) if len(mm) else 0.0,
                "mass_p90": float(np.percentile(mm, 90)) if len(mm) else 0.0,
                "mass_max": float(mm.max()) if len(mm) else 0.0,
                "mass_sum": float(mm.sum()),
            }
        )
        mass_err = max(mass_err, abs(float(mm.sum()) - cur))
    ratios = np.array([r["captured_ratio"] for r in records])
    rels = np.array([r["rel_err"] for r in records])
    dels = np.array([r["deleted_ratio"] for r in records])
    per_token = build_s / max(cur, 1)
    return {
        "heavy_lambda": float(heavy_lambda),
        "queries": records,
        "n_run": nq,
        "median_captured_ratio": float(np.median(ratios)),
        "mean_captured_ratio": float(ratios.mean()),
        "median_rel_err": float(np.median(rels)),
        "mean_rel_err": float(rels.mean()),
        "median_share_cont": float(np.median([r["share_cont"] for r in records])),
        "deleted_hits": int(sum(r["deleted_hit"] for r in records)),
        "median_deleted_ratio": float(np.median(dels)),
        "read_s_mean": float(np.mean([r["read_s"] for r in records])),
        "absorb_build_s": float(build_s),
        "absorbed_tokens_final": int(cur),
        "absorb_per_token_s": float(per_token),
        "absorb_per_batch64_s": float(per_token * BLOCK),
        "well_stats_per_kvhead": well_stats,
        "mass_conservation_err_max": float(mass_err),
    }


def sgf_real_eval_e0(cap, args, run_q):
    """E0 exact 8192 window per query (captured share 0 by construction)."""
    records = []
    q0 = run_q[0]
    sgf_read(q0["q"], cap["raw_k"][:2048], cap["raw_v"][:2048], np.arange(2048))
    for r0 in run_q:
        p = int(r0["p"])
        start = p - args.window + 1
        seg = (r0["seg"], r0["seg"] + BLOCK)
        ta = time.time()
        r = sgf_read(
            r0["q"],
            cap["raw_k"][start : p + 1],
            cap["raw_v"][start : p + 1],
            np.arange(start, p + 1),
            interval=seg,
        )
        records.append(
            {
                "p": p,
                "seg_start": int(seg[0]),
                "exact_seg_mass": float(r0["exact_mass"]),
                "captured_ratio": float(r["share_frac"] / r0["exact_mass"])
                if r0["exact_mass"] > 0
                else 0.0,
                "share_cont": float(r["share_cont"]),
                "share_frac": float(r["share_frac"]),
                "rel_err": float(rel_out_err(r["out"], r0["o_full"])),
                "read_s": float(time.time() - ta),
            }
        )
    return records


def sgf_real_run_span(span, cap, args, kt, vt):
    """Screen last-4k candidates at one span; run E0 + both SGF variants."""
    T = int(span)
    cand = [int(p) for p in cap["qpos"] if T - 4096 <= int(p) < T and int(p) in cap["q_at"]]
    screened = []
    for p in cand:
        seg, mass, far, o_full = sgf_real_exact(cap["q_at"][p], p, kt, vt)
        screened.append(
            {
                "p": p,
                "seg": seg,
                "exact_mass": mass,
                "far_mass": far,
                "o_full": o_full,
                "q": cap["q_at"][p],
            }
        )
    masses = np.array([s["exact_mass"] for s in screened], dtype=np.float64)
    pct = (
        {f"p{q}": float(np.percentile(masses, q)) for q in (0, 10, 25, 50, 75, 90, 100)}
        if masses.size
        else {}
    )
    qualifying = [s for s in screened if s["exact_mass"] >= args.real_min_mass]
    out = {
        "T": T,
        "status": "OK" if len(qualifying) >= 10 else "NOT_RUN-THIN",
        "screening": {
            "n_screened": len(screened),
            "n_qualifying": len(qualifying),
            "min_mass": float(args.real_min_mass),
            "mass_percentiles": pct,
            "screened": [
                {
                    "p": s["p"],
                    "seg_start": s["seg"],
                    "exact_mass": s["exact_mass"],
                    "far_mass": s["far_mass"],
                }
                for s in screened
            ],
        },
    }
    print(f"[real span {T}] screened={len(screened)} qualifying={len(qualifying)}", flush=True)
    if len(qualifying) < 10:
        return out
    if len(qualifying) <= args.real_cap:
        run_q = qualifying
        rule = "all qualifying"
    else:
        idx = np.unique(np.round(np.linspace(0, len(qualifying) - 1, args.real_cap)).astype(int))
        run_q = [qualifying[int(i)] for i in idx]
        rule = "evenly spaced subsample of qualifying, position order (runtime cap)"
    out["run_selection"] = {
        "rule": rule,
        "cap": int(args.real_cap),
        "n_run": len(run_q),
        "run_positions": [int(r["p"]) for r in run_q],
    }
    e0_recs = sgf_real_eval_e0(cap, args, run_q)
    e0_read = float(np.mean([r["read_s"] for r in e0_recs]))
    arms = {
        "E0": {
            "queries": e0_recs,
            "n_run": len(run_q),
            "median_captured_ratio": float(np.median([r["captured_ratio"] for r in e0_recs])),
            "median_rel_err": float(np.median([r["rel_err"] for r in e0_recs])),
            "read_s_mean": e0_read,
            "wall_ratio_read_vs_E0": 1.0,
            "wall_ratio_cadence64_vs_E0": 1.0,
            "wall_ratio_per_query_worst_vs_E0": 1.0,
        }
    }
    for label, lam in (("SGF", 0.0), ("SGF_HEAVY", float(args.sgf_heavy_lambda))):
        ev = sgf_real_eval_variant(cap, args, run_q, lam)
        cad = (BLOCK * ev["read_s_mean"] + ev["absorb_per_batch64_s"]) / (BLOCK * e0_read)
        ev["wall_ratio_read_vs_E0"] = float(ev["read_s_mean"] / e0_read)
        ev["wall_ratio_cadence64_vs_E0"] = float(cad)
        ev["wall_ratio_per_query_worst_vs_E0"] = float(
            (ev["read_s_mean"] + ev["absorb_per_batch64_s"]) / e0_read
        )
        arms[label] = ev
        print(
            f"[real span {T} {label}] med_ratio={ev['median_captured_ratio']:.4f} "
            f"med_relerr={ev['median_rel_err']:.4f} "
            f"del={ev['deleted_hits']}/{len(run_q)} cad={cad:.2f}",
            flush=True,
        )
    out["arms"] = arms
    return out


def sgf_real_gates(results, args) -> tuple[dict, str]:
    """Pre-registered gates @256k: median captured >=0.95, median relerr <=0.05,
    deleted accidental hits <=1/20 (generalised: <=5% of run, min 1)."""
    spans = results["spans"]
    gate_span = 262144 if "262144" in spans else max(int(k) for k in spans)
    r = spans[str(gate_span)]
    gates = {
        "gate_span": int(gate_span),
        "n_screened": r["screening"]["n_screened"],
        "n_qualifying": r["screening"]["n_qualifying"],
        "status": r["status"],
    }
    if r["status"] != "OK":
        gates["PASS_ALL"] = False
        return gates, "THIN"
    n_run = int(r["run_selection"]["n_run"])
    allowed = max(1, int(0.05 * n_run))
    passing = []
    for label in ("SGF", "SGF_HEAVY"):
        a = r["arms"][label]
        ok = (
            a["median_captured_ratio"] >= 0.95
            and a["median_rel_err"] <= 0.05
            and a["deleted_hits"] <= allowed
        )
        gates[label] = {
            "median_captured_ratio": a["median_captured_ratio"],
            "median_rel_err": a["median_rel_err"],
            "deleted_hits": a["deleted_hits"],
            "deleted_allowed_max": allowed,
            "n_run": n_run,
            "pass": bool(ok),
        }
        if ok:
            passing.append(label)
    gates["PASS_ALL"] = bool(passing)
    verdict = f"REAL-FIELD-PASS ({', '.join(passing)})" if passing else "REAL-FIELD-DEAD"
    return gates, verdict


def sgf_real_fmt_report(results, args) -> str:
    lines = [
        f"capture: {results['capture']['source']}; "
        f"verify_maxdiff={results['capture']['verify_maxdiff']:.2e}",
        "SGF-REAL pins: last-4k candidates, exact top far 64-seg >=0.20 qualify, "
        f"cap={args.real_cap} evenly spaced; SGF cost key-distance log(1+M) bridge64 "
        f"(as exp_sgf), SGF_HEAVY lambda={args.sgf_heavy_lambda} "
        "cost=dist/mean||k||^2+lambda*max(m)/mean(m); deleted=zero seg k/v "
        "pre-absorb, hit iff deleted ratio>=0.5.",
        "span screened qualifying run status | arm med_ratio med_relerr del "
        "cadx worstx wellmed wellmax",
    ]
    for T in sorted(results["spans"], key=int):
        r = results["spans"][T]
        sc = r["screening"]
        pct = sc["mass_percentiles"]
        pct_s = " ".join(f"{k}={v:.3f}" for k, v in pct.items()) if pct else "empty"
        lines.append(
            f"{int(T) // 1024:>4}k screened={sc['n_screened']} qualifying={sc['n_qualifying']} "
            f"status={r['status']} massdist[{pct_s}]"
        )
        if r["status"] != "OK":
            continue
        run_n = r["run_selection"]["n_run"]
        for arm in ("E0", "SGF", "SGF_HEAVY"):
            a = r["arms"][arm]
            if arm == "E0":
                lines.append(
                    f"     {arm:<9} run={run_n} med_ratio={a['median_captured_ratio']:.4f} "
                    f"med_relerr={a['median_rel_err']:.4f} readx=1.00 cadx=1.00"
                )
                continue
            med = float(np.median([w["mass_median"] for w in a["well_stats_per_kvhead"]]))
            mx = float(max(w["mass_max"] for w in a["well_stats_per_kvhead"]))
            lines.append(
                f"     {arm:<9} run={run_n} med_ratio={a['median_captured_ratio']:.4f} "
                f"med_relerr={a['median_rel_err']:.4f} "
                f"del={a['deleted_hits']}/{run_n} "
                f"del_med={a['median_deleted_ratio']:.4f} "
                f"cadx={a['wall_ratio_cadence64_vs_E0']:.2f} "
                f"worstx={a['wall_ratio_per_query_worst_vs_E0']:.2f} "
                f"wellmed={med:.0f} wellmax={mx:.0f}"
            )
    g = results["gates"]
    lines.append(f"gates@{g['gate_span']}: {json.dumps(g)}")
    for key in ("causality", "causality_heavy"):
        ca = results.get(key, {})
        if ca:
            lines.append(
                f"{key}: wells={ca['wells_bit_identical']} "
                f"out={ca['output_bit_identical']} pass={ca['pass']} t={ca['t']}"
            )
    res = results["resident"]
    lines.append(
        f"resident SGF 1layer={res['sgf_resident_1layer_bytes']}B "
        f"4layer={res['sgf_resident_4layer_bytes']}B "
        f"({res['sgf_resident_4layer_gib']:.5f} GiB) "
        f"disk_cache={res['disk_capture_cache_bytes']}B (separate)"
    )
    lines.append(f"verdict: {results['verdict']}")
    return "\n".join(lines)


def run_sgf_real(args) -> None:
    import torch

    torch.set_num_threads(args.threads)
    np.random.seed(args.seed)
    poll = sgf_gpu_poll(args)
    if args.capture_device.startswith("cuda") and not torch.cuda.is_available():
        args.capture_device = "cpu"
    dev = torch.device(args.compute_device)
    t_all = time.time()
    torch.set_num_threads(min(2, args.threads))
    cap_raw = capture(args)
    torch.set_num_threads(args.threads)
    km = member_keys(cap_raw["raw_k"])
    q_at = {int(p): cap_raw["raw_q"][i].astype(np.float32) for i, p in enumerate(cap_raw["qpos"])}
    v = cap_raw["raw_v"].astype(np.float32)
    cap = {
        "k_mem": km,
        "vv": v.reshape(len(v), -1),
        "q_at": q_at,
        "qpos": cap_raw["qpos"],
        "raw_k": cap_raw["raw_k"].astype(np.float32),
        "raw_v": cap_raw["raw_v"].astype(np.float32),
    }
    kt = torch.from_numpy(km)
    vt = torch.from_numpy(cap["vv"])
    results = {
        "meta": {
            "experiment": "SGF field on real far segments, L11 replay (SGF-LONGCTX-SPEC s8)",
            "ckpt": args.ckpt,
            "layer": args.layer,
            "stream": args.stream,
            "offset": args.offset,
            "spans": args.span_list,
            "block": BLOCK,
            "sgf_window": args.sgfs_window,
            "sgf_wells_per_kvhead": args.sgfs_wells,
            "bridge": BLOCK,
            "e0_window": args.window,
            "real_candidate_last_tokens": 4096,
            "real_min_mass": float(args.real_min_mass),
            "real_cap": int(args.real_cap),
            "sgf_heavy_lambda": float(args.sgf_heavy_lambda),
            "compute_device": str(dev),
            "torch_threads": args.threads,
            "gpu_poll": poll,
            "capture_device_used": args.capture_device,
            "extra_queries": int(args.extra_queries),
            "cache": str(args.cache),
            "wall_note": "CPU torch, threads=args.threads. read = one query read timed; "
            "cadence64 = (64*read + one bridge-64 absorb batch)/(64*E0 read); "
            "worst = read + one absorb batch. Absorb rate from the shared base build "
            "(deleted rebuilds excluded), as exp_sgf.",
            "metric_note": "captured_ratio = SGF frac-weighted segment mass / exact segment "
            "mass (mean over 12 heads). Gates @gate span: median ratio>=0.95, median "
            "relerr<=0.05, deleted hits<=max(1,5% of run). E0 ratio 0 by construction "
            "(segment outside its window).",
            "deviations": [
                "lambda=1.0 heavy term normalised as in sgf_merge_down docstring (DESIGN pin)",
                "evaluated set capped at real_cap evenly spaced qualifying queries per span",
                "no anchor tier, no sink filter, no frame rotation (raw pre-RoPE, as exp_sgf)",
                "bridge remainder (<64 tokens before the 2048 window) read exact",
            ],
            "wall_s_total": 0.0,
        },
        "capture": {
            "source": cap_raw["source"],
            "verify_maxdiff": cap_raw["verify_maxdiff"],
            "tokens": len(km),
        },
        "spans": {},
        "causality": {},
        "causality_heavy": {},
        "resident": {},
        "gates": {},
        "verdict": "",
    }
    for span in args.span_list:
        results["spans"][str(span)] = sgf_real_run_span(span, cap, args, kt, vt)
    results["causality"] = sgf_causality(cap, args)
    results["causality_heavy"] = sgf_causality(cap, args, heavy_lambda=float(args.sgf_heavy_lambda))
    results["resident"] = sgf_resident(args)
    gates, verdict_str = sgf_real_gates(results, args)
    results["gates"] = gates
    results["verdict"] = verdict_str
    results["meta"]["wall_s_total"] = time.time() - t_all
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1) + "\n")
    rep = sgf_real_fmt_report(results, args)
    print(rep, flush=True)
    out.with_suffix(".md").write_text(
        "```\n" + rep + "\n```\n```json\n" + json.dumps(gates, indent=1) + "\n```\n"
    )


# --------------------------------------------------------------------------
# gates and report
# --------------------------------------------------------------------------


def m_sweep_decision(results, args) -> dict:
    rows = results.get("m_sweep", {})
    chosen = None
    for mm in sorted(rows, key=int):
        r = rows[mm]["arms"]["E1"]
        if r["mass_captured"] >= 0.95 and r["rel_err"] <= 0.05 and r["wall_ratio_cadence"] <= 1.5:
            chosen = mm
            break
    cap = max((r["arms"]["E1"]["mass_captured"] for r in rows.values()), default=0.0)
    return {
        "chosen_m": chosen,
        "mass_ceiling_E1": cap,
        "verdict": (
            f"PROCEED with m={chosen} (mass_captured >= 0.95, relerr <= 5%, cadence wall <= 1.5x)"
            if chosen
            else "CLOSE: no m reaches mass 0.95 (ceiling "
            f"{cap:.4f}); index quality is the lever; N-LSA native training is the next gate"
        ),
    }


def gate_table(results, args) -> dict:
    if not results.get("spans"):
        return {}
    r = results["spans"][str(max(args.span_list))]
    gts = {}
    for arm in ("E1", "E2"):
        a = r["arms"][arm]
        gts[arm] = {
            # section 5 gates
            "needle_ge_18_20": a["needle_hits"] >= 18,
            "recall_at_32_ge_19_20": a["needle_hits"] >= 19,
            "captured_needle_mass_ge_0.90": a["recall"] >= 0.90,
            "needle_mass_full_ge_0.90": a["mass_mean"] >= 0.90,
            "index_scan_le_10pct": a["scan_frac_doc"] <= 0.10,
            "vram_le_2GB": results["vram"]["gate_pass"],
            "wall_le_1.5x_E0": a["wall_ratio_vs_E0"] <= 1.5,
            "wall_cadence_le_1.5x_E0": a["wall_ratio_cadence"] <= 1.5,
            "needle_deleted_le_1_20": a["controls_frac"]["deleted"] <= 0.05,
            "shuffled_position_le_2_20": a["controls_frac"]["shuffled"] <= 0.10,
            "causality_bit_identical": results["causality"]["pass"],
            # experiment 2 addendum gates
            "prune_perhead_ge_50pct": a["prune_frac_perhead"] >= 0.50,
            "prune_global_ge_50pct": a["prune_frac_global"] >= 0.50,
            "zero_recall_loss_vs_exhaustive": a["bnb_mismatch"] == 0,
            "output_rel_err_le_5pct": a["rel_err"] <= 0.05,
            "needle_mass_sel_ge_0.95": a["mass_sel_renorm"] >= 0.95,
            "cadence_recall_ge_18_20": a["needle_hits_cadence"] >= 18,
        }
        primary = (
            "prune_perhead_ge_50pct",
            "zero_recall_loss_vs_exhaustive",
            "output_rel_err_le_5pct",
            "needle_mass_sel_ge_0.95",
            "wall_cadence_le_1.5x_E0",
            "cadence_recall_ge_18_20",
            "needle_deleted_le_1_20",
            "shuffled_position_le_2_20",
            "causality_bit_identical",
            "vram_le_2GB",
            "index_scan_le_10pct",
        )
        gts[arm]["PASS_ALL"] = all(gts[arm][k] for k in primary)
        gts[arm]["kill_wall_gt_2x"] = a["wall_ratio_cadence"] > 2.0
        gts[arm]["kill_recall_lt_16_20"] = min(a["needle_hits"], a["needle_hits_cadence"]) < 16
    return gts


def fmt_report(results, args) -> str:
    lines = []
    sp = results.get("spans", {})
    lines.append(
        f"capture: {results['capture']['source']}; "
        f"verify_maxdiff={results['capture']['verify_maxdiff']:.2e}"
    )
    lines.append("span arm   rec(cad)  mass_full mass_sel relerr   scan   wall(q/cad) prune(ph/gl)")
    for T in sorted(sp, key=int):
        r = sp[T]
        for arm in ("E0", "E1", "E2"):
            a = r["arms"][arm]
            if arm == "E0":
                lines.append(
                    f"{int(T) // 1024:>4}k E0    0/20      0.000     0.000   "
                    f"{a['rel_err']:.4f}  {100 * a['scan_frac_doc']:>5.1f}%  1.00/1.00      -"
                )
                continue
            lines.append(
                f"{int(T) // 1024:>4}k {arm}  "
                f"{a['needle_hits']:>2}/20({a['needle_hits_cadence']:>2}) "
                f"{a['mass_mean']:.3f}     {a['mass_sel_renorm']:.3f}   {a['rel_err']:.4f} "
                f"{100 * a['scan_frac_doc']:>5.1f}%  "
                f"{a['wall_ratio_vs_E0']:.2f}/{a['wall_ratio_cadence']:.2f} "
                f"{a['prune_frac_perhead']:.2f}/{a['prune_frac_global']:.2f}"
            )
    if results.get("m_sweep"):
        lines.append("m    recall mass_cap needle_sh relerr  cadence  scan  ctl(del/shuf)")
        for mm, rr in sorted(results["m_sweep"].items(), key=lambda kv: int(kv[0])):
            a = rr["arms"]["E1"]
            ctl = a["controls_frac"]
            lines.append(
                f"{mm:<4} {a['needle_hits']:>5}/20 {a['mass_captured']:.4f} "
                f"{a['mass_sel_renorm']:.4f}   {a['rel_err']:.4f} {a['wall_ratio_cadence']:.3f} "
                f"{100 * a['scan_frac_doc']:>5.1f}% {ctl['deleted']:.2f}/{ctl['shuffled']:.2f}"
            )
        d = results["m_sweep_decision"]
        lines.append(f"chosen m: {d['chosen_m']} | {d['verdict']}")
    if "variants_run" in results:
        lines.append("variant           visited recall  mass   relerr cadence ctl(del/shuf) gate")
        for k, r in results["variants_run"]["variants"].items():
            ctl = r["controls_frac"] or {}
            lines.append(
                f"{k:<16} {100 * r['visited_frac']:>6.2f}% {r['recall']:>6.2f} "
                f"{r['mass_sel']:.4f} {r['rel_err']:.4f} {r['cadence_wall']:.4f} "
                f"{ctl.get('deleted', 0):.2f}/{ctl.get('shuffled', 0):.2f}   {r['gates_pass']}"
            )
        lines.append(f"best: {results['variants_run']['best']}")
    for arm in ("E1", "E2"):
        if arm not in results.get("gates", {}):
            continue
        g = results["gates"][arm]
        lines.append(f"{arm}: PASS_ALL={g['PASS_ALL']}")
        lines.append("  " + " ".join(f"{k}={g[k]}" for k in g if k != "PASS_ALL"))
    c = results["causality"]
    lines.append(
        f"causality: sel={c['selected_equal']} p={c['probabilities_equal']} "
        f"out={c['output_equal']} ({c['n_selected']} blocks)"
    )
    lines.append(f"VRAM: {results['vram']['peak_gib']:.3f} GiB ({results['vram']['device']})")
    d = results["distill"]
    lines.append(
        f"distill: {d['steps']} steps loss {d['loss_first']:.4f}->{d['loss_last']:.4f} "
        f"{d['wall_s']:.1f}s"
    )
    lines.append(f"verdict: {results['verdict']}")
    return "\n".join(lines)


def verdict(results, args) -> str:
    if results.get("m_sweep_decision"):
        return results["m_sweep_decision"]["verdict"]
    if "variants_run" in results:
        return results["variants_run"]["verdict"]
    g = results["gates"]["E2"]
    if g["kill_wall_gt_2x"] or g["kill_recall_lt_16_20"] or not g["causality_bit_identical"]:
        return "KILL (wall>2x, recall<16/20 or causality)"
    if g["PASS_ALL"]:
        return "PASS (E2 addendum gates met at 256k; next: 4-layer D0 + end-to-end NIAH)"
    failed = [
        k
        for k in (
            "prune_perhead_ge_50pct",
            "output_rel_err_le_5pct",
            "needle_mass_sel_ge_0.95",
            "wall_cadence_le_1.5x_E0",
            "cadence_recall_ge_18_20",
        )
        if not g[k]
    ]
    return f"HOLD (E2 addendum gates not met: {', '.join(failed)})"


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# MSA2 trained-indexer mode (--msa2idx): DECISIVE PROBE, exp5.
# Hypothesis: the 0.838 mass ceiling was untrained index quality. Test the
# indexer half of MSA2 (arXiv:2612.07395) faithfully with main q/k/v frozen:
# TRAIN only indexer parameters on captured windows, supervision = exact-
# attention far-block masses. No src/ edits; existing arms above untouched.
#
# DESIGN pins (fixed before any training or eval result):
# - Layer L11 raw pre-RoPE replay of /tmp/opencode/lsa_msa2_qkv_262k_real.pt
#   (262144 tokens, 2 KV heads x 64, 12 query heads, 16387 captured queries),
#   same replay space as exp1-4 and the SGF modes. No RoPE anywhere.
# - Indexer per KV group g in {0,1} (shared-KV MQA shape):
#   iq_g = Wq_g @ qbar_g, qbar_g = mean of the group's 6 query heads;
#   ik_g(t) = Wk_g @ k_g(t); Wq_g, Wk_g: [64,64] each, c_I = 64, no bias.
#   Pool 4:1 (softmax pool per doc section 2.4 adapted to 4-token groups):
#   each group of 4 consecutive token index keys pools to one subkey with
#   weights softmax_j((p_g.ik_j)/(tau_g*sqrt(64))); probe p_g [64] and
#   tau_g = exp(logtau_g) are trained; p init 0 (uniform), logtau init 0.
#   Block score s_g(b) = max over the block's 16 pooled subkeys of iq_g.sub
#   (Max-Max, exp-free) + log(1+64) mass bias (constant for complete blocks).
# - Selection: far blocks only (complete 64-blocks ending at or before
#   eff_start(t) = ((t+1-8192)//64)*64); fusion score = mean_g softmax(s_g)
#   over far blocks; top-m (m=32) by fusion score, ties by lower block id.
#   Selected blocks are read with EXACT kv (renormalised softmax over
#   window union selected tokens), main branch frozen.
# - Loss (ONE, named): far block-mass cross-entropy
#   L = mean_g CE(P_g^far || softmax(s_g^far)), P_g^far = exact block mass
#   of group g (scale 64^-0.5, raw) renormalised over far blocks.
# - Optimizer: AdamW lr 1e-3 cosine to 0 over 3000 steps, wd 0.01, batch 8.
#   Init W ~ randn/64 (entry std), seeded; T0 = same init frozen (0 steps),
#   T1 = trained from that init. Device: GPU cuda:0 iff poll shows <2 GiB
#   foreign use, else CPU (stated in artifacts).
# - Split by token offset at 131072: TRAIN queries are captured positions in
#   [32768, 131072) (seeded subsample 2048); EVAL queries are >= 258048
#   (real segments) and the last captured query (synthetic). Disjoint.
# - Synthetic needle replicates exp1-4 construction (20 eps, depth 0.5,
#   cosine 0.9, median block-mean norm) except the query is the last
#   captured position 262129 because the real cache has no query at 262143
#   (forced deviation, stated). Real segments replicate the SGF-real
#   protocol exactly (candidates in last 4096, top far sliding 64-segment
#   by mean-head mass, qualify >= 0.20, cap 32 evenly spaced).
# - Wall on CPU 4 threads: per-query = selection + selected exact attn;
#   cadence-64 = selected attn + selection/64, both vs E0 window attn.
#   Pooled subkey build is a cached index write, reported separately.
# - Limitations: single layer; no 2-layer lookahead (index query reads the
#   same layer's captured q, not h_{n-2}); frozen main branch (indexer-only
#   training, NOT joint end-to-end); raw replay has no RoPE rotations.
# --------------------------------------------------------------------------

IDX_GROUPS = 2
IDX_DIM = 64
POOL_GROUP = 4
SUB_PER_BLOCK = BLOCK // POOL_GROUP


def msa2idx_init_params(seed: int) -> dict:
    import torch

    gen = torch.Generator().manual_seed(seed)
    params = {
        "wq": torch.nn.Parameter(torch.randn(IDX_GROUPS, IDX_DIM, IDX_DIM, generator=gen) / 64.0),
        "wk": torch.nn.Parameter(torch.randn(IDX_GROUPS, IDX_DIM, IDX_DIM, generator=gen) / 64.0),
        "probe": torch.nn.Parameter(torch.zeros(IDX_GROUPS, IDX_DIM)),
        "logtau": torch.nn.Parameter(torch.zeros(IDX_GROUPS)),
    }
    return params


def msa2idx_pool_subkeys(wk, probe, tau, k_tokens):
    """k_tokens [T,G,64] -> pooled subkeys [T//4,G,64] (softmax pool 4:1)."""
    import torch

    t4 = (k_tokens.shape[0] // POOL_GROUP) * POOL_GROUP
    ik = torch.einsum("tgd,gcd->tgc", k_tokens[:t4], wk)
    sub = ik.reshape(t4 // POOL_GROUP, POOL_GROUP, IDX_GROUPS, IDX_DIM)
    logits = torch.einsum("gc,ntgc->ntg", probe, sub) / (tau * math.sqrt(IDX_DIM))
    w = torch.softmax(logits, dim=1)
    return torch.einsum("ntg,ntgc->ngc", w, sub)


def msa2idx_block_scores(wq, subkeys, qbar):
    """qbar [B,G,64], subkeys [nb*16,G,64] -> block scores [B,nb,G] (Max-Max)."""
    import torch

    iq = torch.einsum("bgd,gcd->bgc", qbar, wq)
    ss = torch.einsum("bgc,sgc->bsg", iq, subkeys)
    nb = subkeys.shape[0] // SUB_PER_BLOCK
    s = ss[:, : nb * SUB_PER_BLOCK].reshape(qbar.shape[0], nb, SUB_PER_BLOCK, IDX_GROUPS)
    return s.max(dim=2).values + math.log1p(BLOCK)


def msa2idx_select(scores_nb_g: np.ndarray, m: int) -> np.ndarray:
    """Top-m far blocks by mean-group softmax fusion; ties by lower block id."""
    s = scores_nb_g - scores_nb_g.max(axis=0, keepdims=True)
    p = np.exp(s)
    p /= p.sum(axis=0, keepdims=True)
    fused = p.mean(axis=1)
    order = np.argsort(-fused, kind="stable")
    return np.sort(order[:m])


def msa2idx_eff_start(t: int, window: int) -> int:
    return ((t + 1 - window) // BLOCK) * BLOCK


def msa2idx_teacher_p(kt, q, t: int, window: int) -> np.ndarray:
    """Exact far-block mass per KV group for one query; kt torch [T,2,64]."""
    import torch

    eff = msa2idx_eff_start(t, window)
    nb = eff // BLOCK
    out = np.zeros((nb, IDX_GROUPS), dtype=np.float32)
    qt = torch.from_numpy(np.asarray(q, dtype=np.float32)).to(kt.device)
    for g in range(IDX_GROUPS):
        logits = kt[: t + 1, g] @ qt[g * 6 : (g + 1) * 6].T
        probs = torch.softmax(logits * (64**-0.5), dim=0).mean(dim=1)
        mass = probs[:eff].reshape(nb, BLOCK).sum(dim=1).detach().cpu().numpy()
        tot = float(mass.sum())
        out[:, g] = mass / tot if tot > 0 else 1.0 / nb
    return out


def msa2idx_train(args, cap, train_pos, teacher, params, dev) -> tuple[dict, list]:
    """Train indexer only: far block-mass CE, AdamW 1e-3 cosine (pinned)."""
    import torch

    torch.manual_seed(args.seed + 7)
    params = {k: v.detach().clone().to(dev).requires_grad_(True) for k, v in params.items()}
    plist = list(params.values())
    opt = torch.optim.AdamW(plist, lr=args.idx_lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.idx_steps)
    kt = torch.from_numpy(cap["raw_k"]).to(dev)
    qbar_all = np.stack(
        [
            cap["q_at"][int(p)].astype(np.float32).reshape(IDX_GROUPS, 6, IDX_DIM).mean(axis=1)
            for p in train_pos
        ]
    )
    qbar_t = torch.from_numpy(qbar_all).to(dev)
    nbs = np.array([len(x) for x in teacher])
    rng = np.random.default_rng(args.seed + 99)
    order = rng.permutation(len(train_pos))
    ptr = 0
    curve: list[dict] = []

    def run_batch(idxs, train: bool):
        tmax = int(max(int(train_pos[i]) for i in idxs)) + 1
        t4 = (tmax // POOL_GROUP) * POOL_GROUP
        tau = torch.exp(params["logtau"])
        sub = msa2idx_pool_subkeys(params["wk"], params["probe"], tau, kt[:t4])
        s = msa2idx_block_scores(params["wq"], sub, qbar_t[torch.as_tensor(idxs, device=dev)])
        nbmax = s.shape[1]
        bidx = torch.arange(nbmax, device=dev)[None, :, None]
        nbq = torch.as_tensor(nbs[idxs], device=dev)[:, None, None]
        s_masked = s.masked_fill(bidx >= nbq, -1e30)
        ppad = torch.zeros(len(idxs), nbmax, IDX_GROUPS, device=dev)
        for r, i in enumerate(idxs):
            ppad[r, : len(teacher[i])] = torch.from_numpy(teacher[i]).to(dev)
        logp = torch.log_softmax(s_masked, dim=1)
        loss = -(ppad * logp).sum(dim=1).mean()
        with torch.no_grad():
            s_np = s.detach().cpu().numpy()
            rec = 0.0
            for r, i in enumerate(idxs):
                sel = msa2idx_select(s_np[r, : nbs[i]], args.m)
                rec += float(teacher[i][sel].mean(axis=1).sum())
            rec /= len(idxs)
        if train:
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        return float(loss.detach()), rec

    def next_batch():
        nonlocal ptr, order
        idxs = []
        while len(idxs) < args.idx_batch:
            take = min(args.idx_batch - len(idxs), len(order) - ptr)
            idxs.extend(int(i) for i in order[ptr : ptr + take])
            ptr += take
            if ptr >= len(order):
                order = rng.permutation(len(train_pos))
                ptr = 0
        return idxs

    t0 = time.time()
    for step in range(args.idx_steps + 1):
        idxs = next_batch()
        if step % 250 == 0 or step == args.idx_steps:
            loss_v, rec_v = run_batch(idxs, train=False)
            curve.append(
                {
                    "step": int(step),
                    "loss_ce_far": loss_v,
                    "recall_mass_fusion_at_m_batch": rec_v,
                }
            )
            print(
                f"[msa2idx train] step {step}/{args.idx_steps} "
                f"loss={loss_v:.4f} recall_mass@32(batch)={rec_v:.4f}",
                flush=True,
            )
            if step == args.idx_steps:
                break
        run_batch(idxs, train=True)
    info = {
        "steps": int(args.idx_steps),
        "batch": int(args.idx_batch),
        "lr": float(args.idx_lr),
        "optimizer": "AdamW wd=0.01, cosine to 0",
        "loss": "far block-mass CE: mean_g CE(P_g^far || softmax(s_g^far))",
        "wall_s": time.time() - t0,
        "n_train_queries_used": len(train_pos),
        "tau_final": [float(x) for x in torch.exp(params["logtau"].detach()).cpu()],
        "probe_norm_final": [float(x) for x in params["probe"].detach().cpu().norm(dim=1)],
    }
    return {k: v.detach().cpu().clone() for k, v in params.items()}, curve, info


def msa2idx_manual_out(q, k_tok, v_tok):
    """Exact GQA attention over tokens [n,2,64] by grouped matmul (timed path).

    Uniform for E0 (window slice) and indexer arms (gathered union); no
    LSMQA kernel exists, so the wall gate uses one like-for-like CPU path.
    """
    import torch

    qt = torch.from_numpy(np.asarray(q, dtype=np.float32))
    logits = torch.empty(k_tok.shape[0], 12)
    for j in range(2):
        logits[:, j * 6 : (j + 1) * 6] = k_tok[:, j] @ qt[j * 6 : (j + 1) * 6].T
    p = torch.softmax(logits * (64**-0.5), dim=0)
    out = np.empty((12, 64), dtype=np.float32)
    for j in range(2):
        out[j * 6 : (j + 1) * 6] = (p[:, j * 6 : (j + 1) * 6].T @ v_tok[:, j]).numpy()
    return out


def msa2idx_needle_share(q, k_tok, v_tok, rows):
    """Needle mass inside the selected set (diagnostic, untimed)."""
    import torch

    qt = torch.from_numpy(np.asarray(q, dtype=np.float32))
    logits = torch.empty(k_tok.shape[0], 12)
    for j in range(2):
        logits[:, j * 6 : (j + 1) * 6] = k_tok[:, j] @ qt[j * 6 : (j + 1) * 6].T
    p = torch.softmax(logits * (64**-0.5), dim=0)
    return float(p[rows].sum(0).mean()) if len(rows) else 0.0


def msa2idx_subkeys_cpu(params_cpu, k_np):
    import torch

    tau = torch.exp(params_cpu["logtau"])
    kt = torch.from_numpy(np.asarray(k_np, dtype=np.float32))
    with torch.no_grad():
        return msa2idx_pool_subkeys(params_cpu["wk"], params_cpu["probe"], tau, kt)


def msa2idx_select_timed(params_cpu, subkeys, q, nb, m):
    import torch

    qbar = np.asarray(q, dtype=np.float32).reshape(IDX_GROUPS, 6, IDX_DIM).mean(axis=1)
    qt = torch.from_numpy(qbar)[None]
    with torch.no_grad():
        t0 = time.perf_counter()
        s = msa2idx_block_scores(params_cpu["wq"], subkeys, qt)[0].numpy()
        sel = msa2idx_select(s[:nb], m)
        return sel, time.perf_counter() - t0


def msa2idx_eval_synthetic(args, cap, arm_params) -> dict:
    """Exp1-4 needle protocol at 256k; query = last captured position (262129).

    Arms are interleaved per episode for wall timing (drift hits all arms
    equally); timed attn = gather + manual grouped-matmul attention over the
    union token set (E0: contiguous window slice, same manual path).
    """
    import torch

    t_end = int(cap["qpos"].max()) + 1
    tq = t_end - 1
    q = cap["q_at"][tq]
    eff_start = ((t_end - args.window) // BLOCK) * BLOCK
    n_dist = eff_start // BLOCK
    b0 = (262144 // 2) // BLOCK
    km = cap["k_mem"][:t_end]
    vv = cap["vv"][:t_end]
    tk, tv = cap["tk"], cap["tv"]
    kmean = km[:eff_start].reshape(n_dist, BLOCK, km.shape[1]).mean(1)
    nscale = float(np.median(np.linalg.norm(kmean, axis=1)))
    qm = member_query(q)
    seed = args.seed + 262144 * 10
    episodes = []
    for ep in range(args.needles):
        rng = np.random.default_rng([seed, ep])
        base = needle_base(qm, rng)
        episodes.append(needle_tokens(base, rng, args.needle_noise, nscale))
    sub_base, build_s = {}, {}
    for arm in ("T0", "T1"):
        tb = time.perf_counter()
        sub_base[arm] = msa2idx_subkeys_cpu(arm_params[arm], cap["raw_k"][:eff_start])
        build_s[arm] = time.perf_counter() - tb
    msa2idx_manual_out(q, tk[eff_start:t_end], tv[eff_start:t_end])  # warmup, untimed
    acc = {
        a: {
            "hits": 0,
            "deleted": 0,
            "cap": [],
            "rel": [],
            "mf": [],
            "nm": [],
            "t_attn": [],
            "t_sel": [],
            "records": [],
        }
        for a in ("E0", "T0", "T1")
    }
    for ep, ntok in enumerate(episodes):
        mass_full, o_full, _, p_full = full_softmax(q, km, vv, ntok, b0)
        ntok_t = torch.from_numpy(ntok.astype(np.float32).reshape(BLOCK, 2, IDX_DIM))
        ta = time.perf_counter()
        o_win = msa2idx_manual_out(q, tk[eff_start:t_end], tv[eff_start:t_end])
        acc["E0"]["t_attn"].append(time.perf_counter() - ta)
        acc["E0"]["rel"].append(rel_out_err(o_win, o_full))
        acc["E0"]["mf"].append(mass_full)
        acc["E0"]["cap"].append(float(p_full[eff_start:t_end].sum(0).mean()))
        acc["E0"]["records"].append(
            {
                "ep": ep,
                "hit": 0,
                "rel_err": acc["E0"]["rel"][-1],
                "captured": acc["E0"]["cap"][-1],
                "mass_full": mass_full,
            }
        )
        for arm in ("T0", "T1"):
            prm = arm_params[arm]
            sub = sub_base[arm].clone()
            with torch.no_grad():
                pooled = msa2idx_pool_subkeys(
                    prm["wk"], prm["probe"], torch.exp(prm["logtau"]), ntok_t
                )
            sub[b0 * SUB_PER_BLOCK : (b0 + 1) * SUB_PER_BLOCK] = pooled
            sel, dt = msa2idx_select_timed(prm, sub, q, n_dist, args.m)
            acc[arm]["t_sel"].append(dt)
            idx = np.concatenate(
                [np.arange(eff_start, t_end)] + [np.arange(b * BLOCK, (b + 1) * BLOCK) for b in sel]
            )
            rows = np.flatnonzero((idx >= b0 * BLOCK) & (idx < (b0 + 1) * BLOCK))
            ta = time.perf_counter()
            k_tok = tk.index_select(0, torch.from_numpy(idx))
            if len(rows):
                offs = torch.from_numpy((idx[rows] - b0 * BLOCK).astype(np.int64))
                k_tok[torch.from_numpy(rows.astype(np.int64))] = ntok_t[offs]
            v_tok = tv.index_select(0, torch.from_numpy(idx))
            o_sel = msa2idx_manual_out(q, k_tok, v_tok)
            acc[arm]["t_attn"].append(time.perf_counter() - ta)
            nm = msa2idx_needle_share(q, k_tok, v_tok, torch.from_numpy(rows.astype(np.int64)))
            hit = int(b0 in sel)
            acc[arm]["hits"] += hit
            cap_m = float(p_full[idx].sum(0).mean())
            rel = rel_out_err(o_sel, o_full)
            sel_d, _ = msa2idx_select_timed(prm, sub_base[arm], q, n_dist, args.m)
            dh = int(b0 in sel_d)
            acc[arm]["deleted"] += dh
            acc[arm]["cap"].append(cap_m)
            acc[arm]["rel"].append(rel)
            acc[arm]["mf"].append(mass_full)
            acc[arm]["nm"].append(nm)
            acc[arm]["records"].append(
                {
                    "ep": ep,
                    "hit": hit,
                    "deleted_hit": dh,
                    "mass_full": mass_full,
                    "captured": cap_m,
                    "needle_share_renorm": nm,
                    "rel_err": rel,
                }
            )
    arms: dict = {}
    e0_attn = float(np.mean(acc["E0"]["t_attn"]))
    for arm in ("E0", "T0", "T1"):
        a = acc[arm]
        attn_mean = float(np.mean(a["t_attn"]))
        sel_mean = float(np.mean(a["t_sel"])) if a["t_sel"] else 0.0
        recs = a["records"]
        arms[arm] = {
            "needle_hits": a["hits"],
            "deleted_hits": a["deleted"] if arm != "E0" else None,
            "records": recs,
            "mass_full_mean": float(np.mean(a["mf"])),
            "captured_mean": float(np.mean(a["cap"])),
            "rel_err_mean": float(np.mean(a["rel"])),
            "attn_s_mean": attn_mean,
            "sel_s_mean": sel_mean,
            "subkey_build_s": build_s.get(arm, 0.0),
            "wall_ratio_per_query_vs_E0": (attn_mean + sel_mean) / e0_attn,
            "wall_ratio_cadence64_vs_E0": (attn_mean + sel_mean / BLOCK) / e0_attn,
        }
        if arm != "E0" and a["hits"]:
            arms[arm]["needle_share_renorm_mean_hits"] = float(
                np.mean([r["needle_share_renorm"] for r in recs if r["hit"]])
            )
    return {
        "T_nominal": 262144,
        "T_used": int(t_end),
        "query_pos": int(tq),
        "eff_start": int(eff_start),
        "n_far_blocks": int(n_dist),
        "needle_block": int(b0),
        "arms": arms,
    }


def msa2idx_exact_mean_probs(q, p, kt, vt) -> np.ndarray:
    import torch

    logits = torch.empty(p + 1, 12)
    qt = torch.from_numpy(np.asarray(q, dtype=np.float32))
    for j in range(2):
        logits[:, j * 6 : (j + 1) * 6] = (
            kt[: p + 1, j * 64 : (j + 1) * 64] @ qt[j * 6 : (j + 1) * 6].T
        )
    return torch.softmax(logits * (64**-0.5), dim=0).numpy().mean(axis=1).astype(np.float32)


def msa2idx_eval_real(args, cap, arm_params) -> dict:
    """SGF-real protocol at 256k (identical screening) with indexer arms.

    Arms interleaved per query for wall timing; timed attn = gather + manual
    grouped-matmul attention (E0: contiguous window slice, same path).
    """
    import torch

    kt = torch.from_numpy(cap["k_mem"])
    vt = torch.from_numpy(cap["vv"])
    tk, tv = cap["tk"], cap["tv"]
    cand = [int(p) for p in cap["qpos"] if 262144 - 4096 <= int(p) < 262144]
    screened = []
    for p in cand:
        seg, mass, far, o_full = sgf_real_exact(cap["q_at"][p], p, kt, vt)
        screened.append(
            {
                "p": p,
                "seg": seg,
                "exact_mass": mass,
                "far_mass": far,
                "o_full": o_full,
                "q": cap["q_at"][p],
            }
        )
    qualifying = [s for s in screened if s["exact_mass"] >= args.real_min_mass]
    if len(qualifying) <= args.real_cap:
        run_q = qualifying
        rule = "all qualifying"
    else:
        idxs = np.unique(np.round(np.linspace(0, len(qualifying) - 1, args.real_cap)).astype(int))
        run_q = [qualifying[int(i)] for i in idxs]
        rule = "evenly spaced subsample of qualifying, position order (runtime cap)"
    out = {
        "n_screened": len(screened),
        "n_qualifying": len(qualifying),
        "n_run": len(run_q),
        "run_selection_rule": rule,
        "screened_mass_percentiles": {
            f"p{q}": float(np.percentile([s["exact_mass"] for s in screened], q))
            for q in (0, 50, 90, 100)
        }
        if screened
        else {},
        "arms": {},
    }
    print(
        f"[msa2idx real] screened={len(screened)} qualifying={len(qualifying)} run={len(run_q)}",
        flush=True,
    )
    if len(run_q) < 10:
        out["status"] = "NOT_RUN-THIN"
        return out
    out["status"] = "OK"
    sub_all, build_s = {}, {}
    for arm in ("T0", "T1"):
        tb = time.perf_counter()
        sub_all[arm] = msa2idx_subkeys_cpu(arm_params[arm], cap["raw_k"])
        build_s[arm] = time.perf_counter() - tb
    acc = {a: {"records": [], "t_attn": [], "t_sel": []} for a in ("E0", "T0", "T1")}
    for r0 in run_q:
        p = int(r0["p"])
        seg_a, seg_b = int(r0["seg"]), int(r0["seg"]) + BLOCK
        seg_rows = np.arange(seg_a, seg_b)
        m_mean = msa2idx_exact_mean_probs(r0["q"], p, kt, vt)
        exact_mass = float(r0["exact_mass"])
        eff = msa2idx_eff_start(p, args.window)
        nb = eff // BLOCK
        win_idx = np.arange(eff, p + 1)

        def ratio_of(idxs, m_mean=m_mean, seg_rows=seg_rows, exact_mass=exact_mass):
            return float(m_mean[idxs][np.isin(idxs, seg_rows)].sum() / exact_mass)

        ta = time.perf_counter()
        o_e0 = msa2idx_manual_out(r0["q"], tk[eff : p + 1], tv[eff : p + 1])
        acc["E0"]["t_attn"].append(time.perf_counter() - ta)
        acc["E0"]["records"].append(
            {
                "p": p,
                "seg_start": seg_a,
                "exact_seg_mass": exact_mass,
                "captured_ratio": ratio_of(win_idx),
                "rel_err": float(rel_out_err(o_e0, r0["o_full"])),
                "deleted_ratio": None,
                "deleted_hit": None,
            }
        )
        for arm in ("T0", "T1"):
            prm = arm_params[arm]
            sub = sub_all[arm][: nb * SUB_PER_BLOCK]
            sel, dt = msa2idx_select_timed(prm, sub, r0["q"], nb, args.m)
            acc[arm]["t_sel"].append(dt)
            idx = np.concatenate([win_idx] + [np.arange(b * BLOCK, (b + 1) * BLOCK) for b in sel])
            ta = time.perf_counter()
            idx_t = torch.from_numpy(idx)
            o_sel = msa2idx_manual_out(
                r0["q"], tk.index_select(0, idx_t), tv.index_select(0, idx_t)
            )
            acc[arm]["t_attn"].append(time.perf_counter() - ta)
            sub_del = sub.clone()
            s0, s1 = seg_a // POOL_GROUP, (seg_b - 1) // POOL_GROUP
            tok = cap["raw_k"][s0 * POOL_GROUP : (s1 + 1) * POOL_GROUP].copy()
            pos = np.arange(s0 * POOL_GROUP, (s1 + 1) * POOL_GROUP)
            tok[(pos >= seg_a) & (pos < seg_b)] = 0.0
            with torch.no_grad():
                pooled = msa2idx_pool_subkeys(
                    prm["wk"],
                    prm["probe"],
                    torch.exp(prm["logtau"]),
                    torch.from_numpy(tok.astype(np.float32)),
                )
            sub_del[s0 : s1 + 1] = pooled
            sel_d, _ = msa2idx_select_timed(prm, sub_del, r0["q"], nb, args.m)
            idx_d = np.concatenate(
                [win_idx] + [np.arange(b * BLOCK, (b + 1) * BLOCK) for b in sel_d]
            )
            ratio_d = ratio_of(idx_d)
            sel_set = {int(x) for x in sel}
            acc[arm]["records"].append(
                {
                    "p": p,
                    "seg_start": seg_a,
                    "exact_seg_mass": exact_mass,
                    "captured_ratio": ratio_of(idx),
                    "rel_err": float(rel_out_err(o_sel, r0["o_full"])),
                    "seg_blocks": [seg_a // BLOCK, (seg_a + BLOCK - 1) // BLOCK],
                    "seg_block_selected": [
                        seg_a // BLOCK in sel_set,
                        (seg_a + BLOCK - 1) // BLOCK in sel_set,
                    ],
                    "deleted_ratio": ratio_d,
                    "deleted_hit": int(ratio_d >= 0.5),
                }
            )
    e0_attn = float(np.mean(acc["E0"]["t_attn"]))
    for arm in ("E0", "T0", "T1"):
        a = acc[arm]
        records = a["records"]
        ratios = np.array([r["captured_ratio"] for r in records])
        rels = np.array([r["rel_err"] for r in records])
        attn_mean = float(np.mean(a["t_attn"]))
        sel_mean = float(np.mean(a["t_sel"])) if a["t_sel"] else 0.0
        arm_out = {
            "queries": records,
            "n_run": len(records),
            "median_captured_ratio": float(np.median(ratios)),
            "mean_captured_ratio": float(ratios.mean()),
            "median_rel_err": float(np.median(rels)),
            "mean_rel_err": float(rels.mean()),
            "attn_s_mean": attn_mean,
            "sel_s_mean": sel_mean,
            "subkey_build_s": build_s.get(arm, 0.0),
            "wall_ratio_per_query_vs_E0": (attn_mean + sel_mean) / e0_attn,
            "wall_ratio_cadence64_vs_E0": (attn_mean + sel_mean / BLOCK) / e0_attn,
        }
        if arm != "E0":
            arm_out["deleted_hits"] = int(sum(r["deleted_hit"] for r in records))
            arm_out["median_deleted_ratio"] = float(
                np.median([r["deleted_ratio"] for r in records])
            )
        out["arms"][arm] = arm_out
    return out


def msa2idx_gates(results, args) -> tuple[dict, str]:
    synth = results["synthetic_256k"]
    real = results["real_256k"]
    t1s, t1r = synth["arms"]["T1"], real.get("arms", {}).get("T1")
    thin = real.get("status") != "OK" or t1r is None
    n_run = int(real.get("n_run", 0))
    del_allowed = max(1, int(0.05 * n_run)) if n_run else 0
    cad = max(
        t1s.get("wall_ratio_cadence64_vs_E0", 99.0),
        (t1r or {}).get("wall_ratio_cadence64_vs_E0", 99.0),
    )
    gates = {
        "real_median_captured_ge_095": None if thin else bool(t1r["median_captured_ratio"] >= 0.95),
        "real_median_relerr_le_005": None if thin else bool(t1r["median_rel_err"] <= 0.05),
        "synthetic_needle_ge_18_of_20": bool(t1s["needle_hits"] >= 18),
        "synthetic_deleted_collapse_ge_19_of_20": bool(
            args.needles - int(t1s["deleted_hits"] or 0) >= 19
        ),
        "real_deleted_hits_le_max1_5pct": None
        if thin
        else bool(t1r["deleted_hits"] <= del_allowed),
        "cadence64_wall_le_1p5": bool(cad <= 1.5),
        "cadence64_T1_max_synth_real": float(cad),
        "n_real_run": n_run,
        "real_deleted_allowed": del_allowed,
    }
    if thin:
        return gates, "THIN"
    if all(v for v in gates.values() if isinstance(v, bool)):
        return gates, "TRAINED-INDEXER-PASS"
    if not (gates["real_median_captured_ge_095"] and gates["real_median_relerr_le_005"]):
        return gates, "TRAINED-INDEXER-DEAD"
    return gates, "THIN"


def msa2idx_fmt_report(results, args) -> str:
    lines = ["MSA2 trained indexer probe (exp5) @256k, L11 raw replay", ""]
    lines.append("training curve (batch recall = far teacher mass in fusion top-m):")
    for c in results["training"]["curve"]:
        lines.append(
            f"  step {c['step']:>5} loss_ce={c['loss_ce_far']:.4f} "
            f"recall_mass@32={c['recall_mass_fusion_at_m_batch']:.4f}"
        )
    lines.append("")
    s = results["synthetic_256k"]
    lines.append(f"synthetic needle (query@{s['query_pos']}, {args.needles} eps, depth 0.5):")
    lines.append("  arm  hits  deleted  captured  relerr  wall_perq  wall_cad64")
    for arm in ("E0", "T0", "T1"):
        a = s["arms"][arm]
        lines.append(
            f"  {arm:<4} {a['needle_hits']:>2}/20  {a['deleted_hits']!s:>7}  "
            f"{a['captured_mean']:.4f}  {a['rel_err_mean']:.4f}  "
            f"{a['wall_ratio_per_query_vs_E0']:.2f}  {a['wall_ratio_cadence64_vs_E0']:.2f}"
        )
    r = results["real_256k"]
    lines.append(
        f"real far segments: screened={r['n_screened']} qualifying={r['n_qualifying']} "
        f"run={r['n_run']} status={r.get('status')}"
    )
    lines.append("  arm  med_captured  med_relerr  del_hits  wall_perq  wall_cad64")
    for arm in ("E0", "T0", "T1"):
        a = r.get("arms", {}).get(arm)
        if a is None:
            continue
        lines.append(
            f"  {arm:<4} {a['median_captured_ratio']:.4f}  {a['median_rel_err']:.4f}  "
            f"{a.get('deleted_hits', '-')}  {a['wall_ratio_per_query_vs_E0']:.2f}  "
            f"{a['wall_ratio_cadence64_vs_E0']:.2f}"
        )
    lines.append("")
    lines.append(f"gates: {json.dumps(results['gates'], indent=1)}")
    lines.append(f"verdict: {results['verdict']}")
    return "\n".join(lines) + "\n"


def run_msa2idx(args) -> None:
    import shutil

    import torch

    torch.set_num_threads(args.threads)
    np.random.seed(args.seed)
    out_path = Path(args.out)
    free_gib = (
        shutil.disk_usage(out_path.parent if str(out_path.parent) else Path(".")).free / 2**30
    )
    if free_gib < 3.0:
        raise SystemExit(f"disk guard: {free_gib:.2f} GiB free < 3 GiB, refusing to run")
    poll = sgf_gpu_poll(args)
    if args.idx_device == "auto":
        train_dev = (
            torch.device("cuda:0")
            if poll.get("foreign_lt_2gib") and torch.cuda.is_available()
            else torch.device("cpu")
        )
    else:
        train_dev = torch.device(args.idx_device)
    t_all = time.time()
    cap_raw = capture(args)
    km = member_keys(cap_raw["raw_k"])
    q_at = {int(p): cap_raw["raw_q"][i].astype(np.float32) for i, p in enumerate(cap_raw["qpos"])}
    v = cap_raw["raw_v"].astype(np.float32)
    cap = {
        "k_mem": km,
        "vv": v.reshape(len(v), -1),
        "q_at": q_at,
        "qpos": cap_raw["qpos"],
        "raw_k": cap_raw["raw_k"].astype(np.float32),
        "raw_v": v,
        "tk": torch.from_numpy(cap_raw["raw_k"].astype(np.float32)),
        "tv": torch.from_numpy(v),
    }
    split = int(args.idx_split)
    pool = np.asarray([int(p) for p in cap_raw["qpos"] if 32768 <= int(p) < split])
    rng = np.random.default_rng(args.seed + 5)
    chosen = np.sort(rng.choice(pool, size=min(args.idx_train_queries, len(pool)), replace=False))
    kt_dev = torch.from_numpy(cap["raw_k"]).to(train_dev)
    t_teach = time.time()
    teacher = [msa2idx_teacher_p(kt_dev, q_at[int(p)], int(p), args.window) for p in chosen]
    teach_s = time.time() - t_teach
    print(
        f"[msa2idx] teacher precompute {len(chosen)} queries in {teach_s:.1f}s on {train_dev}",
        flush=True,
    )
    init = msa2idx_init_params(args.seed + 11)
    t0_params = {k: v.detach().clone() for k, v in init.items()}
    trained, curve, train_info = msa2idx_train(args, cap, chosen, teacher, init, train_dev)
    results = {
        "meta": {
            "experiment": "MSA2-style TRAINED indexer on captured L11 q/k/v (exp5, proto only)",
            "design_pins": (
                "per-KV-group Wq/Wk 64x64 no bias, c_I=64; softmax pool 4:1 over 4-token "
                "groups, weights softmax((probe.ik)/(tau*sqrt(64))), probe+logtau trained, "
                "init probe=0 logtau=0; Max-Max over 16 pooled subkeys + log(1+64) bias "
                "(constant on complete blocks); fusion selection mean_g softmax(s_g) top-32; "
                "far blocks end<=eff_start(t)=((t+1-8192)//64)*64; read exact KV in window+selected"
            ),
            "loss": "ONE loss: far block-mass CE mean_g CE(P_g^far || softmax(s_g^far))",
            "optimizer": "AdamW lr=1e-3 wd=0.01 cosine to 0, batch 8, steps<=3000 (pinned 3000)",
            "init": "Wq/Wk randn/64 seeded (seed+11); T1 trained from it, "
            "T0 same init frozen steps=0",
            "split": f"token-offset split at {split}: train queries in [32768,{split}) "
            f"(pool {len(pool)}, used {len(chosen)}), eval queries >=258048 / "
            "last captured; disjoint",
            "train_device": str(train_dev),
            "gpu_poll": poll,
            "cache": str(args.cache),
            "disk_free_gib_at_start": float(free_gib),
            "teacher_precompute_s": teach_s,
            "wall_note": "CPU torch threads=args.threads; timed attn=gather+manual grouped "
            "matmul over union (E0 window slice, same path); arms interleaved per "
            "episode/query; "
            "per-query=selection+attn; "
            "cadence64=attn+selection/64; subkey build (cached index) reported separately",
            "limitations": [
                "single layer L11; no 2-layer lookahead (index query from "
                "same-layer captured q, not h_{n-2})",
                "indexer-only training on frozen main branch, NOT joint end-to-end MSA2 training",
                "raw pre-RoPE replay: no rotary rotations in teacher or indexer (as exp1-4)",
                "synthetic query at last captured pos 262129 (real cache has "
                "no 262143), stated deviation",
                "train and eval queries from the same 262k stream slice, split by query position",
            ],
            "verdict_mapping": "PASS=all gates; DEAD=real share/relerr gate fails; else THIN",
            "wall_s_total": 0.0,
        },
        "capture": {
            "source": cap_raw["source"],
            "verify_maxdiff": cap_raw["verify_maxdiff"],
            "tokens": len(km),
        },
        "training": {"info": train_info, "curve": curve},
        "synthetic_256k": {},
        "real_256k": {},
        "gates": {},
        "verdict": "",
    }
    arm_params = {"E0": None, "T0": t0_params, "T1": trained}
    results["synthetic_256k"] = msa2idx_eval_synthetic(args, cap, arm_params)
    results["real_256k"] = msa2idx_eval_real(args, cap, arm_params)
    gates, verdict_str = msa2idx_gates(results, args)
    results["gates"] = gates
    results["verdict"] = verdict_str
    results["meta"]["wall_s_total"] = time.time() - t_all
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=1) + "\n")
    rep = msa2idx_fmt_report(results, args)
    print(rep, flush=True)
    out_path.with_suffix(".md").write_text(
        "```\n" + rep + "\n```\n```json\n" + json.dumps(gates, indent=1) + "\n```\n"
    )


# MSA2 trained-indexer m-sweep mode (--msa2idx2): exp5 follow-up probe.
# Reproduces exp5 training EXACTLY (same pinned recipe in msa2idx_train,
# args.m=32 during training so even the recall log matches; the loss does
# not depend on m), saves the trained indexer, then sweeps the SELECTION
# budget m in {32,64,128} at eval only (exact KV read in window+selected).
# Wall: CPU-wall per-query/cadence-64 from the exp5 eval arms (labelled
# CPU-wall). GPU wall only on a verified-quiet card: foreign compute-app
# memory <500 MiB before the run and re-polled before every item; any
# violation discards the timings (NOT_RUN-LOAD). No training retune.
# --------------------------------------------------------------------------

IDX2_MS = (32, 64, 128)
IDX2_GPU_QUIET_MIB = 500


def idx2_resident_bytes(params_cpu, n_tokens: int) -> dict:
    sub_numel = (n_tokens // POOL_GROUP) * IDX_GROUPS * IDX_DIM
    idx = {k: int(v.numel()) * 4 for k, v in params_cpu.items()}
    return {
        "subkeys_fp32_bytes": int(sub_numel) * 4,
        "index_params_fp32_bytes": int(sum(idx.values())),
        "by_tensor": idx,
        "total_bytes": int(sub_numel) * 4 + int(sum(idx.values())),
        "n_subkeys": int(n_tokens // POOL_GROUP),
        "note": "resident index = pooled subkeys [T/4,2,64] fp32 + Wq/Wk/probe/logtau",
    }


def idx2_foreign_mib() -> tuple[int, list]:
    import os
    import subprocess

    me = os.getpid()
    procs, foreign = [], 0
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        for ln in out.stdout.splitlines():
            parts = [x.strip() for x in ln.split(",") if x.strip()]
            if len(parts) != 2:
                continue
            pid, mib = int(parts[0]), int(parts[1])
            procs.append({"pid": pid, "mib": mib, "ours": pid == me})
            if pid != me:
                foreign += mib
    except Exception as exc:  # poll failure must not crash the probe
        return 999999, [{"error": repr(exc)}]
    return foreign, procs


def idx2_poll_log_summary(path) -> dict:
    import re

    p = Path(path)
    if not p.exists():
        return {"path": str(path), "exists": False}
    lines = [ln.rstrip() for ln in p.read_text().splitlines() if ln.strip()]
    used = []
    for ln in lines:
        m = re.search(r"0,\s*(\d+),\s*\d+,\s*\d+", ln)
        if m:
            used.append(int(m.group(1)))
    return {
        "path": str(path),
        "exists": True,
        "n_samples": len(lines),
        "first": lines[0] if lines else None,
        "last": lines[-1] if lines else None,
        "gpu0_used_mib_min": min(used) if used else None,
        "gpu0_used_mib_max": max(used) if used else None,
        "lines": lines,
    }


def idx2_gpu_attn(q_gpu, k_tok, v_tok):
    import torch

    logits = torch.empty(k_tok.shape[0], 12, device=k_tok.device)
    for j in range(2):
        logits[:, j * 6 : (j + 1) * 6] = k_tok[:, j] @ q_gpu[j * 6 : (j + 1) * 6].T
    p = torch.softmax(logits * (64**-0.5), dim=0)
    out = torch.empty(12, 64, device=k_tok.device)
    for j in range(2):
        out[j * 6 : (j + 1) * 6] = p[:, j * 6 : (j + 1) * 6].T @ v_tok[:, j]
    return out


def idx2_gpu_wall(args, cap, trained, real_ps) -> dict:
    """Honest GPU wall, interleaved E0/T1. Runs ONLY on a verified-quiet card.

    Quiet = foreign compute-app memory <500 MiB at start and re-polled
    (untimed) before every item; a violation discards all timings.
    Per item: E0 = window exact attn; T1 read = GPU selection (block
    scores + fusion top-m) + gather + exact attn over window+selected.
    Cadence-64 = attn + sel/64 + absorb64/64 vs E0 attn, where absorb64
    times pooling one fresh 64-token block into 16 subkeys (Wk+softmax pool).
    """
    import torch

    foreign, procs = idx2_foreign_mib()
    base = {
        "device": "cuda:0",
        "quiet_threshold_mib": IDX2_GPU_QUIET_MIB,
        "foreign_mib_at_start": foreign,
        "procs_at_start": procs,
        "status": "NOT_RUN-LOAD",
    }
    if foreign >= IDX2_GPU_QUIET_MIB or not torch.cuda.is_available():
        base["note"] = "foreign GPU use >=500 MiB at wall start; not measured under load"
        return base
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    tk = torch.from_numpy(cap["raw_k"].astype(np.float32)).to(dev)
    tv = torch.from_numpy(cap["raw_v"].astype(np.float32)).to(dev)
    prm = {k: v.detach().to(dev) for k, v in trained.items()}
    tau = torch.exp(prm["logtau"])
    with torch.no_grad():
        sub_all = msa2idx_pool_subkeys(prm["wk"], prm["probe"], tau, tk)
    t_end = int(cap["qpos"].max()) + 1
    tq = t_end - 1

    def timed(fn):
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        r = fn()
        torch.cuda.synchronize(dev)
        return r, time.perf_counter() - t0

    def gpu_select(sub, q_np, nb, m):
        qbar = torch.from_numpy(
            np.asarray(q_np, dtype=np.float32).reshape(IDX_GROUPS, 6, IDX_DIM).mean(axis=1)
        ).to(dev)
        s = msa2idx_block_scores(prm["wq"], sub[: nb * SUB_PER_BLOCK], qbar[None])[0]
        p = torch.softmax(s - s.max(dim=0, keepdim=True).values, dim=0)
        fused = p.mean(dim=1)
        top = torch.topk(fused, m).indices
        return torch.sort(top).values

    def absorb64(tok64):
        with torch.no_grad():
            return msa2idx_pool_subkeys(prm["wk"], prm["probe"], tau, tok64)

    # absorb: pool fresh 64-token blocks (real far blocks), interleaved reps
    _, abs_t = timed(lambda: absorb64(tk[64 * BLOCK : 65 * BLOCK]))
    abs_samples = [abs_t]
    for r in range(9):
        _, dt = timed(lambda r=r: absorb64(tk[(100 + r) * BLOCK : (101 + r) * BLOCK]))
        abs_samples.append(dt)
    absorb64_s = float(np.median(abs_samples))
    # synthetic episodes, rebuilt exactly as in msa2idx_eval_synthetic
    eff_s = ((t_end - args.window) // BLOCK) * BLOCK
    n_dist_s = eff_s // BLOCK
    b0 = (262144 // 2) // BLOCK
    km = cap["k_mem"][:t_end]
    kmean = km[:eff_s].reshape(n_dist_s, BLOCK, km.shape[1]).mean(1)
    nscale = float(np.median(np.linalg.norm(kmean, axis=1)))
    qm = member_query(cap["q_at"][tq])
    seed = args.seed + 262144 * 10
    episodes = []
    for ep in range(args.needles):
        rng = np.random.default_rng([seed, ep])
        episodes.append(needle_tokens(needle_base(qm, rng), rng, args.needle_noise, nscale))
    items = []
    for ep, ntok in enumerate(episodes):
        items.append(("synthetic", ep, tq, ntok))
    for p in real_ps:
        items.append(("real", int(p), int(p), None))
    acc = {
        m: {k: {"e0": [], "attn": [], "sel": []} for k in ("synthetic", "real")} for m in IDX2_MS
    }
    aborted = None
    for ii, (kind, _key, tpos, ntok) in enumerate(items):
        f_now, _ = idx2_foreign_mib()
        if f_now >= IDX2_GPU_QUIET_MIB:
            aborted = {"item_index": ii, "foreign_mib": f_now}
            break
        q_np = cap["q_at"][tpos]
        q_gpu = torch.from_numpy(np.asarray(q_np, dtype=np.float32)).to(dev)
        eff = msa2idx_eff_start(tpos, args.window)
        nb = eff // BLOCK
        win_idx = torch.arange(eff, tpos + 1, device=dev)
        # needle subkeys for this episode (untimed prep, as in CPU eval)
        sub_ep = sub_all
        ntok_t = None
        if ntok is not None:
            ntok_t = torch.from_numpy(ntok.astype(np.float32).reshape(BLOCK, 2, IDX_DIM)).to(dev)
            with torch.no_grad():
                pooled_n = absorb64(ntok_t)
            sub_ep = sub_all.clone()
            sub_ep[b0 * SUB_PER_BLOCK : (b0 + 1) * SUB_PER_BLOCK] = pooled_n
        order = ("E0", "T1") if ii % 2 == 0 else ("T1", "E0")
        for arm in order:
            if arm == "E0":

                def run_e0(eff=eff, tpos=tpos, ntok_t=ntok_t, win_idx=win_idx, q_gpu=q_gpu):
                    k_w, v_w = tk[eff : tpos + 1], tv[eff : tpos + 1]
                    if ntok_t is not None:
                        k_w = k_w.clone()
                        rows = (win_idx >= b0 * BLOCK) & (win_idx < (b0 + 1) * BLOCK)
                        if bool(rows.any()):
                            offs = (win_idx[rows] - b0 * BLOCK).long()
                            k_w[rows] = ntok_t[offs]
                    return idx2_gpu_attn(q_gpu, k_w, v_w)

                _, dt = timed(run_e0)
                for m in IDX2_MS:
                    acc[m][kind]["e0"].append(dt)
            else:
                for m in IDX2_MS:

                    def run_sel(m=m, sub_ep=sub_ep, q_np=q_np, nb=nb):
                        return gpu_select(sub_ep, q_np, nb, m)

                    sel, dsel = timed(run_sel)

                    def run_attn(sel=sel, win_idx=win_idx, ntok_t=ntok_t, q_gpu=q_gpu):
                        idx = torch.cat(
                            [win_idx]
                            + [
                                torch.arange(int(b) * BLOCK, (int(b) + 1) * BLOCK, device=dev)
                                for b in sel.tolist()
                            ]
                        )
                        k_tok = tk.index_select(0, idx)
                        if ntok_t is not None:
                            rows = (idx >= b0 * BLOCK) & (idx < (b0 + 1) * BLOCK)
                            if bool(rows.any()):
                                offs = (idx[rows] - b0 * BLOCK).long()
                                k_tok[rows] = ntok_t[offs]
                        return idx2_gpu_attn(q_gpu, k_tok, tv.index_select(0, idx))

                    _, dattn = timed(run_attn)
                    acc[m][kind]["sel"].append(dsel)
                    acc[m][kind]["attn"].append(dattn)
    if aborted is not None:
        base["note"] = "GPU became non-quiet mid-run; timings discarded, not reported as wall"
        base["aborted_at"] = aborted
        return base
    out = dict(base)
    out["status"] = "OK"
    out["absorb64_s_median"] = absorb64_s
    out["absorb64_s_samples"] = [float(x) for x in abs_samples]
    out["gpu_peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated(dev))
    out["per_m"] = {}
    for m in IDX2_MS:
        per = {}
        for kind in ("synthetic", "real"):
            a = acc[m][kind]
            e0 = float(np.mean(a["e0"])) if a["e0"] else 0.0
            attn = float(np.mean(a["attn"])) if a["attn"] else 0.0
            sel = float(np.mean(a["sel"])) if a["sel"] else 0.0
            cad = (attn + sel / BLOCK + absorb64_s / BLOCK) / e0 if e0 > 0 else None
            per[kind] = {
                "n": len(a["attn"]),
                "read_ms_per_q": (attn + sel) * 1e3,
                "attn_ms": attn * 1e3,
                "sel_ms": sel * 1e3,
                "e0_attn_ms": e0 * 1e3,
                "per_query_ratio_vs_e0": (attn + sel) / e0 if e0 > 0 else None,
                "cadence64_ratio_vs_e0": cad,
                "cadence64_def": "attn + sel/64 + absorb64/64, vs E0 window attn",
            }
        out["per_m"][str(m)] = per
    return out


def idx2_cpu_wall_remeasure(args, cap, trained, real_ps, repeats=5) -> dict:
    """Clean CPU-wall remeasure (4 threads), median of interleaved repeats.

    Same timed path as the exp5 eval arms (selection via block scores +
    fusion top-m; attn = gather + manual grouped matmul; E0 window slice),
    but repeated with rotated arm order so single-pass transients do not
    decide the gate. No training involved; uses the saved trained indexer.
    Cadence-64 keeps the exp5 definition (attn + sel/64); an absorb-inclusive
    variant is also reported (absorb64 = pooling one fresh 64-token block).
    """
    import torch

    tk, tv = cap["tk"], cap["tv"]
    t_end = int(cap["qpos"].max()) + 1
    tq = t_end - 1
    q_synth = cap["q_at"][tq]
    eff_s = ((t_end - args.window) // BLOCK) * BLOCK
    n_dist_s = eff_s // BLOCK
    b0 = (262144 // 2) // BLOCK
    km = cap["k_mem"][:t_end]
    kmean = km[:eff_s].reshape(n_dist_s, BLOCK, km.shape[1]).mean(1)
    nscale = float(np.median(np.linalg.norm(kmean, axis=1)))
    qm = member_query(q_synth)
    seed = args.seed + 262144 * 10
    sub_base = msa2idx_subkeys_cpu(trained, cap["raw_k"][:eff_s])
    sub_all = msa2idx_subkeys_cpu(trained, cap["raw_k"])
    synth_items = []
    for ep in range(args.needles):
        rng = np.random.default_rng([seed, ep])
        ntok = needle_tokens(needle_base(qm, rng), rng, args.needle_noise, nscale)
        ntok_t = torch.from_numpy(ntok.astype(np.float32).reshape(BLOCK, 2, IDX_DIM))
        sub_ep = sub_base.clone()
        with torch.no_grad():
            pooled_n = msa2idx_pool_subkeys(
                trained["wk"], trained["probe"], torch.exp(trained["logtau"]), ntok_t
            )
        sub_ep[b0 * SUB_PER_BLOCK : (b0 + 1) * SUB_PER_BLOCK] = pooled_n
        synth_items.append((ntok_t, sub_ep))
    # absorb64 on CPU: median of pooled fresh blocks
    abs_samples = []
    for r in range(15):
        blk = tk[(200 + r) * BLOCK : (201 + r) * BLOCK]
        t0 = time.perf_counter()
        with torch.no_grad():
            msa2idx_pool_subkeys(trained["wk"], trained["probe"], torch.exp(trained["logtau"]), blk)
        abs_samples.append(time.perf_counter() - t0)
    absorb64_s = float(np.median(abs_samples))
    msa2idx_manual_out(q_synth, tk[eff_s:t_end], tv[eff_s:t_end])  # warmup
    # acc[m][kind][rep] -> dict of mean times
    raw = {m: {k: [] for k in ("synthetic", "real")} for m in IDX2_MS}
    e0_raw = {k: [] for k in ("synthetic", "real")}
    for rep in range(repeats):
        per = {m: {k: {"attn": [], "sel": []} for k in ("synthetic", "real")} for m in IDX2_MS}
        per_e0 = {k: [] for k in ("synthetic", "real")}
        jobs = []
        for ep, (ntok_t, sub_ep) in enumerate(synth_items):
            jobs.append(("synthetic", ep, tq, q_synth, eff_s, n_dist_s, sub_ep, ntok_t))
        for p in real_ps:
            eff_r = msa2idx_eff_start(int(p), args.window)
            jobs.append(
                ("real", int(p), int(p), cap["q_at"][int(p)], eff_r, eff_r // BLOCK, None, None)
            )
        for ji, (kind, _key, tpos, q_np, eff, nb, sub_ep, ntok_t) in enumerate(jobs):
            sub = sub_ep if kind == "synthetic" else sub_all[: nb * SUB_PER_BLOCK]
            arms = ["E0"] + [f"T{m}" for m in IDX2_MS]
            rot = (ji + rep) % len(arms)
            arms = arms[rot:] + arms[:rot]
            for arm in arms:
                if arm == "E0":
                    ta = time.perf_counter()
                    msa2idx_manual_out(q_np, tk[eff : tpos + 1], tv[eff : tpos + 1])
                    per_e0[kind].append(time.perf_counter() - ta)
                else:
                    m = int(arm[1:])
                    sel, dt = msa2idx_select_timed(trained, sub, q_np, nb, m)
                    idx = np.concatenate(
                        [np.arange(eff, tpos + 1)]
                        + [np.arange(b * BLOCK, (b + 1) * BLOCK) for b in sel]
                    )
                    ta = time.perf_counter()
                    k_tok = tk.index_select(0, torch.from_numpy(idx))
                    if ntok_t is not None:
                        rows = np.flatnonzero((idx >= b0 * BLOCK) & (idx < (b0 + 1) * BLOCK))
                        if len(rows):
                            offs = torch.from_numpy((idx[rows] - b0 * BLOCK).astype(np.int64))
                            k_tok[torch.from_numpy(rows.astype(np.int64))] = ntok_t[offs]
                    v_tok = tv.index_select(0, torch.from_numpy(idx))
                    msa2idx_manual_out(q_np, k_tok, v_tok)
                    per[m][kind]["attn"].append(time.perf_counter() - ta)
                    per[m][kind]["sel"].append(dt)
        e0_raw["synthetic"].append(float(np.mean(per_e0["synthetic"])))
        e0_raw["real"].append(float(np.mean(per_e0["real"])))
        for m in IDX2_MS:
            for kind in ("synthetic", "real"):
                raw[m][kind].append(
                    {
                        "attn_s": float(np.mean(per[m][kind]["attn"])),
                        "sel_s": float(np.mean(per[m][kind]["sel"])),
                    }
                )
    out = {
        "device": "cpu",
        "threads": int(args.threads),
        "repeats": repeats,
        "absorb64_s_median": absorb64_s,
        "absorb64_s_samples": [float(x) for x in abs_samples],
        "e0_attn_s_per_rep": {k: [float(x) for x in v] for k, v in e0_raw.items()},
        "per_m": {},
    }
    for m in IDX2_MS:
        per = {}
        for kind in ("synthetic", "real"):
            cad_reps, cad_abs_reps, perq_reps = [], [], []
            for rep in range(repeats):
                e0 = e0_raw[kind][rep]
                a, s_ = raw[m][kind][rep]["attn_s"], raw[m][kind][rep]["sel_s"]
                cad_reps.append((a + s_ / BLOCK) / e0)
                cad_abs_reps.append((a + s_ / BLOCK + absorb64_s / BLOCK) / e0)
                perq_reps.append((a + s_) / e0)
            per[kind] = {
                "attn_s_median": float(np.median([r["attn_s"] for r in raw[m][kind]])),
                "sel_s_median": float(np.median([r["sel_s"] for r in raw[m][kind]])),
                "read_ms_per_q_median": float(
                    np.median([r["attn_s"] + r["sel_s"] for r in raw[m][kind]]) * 1e3
                ),
                "cadence64_ratio_median": float(np.median(cad_reps)),
                "cadence64_ratio_min": float(np.min(cad_reps)),
                "cadence64_ratio_max": float(np.max(cad_reps)),
                "cadence64_incl_absorb_median": float(np.median(cad_abs_reps)),
                "per_query_ratio_median": float(np.median(perq_reps)),
                "per_rep": [
                    {
                        "attn_s": raw[m][kind][rep]["attn_s"],
                        "sel_s": raw[m][kind][rep]["sel_s"],
                        "cadence64": cad_reps[rep],
                    }
                    for rep in range(repeats)
                ],
            }
        out["per_m"][str(m)] = per
    return out


def idx2_gates(sweep, wall, cpu_remeasure=None) -> tuple[dict, str]:
    gpu_ok = wall.get("status") == "OK"
    per_m, any_relerr_pass, any_pass = {}, False, False
    for m in IDX2_MS:
        s = sweep[str(m)]
        t1s, t1r = s["synthetic_256k"]["arms"]["T1"], s["real_256k"]["arms"]["T1"]
        n_run = int(s["real_256k"]["n_run"])
        del_allowed = max(1, int(0.05 * n_run)) if n_run else 0
        cad_evalpass = max(t1s["wall_ratio_cadence64_vs_E0"], t1r["wall_ratio_cadence64_vs_E0"])
        if gpu_ok:
            cad = max(
                wall["per_m"][str(m)]["synthetic"]["cadence64_ratio_vs_e0"],
                wall["per_m"][str(m)]["real"]["cadence64_ratio_vs_e0"],
            )
            cad_src = "GPU-quiet wall"
        elif cpu_remeasure is not None:
            cad = max(
                cpu_remeasure["per_m"][str(m)]["synthetic"]["cadence64_ratio_median"],
                cpu_remeasure["per_m"][str(m)]["real"]["cadence64_ratio_median"],
            )
            cad_src = "CPU-wall remeasure, median of 5 interleaved repeats (labelled)"
        else:
            cad = cad_evalpass
            cad_src = "CPU-wall eval pass (labelled; GPU wall NOT_RUN)"
        g = {
            "real_median_captured_ge_095": bool(t1r["median_captured_ratio"] >= 0.95),
            "real_median_relerr_le_005": bool(t1r["median_rel_err"] <= 0.05),
            "cadence64_wall_le_1p5": bool(cad <= 1.5),
            "cadence64_source": cad_src,
            "cadence64_T1_max_synth_real": float(cad),
            "cadence64_evalpass_max_synth_real": float(cad_evalpass),
            "synthetic_needle_ge_18_of_20": bool(t1s["needle_hits"] >= 18),
            "synthetic_deleted_collapse_ge_19_of_20": bool(
                20 - int(t1s["deleted_hits"] or 0) >= 19
            ),
            "real_deleted_hits_le_max1_5pct": bool(t1r["deleted_hits"] <= del_allowed),
        }
        g["pass_capture_relerr_cadence"] = bool(
            g["real_median_captured_ge_095"]
            and g["real_median_relerr_le_005"]
            and g["cadence64_wall_le_1p5"]
        )
        g["controls_pass"] = bool(
            g["synthetic_needle_ge_18_of_20"]
            and g["synthetic_deleted_collapse_ge_19_of_20"]
            and g["real_deleted_hits_le_max1_5pct"]
        )
        per_m[str(m)] = g
        any_relerr_pass = any_relerr_pass or (
            g["real_median_captured_ge_095"] and g["real_median_relerr_le_005"]
        )
        any_pass = any_pass or g["pass_capture_relerr_cadence"]
    if any_pass:
        verdict = "TRAINED-INDEXER-PASS"
    elif any_relerr_pass:
        verdict = "PASS-CAPTURE-FAIL-COST"
    else:
        verdict = "TRAINED-INDEXER-DEAD"
    return {"per_m": per_m, "wall_source": "same for all m (see cadence64_source)"}, verdict


def idx2_fmt_report(results) -> str:
    lines = ["MSA2 trained indexer m-sweep (exp5 follow-up) @256k, L11 raw replay", ""]
    lines.append("training curve (batch recall = far teacher mass in fusion top-m, m=32 logging):")
    for c in results["training"]["curve"]:
        lines.append(
            f"  step {c['step']:>5} loss_ce={c['loss_ce_far']:.4f} "
            f"recall_mass@32={c['recall_mass_fusion_at_m_batch']:.4f}"
        )
    lines.append("")
    lines.append("per-m sweep, SAME trained indexer (selection budget only):")
    lines.append(
        "  m synth_hits synth_del synth_cap synth_rel | real_med_cap real_med_rel "
        "real_del | cad64_cpu(synth/real)"
    )
    for m in IDX2_MS:
        s = results["sweep"][str(m)]
        ts, tr = s["synthetic_256k"]["arms"]["T1"], s["real_256k"]["arms"]["T1"]
        lines.append(
            f"  {m:<3} {ts['needle_hits']:>2}/20       {ts['deleted_hits']!s:>3}    "
            f"{ts['captured_mean']:.4f}    {ts['rel_err_mean']:.4f}     | "
            f"{tr['median_captured_ratio']:.4f}      {tr['median_rel_err']:.4f}     "
            f"{tr['deleted_hits']:>2}/{s['real_256k']['n_run']}    | "
            f"{ts['wall_ratio_cadence64_vs_E0']:.2f}/{tr['wall_ratio_cadence64_vs_E0']:.2f}"
        )
    lines.append("")
    lines.append(
        f"resident index bytes: {results['resident_index']['total_bytes']} "
        f"({results['resident_index']})"
    )
    cr = results.get("cpu_wall_remeasure")
    if cr:
        lines.append("CPU-wall remeasure (median of 5 interleaved repeats, labelled CPU-wall):")
        for m in IDX2_MS:
            pm = cr["per_m"][str(m)]
            lines.append(
                f"  m={m} read_ms/q synth={pm['synthetic']['read_ms_per_q_median']:.3f} "
                f"real={pm['real']['read_ms_per_q_median']:.3f} "
                f"cad64 synth={pm['synthetic']['cadence64_ratio_median']:.2f} "
                f"(min {pm['synthetic']['cadence64_ratio_min']:.2f} max "
                f"{pm['synthetic']['cadence64_ratio_max']:.2f}) "
                f"real={pm['real']['cadence64_ratio_median']:.2f} "
                f"(min {pm['real']['cadence64_ratio_min']:.2f} max "
                f"{pm['real']['cadence64_ratio_max']:.2f})"
            )
        lines.append(f"  absorb64_cpu_s={cr['absorb64_s_median']:.6f}")
    w = results["gpu_wall"]
    lines.append(
        f"GPU wall: status={w.get('status')} foreign_mib_at_start={w.get('foreign_mib_at_start')}"
    )
    if w.get("status") == "OK":
        for m in IDX2_MS:
            pm = w["per_m"][str(m)]
            lines.append(
                f"  m={m} read_ms/q synth={pm['synthetic']['read_ms_per_q']:.3f} "
                f"real={pm['real']['read_ms_per_q']:.3f} "
                f"cad64 synth={pm['synthetic']['cadence64_ratio_vs_e0']:.2f} "
                f"real={pm['real']['cadence64_ratio_vs_e0']:.2f}"
            )
    else:
        lines.append(
            "  GPU wall NOT_RUN-LOAD: no verified-quiet window; CPU-wall above is labelled as such."
        )
    lines.append("")
    lines.append(f"gates: {json.dumps(results['gates'], indent=1)}")
    lines.append(f"verdict: {results['verdict']}")
    return "\n".join(lines) + "\n"


def run_msa2idx2(args) -> None:
    import shutil

    import torch

    torch.set_num_threads(args.threads)
    np.random.seed(args.seed)
    out_path = Path(args.out)
    free_gib = (
        shutil.disk_usage(out_path.parent if str(out_path.parent) else Path(".")).free / 2**30
    )
    if free_gib < 3.0:
        raise SystemExit(f"disk guard: {free_gib:.2f} GiB free < 3 GiB, refusing to run")
    poll = sgf_gpu_poll(args)
    if args.idx_device == "auto":
        train_dev = (
            torch.device("cuda:0")
            if poll.get("foreign_lt_2gib") and torch.cuda.is_available()
            else torch.device("cpu")
        )
    else:
        train_dev = torch.device(args.idx_device)
    t_all = time.time()
    cap_raw = capture(args)
    km = member_keys(cap_raw["raw_k"])
    q_at = {int(p): cap_raw["raw_q"][i].astype(np.float32) for i, p in enumerate(cap_raw["qpos"])}
    v = cap_raw["raw_v"].astype(np.float32)
    cap = {
        "k_mem": km,
        "vv": v.reshape(len(v), -1),
        "q_at": q_at,
        "qpos": cap_raw["qpos"],
        "raw_k": cap_raw["raw_k"].astype(np.float32),
        "raw_v": v,
        "tk": torch.from_numpy(cap_raw["raw_k"].astype(np.float32)),
        "tv": torch.from_numpy(v),
    }
    split = int(args.idx_split)
    pool = np.asarray([int(p) for p in cap_raw["qpos"] if 32768 <= int(p) < split])
    rng = np.random.default_rng(args.seed + 5)
    chosen = np.sort(rng.choice(pool, size=min(args.idx_train_queries, len(pool)), replace=False))
    kt_dev = torch.from_numpy(cap["raw_k"]).to(train_dev)
    t_teach = time.time()
    teacher = [msa2idx_teacher_p(kt_dev, q_at[int(p)], int(p), args.window) for p in chosen]
    teach_s = time.time() - t_teach
    print(
        f"[msa2idx2] teacher precompute {len(chosen)} queries in {teach_s:.1f}s on {train_dev}",
        flush=True,
    )
    init = msa2idx_init_params(args.seed + 11)
    t0_params = {k: v.detach().clone() for k, v in init.items()}
    args.m = 32  # exp5 training logging budget; loss is m-independent
    trained, curve, train_info = msa2idx_train(args, cap, chosen, teacher, init, train_dev)
    wpath = Path(args.idx2_weights)
    wpath.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "wq": trained["wq"],
            "wk": trained["wk"],
            "probe": trained["probe"],
            "logtau": trained["logtau"],
            "t0_wq": t0_params["wq"],
            "t0_wk": t0_params["wk"],
            "seed": int(args.seed),
            "steps": int(args.idx_steps),
            "batch": int(args.idx_batch),
            "lr": float(args.idx_lr),
            "split": split,
            "train_device": str(train_dev),
            "tau_final": train_info["tau_final"],
            "probe_norm_final": train_info["probe_norm_final"],
        },
        str(wpath),
    )
    arm_params = {"E0": None, "T0": t0_params, "T1": trained}
    sweep = {}
    for mm in IDX2_MS:
        args.m = mm
        print(f"[msa2idx2] eval m={mm}", flush=True)
        sweep[str(mm)] = {
            "synthetic_256k": msa2idx_eval_synthetic(args, cap, arm_params),
            "real_256k": msa2idx_eval_real(args, cap, arm_params),
        }
    real_ps = [int(r["p"]) for r in sweep["32"]["real_256k"]["arms"]["E0"]["queries"]]
    print("[msa2idx2] CPU-wall remeasure (5 interleaved repeats)", flush=True)
    cpu_remeasure = idx2_cpu_wall_remeasure(args, cap, trained, real_ps)
    if args.idx2_skip_gpu_wall:
        gpu_wall = {"status": "SKIPPED-BY-FLAG", "device": "cuda:0"}
    else:
        gpu_wall = idx2_gpu_wall(args, cap, trained, real_ps)
    gates, verdict_str = idx2_gates(sweep, gpu_wall, cpu_remeasure)
    results = {
        "meta": {
            "experiment": "MSA2 trained-indexer m-sweep + clean wall (exp5 follow-up, proto only)",
            "reproduction": "exp5 training reused verbatim from tools/lsa_msa2_proto.py "
            "--msa2idx (msa2idx_train/init/teacher, same pins/seeds/split/loss); "
            "only the eval selection budget m is swept, pre-registered {32,64,128}",
            "design_pins": "as exp5: per-KV-group Wq/Wk 64x64 no bias c_I=64; softmax "
            "pool 4:1 weights softmax((probe.ik)/(tau*sqrt(64))), probe+logtau trained "
            "init 0; Max-Max over 16 subkeys + log(1+64); fusion mean_g softmax(s_g) "
            "top-m; far blocks end<=eff_start; exact KV read in window+selected",
            "loss": "ONE loss: far block-mass CE mean_g CE(P_g^far || softmax(s_g^far))",
            "optimizer": "AdamW lr=1e-3 wd=0.01 cosine to 0, batch 8, steps=3000",
            "init": "Wq/Wk randn/64 seeded (seed+11); T1 trained, T0 same init frozen",
            "split": f"token-offset split at {split}: train [{32768},{split}) pool "
            f"{len(pool)} used {len(chosen)}; eval >=258048/last captured; disjoint",
            "train_device": str(train_dev),
            "gpu_poll_at_start": poll,
            "gpu_poll_log": idx2_poll_log_summary(args.idx2_poll_log),
            "cache": str(args.cache),
            "disk_free_gib_at_start": float(free_gib),
            "teacher_precompute_s": teach_s,
            "weights_path": str(wpath),
            "wall_note": "CPU-wall = exp5 eval arms (torch threads=args.threads, "
            "interleaved per episode/query; per-query=sel+attn, cadence64=attn+sel/64). "
            "GPU wall only if foreign <500MiB verified before and during; cadence64 "
            "there = attn+sel/64+absorb64/64 vs E0.",
            "limitations": [
                "single layer L11; indexer-only training, frozen main branch",
                "no 2-layer lookahead; raw pre-RoPE replay (as exp1-5)",
                "m is the only swept axis; no retuning after seeing the sweep",
            ],
            "verdict_mapping": "PASS=exists m with captured>=0.95 & relerr<=0.05 & "
            "cad64<=1.5x; PASS-CAPTURE-FAIL-COST=relerr passes at some m, wall fails "
            "all; DEAD=relerr fails even m=128",
            "wall_s_total": 0.0,
        },
        "capture": {
            "source": cap_raw["source"],
            "verify_maxdiff": cap_raw["verify_maxdiff"],
            "tokens": len(km),
        },
        "training": {"info": train_info, "curve": curve},
        "resident_index": idx2_resident_bytes(trained, len(km)),
        "sweep": sweep,
        "cpu_wall_remeasure": cpu_remeasure,
        "gpu_wall": gpu_wall,
        "gates": gates,
        "verdict": verdict_str,
    }
    results["meta"]["wall_s_total"] = time.time() - t_all
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=1) + "\n")
    rep = idx2_fmt_report(results)
    print(rep, flush=True)
    out_path.with_suffix(".md").write_text("```\n" + rep + "\n```\n")


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", default="runs/sft_posttrain_full_r2/ckpt.pt")
    ap.add_argument("--config", default="configs/sft_posttrain_full.toml")
    ap.add_argument("--layer", type=int, default=11)
    ap.add_argument("--stream", default="data-pretrain-bound/train.bin")
    ap.add_argument("--offset", type=int, default=200_000_000)
    ap.add_argument("--tokens", type=int, default=262_144)
    ap.add_argument("--cache", default="/tmp/opencode/lsa_msa2_qkv_262k.pt")
    ap.add_argument("--extra-queries", type=int, default=256)
    ap.add_argument("--spans", default="32768,65536,131072,262144")
    ap.add_argument("--needles", type=int, default=20)
    ap.add_argument("--block", type=int, default=64)
    ap.add_argument("--index-heads", type=int, default=4)
    ap.add_argument("--index-dim", type=int, default=64)
    ap.add_argument("--fanout", type=int, default=8)
    ap.add_argument("--m", type=int, default=32)
    ap.add_argument("--window", type=int, default=8192)
    ap.add_argument("--needle-noise", type=float, default=0.02)
    ap.add_argument("--distill-steps", type=int, default=500)
    ap.add_argument("--distill-tokens", type=int, default=32768)
    ap.add_argument("--distill-batch", type=int, default=8)
    ap.add_argument("--distill-lr", type=float, default=1e-3)
    ap.add_argument("--lambda-lse", type=float, default=0.1)
    ap.add_argument("--sgf", action="store_true", help="SGF field experiment mode (proto only)")
    ap.add_argument("--sgf-window", dest="sgfs_window", type=int, default=2048)
    ap.add_argument("--sgf-wells", dest="sgfs_wells", type=int, default=512)
    ap.add_argument(
        "--real-segments", action="store_true", help="SGF real far-segment mode (proto only)"
    )
    ap.add_argument("--sgf-heavy-lambda", type=float, default=1.0)
    ap.add_argument(
        "--msa2idx", action="store_true", help="MSA2 trained-indexer mode (exp5, proto only)"
    )
    ap.add_argument(
        "--msa2idx2", action="store_true", help="exp5 follow-up: train + m-sweep {32,64,128}"
    )
    ap.add_argument("--idx2-weights", default="runs/lsa_msa2/indexer_t1.pt")
    ap.add_argument("--idx2-poll-log", default="runs/lsa_msa2/gpu_poll_idx2.log")
    ap.add_argument("--idx2-skip-gpu-wall", action="store_true")
    ap.add_argument("--idx-steps", type=int, default=3000)
    ap.add_argument("--idx-batch", type=int, default=8)
    ap.add_argument("--idx-lr", type=float, default=1e-3)
    ap.add_argument("--idx-train-queries", type=int, default=2048)
    ap.add_argument("--idx-split", type=int, default=131072)
    ap.add_argument("--idx-device", default="auto")
    ap.add_argument("--real-cap", type=int, default=32)
    ap.add_argument("--real-min-mass", type=float, default=0.20)
    ap.add_argument("--variants", action="store_true", help="experiment 3 mode")
    ap.add_argument("--m-sweep", default="", help="experiment 4: comma list of m values")
    ap.add_argument("--whiten-shrink", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--causality-t", type=int, default=16384)
    ap.add_argument("--capture-device", default="cuda:0")
    ap.add_argument("--distill-device", default="auto")
    ap.add_argument("--compute-device", default="cpu")
    ap.add_argument("--out", default="runs/lsa_msa2/exp1.json")
    args = ap.parse_args(argv)
    args.span_list = sorted(int(s) for s in args.spans.split(","))
    if args.span_list[-1] > args.tokens:
        raise SystemExit("max span exceeds captured tokens")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.msa2idx2:
        run_msa2idx2(args)
        return
    if args.msa2idx:
        run_msa2idx(args)
        return
    if args.real_segments:
        run_sgf_real(args)
        return
    if args.sgf:
        run_sgf(args)
        return
    import torch

    torch.set_num_threads(args.threads)
    np.random.seed(args.seed)
    if args.capture_device.startswith("cuda") and not torch.cuda.is_available():
        args.capture_device = "cpu"
    dev = torch.device(args.compute_device)
    t_all = time.time()

    cap_raw = capture(args)
    km = member_keys(cap_raw["raw_k"])
    q_at = {int(p): cap_raw["raw_q"][i].astype(np.float32) for i, p in enumerate(cap_raw["qpos"])}
    v = cap_raw["raw_v"].astype(np.float32)
    vb = v.reshape(len(v) // BLOCK, BLOCK, v.shape[1], v.shape[2]).mean(axis=(1, 2))
    cap = {
        "k_mem": km,
        "q_at": q_at,
        "qpos": cap_raw["qpos"],
        "raw_k": cap_raw["raw_k"].astype(np.float32),
        "raw_v": cap_raw["raw_v"].astype(np.float32),
        "v_blocks_mean": vb,
    }
    print(f"[prep] members {km.shape} blocks {vb.shape} {time.time() - t_all:.1f}s", flush=True)

    dm = km.shape[1]
    proj_sets = {"E1": fixed_projections(args.index_heads, args.index_dim, dm, args.seed)}
    pool_pos = np.asarray(
        [p for p in cap_raw["qpos"] if args.window + BLOCK <= p < args.distill_tokens]
    )
    qm_pool = np.stack([member_query(q_at[int(p)]) for p in pool_pos])
    qh_pool = np.stack([q_at[int(p)] for p in pool_pos])
    distill_dev = (
        torch.device(args.capture_device)
        if args.distill_device == "auto" and args.capture_device.startswith("cuda")
        else torch.device(args.distill_device if args.distill_device != "auto" else "cpu")
    )
    dist = distill(args, km, qh_pool, qm_pool, pool_pos, distill_dev)
    proj_sets["E2"] = (dist["Wq"], dist["Wk"])
    del dist["Wq"], dist["Wk"]
    print(f"[distill] {dist}", flush=True)

    results = {
        "meta": {
            "doc": "research/INFINITE-CONTEXT-LSA-MSA2.md section 5",
            "ckpt": args.ckpt,
            "layer": args.layer,
            "stream": args.stream,
            "offset": args.offset,
            "spans": args.span_list,
            "needles": args.needles,
            "block": BLOCK,
            "window": args.window,
            "m": args.m,
            "fanout": args.fanout,
            "index_heads": args.index_heads,
            "index_dim": args.index_dim,
            "member_space": int(dm),
            "needle": "64-token block at depth 0.5, synthetic unit key at cosine 0.9 with "
            "the real end-position query, per-token noise 0.02, fresh per episode",
            "query": "layer L11 real captured q at the span end position, per KV head the "
            "mean of its 6 query heads",
            "rope": "none: raw pre-RoPE q/k, matching the index's rotary-free design",
            "compute_device": str(dev),
            "torch_threads": args.threads,
            "wall_note": "wall = one shared window-SDPA baseline + the arm's descent + block "
            "read on the compute device; w is per query, w_amortized divides the index cost "
            "by 64 (the design's selection cadence); tree build reported separately",
            "wall_s_total": 0.0,
        },
        "capture": {
            "source": cap_raw["source"],
            "verify_maxdiff": cap_raw["verify_maxdiff"],
            "tokens": len(km),
        },
        "distill": dist,
        "spans": {},
        "m_sweep": {},
        "causality": {},
        "vram": {},
        "gates": {},
        "verdict": "",
    }
    if args.m_sweep:
        m0 = args.m
        for mm in (int(x) for x in args.m_sweep.split(",")):
            args.m = mm
            res = run_span(max(args.span_list), cap, proj_sets, dev, args)
            results["m_sweep"][str(mm)] = res
            e1 = res["arms"]["E1"]
            print(
                f"[m={mm}] recall {e1['needle_hits']}/20 mass_cap {e1['mass_captured']:.4f} "
                f"needle_share {e1['mass_sel_renorm']:.4f} relerr {e1['rel_err']:.4f} "
                f"cad {e1['wall_ratio_cadence']:.3f} scan {100 * e1['scan_frac_doc']:.1f}%",
                flush=True,
            )
        args.m = m0
        results["m_sweep_decision"] = m_sweep_decision(results, args)
    for span in args.span_list if not args.m_sweep else ():
        res = run_span(span, cap, proj_sets, dev, args)
        results["spans"][str(span)] = res
        print(
            f"[span {span}] "
            + " ".join(
                f"{a}:{res['arms'][a]['needle_hits']}/20 "
                f"sc={100 * res['arms'][a]['scan_frac_doc']:.1f}% "
                f"w={res['arms'][a]['wall_ratio_vs_E0']:.2f}/{res['arms'][a]['wall_ratio_cadence']:.2f}"
                for a in ("E0", "E1", "E2")
            )
            + f" {res['wall_s']:.1f}s",
            flush=True,
        )
    results["causality"] = causality_check(args, cap, proj_sets["E1"], dev)
    if args.variants:
        results["causality_beam"] = causality_check(
            args, cap, proj_sets["E1"], dev, mode="beam", fanout=4
        )
        results["variants_run"] = run_variants(max(args.span_list), cap, proj_sets["E1"], args, dev)
        print(
            json.dumps(
                {
                    k: {kk: vv for kk, vv in v.items() if kk != "controls_frac"}
                    for k, v in results["variants_run"]["variants"].items()
                },
                indent=1,
            )
        )
        print("best:", results["variants_run"]["best"], results["variants_run"]["verdict"])
    results["vram"] = vram_check(cap, args, torch.device(args.capture_device))
    results["gates"] = gate_table(results, args)
    results["verdict"] = verdict(results, args)
    results["meta"]["wall_s_total"] = time.time() - t_all
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1) + "\n")
    rep = fmt_report(results, args)
    print(rep, flush=True)
    out.with_suffix(".md").write_text(
        "```\n" + rep + "\n```\n```json\n" + json.dumps(results["gates"], indent=1) + "\n```\n"
    )


if __name__ == "__main__":
    main()

"""Infinite-context prototype measurement (CPU only, no training, no src edits).

Three arms, each labelled where a stand-in is used:

A. Synthetic long-stream needle (N chunks, default 200k). Keys are mean-pooled
   hash/random-projection word vectors (dim 128, seeded) — a cheap stand-in for
   JEPA step latents, NOT a trained encoder. Reports IVF recall@1/@5 of the
   ground-truth target chunk (absolute) and vs exact scan, scanned fraction,
   wall vs exact scan, and consecutive-chunk cosdist (the JEPA failure mode).

B. Block-sparse attention vs FULL attention on real KDA q/k
   (runs/pyramid/qk_262144.pt, layer-1 head-0, unit-norm rows). Values are
   seeded Gaussian (labelled stand-in; mass depends only on q/k, output error
   also given for V=keys as a sensitivity arm). Selectors: window-only,
   window+top-m blocks by mean-pooled key, by max-pooled key, by oracle maxsim,
   and by IVF over mean-pooled block keys; each with renormalized sparse
   softmax (MoBA-style) and with an NSA-style compressed-representative tail.
   Logit scale tau multiplies the cosine logits (tau=1 is literal); the tau
   sweep shows how sharp attention must be for the gate to pass.

C. cont_v1 backbone subset (default first 20k chunks of arm A): mean-pooled
   model._hidden per chunk and a fresh StepJepaHead (seed 20261211, as in
   tools/jepa_para_diag.py), exact + IVF recall on the subset, consecutive
   cosdist. Skippable with --backbone-chunks 0.

Gate (arm B): mass >= 0.99 AND relerr <= 0.01 at scanned <= 10% of past tokens
for a non-oracle selector. Gate (arm A): recall@5 >= 0.90 at scan <= 5%.

Run: CUDA_VISIBLE_DEVICES= .venv/bin/python tools/infctx_proto.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))

from pyramid_ivf import build_ivf, load_real_qk, probe_order  # noqa: E402

# --------------------------------------------------------------------------
# shared exact / IVF top-k search
# --------------------------------------------------------------------------


def exact_topk(keys: np.ndarray, queries: np.ndarray, k: int) -> np.ndarray:
    out = np.empty((queries.shape[0], k), dtype=np.int64)
    for i in range(0, queries.shape[0], 128):
        s = queries[i : i + 128] @ keys.T
        part = np.argpartition(-s, k - 1, axis=1)[:, :k]
        vals = np.take_along_axis(s, part, axis=1)
        order = np.argsort(-vals, axis=1)
        out[i : i + 128] = np.take_along_axis(part, order, axis=1)
    return out


def ivf_topk(
    keys: np.ndarray,
    queries: np.ndarray,
    lists: list[np.ndarray],
    order: np.ndarray,
    p: int,
    k: int,
) -> tuple[np.ndarray, float]:
    topk = np.empty((queries.shape[0], k), dtype=np.int64)
    scanned = 0
    for i in range(queries.shape[0]):
        cand = np.concatenate([lists[c] for c in order[i, :p]])
        scanned += cand.shape[0]
        s = keys[cand] @ queries[i]
        kk = min(k, cand.shape[0])
        part = np.argpartition(-s, kk - 1)[:kk]
        part = part[np.argsort(-s[part])]
        topk[i, :kk] = cand[part]
        topk[i, kk:] = cand[part[-1]]
    return topk, scanned / (queries.shape[0] * keys.shape[0])


def recall_at(pred_topk: np.ndarray, targets: np.ndarray, r: int) -> float:
    return float(np.mean([targets[i] in pred_topk[i, :r] for i in range(len(targets))]))


def consec_cosdist(keys: np.ndarray) -> dict[str, float]:
    a, b = keys[:-1], keys[1:]
    cos = np.einsum("ij,ij->i", a, b) / (
        np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12
    )
    rng = np.random.default_rng(99)
    ia = rng.integers(0, len(keys), size=2000)
    ib = rng.integers(0, len(keys), size=2000)
    cosr = np.einsum("ij,ij->i", keys[ia], keys[ib]) / (
        np.linalg.norm(keys[ia], axis=1) * np.linalg.norm(keys[ib], axis=1) + 1e-12
    )
    return {
        "mean": float((1 - cos).mean()),
        "median": float(np.median(1 - cos)),
        "random_pair_mean": float((1 - cosr).mean()),
    }


def unit(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


# --------------------------------------------------------------------------
# Arm A: synthetic stream + hash keys
# --------------------------------------------------------------------------

FIRSTS = [f"name{i:03d}" for i in range(200)]
LASTS = [f"house{i:03d}" for i in range(200)]
ATTRS = [f"item{i:03d}" for i in range(250)]
TOPICS = [[f"topic{i:03d}a", f"topic{i:03d}b"] for i in range(300)]
TEMPLATES: list[list[str]] = [
    "the record shows that {E} kept {N} {A} beside the old station",
    "according to the ledger {E} stored {N} {A} near the harbour wall",
    "witnesses noted that {E} carried {N} {A} through the narrow market lane",
    "the archive entry lists {E} with {N} {A} under the north bridge",
    "local reports say {E} delivered {N} {A} to the hillside workshop",
    "the quarterly note confirms {E} received {N} {A} at the river depot",
    "inspectors found {E} counting {N} {A} inside the timber yard",
    "the harbour clerk wrote that {E} shipped {N} {A} past the lighthouse",
    "neighbours recalled {E} hiding {N} {A} beneath the chapel steps",
    "the survey team recorded {E} moving {N} {A} across the frozen field",
    "a marginal annotation states {E} guarded {N} {A} during the long winter",
    "the ferry manifest shows {E} loading {N} {A} before dawn",
    "students were told {E} traded {N} {A} for copper tools at the fair",
    "the engineer certified {E} installed {N} {A} along the canal bank",
    "old letters mention {E} burying {N} {A} behind the orchard gate",
    "the customs officer counted {E} presenting {N} {A} at the border post",
]


def gen_stream(n: int, seed: int, dim: int) -> dict:
    rng = np.random.default_rng(seed)
    scale = 1.0 / np.sqrt(dim)
    first_v = rng.standard_normal((len(FIRSTS), dim), dtype=np.float32) * scale
    last_v = rng.standard_normal((len(LASTS), dim), dtype=np.float32) * scale
    attr_v = rng.standard_normal((len(ATTRS), dim), dtype=np.float32) * scale
    topic_v = rng.standard_normal((300, 2, dim), dtype=np.float32) * scale
    num_v = rng.standard_normal((90000, dim), dtype=np.float32) * scale
    vocab: dict[str, int] = {}
    for t in TEMPLATES:
        for w in t.split():
            if "{E}" not in w and "{N}" not in w and "{A}" not in w and w not in vocab:
                vocab[w] = len(vocab)
    word_v = rng.standard_normal((len(vocab), dim), dtype=np.float32) * scale
    templ_sum = np.array(
        [
            sum(word_v[vocab[w]] for w in t.split() if w not in ("{E}", "{N}", "{A}"))
            for t in TEMPLATES
        ],
        dtype=np.float32,
    )
    fi = rng.integers(0, len(FIRSTS), n)
    li = rng.integers(0, len(LASTS), n)
    num = rng.integers(10000, 100000, n)
    ai = rng.integers(0, len(ATTRS), n)
    ti = rng.integers(0, len(TEMPLATES), n)
    topic = (np.arange(n) // 25) % 300  # episode of 25 chunks shares a topic
    keys = unit(
        templ_sum[ti]
        + first_v[fi]
        + last_v[li]
        + num_v[num - 10000]
        + attr_v[ai]
        + topic_v[topic, 0]
        + topic_v[topic, 1]
    ).astype(np.float32)
    # IDF-style variant: frequent template words downweighted (0.3), topic 0.5.
    # Both variants are reported; the unweighted one is the literal mean-pool.
    keys_idf = unit(
        0.3 * templ_sum[ti]
        + first_v[fi]
        + last_v[li]
        + num_v[num - 10000]
        + attr_v[ai]
        + 0.5 * (topic_v[topic, 0] + topic_v[topic, 1])
    ).astype(np.float32)
    return {
        "fi": fi,
        "li": li,
        "num": num,
        "ai": ai,
        "ti": ti,
        "topic": topic,
        "keys": keys,
        "keys_idf": keys_idf,
        "first_v": first_v,
        "last_v": last_v,
        "attr_v": attr_v,
        "topic_v": topic_v,
        "num_v": num_v,
        "templ_sum": templ_sum,
    }


def chunk_text(st: dict, i: int) -> str:
    t = TEMPLATES[int(st["ti"][i])]
    return (
        t.replace("{E}", f"{FIRSTS[int(st['fi'][i])]} {LASTS[int(st['li'][i])]}")
        .replace("{N}", str(int(st["num"][i])))
        .replace("{A}", ATTRS[int(st["ai"][i])])
        + f" {TOPICS[int(st['topic'][i])][0]} {TOPICS[int(st['topic'][i])][1]}"
    )


def query_for(
    st: dict, i: int, rng: np.random.Generator, weighted: bool = False
) -> tuple[np.ndarray, str]:
    ti = int(rng.integers(0, len(TEMPLATES)))
    while ti == int(st["ti"][i]):
        ti = int(rng.integers(0, len(TEMPLATES)))
    w_templ = 0.3 if weighted else 1.0
    w_topic = 0.5 if weighted else 1.0
    parts = [
        w_templ * st["templ_sum"][ti],
        st["first_v"][st["fi"][i]],
        st["last_v"][st["li"][i]],
        st["num_v"][st["num"][i] - 10000],
    ]
    words = (
        TEMPLATES[ti]
        .replace("{E}", f"{FIRSTS[st['fi'][i]]} {LASTS[st['li'][i]]}")
        .replace("{N}", str(int(st["num"][i])))
        .replace("{A}", ATTRS[st["ai"][i]])
    )
    if rng.random() < 0.8:
        parts.append(st["attr_v"][st["ai"][i]])
    else:
        words = words.replace(ATTRS[st["ai"][i]], "").replace("  ", " ")
    if rng.random() < 0.5:
        parts.append(
            w_topic * (st["topic_v"][st["topic"][i], 0] + st["topic_v"][st["topic"][i], 1])
        )
        words += f" {TOPICS[st['topic'][i]][0]} {TOPICS[st['topic'][i]][1]}"
    q = unit(np.sum(parts, axis=0, keepdims=True).astype(np.float32))[0]
    return q, words


def arm_synthetic(n: int, n_queries: int, dim: int, ivf_k: int, seed: int) -> dict:
    print(f"[A] synthetic chunks={n} dim={dim} queries={n_queries}", flush=True)
    t0 = time.time()
    st = gen_stream(n, seed, dim)
    rngq = np.random.default_rng(seed + 1)
    targets = rngq.integers(0, n, size=n_queries)
    qpairs = [query_for(st, int(t), rngq) for t in targets]
    queries = np.stack([q for q, _ in qpairs]).astype(np.float32)
    qtexts = [w for _, w in qpairs]
    rngq2 = np.random.default_rng(seed + 1)
    _ = rngq2.integers(0, n, size=n_queries)  # consume the targets draw, same choices
    queries_idf = np.stack(
        [query_for(st, int(t), rngq2, weighted=True)[0] for t in targets]
    ).astype(np.float32)
    print(f"[A] keys built {time.time() - t0:.1f}s", flush=True)

    def evaluate(keys_v: np.ndarray, queries_v: np.ndarray, label: str) -> dict:
        t_e = time.time()
        exact5 = exact_topk(keys_v, queries_v, 5)
        exact_wall = time.time() - t_e
        out: dict = {
            "label": label,
            "consec_cosdist": consec_cosdist(keys_v),
            "exact_scan_recall@1_abs": recall_at(exact5, targets, 1),
            "exact_scan_recall@5_abs": recall_at(exact5, targets, 5),
            "exact_scan_wall_s": exact_wall,
            "ivf": [],
        }
        print(
            f"[A:{label}] exact recall@1={out['exact_scan_recall@1_abs']:.3f} "
            f"@5={out['exact_scan_recall@5_abs']:.3f} wall={exact_wall:.2f}s "
            f"consec={out['consec_cosdist']}",
            flush=True,
        )
        t_b = time.time()
        cent, lists, stats = build_ivf(keys_v, ivf_k, 10, seed, 8192)
        out["ivf_build_s"] = time.time() - t_b
        out["ivf_stats"] = stats
        order = probe_order(queries_v, cent, "euclidean")
        for p in (1, 4, 16, 32, 64, 256):
            t_p = time.time()
            top5, scan = ivf_topk(keys_v, queries_v, lists, order, p, 5)
            wall = time.time() - t_p
            row = {
                "p": p,
                "scan_frac": float(scan),
                "recall@1_abs": recall_at(top5, targets, 1),
                "recall@5_abs": recall_at(top5, targets, 5),
                "recall@1_vs_exact": float(np.mean(top5[:, 0] == exact5[:, 0])),
                "recall@5_vs_exact": float(
                    np.mean([len(set(top5[i]) & set(exact5[i])) / 5 for i in range(len(targets))])
                ),
                "wall_s": wall,
            }
            out["ivf"].append(row)
            print(
                f"[A:{label}] p={p:<4d} scan={100 * scan:5.2f}% abs@1={row['recall@1_abs']:.3f} "
                f"abs@5={row['recall@5_abs']:.3f} vsExact@1={row['recall@1_vs_exact']:.3f} "
                f"wall={wall:.2f}s",
                flush=True,
            )
        return out

    res: dict = {
        "n_chunks": n,
        "dim": dim,
        "n_queries": n_queries,
        "variants": {
            "unweighted_meanpool": evaluate(st["keys"], queries, "unweighted"),
            "idf_weighted": evaluate(st["keys_idf"], queries_idf, "idf"),
        },
    }
    res["_stream"] = st
    res["_targets"] = targets
    res["_qtexts"] = qtexts
    return res


# --------------------------------------------------------------------------
# Arm B: block-sparse attention vs full attention (real q/k)
# --------------------------------------------------------------------------


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def arm_attention(
    seq: int, n_queries: int, block: int, window: int, taus: list[float], seed: int
) -> dict:
    print(f"[B] real qk seq={seq} queries={n_queries} B={block} W={window}", flush=True)
    keys, queries_all = load_real_qk(ROOT / "runs" / "pyramid" / "qk_262144.pt", 0, 0)
    keys = keys[:seq]
    d = keys.shape[1]
    rngv = np.random.default_rng(seed)
    values = unit(rngv.standard_normal((seq, d), dtype=np.float32)).astype(np.float32)
    nb = seq // block
    kb = keys[: nb * block].reshape(nb, block, d)
    block_mean_k = kb.mean(axis=1)
    block_max_k = kb.max(axis=1)
    vb = values[: nb * block].reshape(nb, block, d)
    block_mean_v = vb.mean(axis=1)
    kb_as_v = keys  # sensitivity arm: V = K

    t0 = time.time()
    cent, lists, _stats = build_ivf(block_mean_k.astype(np.float32), 256, 10, seed, 8192)
    print(f"[B] block IVF (k=256 over {nb} blocks) built {time.time() - t0:.1f}s", flush=True)

    rngq = np.random.default_rng(seed + 5)
    positions = np.sort(rngq.choice(np.arange(32768, seq), size=n_queries, replace=False))
    qpos = queries_all[positions]
    ivf_order = probe_order(qpos.astype(np.float32), cent, "euclidean")

    ms = [0, 8, 32, 128]
    configs: list[dict] = []
    main_taus = taus if taus else [1.0, 16.0]
    for tau in main_taus:
        for sel in ("mean", "maxpool", "oracle", "ivf64", "ivf256"):
            for m in ms:
                if sel.startswith("ivf") and m == 0:
                    continue
                configs.append({"sel": sel, "m": m, "tau": tau, "arm": "sparse"})
                configs.append({"sel": sel, "m": m, "tau": tau, "arm": "nsa"})
    for tau in (4.0, 64.0):
        configs.append({"sel": "mean", "m": 32, "tau": tau, "arm": "sparse"})
        configs.append({"sel": "mean", "m": 32, "tau": tau, "arm": "nsa"})
    acc: dict[str, dict] = {}
    for c in configs:
        key = json.dumps(c, sort_keys=True)
        acc[key] = {**c, "mass": 0.0, "relerr": 0.0, "scan": 0.0, "n": 0}
    extra_key_arm = {"sel": "mean", "m": 32, "tau": 16.0, "arm": "nsa", "values": "V=K"}
    acc[json.dumps(extra_key_arm, sort_keys=True)] = {
        **extra_key_arm,
        "mass": 0.0,
        "relerr": 0.0,
        "scan": 0.0,
        "n": 0,
    }

    t0 = time.time()
    for qi, t in enumerate(positions):
        t = int(t)
        n_past = t + 1
        win_start = max(0, n_past - window)
        eff_start = (win_start // block) * block
        n_distant = eff_start // block
        base_cos = keys[:n_past] @ qpos[qi]
        mean_scores = block_mean_k[:n_distant] @ qpos[qi] if n_distant else np.zeros(0)
        max_scores = block_max_k[:n_distant] @ qpos[qi] if n_distant else np.zeros(0)
        if n_distant:
            full_blocks = base_cos[: n_distant * block].reshape(n_distant, block)
            oracle_scores = full_blocks.max(axis=1)
        else:
            oracle_scores = np.zeros(0)
        rankings: dict[str, np.ndarray] = {
            "mean": np.argsort(-mean_scores) if n_distant else np.zeros(0, dtype=int),
            "maxpool": np.argsort(-max_scores) if n_distant else np.zeros(0, dtype=int),
            "oracle": np.argsort(-oracle_scores) if n_distant else np.zeros(0, dtype=int),
        }
        for sel, p in (("ivf64", 64), ("ivf256", 256)):
            cand = (
                np.concatenate([lists[c] for c in ivf_order[qi, :p]])
                if len(lists)
                else np.zeros(0, dtype=int)
            )
            cand = cand[cand < n_distant]
            if cand.size:
                rankings[sel] = cand[np.argsort(-mean_scores[cand])]
            else:
                rankings[sel] = np.zeros(0, dtype=int)

        for tau in sorted({c["tau"] for c in configs}):
            logits = tau * base_cos
            w_full = softmax(logits)
            out_full = w_full @ values[:n_past]
            out_full_kv = w_full @ kb_as_v[:n_past]
            for c in configs:
                if c["tau"] != tau:
                    continue
                sel_blocks = rankings[c["sel"]][: c["m"]]
                sel_set = set(int(b) for b in sel_blocks)
                idx_parts = [np.arange(eff_start, n_past)]
                for b in sel_blocks:
                    idx_parts.append(np.arange(int(b) * block, (int(b) + 1) * block))
                idx = np.concatenate(idx_parts) if len(idx_parts) > 1 else idx_parts[0]
                mass = float(w_full[idx].sum())
                scan = idx.shape[0] / n_past
                if c["arm"] == "sparse":
                    out = softmax(logits[idx]) @ values[idx]
                else:
                    rep_blocks = np.array(
                        [b for b in range(n_distant) if b not in sel_set], dtype=int
                    )
                    rep_logits = (
                        tau * (block_mean_k[rep_blocks] @ qpos[qi])
                        if rep_blocks.size
                        else np.zeros(0)
                    )
                    all_logits = np.concatenate([logits[idx], rep_logits])
                    all_vals = (
                        np.concatenate([values[idx], block_mean_v[rep_blocks]], axis=0)
                        if rep_blocks.size
                        else values[idx]
                    )
                    out = softmax(all_logits) @ all_vals
                    scan = (idx.shape[0] + rep_blocks.shape[0]) / n_past
                relerr = float(np.linalg.norm(out - out_full) / (np.linalg.norm(out_full) + 1e-12))
                a = acc[json.dumps(c, sort_keys=True)]
                a["mass"] += mass
                a["relerr"] += relerr
                a["scan"] += scan
                a["n"] += 1
                if c["sel"] == "mean" and c["m"] == 32 and tau == 16.0 and c["arm"] == "nsa":
                    a2 = acc[json.dumps(extra_key_arm, sort_keys=True)]
                    rep_blocks = np.array(
                        [b for b in range(n_distant) if b not in sel_set], dtype=int
                    )
                    rep_logits = (
                        tau * (block_mean_k[rep_blocks] @ qpos[qi])
                        if rep_blocks.size
                        else np.zeros(0)
                    )
                    vals_k = (
                        np.concatenate([kb_as_v[idx], block_mean_k[rep_blocks]], axis=0)
                        if rep_blocks.size
                        else kb_as_v[idx]
                    )
                    out2 = softmax(np.concatenate([logits[idx], rep_logits])) @ vals_k
                    a2["mass"] += mass
                    a2["relerr"] += float(
                        np.linalg.norm(out2 - out_full_kv) / (np.linalg.norm(out_full_kv) + 1e-12)
                    )
                    a2["scan"] += scan
                    a2["n"] += 1
        if qi % 64 == 0:
            print(f"[B] query {qi}/{n_queries} {time.time() - t0:.1f}s", flush=True)
    rows = []
    for a in acc.values():
        if a["n"] == 0:
            continue
        rows.append(
            {
                **{kk: a[kk] for kk in a if kk not in ("mass", "relerr", "scan", "n")},
                "mass_captured": a["mass"] / a["n"],
                "relerr": a["relerr"] / a["n"],
                "scan_frac": a["scan"] / a["n"],
            }
        )
    rows.sort(key=lambda r: (r["tau"], r["sel"], r["m"], r["arm"]))
    gate_rows = [
        r
        for r in rows
        if r.get("values") is None
        and r["sel"] != "oracle"
        and r["mass_captured"] >= 0.99
        and r["relerr"] <= 0.01
        and r["scan_frac"] <= 0.10
    ]
    print(f"[B] done {time.time() - t0:.1f}s gate_rows={len(gate_rows)}", flush=True)
    for r in rows:
        if r["tau"] in (1.0, 16.0) and r["m"] in (0, 32, 128):
            print(
                f"[B] tau={r['tau']:<5} sel={r['sel']:<8} m={r['m']:<4} arm={r['arm']:<7}"
                f" mass={r['mass_captured']:.4f} relerr={r['relerr']:.4f}"
                f" scan={100 * r['scan_frac']:.2f}%",
                flush=True,
            )
    return {
        "seq": seq,
        "n_queries": n_queries,
        "block": block,
        "window": window,
        "values": "seeded Gaussian unit rows (stand-in); sensitivity arm V=K",
        "logits": "tau * cos(q,k) on unit-norm real KDA head-0 q/k",
        "rows": rows,
        "gate_pass_rows": gate_rows,
        "wall_s": time.time() - t0,
    }


# --------------------------------------------------------------------------
# Arm C: cont_v1 backbone subset
# --------------------------------------------------------------------------


def arm_backbone(
    st: dict, targets: np.ndarray, qtexts_all: list[str], n_chunks: int, n_queries: int, seed: int
) -> dict:
    import torch

    from dormouse_train.config_load import load_config
    from dormouse_train.data.tokenizer import Tokenizer
    from dormouse_train.model.model import DormouseModel
    from dormouse_train.model.step_jepa import StepJepaHead

    print(f"[C] backbone subset chunks={n_chunks}", flush=True)
    tok = Tokenizer.from_json(str(ROOT / "tokenizer32k_special.json"))
    eos = tok.token_to_id("<|end|>")
    cfg = load_config(str(ROOT / "configs" / "step_jepa_b2_arm.toml"))
    import dataclasses

    model_cfg = dataclasses.replace(cfg.model, step_jepa_weight=0.0)
    torch.manual_seed(7)
    model = DormouseModel(model_cfg)
    ckpt = torch.load(str(ROOT / "runs" / "cont_v1_init.pt"), map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model"], strict=False)
    del ckpt
    model.eval()
    torch.manual_seed(20261211)
    head = StepJepaHead(model_cfg.d_model).eval()

    def pool_texts(texts: list[str]) -> np.ndarray:
        seq_len = 1024
        batch = 4
        sums = np.zeros((len(texts), model_cfg.d_model), dtype=np.float64)
        counts = np.zeros(len(texts), dtype=np.int64)
        row: list[int] = []
        spans: list[tuple[int, int, int]] = []  # (text idx, start, end) within row
        pending: list[tuple[list[int], list[tuple[int, int, int]]]] = []

        def flush_rows(force: bool = False) -> None:
            nonlocal row, spans
            if row:
                pending.append((row, spans))
                row, spans = [], []
            while pending and (force or len(pending) >= batch):
                chunk = pending[:batch]
                del pending[:batch]
                x = torch.tensor(
                    [r + [eos] * (seq_len - len(r)) for r, _ in chunk], dtype=torch.long
                )
                with torch.no_grad():
                    hidden = model._hidden(x).float().numpy()
                for ri, (_, sp) in enumerate(chunk):
                    for ti_, s, e in sp:
                        sums[ti_] += hidden[ri, s:e].sum(axis=0)
                        counts[ti_] += e - s

        for ti_, text in enumerate(texts):
            ids = [*tok.encode(text), eos]
            if len(ids) > seq_len:
                ids = ids[:seq_len]
            if len(row) + len(ids) > seq_len:
                flush_rows()
            s = len(row)
            row.extend(ids)
            spans.append((ti_, s, len(row)))
            if len(row) == seq_len:
                flush_rows()
            if ti_ % 2000 == 0 and ti_ > 0:
                print(f"[C] pooled {ti_}/{len(texts)}", flush=True)
        flush_rows(force=True)
        return (sums / np.maximum(counts, 1)[:, None]).astype(np.float32)

    t0 = time.time()
    texts = [chunk_text(st, i) for i in range(n_chunks)]
    pooled = pool_texts(texts)
    print(f"[C] chunk pooling {time.time() - t0:.1f}s", flush=True)
    t0 = time.time()
    keep = [i for i, t in enumerate(targets) if t < n_chunks][:n_queries]
    local_targets = targets[keep]
    qtexts = [qtexts_all[i] for i in keep]  # same paraphrases as arm A
    qpooled = pool_texts(qtexts)
    print(f"[C] query pooling {time.time() - t0:.1f}s nq={len(qtexts)}", flush=True)

    def evaluate(keys_np: np.ndarray, queries_np: np.ndarray, label: str, ivf_k: int) -> dict:
        kk = unit(keys_np.astype(np.float32))
        qq = unit(queries_np.astype(np.float32))
        exact5 = exact_topk(kk, qq, 5)
        cent, lists, stats = build_ivf(kk, ivf_k, 5, seed, 8192)
        order = probe_order(qq, cent, "euclidean")
        rows = []
        for p in (4, 16, 64):
            top5, scan = ivf_topk(kk, qq, lists, order, p, 5)
            rows.append(
                {
                    "p": p,
                    "scan_frac": float(scan),
                    "recall@1_abs": recall_at(top5, local_targets, 1),
                    "recall@5_abs": recall_at(top5, local_targets, 5),
                    "recall@1_vs_exact": float(np.mean(top5[:, 0] == exact5[:, 0])),
                }
            )
        out = {
            "label": label,
            "exact_recall@1_abs": recall_at(exact5, local_targets, 1),
            "exact_recall@5_abs": recall_at(exact5, local_targets, 5),
            "consec_cosdist": consec_cosdist(kk),
            "ivf": rows,
            "ivf_stats": stats,
        }
        print(
            f"[C] {label}: exact@1={out['exact_recall@1_abs']:.3f}"
            f" @5={out['exact_recall@5_abs']:.3f} "
            f"consec={out['consec_cosdist']}",
            flush=True,
        )
        for r in rows:
            print(
                f"[C] {label} p={r['p']} scan={100 * r['scan_frac']:.2f}% "
                f"abs@1={r['recall@1_abs']:.3f} abs@5={r['recall@5_abs']:.3f}",
                flush=True,
            )
        return out

    res: dict = {
        "n_chunks": n_chunks,
        "n_queries": len(local_targets),
        "query_note": "same paraphrase texts as arm A (different template, shared entity/number)",
    }
    res["pooled_hidden"] = evaluate(pooled, qpooled, "mean-pooled hidden 768d", 256)
    with torch.no_grad():
        slots = head.encode(torch.from_numpy(pooled)).numpy().reshape(len(pooled), -1)
        qslots = head.encode(torch.from_numpy(qpooled)).numpy().reshape(len(qpooled), -1)
    res["jepa_slots_fresh"] = evaluate(
        slots, qslots, "fresh StepJepaHead slots 128d (seed 20261211)", 256
    )
    return res


# --------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--chunks", type=int, default=200000)
    ap.add_argument("--queries", type=int, default=512)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--ivf-k", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--backbone-chunks", type=int, default=20000)
    ap.add_argument("--attn-seq", type=int, default=262144)
    ap.add_argument("--attn-queries", type=int, default=256)
    ap.add_argument("--attn-block", type=int, default=64)
    ap.add_argument("--attn-window", type=int, default=8192)
    ap.add_argument("--taus", default="1,16")
    ap.add_argument("--skip-synth", action="store_true")
    ap.add_argument("--skip-attn", action="store_true")
    ap.add_argument("--skip-backbone", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    taus = [float(x) for x in args.taus.split(",") if x.strip()]
    results: dict = {"args": {k: str(v) for k, v in vars(args).items()}}

    def dump() -> None:
        if args.out:
            args.out.write_text(json.dumps(results) + "\n")

    st = targets = qtexts_all = None
    if not args.skip_synth:
        a = arm_synthetic(args.chunks, args.queries, args.dim, args.ivf_k, args.seed)
        st, targets, qtexts_all = a.pop("_stream"), a.pop("_targets"), a.pop("_qtexts")
        results["synthetic_hash"] = a
        dump()
    if not args.skip_attn:
        try:
            results["attention_real_qk"] = arm_attention(
                args.attn_seq, args.attn_queries, args.attn_block, args.attn_window, taus, args.seed
            )
        except Exception as exc:  # keep other arms' results
            results["attention_real_qk_error"] = repr(exc)
            print(f"[B] FAILED: {exc!r}", flush=True)
        dump()
    if not args.skip_backbone and args.backbone_chunks > 0 and st is not None:
        try:
            results["backbone_subset"] = arm_backbone(
                st, targets, qtexts_all, args.backbone_chunks, args.queries, args.seed
            )
        except Exception as exc:
            results["backbone_subset_error"] = repr(exc)
            print(f"[C] FAILED: {exc!r}", flush=True)
        dump()

    payload = json.dumps(results)
    if args.out:
        args.out.write_text(payload + "\n")
    print(
        "INFCTX_JSON " + payload[:200] + " ...<truncated in log; full JSON in --out file>",
        flush=True,
    )
    print("INFCTX_DONE", flush=True)


if __name__ == "__main__":
    main()

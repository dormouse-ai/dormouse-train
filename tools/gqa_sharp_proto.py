"""Real-GQA sharpness + block-sparse attention measurement (CPU only, no training).

Arm B rerun of research/INFINITE-CONTEXT.md section 5 on REAL GQA q/k/v.

Extraction: checkpoint `runs/sft_posttrain_full_r2/ckpt.pt` (config
`configs/sft_posttrain_full.toml`, 12L kda/kda/gqa, seq_len 1024, GQA layers
2/5/8/11, 12 q-heads / 2 kv-heads / head_dim 64) is run over a contiguous
131,072-token stream from `data-pretrain-bound/train.bin` (uint16 memmap) in
1,024-token windows (the trained window; the model cannot forward longer,
`GQA.max_seq=1024` at src/dormouse_train/model/gqa.py:146-151). Each GQA
module's `_project` (gqa.py:189-207, called from forward at gqa.py:154) is
wrapped: the wrapper records the raw (pre-RoPE) q projection at sampled query
positions, the raw k projection and v for every token, and verifies on the
first window that re-rotating the raw projections reproduces the module's own
rotated q/k exactly. KDA state resets per window (the trained regime); RoPE
positions restart per window. That tiling is labelled, not hidden.

Analysis, per GQA layer and query head, for sampled queries (positions in
[98304, 131072)): full causal softmax over the concatenated 131k-token past
vs window-8192-exact + top-m distant 64-token blocks (m in {0,8,32,128,512}),
selectors = mean-pooled block key (exact scan), IVF over mean-pooled block
keys (k=128 clusters, p=32 probed), and oracle by true block mass (ceiling).
Logits use the captured rotated q/k at scale head_dim**-0.5 (gqa.py:102).

Two RoPE continuations past the trained 1024 range are reported separately:
`tiled` (position mod 1024, i.e. the literal as-captured rotations concatenated)
and `global` (same RoPE formula extrapolated to absolute positions
0..131071; positions past 1023 are untrained). Within-tile sharpness
(past restricted to the query's own 1024-token window) is identical under
both and is reported as the trained-regime diagnostic.

Gate: mass >= 0.99 AND relerr <= 0.01 at scanned <= 10% of past tokens, on
>= 3 of 4 GQA layers (non-oracle selector), per RoPE variant, per layer.

Run (from repo root /home/sehaxe/dormouse2/train):
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 \
    .venv/bin/python tools/gqa_sharp_proto.py \
    --out /tmp/opencode/gqa_sharp_results.json \
    --save-qkv /tmp/opencode/gqa_qkv_131k.pt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

BLOCK = 64
WINDOW = 8192
MS = (0, 8, 32, 128, 512)
SELECTORS = ("mean", "ivf", "oracle")
IVF_K = 128
IVF_P = 32
GQA_LAYERS = (2, 5, 8, 11)


# --------------------------------------------------------------------------
# extraction
# --------------------------------------------------------------------------


def extract(args) -> dict:
    import torch

    from dormouse_train.config_load import load_config
    from dormouse_train.model.model import DormouseModel

    torch.set_num_threads(args.threads)
    t_start = time.time()
    cfg = load_config(str(ROOT / args.config))
    model = DormouseModel(cfg.model)
    ckpt = torch.load(str(ROOT / args.ckpt), map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    if missing or unexpected:
        raise SystemExit(f"load mismatch missing={missing[:5]} unexpected={unexpected[:5]}")
    del ckpt
    model.eval()
    print(
        f"[extract] model built+loaded step config seq_len={cfg.model.seq_len} "
        f"{time.time() - t_start:.1f}s",
        flush=True,
    )

    rng = np.random.default_rng(args.seed)
    qpos = np.sort(
        rng.choice(np.arange(args.query_min, args.tokens), size=args.queries, replace=False)
    )
    qpos_set = {int(p): i for i, p in enumerate(qpos)}

    layers: dict[int, dict] = {}
    for li in GQA_LAYERS:
        attn = model.blocks[li].attn
        assert type(attn).__name__ == "GQA" and not attn.parallax
        layers[li] = {
            "mod": attn,
            "raw_k": [],
            "v": [],
            "raw_q_samp": np.zeros((args.queries, attn.n_heads, attn.head_dim), dtype=np.float16),
            "calls": 0,
            "verify_maxdiff": None,
        }

    win = int(cfg.model.seq_len)
    state = {"window": 0}

    def make_wrapper(li: int, mod):
        orig = mod._project

        def wrapped(x, positions=None):
            q_rot, k_rot, v = orig(x, positions)
            entry = layers[li]
            entry["calls"] += 1
            b, s, _ = x.shape
            assert b == 1 and s == win, (b, s)
            if positions is not None:
                assert torch.equal(positions[0], torch.arange(s)), li
            q_raw = mod.q_proj(x).view(b, s, mod.n_heads, mod.head_dim)
            k_raw = mod.k_proj(x).view(b, s, mod.n_kv_heads, mod.head_dim)
            if entry["verify_maxdiff"] is None:
                cos, sin = mod._tables(x.dtype)
                cos, sin = cos[:s], sin[:s]

                def rot(t):
                    t = t.transpose(1, 2)
                    e, o = t[..., 0::2], t[..., 1::2]
                    return torch.stack((e * cos - o * sin, e * sin + o * cos), dim=-1).flatten(-2)

                dq = float((rot(q_raw) - q_rot).abs().max())
                dk = float((rot(k_raw) - k_rot).abs().max())
                entry["verify_maxdiff"] = max(dq, dk)
                print(
                    f"[extract] layer {li} re-rotation verify maxdiff={max(dq, dk):.2e}", flush=True
                )
            entry["raw_k"].append(k_raw[0].detach().half().numpy())  # [s,nkv,d]
            entry["v"].append(v[0].transpose(0, 1).detach().half().numpy())  # [nkv,s,d]->[s,nkv,d]
            start = state["window"] * win
            for local in range(s):
                qi = qpos_set.get(start + local)
                if qi is not None:
                    entry["raw_q_samp"][qi] = q_raw[0, local].detach().half().numpy()
            return q_rot, k_rot, v

        return wrapped

    for li, entry in layers.items():
        entry["mod"]._project = make_wrapper(li, entry["mod"])

    buf = np.memmap(str(ROOT / args.bin), dtype=np.uint16, mode="r")
    if args.offset + args.tokens > len(buf):
        raise SystemExit("stream runs past end of bin")
    seg = np.asarray(buf[args.offset : args.offset + args.tokens])
    if int(seg.max()) >= int(cfg.model.vocab):
        raise SystemExit(f"token id >= vocab: {int(seg.max())} >= {cfg.model.vocab}")
    n_win = args.tokens // win
    t0 = time.time()
    with torch.no_grad():
        for w in range(n_win):
            state["window"] = w
            x = torch.from_numpy(seg[w * win : (w + 1) * win].astype(np.int64))[None]
            model._hidden(x)
            if (w + 1) % 16 == 0 or w == 0:
                print(f"[extract] window {w + 1}/{n_win} {time.time() - t0:.1f}s", flush=True)
    for entry in layers.values():
        assert entry["calls"] == n_win, (entry["calls"], n_win)
        assert entry["verify_maxdiff"] is not None and entry["verify_maxdiff"] < 1e-4, entry[
            "verify_maxdiff"
        ]
    out = {
        "qpos": qpos,
        "layers": {
            li: {
                "raw_k": np.concatenate(e["raw_k"], axis=0),
                "v": np.concatenate(e["v"], axis=0),
                "raw_q_samp": e["raw_q_samp"],
                "verify_maxdiff": e["verify_maxdiff"],
                "calls": e["calls"],
            }
            for li, e in layers.items()
        },
        "wall_s": time.time() - t0,
        "total_s": time.time() - t_start,
        "win": win,
    }
    del model
    return out


# --------------------------------------------------------------------------
# analysis
# --------------------------------------------------------------------------


def rotate_rows(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """x [T, H, D] with cos/sin pre-expanded to [T, 1, D/2]; pairing as gqa.py:274-277."""
    out = np.empty_like(x)
    e, o = x[..., 0::2], x[..., 1::2]
    out[..., 0::2] = e * cos - o * sin
    out[..., 1::2] = e * sin + o * cos
    return out


def softmax_cols(logits: np.ndarray) -> np.ndarray:
    logits = logits - logits.max(axis=0, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=0, keepdims=True)


def analyze_layer(raw_k, v, raw_q_samp, qpos, tables, win, seed) -> dict:
    """raw_k/v: [T, nkv, D] fp16; raw_q_samp: [NQ, NH, D] fp16. tables per variant.

    Sparse outputs use the identity softmax_S(v) = sum_{i in S} p_i v_i / sum_S p_i
    with p the FULL softmax, aggregated per complete block (block_pV) plus a
    token-level window sum; cumulative sums over the ranked distant blocks give
    every m in one pass. Algebraically identical to renormalised sparse softmax.
    """
    from pyramid_ivf import build_ivf, probe_order

    assert raw_k.shape == v.shape and raw_k.shape[2] == raw_q_samp.shape[2], (
        raw_k.shape,
        v.shape,
        raw_q_samp.shape,
    )
    T, nkv, D = raw_k.shape
    NH = raw_q_samp.shape[1]
    scale = D**-0.5
    heads_per_kv = NH // nkv
    nb = T // BLOCK
    results: dict[tuple, dict] = {}
    sharp_per_head: list[dict] = [
        {
            "head": head,
            "kv_head": head // heads_per_kv,
            "logit_std": 0.0,
            "perplexity": 0.0,
            "perplexity_frac": 0.0,
            "eff_n": 0.0,
            "top64_mass": 0.0,
            "top1pct_block_mass": 0.0,
            "wt_logit_std": 0.0,
            "wt_perplexity_frac": 0.0,
            "wt_top64_mass": 0.0,
            "n": 0,
        }
        for head in range(NH)
    ]

    for variant, (cos_k, sin_k, cos_q, sin_q) in tables.items():
        K = rotate_rows(raw_k.astype(np.float32), cos_k[:, None, :], sin_k[:, None, :])
        Q = rotate_rows(raw_q_samp.astype(np.float32), cos_q[:, None, :], sin_q[:, None, :])
        Vf = v.astype(np.float32)
        for kv in range(nkv):
            Kkv = K[:, kv, :]
            Vkv = Vf[:, kv, :]
            Vblocks = Vkv[: nb * BLOCK].reshape(nb, BLOCK, D)
            block_mean_k = Kkv[: nb * BLOCK].reshape(nb, BLOCK, D).mean(axis=1)
            cent, lists, ivf_stats = build_ivf(
                block_mean_k.astype(np.float32), IVF_K, 10, seed + kv, 8192
            )
            hs = list(range(kv * heads_per_kv, (kv + 1) * heads_per_kv))
            g = len(hs)
            order = probe_order(
                Q[:, hs, :].reshape(-1, D).astype(np.float32), cent, "euclidean"
            ).reshape(len(qpos), g, -1)
            cand_mean = 0.0
            for qi, t in enumerate(qpos):
                t = int(t)
                past = t + 1
                eff_start = (max(0, past - WINDOW) // BLOCK) * BLOCK
                n_dist = eff_start // BLOCK
                win_len = past - eff_start
                tile_start = (t // win) * win
                logits = (Kkv[:past] @ Q[qi, hs].T) * scale  # [past, g]
                p = softmax_cols(logits)
                out_full = p.T @ Vkv[:past]  # [g, D]
                nbc = past // BLOCK
                bm = p[: nbc * BLOCK].reshape(nbc, BLOCK, g).sum(axis=1)  # [nbc, g]
                Pb = p[: nbc * BLOCK].reshape(nbc, BLOCK, g)
                block_pV = np.matmul(Pb.transpose(0, 2, 1), Vblocks[:nbc])  # [nbc,g,D]
                win_p = p[eff_start:past]
                win_mass = win_p.sum(axis=0)
                win_pV = win_p.T @ Vkv[eff_start:past]
                mean_scores = block_mean_k[:n_dist] @ Q[qi, hs].T
                rank_mean = np.argsort(-mean_scores, axis=0)
                rank_oracle = np.argsort(-bm[:n_dist], axis=0)
                # vectorised sharpness over the head group
                ent = -np.sum(np.where(p > 0, p * np.log(np.maximum(p, 1e-300)), 0.0), axis=0)
                top64 = (
                    np.partition(p, -64, axis=0)[-64:].sum(axis=0) if past >= 64 else p.sum(axis=0)
                )
                n_top_blk = max(1, round(0.01 * nbc))
                top1pct = np.partition(bm, -n_top_blk, axis=0)[-n_top_blk:].sum(axis=0)
                lw = logits[tile_start:past]
                pw = softmax_cols(lw)
                entw = -np.sum(np.where(pw > 0, pw * np.log(np.maximum(pw, 1e-300)), 0.0), axis=0)
                wt_top64 = (
                    np.partition(pw, -64, axis=0)[-64:].sum(axis=0)
                    if len(pw) >= 64
                    else pw.sum(axis=0)
                )
                lstd = logits.std(axis=0)
                effn = 1.0 / np.maximum((p * p).sum(axis=0), 1e-300)
                for gi, head in enumerate(hs):
                    sp = sharp_per_head[head]
                    sp["logit_std"] += float(lstd[gi])
                    sp["perplexity"] += float(np.exp(ent[gi]))
                    sp["perplexity_frac"] += float(np.exp(ent[gi]) / past)
                    sp["eff_n"] += float(effn[gi])
                    sp["top64_mass"] += float(top64[gi])
                    sp["top1pct_block_mass"] += float(top1pct[gi])
                    sp["wt_logit_std"] += float(lw[:, gi].std())
                    sp["wt_perplexity_frac"] += float(np.exp(entw[gi]) / len(lw))
                    sp["wt_top64_mass"] += float(wt_top64[gi])
                    sp["n"] += 1
                    cand = np.concatenate([lists[c] for c in order[qi, gi, :IVF_P]])
                    cand = cand[cand < n_dist]
                    cand_mean += cand.shape[0] / max(n_dist, 1)
                    rank_ivf = (
                        cand[np.argsort(-mean_scores[cand, gi])]
                        if cand.size
                        else np.zeros(0, dtype=np.int64)
                    )
                    out_n = np.linalg.norm(out_full[gi]) + 1e-12
                    for sel, ranking in (
                        ("mean", rank_mean[:, gi]),
                        ("oracle", rank_oracle[:, gi]),
                        ("ivf", rank_ivf),
                    ):
                        if ranking.size:
                            cum_p = np.cumsum(bm[ranking, gi])
                            cum_pV = np.cumsum(block_pV[ranking, gi, :], axis=0)
                        for m in MS:
                            mm = min(m, int(ranking.size))
                            if mm > 0:
                                mass = float(win_mass[gi] + cum_p[mm - 1])
                                out = (win_pV[gi] + cum_pV[mm - 1]) / mass
                                ntok = win_len + mm * BLOCK
                            else:
                                mass = float(win_mass[gi])
                                out = win_pV[gi] / mass
                                ntok = win_len
                            if not np.isfinite(out).all():
                                # selected set underflowed in float32 full-softmax
                                # weights (mass ~0): stable renormalised softmax
                                tok = np.arange(eff_start, past)
                                if mm > 0:
                                    tok = np.concatenate(
                                        [
                                            tok,
                                            (ranking[:mm, None] * BLOCK + np.arange(BLOCK)).ravel(),
                                        ]
                                    )
                                lo = logits[tok, gi].astype(np.float64)
                                lo = lo - lo.max()
                                wgt = np.exp(lo)
                                out = (wgt @ Vkv[tok].astype(np.float64)) / wgt.sum()
                            rerr = float(np.linalg.norm(out - out_full[gi]) / out_n)
                            scan = ntok / past
                            for scope, hh in (("layer", -1), ("head", head)):
                                a = results.setdefault(
                                    (variant, sel, m, scope, hh),
                                    {"mass": 0.0, "relerr": 0.0, "scan": 0.0, "n": 0},
                                )
                                a["mass"] += mass
                                a["relerr"] += rerr
                                a["scan"] += scan
                                a["n"] += 1
                if qi % 64 == 0:
                    print(f"[analyze:{variant}] kv={kv} q {qi}/{len(qpos)}", flush=True)
            print(
                f"[analyze:{variant}] kv={kv} "
                f"ivf cand_frac={cand_mean / (len(qpos) * g):.3f} stats={ivf_stats}",
                flush=True,
            )
    for sp in sharp_per_head:
        n = sp.pop("n")
        for kk in list(sp):
            if kk not in ("head", "kv_head"):
                sp[kk] = sp[kk] / n
    rows = []
    for (variant, sel, m, scope, hh), a in sorted(results.items()):
        rows.append(
            {
                "variant": variant,
                "selector": sel,
                "m": m,
                "scope": scope,
                "head": hh,
                "mass": a["mass"] / a["n"],
                "relerr": a["relerr"] / a["n"],
                "scan": a["scan"] / a["n"],
                "n": a["n"],
            }
        )
    return {"rows": rows, "sharpness_per_head": sharp_per_head}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", default="runs/sft_posttrain_full_r2/ckpt.pt")
    ap.add_argument("--config", default="configs/sft_posttrain_full.toml")
    ap.add_argument("--bin", default="data-pretrain-bound/train.bin")
    ap.add_argument("--offset", type=int, default=200_000_000)
    ap.add_argument("--tokens", type=int, default=131072)
    ap.add_argument("--queries", type=int, default=256)
    ap.add_argument("--query-min", type=int, default=98304)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--save-qkv", type=Path, default=None)
    ap.add_argument(
        "--load-qkv",
        type=Path,
        default=None,
        help="skip extraction; load tensors saved by --save-qkv",
    )
    args = ap.parse_args()

    t_all = time.time()
    if args.load_qkv:
        import torch

        from dormouse_train.config_load import load_config

        pack = torch.load(str(args.load_qkv), map_location="cpu", weights_only=True)
        win = int(load_config(str(ROOT / args.config)).model.seq_len)
        ext = {
            "qpos": pack["qpos"].numpy(),
            "win": win,
            "wall_s": 0.0,
            "layers": {
                li: {
                    "raw_k": pack["layers"][li]["raw_k"].numpy(),
                    "v": pack["layers"][li]["v"].numpy(),
                    "raw_q_samp": pack["layers"][li]["raw_q_samp"].numpy(),
                    "verify_maxdiff": None,
                    "calls": None,
                }
                for li in GQA_LAYERS
            },
        }
        del pack
    else:
        ext = extract(args)
    qpos = ext["qpos"]
    T = args.tokens
    D = 64
    freq = 10000.0 ** (-2.0 * np.arange(D // 2, dtype=np.float32) / D)
    pos_all = np.arange(T, dtype=np.float32)
    ang_g = np.outer(pos_all, freq)
    cos_g, sin_g = np.cos(ang_g).astype(np.float32), np.sin(ang_g).astype(np.float32)
    ang_t = np.outer(np.arange(ext["win"], dtype=np.float32), freq)
    cos_t, sin_t = np.cos(ang_t).astype(np.float32), np.sin(ang_t).astype(np.float32)
    tables = {
        "tiled": (
            cos_t[np.arange(T) % ext["win"]],
            sin_t[np.arange(T) % ext["win"]],
            cos_t[qpos % ext["win"]],
            sin_t[qpos % ext["win"]],
        ),
        "global": (cos_g, sin_g, cos_g[qpos], sin_g[qpos]),
    }
    # sharpness_by_variant is computed inside analyze per variant for rows;
    # per-head sharpness there mixes variants in one accumulator set per call
    # is avoided by running analyze twice, once per variant table.
    per_layer = {}
    for li in GQA_LAYERS:
        e = ext["layers"][li]
        per_layer[li] = {}
        for variant in ("tiled", "global"):
            t0 = time.time()
            res = analyze_layer(
                e["raw_k"],
                e["v"],
                e["raw_q_samp"],
                qpos,
                {variant: tables[variant]},
                ext["win"],
                args.seed,
            )
            per_layer[li][variant] = {**res, "wall_s": time.time() - t0}
            print(f"[layer {li}:{variant}] done {time.time() - t0:.1f}s", flush=True)

    def layer_rows(li, variant, sel):
        return [
            r
            for r in per_layer[li][variant]["rows"]
            if r["scope"] == "layer" and r["selector"] == sel
        ]

    gate = {}
    for variant in ("tiled", "global"):
        passing = []
        for li in GQA_LAYERS:
            ok = False
            for sel in ("mean", "ivf"):
                for r in layer_rows(li, variant, sel):
                    if r["mass"] >= 0.99 and r["relerr"] <= 0.01 and r["scan"] <= 0.10:
                        ok = True
            passing.append(ok)
            gate[f"{variant}:layer{li}"] = ok
        gate[f"{variant}:layers_passing"] = sum(passing)
        gate[f"{variant}:PASS"] = sum(passing) >= 3

    results = {
        "args": {k: str(v) for k, v in vars(args).items()},
        "meta": {
            "ckpt": args.ckpt,
            "config": args.config,
            "bin": args.bin,
            "offset_tokens": args.offset,
            "tokens": args.tokens,
            "window_tokens": ext["win"],
            "n_windows": args.tokens // ext["win"],
            "gqa_layers": list(GQA_LAYERS),
            "n_heads": 12,
            "n_kv_heads": 2,
            "head_dim": 64,
            "scale": 64**-0.5,
            "heldout_note": "data-pretrain-bound/heldout.bin is 0 bytes; stream is "
            "train.bin at the stated offset",
            "extraction_wall_s": ext["wall_s"],
            "verify_maxdiff": {str(li): ext["layers"][li]["verify_maxdiff"] for li in GQA_LAYERS},
            "query_positions": {
                "n": len(qpos),
                "min": int(qpos.min()),
                "max": int(qpos.max()),
            },
            "hook": "GQA._project wrapped (src/dormouse_train/model/gqa.py:189-207, "
            "called at gqa.py:154); raw q/k recomputed from q_proj/k_proj on "
            "the same input x, v taken from the module return",
            "kda_carry": "none: KDA state resets each 1024 window (trained regime)",
        },
        "per_layer": {str(li): per_layer[li] for li in GQA_LAYERS},
        "gate": gate,
        "wall_s": time.time() - t_all,
    }
    if args.out:
        args.out.write_text(json.dumps(results) + "\n")
    if args.save_qkv:
        import torch

        torch.save(
            {
                "qpos": torch.tensor(qpos),
                "layers": {
                    li: {
                        "raw_k": torch.as_tensor(ext["layers"][li]["raw_k"]),
                        "v": torch.as_tensor(ext["layers"][li]["v"]),
                        "raw_q_samp": torch.as_tensor(ext["layers"][li]["raw_q_samp"]),
                    }
                    for li in GQA_LAYERS
                },
            },
            str(args.save_qkv),
        )
    # compact stdout table
    for li in GQA_LAYERS:
        for variant in ("tiled", "global"):
            sp = per_layer[li][variant]["sharpness_per_head"]
            m_std = np.mean([s["logit_std"] for s in sp])
            m_pplf = np.mean([s["perplexity_frac"] for s in sp])
            m_t64 = np.mean([s["top64_mass"] for s in sp])
            m_b1 = np.mean([s["top1pct_block_mass"] for s in sp])
            m_wt = np.mean([s["wt_top64_mass"] for s in sp])
            print(
                f"L{li} {variant:<7} logit_std={m_std:.3f} ppl_frac={m_pplf:.4f} "
                f"top64={m_t64:.4f} top1pct_blk={m_b1:.4f} wt_top64={m_wt:.4f}",
                flush=True,
            )
            for sel in SELECTORS:
                for r in layer_rows(li, variant, sel):
                    if r["m"] in (0, 32, 128, 512):
                        print(
                            f"  {sel:<7} m={r['m']:<4} mass={r['mass']:.4f} "
                            f"relerr={r['relerr']:.4f} scan={100 * r['scan']:.2f}%",
                            flush=True,
                        )
    print(f"GATE {json.dumps(gate)}", flush=True)
    print(f"DONE wall={time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()

"""HCA mean-pool simulation on captured real GQA q/k/v (CPU only, no training).

Loads the capture saved by tools/gqa_sharp_proto.py
(/tmp/opencode/gqa_qkv_131k.pt: raw pre-RoPE k, v for 131,072 tokens and raw q
at 256 sampled positions, GQA layers 2/5/8/11, 12 q-heads / 2 kv-heads /
head_dim 64) and simulates DeepSeek-V4-style Heavily Compressed Attention
(arXiv:2606.19348 sec. 2.3.2) with the simplest compressor: per kv head,
mean-pool the rotated keys and the values over each complete block of C
tokens (C in {32, 128, 512}), then softmax-attend over ALL compressed latents.

Arms per query (true reference = full causal softmax over all past tokens):
- pure        : compressed latents only (complete blocks), no local branch.
- win128      : last 128 tokens exact + compressed blocks before them
                (DeepSeek V4's sliding branch size, paper-claimed n_win=128).
- win8192     : last 8192 tokens exact + compressed blocks before them
                (this project's arch-v2 D9 window).
- win8192_logC: sensitivity arm, compressed logits get +log(C); not DeepSeek.
                (A log-C shift on the pure arm cancels in softmax, so no pure_logC.)

Metrics per query head, averaged over heads and sampled queries:
- relerr  : ||out_approx - out_full|| / ||out_full||.
- overlap : sum_i min(p_i, implied_i), the total-variation mass overlap
            between the true softmax p and the distribution the arm implies
            (compressed block weight w_c spread as w_c/C per token). 1.0 = exact.

RoPE past the trained 1024 range does not exist in the checkpoint, so both
continuations from gqa_sharp_proto.py are reported separately: tiled (position
mod 1024) and global (absolute positions, untrained extrapolation).

This is a zero-shot substitution test: the checkpoint was trained dense within
1024-token windows, never with compression in the loop. Mean-pooling is also a
weaker compressor than DeepSeek's learned per-channel softmax-weighted sum
(paper eqs. 20-23). A fail here condemns plug-in mean-pool HCA on this
checkpoint, not a from-scratch trained HCA; see research/CONTEXT-CSA-HCA.md.

Run (from /home/sehaxe/dormouse2/train):
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=12 .venv/bin/python tools/csa_hca_proto.py \
    --out /tmp/opencode/csa_hca_results.json
  ... --max-queries 8 --variants tiled   # smoke
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

GQA_LAYERS = (2, 5, 8, 11)
COMPRESSIONS = (32, 128, 512)
WINDOWS = (128, 8192)
CAPTURE = "/tmp/opencode/gqa_qkv_131k.pt"


def rotate_rows(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """x [T, H, D], cos/sin [T, 1, D/2]; pairing as in gqa.py (see gqa_sharp_proto)."""
    out = np.empty_like(x)
    e, o = x[..., 0::2], x[..., 1::2]
    out[..., 0::2] = e * cos - o * sin
    out[..., 1::2] = e * sin + o * cos
    return out


def softmax_cols(logits: np.ndarray) -> np.ndarray:
    """Stable softmax over axis 0 for [n, g] logits (float32)."""
    lo = logits - logits.max(axis=0, keepdims=True)
    e = np.exp(lo)
    return e / e.sum(axis=0, keepdims=True)


def arm_out(logits_full, p_full, v_kv, vc, logits_c, past, c_block, window, log_c):
    """One arm for one query, all heads of one kv group at once.

    logits_full [past, g], p_full [past, g] true softmax, v_kv [T, D],
    vc [nblocks, D] mean values, logits_c [nblocks, g] compressed-key logits.
    window=None -> pure compressed; else exact tokens from the aligned window
    start plus complete compressed blocks strictly before it.
    Returns (relerr[g], overlap[g], out[g, D]).
    """
    if window is None:
        w0 = 0
        nb = past // c_block
        lo = logits_c[:nb] + (math.log(c_block) if log_c else 0.0)
        v_items = vc[:nb]
        w = softmax_cols(lo)  # [nb, g]
        out = w.T @ v_items
        implied_blk = w / c_block  # per-token implied weight inside a block
        pc = p_full[: nb * c_block].reshape(nb, c_block, -1)
        overlap = np.minimum(pc, implied_blk[:, None, :]).sum(axis=(0, 1))
        return out, overlap
    w0 = max(0, past - window)
    w0 = (w0 // c_block) * c_block
    nb = w0 // c_block
    lo_win = logits_full[w0:past]
    lo_cmp = logits_c[:nb] + (math.log(c_block) if log_c else 0.0)
    lo = np.concatenate([lo_win, lo_cmp], axis=0) if nb else lo_win
    w = softmax_cols(lo)
    v_items = np.concatenate([v_kv[w0:past], vc[:nb]], axis=0) if nb else v_kv[w0:past]
    out = w.T @ v_items
    overlap = np.minimum(p_full[w0:past], w[: past - w0]).sum(axis=0)
    if nb:
        implied_blk = w[past - w0 :] / c_block
        pc = p_full[: nb * c_block].reshape(nb, c_block, -1)
        overlap = overlap + np.minimum(pc, implied_blk[:, None, :]).sum(axis=(0, 1))
    return out, overlap


def analyze_layer(raw_k, v, raw_q_samp, qpos, tables):
    """One GQA layer, one RoPE variant. Returns {(arm, C): {relerr, overlap, n}}."""
    T, nkv, D = raw_k.shape
    nh = raw_q_samp.shape[1]
    per_kv = nh // nkv
    scale = D**-0.5
    cos_k, sin_k, cos_q, sin_q = tables
    K = rotate_rows(raw_k.astype(np.float32), cos_k[:, None, :], sin_k[:, None, :])
    Q = rotate_rows(raw_q_samp.astype(np.float32), cos_q[:, None, :], sin_q[:, None, :])
    Vf = v.astype(np.float32)
    acc: dict[tuple[str, int], dict] = {}
    for kv in range(nkv):
        k_kv, v_kv = K[:, kv, :], Vf[:, kv, :]
        q_g = Q[:, kv * per_kv : (kv + 1) * per_kv, :]  # [NQ, g, D]
        # mean-pooled compressed latents per compression rate
        comp = {}
        for c_block in COMPRESSIONS:
            nb = T // c_block
            kc = k_kv[: nb * c_block].reshape(nb, c_block, D).mean(axis=1)
            vc = v_kv[: nb * c_block].reshape(nb, c_block, D).mean(axis=1)
            comp[c_block] = (kc, vc)
        for qi, t in enumerate(qpos):
            past = int(t) + 1
            logits_full = (k_kv[:past] @ q_g[qi].T) * scale  # [past, g]
            p_full = softmax_cols(logits_full)
            out_full = p_full.T @ v_kv[:past]
            norm_full = np.linalg.norm(out_full, axis=1) + 1e-12
            for c_block, (kc, vc) in comp.items():
                logits_c = (kc @ q_g[qi].T) * scale  # [nblocks, g]
                arms = [("pure", None, False)]
                arms += [(f"win{w}", w, False) for w in WINDOWS]
                arms += [("win8192_logC", 8192, True)]
                for name, window, log_c in arms:
                    out, overlap = arm_out(
                        logits_full, p_full, v_kv, vc, logits_c, past, c_block, window, log_c
                    )
                    relerr = np.linalg.norm(out - out_full, axis=1) / norm_full
                    a = acc.setdefault((name, c_block), {"relerr": 0.0, "overlap": 0.0, "n": 0})
                    a["relerr"] += float(relerr.sum())
                    a["overlap"] += float(overlap.sum())
                    a["n"] += int(relerr.size)
        print(f"  kv {kv} done", flush=True)
    return {
        f"{name}|{c_block}": {
            "relerr": a["relerr"] / a["n"],
            "overlap": a["overlap"] / a["n"],
            "n": a["n"],
        }
        for (name, c_block), a in sorted(acc.items())
    }


def arith() -> dict:
    """Bytes/FLOPs ledger (DECISION params labelled; arithmetic only).

    Model: 4 GQA layers (layers 2/5/8 = HCA m'=128, layer 11 = CSA m=4),
    2 kv heads, head_dim 64, 12 q heads, SWA window 8192 exact tokens on every
    GQA layer, bf16 unless noted. CSA top-k DECISION: 512 compressed entries
    (DeepSeek-V4-Flash paper value). Indexer DECISION: cI=64 fp8 keys,
    H_I=8 indexer heads (DeepSeek uses 64 heads x 128 dims; ours is smaller).
    """
    nkv, d, nh, windows = 2, 64, 12, 8192
    per_tok_kv_bf16_layer = 2 * nkv * d * 2  # K+V, 2 kv heads, 64 dims, 2 B = 512 B
    out = {"params": {"nkv": nkv, "head_dim": d, "n_qheads": nh, "window": windows}}
    for total in (4_000_000, 16_000_000):  # decimal M, as in INFINITE-CONTEXT.md
        hca_lat = total // 128
        csa_ent = total // 4

        def core(nkeys):  # FLOPs/query/layer: 2*(QK+PV MACs)
            return 4 * nkeys * nh * d

        idx_flops_per_tok = 2 * csa_ent * 8 * 64  # MACs x2, per-token selection
        out[str(total)] = {
            "swa_kv_mib": windows * per_tok_kv_bf16_layer * 4 / 2**20,
            "hca_kv_bf16_mib_per_layer": hca_lat * per_tok_kv_bf16_layer / 2**20,
            "hca_kv_bf16_mib_3layers": 3 * hca_lat * per_tok_kv_bf16_layer / 2**20,
            "hca_kv_fp8_mib_3layers": 3 * hca_lat * per_tok_kv_bf16_layer / 2 / 2**20,
            "csa_kv_bf16_mib_1layer": csa_ent * per_tok_kv_bf16_layer / 2**20,
            "csa_kv_fp8_mib_1layer": csa_ent * per_tok_kv_bf16_layer / 2 / 2**20,
            "csa_indexer_keys_fp8_mib": csa_ent * 64 / 2**20,
            "fp8_full_kv_disk_gib_4layers_optional": (
                total * (per_tok_kv_bf16_layer // 2) * 4 / 2**30
            ),
            "token_ids_disk_mib": total * 2 / 2**20,
            "decode_core_flops_tok_window_only_4layers": 4 * core(windows),
            "decode_core_flops_tok_hca_layer": core(windows + hca_lat),
            "decode_core_flops_tok_csa_layer_core": core(windows + 512),
            "decode_indexer_flops_tok_csa_pertoken": idx_flops_per_tok,
            "decode_indexer_flops_tok_csa_amort128": idx_flops_per_tok // 128,
            "decode_core_flops_tok_full_4layers": 4 * core(total),
            "decode_core_flops_tok_plan_4layers": 3 * core(windows + hca_lat)
            + core(windows + 512)
            + idx_flops_per_tok // 128,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--load-qkv", default=CAPTURE)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--max-queries", type=int, default=None)
    ap.add_argument("--query-stride", type=int, default=1)
    ap.add_argument("--variants", default="tiled,global")
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()

    import torch

    torch.set_num_threads(args.threads)
    t_all = time.time()
    pack = torch.load(args.load_qkv, map_location="cpu", weights_only=True)
    qpos = pack["qpos"].numpy()
    qidx = np.arange(len(qpos))[:: args.query_stride]
    qpos = qpos[qidx]
    if args.max_queries:
        qpos = qpos[: args.max_queries]
        qidx = qidx[: args.max_queries]
    layers = {
        li: {k: pack["layers"][li][k].numpy() for k in ("raw_k", "v", "raw_q_samp")}
        for li in GQA_LAYERS
    }
    for e in layers.values():
        e["raw_q_samp"] = e["raw_q_samp"][qidx]
    del pack
    T = layers[GQA_LAYERS[0]]["raw_k"].shape[0]
    D = 64
    win = 1024  # capture config seq_len (configs/sft_posttrain_full.toml:27)
    freq = 10000.0 ** (-2.0 * np.arange(D // 2, dtype=np.float32) / D)
    pos_all = np.arange(T, dtype=np.float32)
    ang_g = np.outer(pos_all, freq)
    cos_g, sin_g = np.cos(ang_g).astype(np.float32), np.sin(ang_g).astype(np.float32)
    ang_t = np.outer(np.arange(win, dtype=np.float32), freq)
    cos_t, sin_t = np.cos(ang_t).astype(np.float32), np.sin(ang_t).astype(np.float32)
    tables = {
        "tiled": (
            cos_t[np.arange(T) % win],
            sin_t[np.arange(T) % win],
            cos_t[qpos % win],
            sin_t[qpos % win],
        ),
        "global": (cos_g, sin_g, cos_g[qpos], sin_g[qpos]),
    }
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    results: dict = {
        "meta": {
            "tokens": T,
            "queries": len(qpos),
            "layers": list(GQA_LAYERS),
            "compressions": list(COMPRESSIONS),
            "capture": args.load_qkv,
        },
        "arith": arith(),
        "per_layer": {},
    }
    for li in GQA_LAYERS:
        results["per_layer"][str(li)] = {}
        for variant in variants:
            t0 = time.time()
            e = layers[li]
            res = analyze_layer(e["raw_k"], e["v"], e["raw_q_samp"], qpos, tables[variant])
            res["wall_s"] = time.time() - t0
            results["per_layer"][str(li)][variant] = res
            print(f"[L{li}:{variant}] {time.time() - t0:.1f}s", flush=True)
            for key in ("pure|32", "pure|128", "pure|512", "win128|128", "win8192|128"):
                r = res[key]
                print(
                    f"  {key:<16} relerr={r['relerr']:.4f} overlap={r['overlap']:.4f} n={r['n']}",
                    flush=True,
                )
        # gate: pure HCA at compression 128, relerr <= 0.05, per layer/variant
        results["per_layer"][str(li)]["gate_pure128"] = {
            v: results["per_layer"][str(li)][v]["pure|128"]["relerr"] <= 0.05 for v in variants
        }
    results["wall_s"] = time.time() - t_all
    print("ARITH " + json.dumps(results["arith"]))
    print(f"DONE wall={results['wall_s']:.1f}s")
    if args.out:
        args.out.write_text(json.dumps(results) + "\n")


if __name__ == "__main__":
    main()

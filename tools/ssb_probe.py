#!/usr/bin/env python3
"""SSB step 0: 650M probe on eval-contract brackets/quotes.

Measures:
  1. Per-token CE on eval-contract 64x2048 scored tokens, split by delimiter class
     (closers vs non-closers) and stack depth.
  2. GQA-layer attention mass / top-k match on the matching opener for closer
     tokens (query = predicting closer, and query = closer token itself).
No checkpoints are written; small JSON only.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/sehaxe/dormouse2/wt-phase0-snap/src")
sys.path.insert(0, "/home/sehaxe/dormouse2/core/src")

CKPT = "/home/sehaxe/dormouse2/wt-phase0-snap/runs/lr2e5/attnres_2e5n/ckpt.pt"
CONFIG = "/home/sehaxe/dormouse2/wt-phase0-snap/configs/lr2e5/attnres_2e5n.toml"
HELDOUT = "/home/sehaxe/dormouse2/train/data-eval-contract/heldout.bin"
TOKENIZER = "/home/sehaxe/dormouse2/wt-v3/tokenizer32k_special.json"

# opener -> closer; quote entries use explicit open/close or symmetric toggle
OPEN_TO_CLOSE = {
    "(": ")",
    "[": "]",
    "{": "}",
    "\u201c": "\u201d",  # “ ”
    "\u00ab": "\u00bb",  # « »
}
SYMMETRIC = {'"'}
CLOSERS = set(OPEN_TO_CLOSE.values()) | SYMMETRIC
QUOTE_CLOSERS = {"\u201d", "\u00bb", '"'}
BRACKET_CLOSERS = {")", "]", "}"}


def parse_window(token_texts: list[str]):
    """Return per-token records: closer, opener_token, depth_before/after, matched."""
    stack: list[tuple[str, int]] = []
    recs = []
    for i, s in enumerate(token_texts):
        d_before = len(stack)
        closer = False
        opener = -1
        matched = False
        opened = False
        close_kind = None
        for ch in s:
            if ch in OPEN_TO_CLOSE:
                stack.append((OPEN_TO_CLOSE[ch], i))
                opened = True
            elif ch in SYMMETRIC:
                if stack and stack[-1][0] == ch:
                    opener = stack[-1][1]
                    stack.pop()
                    matched = True
                    closer = True
                    close_kind = "quote"
                else:
                    stack.append((ch, i))
                    opened = True
            elif ch in CLOSERS:
                closer = True
                if close_kind is None:
                    close_kind = "quote" if ch in QUOTE_CLOSERS else "bracket"
                if stack and stack[-1][0] == ch:
                    opener = stack[-1][1]
                    stack.pop()
                    matched = True
        d_after = len(stack)
        recs.append(
            {
                "token": i,
                "closer": closer,
                "matched": matched,
                "opener_token": opener,
                "opened": opened,
                "close_kind": close_kind,
                "depth_before": d_before,
                "depth_after": d_after,
            }
        )
    return recs


def load_model(device: str):
    from dormouse_train.config_load import load_config
    from dormouse_train.model.model import DormouseModel

    cfg = load_config(CONFIG)
    model = DormouseModel(cfg.model)
    ck = torch.load(CKPT, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model"])
    del ck
    model.eval().to(device)
    return cfg, model


class GQAAttnCapture:
    """Wrap GQA.forward to compute output plus attention stats on selected queries."""

    def __init__(self, model):
        self.query_pos: list[int] = []
        self.target_pos: list[int] = []
        self.stats: dict[int, list[dict]] = defaultdict(list)
        self._patch(model)

    def set_queries(self, qpos: list[int], tpos: list[int]):
        self.query_pos = qpos
        self.target_pos = tpos

    def _patch(self, model):
        from dormouse_train.model.gqa import GQA

        outer = self
        for name, mod in model.named_modules():
            if isinstance(mod, GQA):
                layer = int(name.split(".")[1])

                def make_forward(m, layer):
                    def forward(x, counters=None, positions=None):
                        return outer._forward(m, layer, x, positions)

                    return forward

                mod.forward = make_forward(mod, layer)

    @torch.no_grad()
    def _forward(self, mod, layer: int, x, positions=None):
        batch, seq, _ = x.shape
        q, k, v = mod._project(x, positions)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            scale=mod.scale,
            enable_gqa=mod.n_kv_heads != mod.n_heads,
        )
        y = mod.o_proj(out.transpose(1, 2).reshape(batch, seq, mod.d_kv))
        if self.query_pos:
            qs = torch.tensor(self.query_pos, device=x.device, dtype=torch.long)
            qsel = q[:, :, qs, :]
            rep = mod.n_heads // mod.n_kv_heads
            k_all = k.repeat_interleave(rep, dim=1)
            max_s = int(qs.max().item()) + 1
            kk = k_all[:, :, :max_s, :]
            logits = torch.einsum("bhqd,bhkd->bhqk", qsel, kk) * mod.scale
            key_pos = torch.arange(max_s, device=x.device)
            allow = key_pos[None, :] <= qs[:, None]
            logits = logits.masked_fill(~allow[None, None], float("-inf"))
            probs = torch.softmax(logits.float(), dim=-1).mean(dim=0)  # [h,nq,max_s]
            targets = torch.tensor(self.target_pos, device=x.device, dtype=torch.long)
            valid = targets >= 0
            h, nq, _ = probs.shape
            if nq and valid.any():
                tgt = targets.clamp_min(0)
                mass = probs.gather(2, tgt[None, :, None].expand(h, nq, 1))[..., 0]
                top1 = probs.argmax(dim=-1)
                match1 = (top1 == tgt[None, :]) & valid[None, :]
                topk = probs.topk(min(5, probs.shape[-1]), dim=-1).indices
                match5 = (topk == tgt[None, :, None]).any(-1) & valid[None, :]
                mv = mass[:, valid]
                m1 = match1[:, valid]
                m5 = match5[:, valid]
                rec = {
                    "nq": int(valid.sum().item()),
                    "mass_mean": float(mv.mean().item()),
                    "mass_med": float(mv.median().item()),
                    "mass_max_head_mean": float(mv.max(dim=0).values.mean().item()),
                    "top1_head_frac": float(m1.float().mean().item()),
                    "top5_head_frac": float(m5.float().mean().item()),
                    "top1_any_head_q_frac": float(m1.any(dim=0).float().mean().item()),
                    "top5_any_head_q_frac": float(m5.any(dim=0).float().mean().item()),
                }
                self.stats[layer].append(rec)
        return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--out", default="/home/sehaxe/dormouse2/wt-v3/research/EXP-SSB-PAL-ssb-probe.json"
    )
    ap.add_argument("--windows", type=int, default=64)
    args = ap.parse_args()

    t0 = time.time()
    from tokenizers import Tokenizer

    tokz = Tokenizer.from_file(TOKENIZER)
    raw = np.fromfile(HELDOUT, dtype=np.uint16)
    windows = []
    for j in range(args.windows):
        s = raw[j * 2049 : (j + 1) * 2049]
        texts = [tokz.decode([int(t)]) for t in s.tolist()]
        recs = parse_window(texts)
        windows.append({"tokens": s, "texts": texts, "recs": recs})
    print(f"parsed {len(windows)} windows in {time.time() - t0:.1f}s", flush=True)

    cfg, model = load_model(args.device)
    cap = GQAAttnCapture(model)

    ce_all: list[float] = []
    closer_ce, other_ce = [], []
    closer_ce_bracket, closer_ce_quote = [], []
    depth_ce_matched = defaultdict(list)
    closer_ce_matched, closer_ce_unmatched = [], []
    opener_ce = []
    n_closers = n_matched = 0
    attn_stats = {"pred": defaultdict(list), "tok": defaultdict(list)}

    device = args.device
    t_run = time.time()
    with torch.no_grad():
        for wi, w in enumerate(windows):
            x = torch.from_numpy(w["tokens"][:2048].astype(np.int64))[None].to(device)
            y = torch.from_numpy(w["tokens"][1:2049].astype(np.int64))[None].to(device)
            recs = w["recs"]
            pred_q, pred_t, tok_q, tok_t = [], [], [], []
            for r in recs[1:]:
                c = r["token"]
                if r["closer"] and r["matched"] and r["opener_token"] >= 0:
                    q = c - 1
                    if 0 <= q < 2048 and r["opener_token"] <= q:
                        pred_q.append(q)
                        pred_t.append(r["opener_token"])
                    q = c
                    if 0 <= q < 2048 and r["opener_token"] <= q:
                        tok_q.append(q)
                        tok_t.append(r["opener_token"])
            cap.set_queries(pred_q, pred_t)
            cap.stats.clear()
            hidden = model._hidden(x)
            for layer, rows in cap.stats.items():
                attn_stats["pred"][layer].extend(rows)
            cap.set_queries(tok_q, tok_t)
            cap.stats.clear()
            _ = model._hidden(x)
            for layer, rows in cap.stats.items():
                attn_stats["tok"][layer].extend(rows)
            cap.set_queries([], [])

            ce = torch.empty(2048, dtype=torch.float32, device=device)
            hf = hidden.reshape(-1, cfg.model.d_model)
            yf = y.reshape(-1)
            for st in range(0, 2048, 256):
                en = min(2048, st + 256)
                logits = model.head(hf[st:en].to(torch.float32)).float()
                ce[st:en] = F.cross_entropy(logits, yf[st:en], reduction="none")
            ce_cpu = ce.cpu().numpy()
            for k in range(2048):
                r_target = recs[k + 1]
                val = float(ce_cpu[k])
                ce_all.append(val)
                if r_target["closer"]:
                    closer_ce.append(val)
                    if r_target["close_kind"] == "quote":
                        closer_ce_quote.append(val)
                    else:
                        closer_ce_bracket.append(val)
                    n_closers += 1
                    if r_target["matched"]:
                        closer_ce_matched.append(val)
                        n_matched += 1
                    else:
                        closer_ce_unmatched.append(val)
                    depth_ce_matched[r_target["depth_before"]].append(val)
                else:
                    other_ce.append(val)
                if r_target["opened"]:
                    opener_ce.append(val)
            if (wi + 1) % 16 == 0:
                print(
                    f"window {wi + 1}/{len(windows)} elapsed {time.time() - t_run:.1f}s", flush=True
                )

    ln2 = math.log(2)

    def summarize(vals):
        if not vals:
            return {"n": 0}
        a = np.array(vals, dtype=np.float64)
        return {
            "n": len(a),
            "ce_nats": float(a.mean()),
            "ce_bits_per_tok": float(a.mean() / ln2),
            "median_bits": float(np.median(a) / ln2),
            "p90_bits": float(np.percentile(a, 90) / ln2),
        }

    total_ce = float(np.sum(ce_all))
    total_bytes = 601572
    all_bpb = total_ce / (ln2 * total_bytes)
    closer_summary = summarize(closer_ce)
    other_summary = summarize(other_ce)
    depth_summary = []
    for d in sorted(depth_ce_matched):
        a = np.array(depth_ce_matched[d])
        depth_summary.append(
            {"depth": int(d), "n": len(a), "ce_bits_per_tok": float(a.mean() / ln2)}
        )
    attn_out = {}
    for kind in ("pred", "tok"):
        rows = {}
        for layer, recs_ in sorted(attn_stats[kind].items()):
            if not recs_:
                continue

            def wagg(key, recs_=recs_):
                wsum = sum(r[key] * r["nq"] for r in recs_)
                nsum = sum(r["nq"] for r in recs_)
                return float(wsum / max(1, nsum))

            rows[int(layer)] = {
                "queries": int(sum(r["nq"] for r in recs_)),
                "mass_mean": wagg("mass_mean"),
                "mass_med_winmean": float(np.mean([r["mass_med"] for r in recs_])),
                "mass_max_head_mean": wagg("mass_max_head_mean"),
                "top1_head_frac": wagg("top1_head_frac"),
                "top5_head_frac": wagg("top5_head_frac"),
                "top1_any_head_q_frac": wagg("top1_any_head_q_frac"),
                "top5_any_head_q_frac": wagg("top5_any_head_q_frac"),
            }
        attn_out[kind] = rows

    result = {
        "windows": len(windows),
        "scored_tokens": len(ce_all),
        "total_ce_nats": total_ce,
        "total_bytes": total_bytes,
        "bpb": all_bpb,
        "closer_tokens": n_closers,
        "closer_matched": n_matched,
        "closer_matched_frac": (n_matched / n_closers) if n_closers else None,
        "closer": closer_summary,
        "other": other_summary,
        "closer_minus_other_bits_per_tok": (
            closer_summary["ce_bits_per_tok"] - other_summary["ce_bits_per_tok"]
            if n_closers and other_summary.get("n")
            else None
        ),
        "closer_bracket": summarize(closer_ce_bracket),
        "closer_quote": summarize(closer_ce_quote),
        "closer_matched_summary": summarize(closer_ce_matched),
        "closer_unmatched_summary": summarize(closer_ce_unmatched),
        "opener_summary": summarize(opener_ce),
        "depth_breakdown_matched_closers": depth_summary,
        "attention": attn_out,
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

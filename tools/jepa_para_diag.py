"""JEPA paragraph segmentation diagnostic on plain pretrain text (CPU).

Question: turn-pooled latents on the real model are near-identical
(consecutive slot cosdist 0.0131 fresh head, research/JEPA-SEG-FIX.md).
Next-model arch D5 proposes paragraph segments for pretrain text.
Do paragraph segments on plain pretrain text actually separate?

Protocol mirrors tools/step_jepa_seg_proto.py --mode real so numbers are
comparable: backbone runs/cont_v1_init.pt (pre-JEPA) loaded into the
step_jepa_b2_arm config with step_jepa_weight=0, one freshly seeded
production StepJepaHead (torch.manual_seed(20261211), K=2 slots x 64),
mean-pool of model._hidden per segment, same _seg_stats definitions
(raw/slot std, consecutive + random cosine distance, identity MSE).

Difference: pretrain stream instead of SFT. Windows come from
TokenBin.batch(step, 4, 1024, seed=7) over data-pretrain-bound/train.bin
(the training-distribution sampler), and all segmentations are derived
from the token ids of each row in the same hidden states:

- paragraph: pieces between blank-line separators. A separator is a
  maximal run of tokens whose stored text contains U+010A (newline),
  with total newline count >= 2 (covers id 683 for "\\n\\n", runs like
  [683, 201], and tokens such as ".<newline><newline>"). Single-newline
  runs stay inside a paragraph. Pieces split at <|end|> (32770);
  consecutive pairs never cross <|end|>.
- paragraph_d5: the D5 arm of NEXT-MODEL-ARCH.md section 3: pieces
  merged (contiguous span, internal separators included) until
  >= 32 tokens, longer pieces split at 512, tail emitted as-is.
- sentence3: 3 consecutive sentences per segment. A sentence end is a
  token whose stored text, stripped of trailing newline/quote/bracket
  characters, ends in . ! ? (or CJK equivalents). Groups reset at
  <|end|>; leftover 1-2 sentences are dropped.
- fixed256: control, contiguous 256-token chunks of the window.

Gate (pre-stated): paragraph segmentation is viable iff consecutive
slot cosdist (mean) >= 0.04 AND slot std (mean per dim) >= 0.10.

CPU only. No production code touched. Run:
  CUDA_VISIBLE_DEVICES= .venv/bin/python tools/jepa_para_diag.py
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

BASELINE_TURN_SLOT_COSDIST = 0.0131  # research/JEPA-SEG-FIX.md, turn arm
NL_CHAR = "Ċ"  # byte-level BPE spelling of newline in stored token text


# ------------------------------------------------------------------ stats
def _seg_stats(
    pooled: torch.Tensor, slots: torch.Tensor, pairs: list[tuple[int, int]], rng: random.Random
) -> dict:
    """Same definitions as step_jepa_seg_proto._seg_stats."""

    def cosdist(a: torch.Tensor, b: torch.Tensor) -> float:
        return float(1.0 - F.cosine_similarity(a.float(), b.float(), dim=-1).mean())

    flat = slots.reshape(slots.shape[0], -1)
    out: dict = {
        "n_segments": int(pooled.shape[0]),
        "n_consecutive_pairs": len(pairs),
        "raw_std_mean_per_dim": float(pooled.std(dim=0).mean()) if pooled.shape[0] > 1 else 0.0,
        "slot_std_mean_per_dim": float(flat.std(dim=0).mean()) if flat.shape[0] > 1 else 0.0,
    }
    if pairs:
        i0 = torch.tensor([a for a, _ in pairs])
        i1 = torch.tensor([b for _, b in pairs])
        out["raw_cosdist_consecutive_mean"] = cosdist(pooled[i0], pooled[i1])
        out["slot_cosdist_consecutive_mean"] = cosdist(flat[i0], flat[i1])
        out["slot_cosdist_consecutive_median"] = float(
            (1.0 - F.cosine_similarity(flat[i0].float(), flat[i1].float(), dim=-1)).median()
        )
        out["identity_mse_slot"] = float(((flat[i0] - flat[i1]) ** 2).mean())
        done = 0
        ra, rb = [], []
        while done < 1000 and pooled.shape[0] > 2:
            a = rng.randrange(pooled.shape[0])
            b = rng.randrange(pooled.shape[0])
            if a != b:
                ra.append(a)
                rb.append(b)
                done += 1
        out["raw_cosdist_random_mean"] = cosdist(pooled[ra], pooled[rb])
        out["slot_cosdist_random_mean"] = cosdist(flat[ra], flat[rb])
    return out


# ------------------------------------------------------------ segmentation
def _separators(row: list[int], nl_count: list[int]) -> list[tuple[int, int]]:
    """Maximal newline-token runs whose total newline count is >= 2."""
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


def paragraph_pieces(
    row: list[int], nl_count: list[int], eos_id: int
) -> list[tuple[int, int, int]]:
    seps = _separators(row, nl_count)
    gaps: list[tuple[int, int]] = []
    prev = 0
    for s, e in seps:
        if s > prev:
            gaps.append((prev, s))
        prev = e
    if len(row) > prev:
        gaps.append((prev, len(row)))
    # EOS inside a gap splits it; EOS between gaps cannot occur because a
    # gap is maximal between separators, so EOS sits inside exactly one gap.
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


def paragraph_d5(pieces: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    """Merge within EOS-run to >=32 tokens (contiguous span), cap pieces at 512."""
    out: list[tuple[int, int, int]] = []
    runs: dict[int, list[tuple[int, int]]] = {}
    for s, e, run in pieces:
        runs.setdefault(run, []).append((s, e))
    for run, plist in runs.items():
        chunks: list[tuple[int, int]] = []
        for s, e in plist:
            if e - s > 512:
                chunks += [(s + k, min(e, s + k + 512)) for k in range(0, e - s, 512)]
            else:
                chunks.append((s, e))
        start: int | None = None
        end = 0
        for cs, ce in chunks:
            if start is None:
                start = cs
            end = ce
            if end - start >= 32:
                out.append((start, end, run))
                start = None
        if start is not None:
            out.append((start, end, run))
    out.sort()
    return out


def sentence_groups(
    row: list[int], ender_ids: set[int], eos_id: int, group: int = 3
) -> list[tuple[int, int, int]]:
    out: list[tuple[int, int, int]] = []
    run = 0
    sent_start = 0
    group_start: int | None = None
    in_group = 0
    for i, t in enumerate(row):
        if t == eos_id:
            run += 1
            sent_start = i + 1
            group_start = None
            in_group = 0
            continue
        if t in ender_ids:
            if group_start is None:
                group_start = sent_start
            in_group += 1
            if in_group == group:
                out.append((group_start, i + 1, run))
                group_start = None
                in_group = 0
            sent_start = i + 1
    return out


def fixed_chunks(row_len: int = 1024, chunk: int = 256) -> list[tuple[int, int, int]]:
    return [(s, min(s + chunk, row_len), 0) for s in range(0, row_len, chunk)]


# --------------------------------------------------------------------- run
def run_diag(target_segments: int, max_windows: int, batch: int, seq_len: int, data_seed: int) -> dict:
    from dormouse_train.config_load import load_config
    from dormouse_train.data.bin import TokenBin
    from dormouse_train.data.tokenizer import Tokenizer
    from dormouse_train.model.model import DormouseModel
    from dormouse_train.model.step_jepa import StepJepaHead

    tok = Tokenizer.from_json("tokenizer32k_special.json")
    eos_id = tok.token_to_id("<|end|>")
    nl2_id = tok.token_to_id("ĊĊ")
    nl_id = tok.token_to_id("Ċ")
    vocab = 32773
    nl_count = [0] * vocab
    ender_ids: set[int] = set()
    for i in range(vocab):
        t = tok.id_to_token(i)
        if not t:
            continue
        nl_count[i] = t.count(NL_CHAR)
        core = t.rstrip(NL_CHAR + "\"'’”)] }")
        if core.endswith((".", "!", "?", "。", "！", "？")):
            ender_ids.add(i)
    print(
        f"[diag] eos={eos_id} nl={nl_id} nl2={nl2_id} ender_ids={len(ender_ids)} "
        f"nl_tokens={sum(1 for c in nl_count if c > 0)}",
        flush=True,
    )

    cfg = load_config("configs/step_jepa_b2_arm.toml")
    model_cfg = dataclasses.replace(cfg.model, step_jepa_weight=0.0)
    torch.manual_seed(7)
    model = DormouseModel(model_cfg)
    ckpt = torch.load("runs/cont_v1_init.pt", map_location="cpu", weights_only=True)
    missing, _ = model.load_state_dict(ckpt["model"], strict=False)
    del ckpt
    model.eval()
    torch.manual_seed(20261211)
    head = StepJepaHead(model_cfg.d_model).eval()  # same fresh encoder as seg proto
    tb = TokenBin("data-pretrain-bound/train.bin")
    print(
        f"[diag] backbone=runs/cont_v1_init.pt missing_keys={len(missing)} "
        f"corpus=data-pretrain-bound/train.bin tokens={len(tb)}",
        flush=True,
    )

    types = ["paragraph", "paragraph_d5", "sentence3", "fixed256"]
    pools: dict[str, list[torch.Tensor]] = {t: [] for t in types}
    lens: dict[str, list[int]] = {t: [] for t in types}
    pairs: dict[str, list[tuple[int, int]]] = {t: [] for t in types}
    quote: dict | None = None
    rows_seen = 0
    rows_lt2_para = 0
    windows = 0
    t0 = time.time()
    step = 0
    with torch.no_grad():
        while windows < max_windows:
            x, _y = tb.batch(step, batch, seq_len, data_seed)
            step += 1
            hidden = model._hidden(x)
            windows += batch

            def add(kind: str, row_idx: int, spans: list[tuple[int, int, int]]) -> None:
                idx: list[int] = []
                for s, e, _run in spans:
                    pools[kind].append(hidden[row_idx, s:e].mean(dim=0))
                    lens[kind].append(e - s)
                    idx.append(len(pools[kind]) - 1)
                for a, b, sa, sb in zip(idx, idx[1:], spans, spans[1:], strict=False):
                    if sa[2] == sb[2]:
                        pairs[kind].append((a, b))

            for r in range(batch):
                rows_seen += 1
                row = x[r].tolist()
                pieces = paragraph_pieces(row, nl_count, eos_id)
                if len(pieces) < 2:
                    rows_lt2_para += 1
                if quote is None:
                    for (s1, e1, run1), (s2, e2, run2) in zip(pieces, pieces[1:], strict=False):
                        if run1 == run2:
                            quote = {
                                "step": step - 1,
                                "row": r,
                                "span1": [s1, e1],
                                "span2": [s2, e2],
                                "len1_tokens": e1 - s1,
                                "len2_tokens": e2 - s2,
                                "text1_first200": tok.decode(row[s1:e1])[:200],
                                "text2_first200": tok.decode(row[s2:e2])[:200],
                            }
                            break
                add("paragraph", r, pieces)
                add("paragraph_d5", r, paragraph_d5(pieces))
                add("sentence3", r, sentence_groups(row, ender_ids, eos_id))
                add("fixed256", r, fixed_chunks(seq_len))
            print(
                f"[diag] windows={windows} "
                + " ".join(f"{t}={len(pools[t])}/{len(pairs[t])}" for t in types)
                + f" {time.time() - t0:.0f}s",
                flush=True,
            )
            if all(len(pools[t]) >= target_segments for t in ("paragraph", "sentence3", "fixed256")):
                break

    rng = random.Random(99)

    def pack(kind: str) -> dict:
        if not pools[kind]:
            return {"n_segments": 0, "n_consecutive_pairs": 0}
        p = torch.stack(pools[kind])
        with torch.no_grad():
            slots = head.encode(p)
        s = _seg_stats(p, slots, pairs[kind], rng)
        arr = np.asarray(lens[kind], dtype=float)
        s["len_mean"] = float(arr.mean())
        s["len_median"] = float(np.median(arr))
        s["len_p10"] = float(np.percentile(arr, 10))
        s["len_p90"] = float(np.percentile(arr, 90))
        s["frac_len_lt32"] = float((arr < 32).mean())
        s["frac_len_gt512"] = float((arr > 512).mean())
        return s

    para_lens = np.asarray(lens["paragraph"], dtype=float)
    dist = {
        "n_paragraph_pieces": int(para_lens.size),
        "len_mean": float(para_lens.mean()) if para_lens.size else 0.0,
        "len_median": float(np.median(para_lens)) if para_lens.size else 0.0,
        "len_p10": float(np.percentile(para_lens, 10)) if para_lens.size else 0.0,
        "len_p90": float(np.percentile(para_lens, 90)) if para_lens.size else 0.0,
        "frac_lt32": float((para_lens < 32).mean()) if para_lens.size else 0.0,
        "frac_gt512": float((para_lens > 512).mean()) if para_lens.size else 0.0,
        "frac_lt8": float((para_lens < 8).mean()) if para_lens.size else 0.0,
        "rows_seen": rows_seen,
        "rows_with_lt2_paragraph_pieces": rows_lt2_para,
        "frac_rows_lt2": rows_lt2_para / max(rows_seen, 1),
    }
    res_types = {t: pack(t) for t in types}
    para = res_types["paragraph"]
    para_cos = para.get("slot_cosdist_consecutive_mean")
    viable = bool(para_cos is not None and para_cos >= 0.04 and para["slot_std_mean_per_dim"] >= 0.10)
    ranked = sorted(
        (t for t in ("paragraph", "sentence3", "fixed256") if "slot_cosdist_consecutive_mean" in res_types[t]),
        key=lambda t: res_types[t]["slot_cosdist_consecutive_mean"],
        reverse=True,
    )
    res = {
        "backbone": "runs/cont_v1_init.pt",
        "ckpt_missing_keys": len(missing),
        "tokenizer": "tokenizer32k_special.json",
        "corpus": "data-pretrain-bound/train.bin",
        "corpus_tokens": len(tb),
        "eos_id": eos_id,
        "nl_id": nl_id,
        "nl2_id": nl2_id,
        "data_seed": data_seed,
        "head_seed": 20261211,
        "batch": batch,
        "seq_len": seq_len,
        "windows": windows,
        "seconds": round(time.time() - t0, 1),
        "paragraph_distribution": dist,
        "quote": quote,
        "types": res_types,
        "baseline_turn_slot_cosdist_consecutive_mean": BASELINE_TURN_SLOT_COSDIST,
        "gate": {
            "rule": "viable iff paragraph consecutive slot cosdist mean >= 0.04 AND slot std >= 0.10",
            "paragraph_viable": viable,
            "paragraph_ratio_vs_turn_baseline": (para_cos / BASELINE_TURN_SLOT_COSDIST) if para_cos else None,
        },
        "max_separation_type_among_para_sentence_fixed": ranked[0] if ranked else None,
    }
    print("DIAG_JSON " + json.dumps(res), flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-segments", type=int, default=240)
    ap.add_argument("--max-windows", type=int, default=800)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--data-seed", type=int, default=7)
    args = ap.parse_args()
    torch.set_num_threads(min(10, torch.get_num_threads()))
    print(f"device=cpu threads={torch.get_num_threads()}", flush=True)
    run_diag(args.target_segments, args.max_windows, args.batch, args.seq_len, args.data_seed)


if __name__ == "__main__":
    main()

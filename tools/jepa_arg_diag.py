"""JEPA argument-only pooling diagnostic on agent trajectories (CPU).

Question: tool-call full-span latents are near-identical step to step
(consecutive slot cosdist 0.0029, std 0.057, identity MSE 0.0058;
research/JEPA-SEG-FIX.md) because the span is template-dominated. If
pooling ONLY the argument-value tokens removes the scaffold, do the
latents separate enough for JEPA on agent steps?

Protocol mirrors tools/step_jepa_seg_proto.py --mode real so numbers are
comparable: backbone runs/cont_v1_init.pt (pre-JEPA) loaded into the
step_jepa_b2_arm config with step_jepa_weight=0, one freshly seeded
production StepJepaHead (torch.manual_seed(20261211), K=2 slots x 64),
mean-pool of model._hidden per segment, same _seg_stats definitions
(raw/slot std, consecutive + random cosine distance, identity MSE),
windows from SFTBin.batch_masked(step, 4, 1024, seed=7) over
data-posttrain/train.bin (manifest: 1012 documents, of which 477 are the
agentic-special source docs; tokenizer32k_special.json).

Arms, all inside assistant turns of the same windows:
- turn (replication control): SFT-mask runs, mean-pool (expect ~0.0131).
- full (a) (replication control): `<tool_call>`..`</tool_call>` span
  mean-pool (expect ~0.0029).
- args (b): same span, mean-pool over ARGUMENT-VALUE tokens only.
  Exact mapping: decode the span ids to text; parse the JSON between the
  markers (object or list of objects); walk each call's "arguments"
  value in document order and take its string leaves; locate each leaf
  as a JSON string literal that is not a key (a literal followed by ':')
  and lies at/after its "arguments" value start, consuming literals in
  order. Char spans become byte spans via per-char UTF-8 lengths, token
  byte spans via stored-token byte lengths (len of id_to_token, the
  sft.token_bytes invariant); a token is an argument token iff its byte
  span overlaps an argument literal's content (inside the quotes).
  Non-string scalar leaves are counted and excluded (rare). If the
  token byte total disagrees with the decoded text byte length, the
  span is skipped for (b) and counted (map_fail).
- turnminus (c): whole assistant turn, but scaffold tokens of tool
  calls inside it masked out of the pool (scaffold = span tokens that
  are not argument tokens; parse/map failures mask the whole span).
  Turns without tool calls are unchanged, so (c) shares turn pairs.

Also reported: scaffold fraction = 1 - argument_tokens/full_span_tokens,
token-weighted over parsed spans (the dilution factor), and the first
three consecutive argument-only segments verbatim (truncated) as audit.

Gate (pre-stated): JEPA-on-agent-steps viable iff (b) consecutive slot
cosdist mean >= 0.04 AND >= 3x the turn baseline 0.0131 AND (b) slot std
(mean per dim) >= 0.10.

CPU only. No production code touched. Run:
  CUDA_VISIBLE_DEVICES= .venv/bin/python tools/jepa_arg_diag.py
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

BASELINE_TURN_SLOT_COSDIST = 0.0131  # research/JEPA-SEG-FIX.md, turn arm
OPEN_MARK = "<tool_call>"
CLOSE_MARK = "</tool_call>"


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


# --------------------------------------------------------------- spans
def _runs(mask_row: torch.Tensor) -> list[tuple[int, int]]:
    flags = mask_row.detach()
    prev = torch.cat([flags.new_zeros(1), flags[:-1]])
    starts = torch.nonzero(flags & ~prev).flatten().tolist()
    following = torch.cat([flags[1:], flags.new_zeros(1)])
    stops = (torch.nonzero(flags & ~following).flatten() + 1).tolist()
    return [(int(s), int(e)) for s, e in zip(starts, stops, strict=True)]


def _pattern_starts(row: list[int], pattern: list[int]) -> list[int]:
    width = len(pattern)
    if len(row) < width:
        return []
    return [i for i in range(len(row) - width + 1) if row[i : i + width] == pattern]


def _literals(jtext: str) -> list[tuple[int, int, object, bool]]:
    """JSON string literals: (content_start, content_end, decoded, is_key)."""
    out: list[tuple[int, int, object, bool]] = []
    i, n = 0, len(jtext)
    while i < n:
        if jtext[i] != '"':
            i += 1
            continue
        j = i + 1
        esc = False
        while j < n:
            c = jtext[j]
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                break
            j += 1
        if j >= n:
            break
        try:
            dec: object = json.loads(jtext[i : j + 1])
        except Exception:
            dec = None
        k = j + 1
        while k < n and jtext[k] in " \t\r\n":
            k += 1
        out.append((i + 1, j, dec, k < n and jtext[k] == ":"))
        i = j + 1
    return out


def _walk_leaves(value: object, strings: list[str], counter: dict[str, int]) -> None:
    if isinstance(value, dict):
        for item in value.values():
            _walk_leaves(item, strings, counter)
    elif isinstance(value, list):
        for item in value:
            _walk_leaves(item, strings, counter)
    elif isinstance(value, str):
        strings.append(value)
    else:
        counter["nonstring_leaves"] = counter.get("nonstring_leaves", 0) + 1


def argument_intervals(text: str, counter: dict[str, int]) -> tuple[list[str], list[tuple[int, int]]] | None:
    """Decoded argument string values + their char content spans in `text`.

    Returns None when the JSON does not parse (counter bumped).
    """
    try:
        js = text.index(OPEN_MARK) + len(OPEN_MARK)
        je = text.rindex(CLOSE_MARK)
    except ValueError:
        counter["no_markers"] = counter.get("no_markers", 0) + 1
        return None
    jtext = text[js:je]
    try:
        obj = json.loads(jtext)
    except Exception:
        counter["parse_fail"] = counter.get("parse_fail", 0) + 1
        return None
    calls = obj if isinstance(obj, list) else [obj]
    for call in calls:
        if not isinstance(call, dict) or "arguments" not in call:
            counter["no_arguments"] = counter.get("no_arguments", 0) + 1
    lits = _literals(jtext)
    used = [False] * len(lits)
    values: list[str] = []
    intervals: list[tuple[int, int]] = []
    search_from = 0
    for call in calls:
        if not isinstance(call, dict) or "arguments" not in call:
            continue
        region_start = None
        for cs, _ce, dec, is_key in lits:
            if is_key and dec == "arguments" and cs - 1 >= search_from:
                # content starts at cs; closing quote at _ce; find ':' after it
                k = _ce + 1
                while k < len(jtext) and jtext[k] in " \t\r\n":
                    k += 1
                if k < len(jtext) and jtext[k] == ":":
                    k += 1
                    while k < len(jtext) and jtext[k] in " \t\r\n":
                        k += 1
                    region_start = k
                break
        if region_start is None:
            counter["no_arguments_region"] = counter.get("no_arguments_region", 0) + 1
            continue
        search_from = region_start
        call_strings: list[str] = []
        _walk_leaves(call["arguments"], call_strings, counter)
        for value in call_strings:
            hit = None
            for idx, (cs, ce, dec, is_key) in enumerate(lits):
                if not used[idx] and not is_key and cs >= region_start and dec == value:
                    hit = idx
                    break
            if hit is None:
                counter["unmatched_value"] = counter.get("unmatched_value", 0) + 1
                continue
            used[hit] = True
            cs, ce = lits[hit][0], lits[hit][1]
            values.append(value)
            intervals.append((js + cs, js + ce))
    return values, intervals


def argument_token_positions(
    row: list[int], s: int, e: int, text: str, intervals: list[tuple[int, int]],
    byte_len: list[int], counter: dict[str, int],
) -> list[int] | None:
    """Relative token indices in row[s:e] overlapping argument byte spans."""
    piece = row[s:e]
    if sum(byte_len[t] for t in piece) != len(text.encode("utf-8")):
        counter["map_fail"] = counter.get("map_fail", 0) + 1
        return None
    prefix = [0]
    for ch in text:
        prefix.append(prefix[-1] + len(ch.encode("utf-8")))
    byte_intervals = [(prefix[a], prefix[b]) for a, b in intervals]
    out: list[int] = []
    pos = 0
    for rel, tok_id in enumerate(piece):
        bs, be = pos, pos + byte_len[tok_id]
        pos = be
        if any(bs < ce and cs < be for cs, ce in byte_intervals):
            out.append(rel)
            if not any(bs >= cs and be <= ce for cs, ce in byte_intervals):
                counter["partial_overlap_tokens"] = counter.get("partial_overlap_tokens", 0) + 1
    return out


# --------------------------------------------------------------------- run
def run_diag(target_pairs: int, max_windows: int, batch: int, seq_len: int) -> dict:
    from dormouse_train.config_load import load_config
    from dormouse_train.data.sft import SFTBin
    from dormouse_train.data.tokenizer import Tokenizer
    from dormouse_train.model.model import DormouseModel
    from dormouse_train.model.step_jepa import StepJepaHead

    tok = Tokenizer.from_json("tokenizer32k_special.json")
    open_pat = tok.encode(OPEN_MARK)
    close_pat = tok.encode(CLOSE_MARK)
    vocab = 32773
    byte_len = [0] * vocab
    for i in range(vocab):
        piece = tok.id_to_token(i)
        byte_len[i] = len(piece) if piece else 0
    manifest = json.loads(Path("data-posttrain/train.bin.json").read_text())
    print(
        f"[diag] open_pat={open_pat} close_pat={close_pat} "
        f"corpus=data-posttrain/train.bin tokens={manifest['tokens']} "
        f"documents={manifest['documents']} sources={manifest['sources']}",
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
    head = StepJepaHead(model_cfg.d_model).eval()  # one fresh encoder, all arms
    sb = SFTBin.from_tokenizer("data-posttrain/train.bin", "tokenizer32k_special.json")
    print(f"[diag] backbone=runs/cont_v1_init.pt missing_keys={len(missing)}", flush=True)

    types = ["turn", "full", "args", "turnminus"]
    pools: dict[str, list[torch.Tensor]] = {t: [] for t in types}
    lens: dict[str, list[int]] = {t: [] for t in types}
    pairs: dict[str, list[tuple[int, int]]] = {t: [] for t in types}
    counter: dict[str, int] = {}
    arg_records: list[dict] = []  # one per retained (b) segment, in order
    full_tokens_total = 0
    arg_tokens_total = 0
    span_arg_fracs: list[float] = []
    rows_seen = 0
    windows = 0
    t0 = time.time()

    with torch.no_grad():
        for step in range(0, max_windows * 10, batch):
            if windows >= max_windows:
                break
            if len(pairs["args"]) >= target_pairs and len(pairs["full"]) >= target_pairs:
                break
            x, _y, mask = sb.batch_masked(step, batch, seq_len, 7)
            hidden = model._hidden(x)
            windows += batch
            for r in range(batch):
                rows_seen += 1
                row = x[r].tolist()
                spans = _runs(mask[r] > 0)
                # tool-call spans inside a turn, classified once, reused by all arms
                opens = _pattern_starts(row, open_pat)
                closes = _pattern_starts(row, close_pat)
                tool_spans: list[dict] = []
                ci = 0
                for o in opens:
                    while ci < len(closes) and closes[ci] < o:
                        ci += 1
                    if ci >= len(closes):
                        break
                    s, e = int(o), int(closes[ci]) + len(close_pat)
                    ci += 1
                    inside = [k for k, (ts, te) in enumerate(spans) if s >= ts and e <= te]
                    if not inside:
                        continue
                    text = tok.decode(row[s:e])
                    parsed = argument_intervals(text, counter)
                    arg_pos: list[int] | None = None
                    values: list[str] = []
                    if parsed is not None:
                        values, intervals = parsed
                        arg_pos = argument_token_positions(row, s, e, text, intervals, byte_len, counter)
                    if arg_pos is not None:
                        full_tokens_total += e - s
                        arg_tokens_total += len(arg_pos)
                        span_arg_fracs.append(len(arg_pos) / max(e - s, 1))
                    tool_spans.append(
                        {"s": s, "e": e, "turn": inside[0], "arg_pos": arg_pos,
                         "values": values, "text": text}
                    )
                # (c) scaffold positions per turn: span tokens not argument tokens
                scaffold: dict[int, set[int]] = {}
                for tsp in tool_spans:
                    if tsp["arg_pos"] is None:
                        masked = set(range(tsp["s"], tsp["e"]))
                    else:
                        keep = {tsp["s"] + k for k in tsp["arg_pos"]}
                        masked = set(range(tsp["s"], tsp["e"])) - keep
                    scaffold.setdefault(tsp["turn"], set()).update(masked)
                # turn arms
                turn_idx: list[int] = []
                minus_idx: list[int] = []
                for ti, (ts, te) in enumerate(spans):
                    pools["turn"].append(hidden[r, ts:te].mean(dim=0))
                    lens["turn"].append(te - ts)
                    turn_idx.append(len(pools["turn"]) - 1)
                    keep_pos = [p for p in range(ts, te) if p not in scaffold.get(ti, set())]
                    if keep_pos:
                        pools["turnminus"].append(hidden[r, keep_pos].mean(dim=0))
                        lens["turnminus"].append(len(keep_pos))
                        minus_idx.append(len(pools["turnminus"]) - 1)
                pairs["turn"] += list(itertools.pairwise(turn_idx))
                pairs["turnminus"] += list(itertools.pairwise(minus_idx))
                # tool arms (a) full, (b) arguments-only
                full_idx: list[int] = []
                args_idx: list[int] = []
                for tsp in tool_spans:
                    s, e = tsp["s"], tsp["e"]
                    pools["full"].append(hidden[r, s:e].mean(dim=0))
                    lens["full"].append(e - s)
                    full_idx.append(len(pools["full"]) - 1)
                    if tsp["arg_pos"]:
                        pos = [s + k for k in tsp["arg_pos"]]
                        pools["args"].append(hidden[r, pos].mean(dim=0))
                        lens["args"].append(len(pos))
                        args_idx.append(len(pools["args"]) - 1)
                        arg_records.append(
                            {
                                "row_seq": rows_seen - 1,
                                "seg_index": args_idx[-1],
                                "argument_values": [v[:240] for v in tsp["values"][:8]],
                                "arg_token_text_first240": tok.decode([row[p] for p in pos])[:240],
                                "full_span_first200": tsp["text"][:200],
                                "n_arg_tokens": len(pos),
                                "full_len_tokens": e - s,
                            }
                        )
                pairs["full"] += list(itertools.pairwise(full_idx))
                pairs["args"] += list(itertools.pairwise(args_idx))
            print(
                f"[diag] windows={windows} "
                + " ".join(f"{t}={len(pools[t])}/{len(pairs[t])}" for t in types)
                + f" {time.time() - t0:.0f}s",
                flush=True,
            )

    # audit quotes: first three consecutive (b) segments in one row, else first three
    quotes: list[dict] = []
    for i in range(len(arg_records) - 2):
        trio = arg_records[i : i + 3]
        if trio[0]["row_seq"] == trio[1]["row_seq"] == trio[2]["row_seq"] and all(
            trio[k + 1]["seg_index"] == trio[k]["seg_index"] + 1 for k in range(2)
        ):
            quotes = trio
            break
    if not quotes:
        quotes = arg_records[:3]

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
        return s

    res_types = {t: pack(t) for t in types}
    fracs = np.asarray(span_arg_fracs, dtype=float)
    scaffold = {
        "n_parsed_spans": int(fracs.size),
        "full_tokens_total": int(full_tokens_total),
        "arg_tokens_total": int(arg_tokens_total),
        "arg_fraction_token_weighted": arg_tokens_total / max(full_tokens_total, 1),
        "scaffold_fraction_token_weighted": 1.0 - arg_tokens_total / max(full_tokens_total, 1),
        "arg_fraction_per_span_mean": float(fracs.mean()) if fracs.size else 0.0,
        "arg_fraction_per_span_median": float(np.median(fracs)) if fracs.size else 0.0,
        "counter": counter,
    }
    b = res_types["args"]
    b_cos = b.get("slot_cosdist_consecutive_mean")
    gate = {
        "rule": "viable iff (b) cosdist >= 0.04 AND >= 3x0.0131 AND slot std >= 0.10",
        "thr_3x_turn": 3 * BASELINE_TURN_SLOT_COSDIST,
        "clause_cosdist_ge_0.04": bool(b_cos is not None and b_cos >= 0.04),
        "clause_cosdist_ge_3x_turn": bool(b_cos is not None and b_cos >= 3 * BASELINE_TURN_SLOT_COSDIST),
        "clause_slot_std_ge_0.10": bool(b.get("slot_std_mean_per_dim", 0.0) >= 0.10),
        "ratio_b_vs_turn_baseline": (b_cos / BASELINE_TURN_SLOT_COSDIST) if b_cos else None,
        "ratio_b_vs_full_measured": (
            b_cos / res_types["full"]["slot_cosdist_consecutive_mean"]
            if b_cos and res_types["full"].get("slot_cosdist_consecutive_mean")
            else None
        ),
    }
    gate["viable"] = bool(
        gate["clause_cosdist_ge_0.04"] and gate["clause_cosdist_ge_3x_turn"] and gate["clause_slot_std_ge_0.10"]
    )
    ranked = sorted(
        (t for t in types if "slot_cosdist_consecutive_mean" in res_types[t]),
        key=lambda t: res_types[t]["slot_cosdist_consecutive_mean"],
        reverse=True,
    )
    res = {
        "backbone": "runs/cont_v1_init.pt",
        "ckpt_missing_keys": len(missing),
        "tokenizer": "tokenizer32k_special.json",
        "corpus": "data-posttrain/train.bin",
        "corpus_tokens": manifest["tokens"],
        "corpus_documents": manifest["documents"],
        "corpus_sources": manifest["sources"],
        "head_seed": 20261211,
        "batch": batch,
        "seq_len": seq_len,
        "windows_rows": windows,
        "seconds": round(time.time() - t0, 1),
        "scaffold": scaffold,
        "quotes": quotes,
        "types": res_types,
        "baseline_turn_slot_cosdist": BASELINE_TURN_SLOT_COSDIST,
        "gate": gate,
        "best_segmentation_by_cosdist": ranked[0] if ranked else None,
    }
    print("DIAG_JSON " + json.dumps(res), flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-pairs", type=int, default=180)
    ap.add_argument("--max-windows", type=int, default=400)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=1024)
    args = ap.parse_args()
    torch.set_num_threads(min(10, torch.get_num_threads()))
    print(f"device=cpu threads={torch.get_num_threads()}", flush=True)
    run_diag(args.target_pairs, args.max_windows, args.batch, args.seq_len)


if __name__ == "__main__":
    main()

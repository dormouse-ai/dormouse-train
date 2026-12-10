"""NIAH across 2k, 32k and 256k at a constant 1,024-token slice.

Depth is the fraction of the context before the query. At 2k, 90% lands inside the
final slice, so that cell can be answered by the local GQA layers; at 32k and 256k
every needle is outside the final slice, so only the KDA carry can reach it. The
contrast between those cells is the state measurement.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

sys.path.insert(0, "/home/sehaxe/dormouse2/train/src")
sys.path.insert(0, "/home/sehaxe/dormouse2/core/src")
sys.path.insert(0, "/home/sehaxe/dormouse2/dormouse-kernels/src")

from dormouse_train.config_load import load_config
from dormouse_train.model import scan as scan_mod
from dormouse_train.model.model import DormouseModel

ROOT = Path("/home/sehaxe/dormouse2/train")
TOKENIZER = ROOT.parent / "app/data-prep-2h/tokenizer32k.json"
BIN = Path("/mnt/e43497ab-0ff2-45b4-b45f-28de3339a53e/data-token-hard15/train.bin")


def single_token_words(tok: Tokenizer, limit: int = 400) -> list[tuple[int, str]]:
    inv = {i: s for s, i in tok.get_vocab().items()}
    out: list[tuple[int, str]] = []
    for i in range(1000, 32768):
        if not inv.get(i, "").startswith("Ġ"):
            continue
        word = tok.decode([i]).strip()
        if not word.isalpha() or not 4 <= len(word) <= 10:
            continue
        if tok.encode(" " + word).ids == [i]:
            out.append((i, word))
        if len(out) >= limit:
            break
    return out


def filler(n: int, rng: np.random.Generator, buf: np.ndarray) -> np.ndarray:
    start = int(rng.integers(0, len(buf) - n - 1))
    return np.asarray(buf[start : start + n], dtype=np.int64)


def example(tok, buf, rng, total, depth, word):
    fact = tok.encode(f" The secret word is {word}.").ids
    prompt = tok.encode(" The secret word is").ids
    answer = tok.encode(f" {word}").ids
    body_len = total - len(prompt)
    seq = filler(body_len, rng, buf)
    pos = int(depth * (body_len - len(fact) - 1))
    seq[pos : pos + len(fact)] = fact
    #: The answer is scored as the token after the question. Appending it to the input
    #: and reading its own position scores an echo of the input token (6/8 with the
    #: fact deleted), not retrieval.
    x = np.concatenate([seq, np.asarray(prompt)])
    assert len(x) == total
    return torch.from_numpy(x)[None], answer[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/archive/long256k_eval_3l.toml"))
    ap.add_argument("--ckpt", default=str(ROOT / "runs/long256k/niah_sft.pt"))
    ap.add_argument("--lengths", default="2048,32768,262144")
    ap.add_argument("--depths", default="0.05,0.25,0.5,0.9")
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=str(ROOT / "runs/long256k/niah.jsonl"))
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(TOKENIZER))
    words = single_token_words(tok)
    rng0 = np.random.default_rng(0)
    order = rng0.permutation(len(words))
    test_words = [words[i] for i in order[int(0.85 * len(words)) :]]
    config = load_config(Path(args.config))
    raw = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    buf = np.memmap(BIN, dtype=np.uint16, mode="r")
    rows = []
    for length in [int(v) for v in args.lengths.split(",")]:
        mcfg = replace(config.model, loop_passes=length // 1024, seq_len=length)
        model = DormouseModel(mcfg).to(args.device).eval()
        ignored = ("loop_gates.", "pass_mix", "pass_scale", "pass_shift", "mor_router")
        missing, _ = model.load_state_dict(raw["model"], strict=False)
        assert not [n for n in missing if not n.startswith(ignored)], missing
        for depth in [float(v) for v in args.depths.split(",")]:
            hits = 0
            n = args.samples
            t0 = time.perf_counter()
            for start in range(0, n, args.batch):
                xs: list[torch.Tensor] = []
                targets: list[int] = []
                for s in range(start, min(start + args.batch, n)):
                    #: The same word at every depth, so the curve is position, not word difficulty.
                    word = test_words[s % len(test_words)][1]
                    rng = np.random.default_rng([s, int(depth * 1000), length])
                    x, target = example(tok, buf, rng, length, depth, word)
                    xs.append(x)
                    targets.append(target)
                x = torch.cat(xs).to(args.device)
                with torch.no_grad():
                    model.pass_states = None
                    h = model.embed(x)
                    h = scan_mod.scan(model, h, None)
                    h = model._finish(h[:, -1:], x[:, -1:], None, False)
                    logits = model.head(h)[:, 0]
                want = torch.tensor(targets, device=args.device)
                hits += int((logits.argmax(dim=-1) == want).sum())
            dt = (time.perf_counter() - t0) / n
            row = {
                "length": length,
                "depth": depth,
                "n": n,
                "exact": hits,
                "s": round(dt, 2),
                "device": args.device,
                "peak_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
            }
            print(json.dumps(row), flush=True)
            rows.append(row)
    out.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()

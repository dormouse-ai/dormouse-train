"""Teach the 3L pilot the NIAH copy at 2k, then test how far the KDA carry holds it.

The fact is always placed before the final 1,024-token slice, so the local GQA layers
cannot see it; only the KDA state crosses the seam. Training at 2,048 tokens (2 slices)
therefore trains the carry, not a local-attention shortcut. Evaluation keeps the slice
width at 1,024 and grows the number of slices to 32 (32k) and 256 (256k).

This is a task fine-tune, not a language-model claim: it measures what the fixed state
can hold, with the format held constant.
"""

from __future__ import annotations

import argparse
import json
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
    """Word tokens that occupy exactly one position after a leading space."""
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


def example(
    tok: Tokenizer,
    buf: np.ndarray,
    rng: np.random.Generator,
    total: int,
    depth: float,
    word: str,
) -> tuple[torch.Tensor, int]:
    fact = tok.encode(f" The secret word is {word}.").ids
    prompt = tok.encode(" The secret word is").ids
    answer = tok.encode(f" {word}").ids
    if len(answer) != 1:
        raise ValueError(f"{word!r} is not one token: {answer}")
    body_len = total - len(prompt)
    seq = filler(body_len, rng, buf)
    pos = int(depth * (body_len - len(fact) - 1))
    seq[pos : pos + len(fact)] = fact
    #: The answer is the NEXT token after the question, never an input token. Feeding it
    #: in and scoring it at its own position trains an echo, not retrieval: the old form
    #: scored 6/8 at 256k and 6/8 with the fact deleted.
    x = np.concatenate([seq, np.asarray(prompt)])
    assert len(x) == total
    return torch.from_numpy(x)[None], answer[0]


def load_compatible(model: DormouseModel, state: dict[str, torch.Tensor]) -> list[str]:
    """Load every tensor whose shape still matches; return the names that did not.

    A wider KDA state changes the attention projections' shapes, so a checkpoint from
    the narrow model cannot be read into it. Every other tensor (embedding, FFN, norms,
    head) loads unchanged; the dropped ones are reported, never silently zeroed.
    """
    own = model.state_dict()
    keep = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    dropped = [k for k in state if k not in keep]
    #: A dropped embedding or head is not a deliberate width change: it means the tool
    #: would evaluate a randomly initialised table and report a number about that model.
    #: The width exceptions this function exists for are the KDA attention projections.
    fatal = [name for name in dropped if not name.startswith("blocks.")]
    if fatal:
        raise ValueError(
            f"{fatal} do not fit this model and are not a per-block width change: "
            "loading would leave them at initialisation and the measurement would "
            "describe a different model"
        )
    model.load_state_dict(keep, strict=False)
    return dropped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/long256k_eval_3l.toml"))
    ap.add_argument("--ckpt", default=str(ROOT / "runs/masterpiece/ckpt.pt"))
    ap.add_argument("--out", default=str(ROOT / "runs/long256k/niah_sft.pt"))
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--total", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--init", default=None)
    ap.add_argument("--fixed-word", default=None)
    ap.add_argument("--depth-min", type=float, default=0.02)
    ap.add_argument("--depth-max", type=float, default=0.45)
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(TOKENIZER))
    words = single_token_words(tok)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(words))
    train_words = [words[i] for i in order[: int(0.85 * len(words))]]
    test_words = [words[i] for i in order[int(0.85 * len(words)) :]]
    if args.fixed_word:
        train_words = [(0, args.fixed_word)]
    print("words", len(words), "train", len(train_words), "test", len(test_words))
    config = load_config(Path(args.config))
    raw = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    if args.init:
        raw = torch.load(args.init, map_location="cpu", weights_only=True)
    mcfg = replace(config.model, loop_passes=args.total // 1024, seq_len=args.total)
    model = DormouseModel(mcfg, grad_checkpoint=args.grad_checkpoint).to(args.device)
    ignored = ("loop_gates.", "pass_mix", "pass_scale", "pass_shift", "mor_router")
    dropped = load_compatible(model, raw["model"])
    missing = [n for n in model.state_dict() if n not in raw["model"]]
    assert not [n for n in missing if not n.startswith(ignored)], missing
    if dropped:
        print(json.dumps({"dropped": len(dropped), "first": dropped[:6]}), flush=True)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    buf = np.memmap(BIN, dtype=np.uint16, mode="r")
    data_rng = np.random.default_rng(7)
    losses: list[float] = []
    t0 = time.time()
    for step in range(1, args.steps + 1):
        xs: list[torch.Tensor] = []
        targets: list[int] = []
        for _ in range(args.batch):
            word = train_words[int(data_rng.integers(0, len(train_words)))][1]
            depth = float(data_rng.uniform(args.depth_min, args.depth_max))
            x, target = example(tok, buf, data_rng, args.total, depth, word)
            xs.append(x)
            targets.append(target)
        x = torch.cat(xs).to(args.device)
        target = torch.tensor(targets, device=args.device)
        model.pass_states = None
        h = model.embed(x)
        h = scan_mod.scan(model, h, None)
        h = model._finish(h[:, -1:], x[:, -1:], None, False)
        logits = model.head(h)[:, 0]
        loss = torch.nn.functional.cross_entropy(logits, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss))
        if step % 20 == 0:
            print(
                json.dumps(
                    {
                        "step": step,
                        "loss": round(float(np.mean(losses[-20:])), 3),
                        "s_step": round((time.time() - t0) / step, 2),
                        "word": word,
                        "depth": round(depth, 2),
                    }
                ),
                flush=True,
            )
        if step % args.save_every == 0 or step == args.steps:
            torch.save(
                {
                    "model": model.state_dict(),
                    "step": step,
                    "config": {"model": mcfg.__dict__},
                    "losses": losses[-200:],
                },
                out,
            )
    print("saved", out)
    if torch.cuda.is_available():
        print(
            json.dumps(
                {"peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()

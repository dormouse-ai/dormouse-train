"""N-gram prompt-lookup draft acceptance on greedy decode (DeepInfer-style self-draft).

Measures the draft acceptance rate and the verify-cost break-even of a k-token
prompt-lookup draft against the target's own greedy continuation. The current
DecodeSession advances one position per forward (KDA recurrence + GQA cache), so
verification of k drafts is still k steps here: the table reports both the ideal
1-step verify speedup and the actual sequential verify cost.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from dormouse_train.config_load import load_config
from dormouse_train.model.decode import DecodeSession
from dormouse_train.model.model import DormouseModel

ROOT = Path("/home/sehaxe/dormouse2")
CFG650 = str(ROOT / "train/configs/pretrain_v6_moe_latent.toml")
CKPT650 = str(ROOT / "train/runs/pretrain_v6_moe_latent/ckpt.pt")
CFG2B = str(ROOT / "train/configs/pretrain_v6_2b.toml")


def real_ids(n: int, vocab: int) -> torch.Tensor:
    a = np.fromfile(ROOT / "train/data-eval-contract/heldout.bin", dtype=np.uint16, count=n)
    return torch.tensor(a.astype(np.int64) % vocab, device="cuda").unsqueeze(0)


def draft_lookup(history: list[int], k: int, ngram: int = 3) -> list[int]:
    """Most recent match of the last `ngram` tokens proposes up to k continuations."""
    if len(history) < ngram + 1:
        return []
    suffix = history[-ngram:]
    for start in range(len(history) - ngram - 1, -1, -1):
        if history[start : start + ngram] == suffix:
            pos = start + ngram
            return history[pos : pos + k]
    return []


@torch.no_grad()
def run(model: DormouseModel, which: str, context: int, tokens: int, k: int) -> None:
    prompt = real_ids(context, model.config.vocab)
    session = DecodeSession(model, max_seq=context + tokens + 64)
    session.prefill(prompt)
    history = prompt[0].tolist()
    target: list[int] = []
    for _ in range(tokens):
        nxt = int(session.token[0, 0])
        target.append(nxt)
        session.step()
        history.append(nxt)
    # replay proposal/acceptance using the target's own greedy stream
    base = prompt[0].tolist()
    draft_total = 0
    accepted = 0
    proposals = 0
    target_calls = 0
    pos = 0
    while pos < len(target):
        draft = draft_lookup([*base, *target[:pos]], k)
        n = min(len(draft), len(target) - pos)
        if n == 0:
            target_calls += 1
            pos += 1
            continue
        proposals += 1
        draft_total += n
        hit = 0
        for j in range(n):
            if draft[j] == target[pos + j]:
                hit += 1
            else:
                break
        accepted += hit
        target_calls += 1  # one batched verify forward (ideal)
        pos += min(hit + 1, len(target) - pos)  # accepted drafts + bonus token
    seq_calls = len(target)
    print(
        f"{which} ctx={context} tok={tokens} k={k}: proposals={proposals} "
        f"tokens/proposal={draft_total / max(proposals, 1):.2f} "
        f"accepted={accepted}/{draft_total} ({accepted / max(draft_total, 1):.1%}) "
        f"mean_accept={accepted / max(proposals, 1):.2f} "
        f"ideal_verify_calls={target_calls} speedup={seq_calls / max(target_calls, 1):.2f}x "
        f"actual_sequential_calls={seq_calls} (no gain: 1 token/forward)"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="650")
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    torch.manual_seed(0)
    cfg, ckpt = (CFG650, CKPT650) if args.which == "650" else (CFG2B, None)
    config = replace(
        load_config(Path(cfg)).model, seq_len=max(args.context + args.tokens + 64, 1024)
    )
    model = DormouseModel(config).to(torch.bfloat16).to("cuda")
    if ckpt:
        model.load_state_dict(torch.load(ckpt, map_location="cuda", weights_only=True)["model"])
    model.eval()
    for k in (3, 5, 8):
        run(model, args.which, args.context, args.tokens, k)


if __name__ == "__main__":
    main()

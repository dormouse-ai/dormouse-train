"""Does relu or abs rescue the max-pooled pyramid on signed keys, and at what cost?

The pyramid is exact only when queries and keys are non-negative: a coordinate-wise
maximum bounds a dot product from above only if every factor is non-negative. Hidden
states and KDA queries are signed, so `search` refuses them. Two candidate repairs:

    relu: q' = relu(q), k' = relu(k)   # drop the negative quadrant
    abs:  q' = |q|,    k' = |k|        # fold sign, count anti-correlation as agreement

Both keep the bound. Neither keeps the geometry, so three numbers are needed per arm:

1. signed exhaustive: does the transformed search still find the planted signed key?
2. transformed exhaustive: what does the transform itself cost?
3. pyramid on transformed: what does the descent cost on top of the transform?

A pyramid that agrees with its own exhaustive scan has a search bug; one that agrees
but whose transform loses the needle has a geometry problem. Recall is over the true
needle index, not over the score value.

    python tools/pyramid_retrieval.py --tokens 4096 --needles 8 --trials 200
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dormouse_train.model.ivf import TwoLevelIndex
from dormouse_train.model.pyramid import KeyPyramid


def planted(
    tokens: int, dim: int, needles: int, trial: int, *, signal: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Signed keys with `needles` planted rows, and one noisy query per needle."""
    gen = torch.Generator().manual_seed(trial)
    keys = torch.randn(tokens, dim, generator=gen)
    positions = torch.randperm(tokens, generator=gen)[:needles]
    query = torch.randn(needles, dim, generator=gen)
    #: The planted key is the query plus noise, so the correct row wins the exhaustive
    #: scan by a margin `signal` controls. Keys stay signed.
    keys[positions] = query + torch.randn(needles, dim, generator=gen) / signal
    return keys, query, positions


def hits(top: torch.Tensor, truth: torch.Tensor) -> tuple[float, float]:
    """Top-1 rate and top-k containment rate over the true row index."""
    top1 = (top[:, 0] == truth).float().mean().item()
    topk = (top == truth[:, None]).any(dim=1).float().mean().item()
    return top1, topk


def run(transform: str, args: argparse.Namespace) -> dict[str, float]:
    signed = [0.0, 0.0]
    transformed = [0.0, 0.0]
    pyramid = [0.0, 0.0]
    index_arm = [0.0, 0.0]
    agreement = 0.0
    index_agreement = 0.0
    index_cmp = 0.0
    index_leaves = 0.0
    index_bytes = 0.0
    for trial in range(args.trials):
        keys, query, truth = planted(args.tokens, args.dim, args.needles, trial, signal=args.signal)
        top = (query @ keys.T).topk(args.top_k, dim=-1).indices
        t1, tk = hits(top, truth)
        signed[0] += t1
        signed[1] += tk
        if transform == "relu":
            keys_p, query_p = keys.relu(), query.relu()
        else:
            keys_p, query_p = keys.abs(), query.abs()
        exact = (query_p @ keys_p.T).topk(args.top_k, dim=-1).indices
        t1, tk = hits(exact, truth)
        transformed[0] += t1
        transformed[1] += tk
        index = KeyPyramid.load(keys_p, levels=args.levels, fanout=args.fanout)
        _, found = index.search(query_p, top_k=args.top_k)
        t1, tk = hits(found, truth)
        pyramid[0] += t1
        pyramid[1] += tk
        #: The two-level index scores the signed key, with no transform. The leaf it
        #: reads is scored exactly; the only approximation is which cell it looked in.
        index = TwoLevelIndex.build(keys, cells=args.cells, iters=4, seed=trial)
        istats: dict[str, int] = {}
        _, ifound = index.search(query, keep=args.keep, top_k=args.top_k, stats=istats)
        t1, tk = hits(ifound, truth)
        index_arm[0] += t1
        index_arm[1] += tk
        index_cmp += istats["comparisons"]
        index_leaves += istats["leaves"]
        index_bytes += index.budget(bits=4)
        same_i = (ifound[:, :, None] == top[:, None, :]).any(dim=-1).all(dim=-1)
        index_agreement += same_i.float().mean().item()
        #: Does the descent return the same leaf set as the scan it approximates?
        same = (found[:, :, None] == exact[:, None, :]).any(dim=-1).all(dim=-1)
        agreement += same.float().mean().item()
    n = args.trials
    return {
        "transform": transform,
        "signed_exact_top1": signed[0] / n,
        "signed_exact_topk": signed[1] / n,
        "transformed_exact_top1": transformed[0] / n,
        "transformed_exact_topk": transformed[1] / n,
        "pyramid_top1": pyramid[0] / n,
        "pyramid_topk": pyramid[1] / n,
        "same_set_as_transformed_scan": agreement / n,
        "index_top1": index_arm[0] / n,
        "index_topk": index_arm[1] / n,
        "index_agreement_with_signed_scan": index_agreement / n,
        "index_comparisons": index_cmp / n,
        "index_leaves": index_leaves / n,
        "index_bytes": index_bytes / n,
        "cells": float(args.cells),
        "keep": float(args.keep),
        "levels": float(args.levels),
        "fanout": float(args.fanout),
        "tokens": float(args.tokens),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--needles", type=int, default=8)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--signal", type=float, default=4.0)
    ap.add_argument("--levels", type=int, default=3)
    ap.add_argument("--fanout", type=int, default=4)
    ap.add_argument("--cells", type=int, default=256)
    ap.add_argument("--keep", type=int, default=8)
    args = ap.parse_args()
    for transform in ("relu", "abs"):
        row = run(transform, args)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)


if __name__ == "__main__":
    main()

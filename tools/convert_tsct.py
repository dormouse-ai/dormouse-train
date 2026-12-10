"""Convert a dense bf16 checkpoint into the TSCT layout by truncated SVD.

A `FactorLinear` stores `u [in, r]` and `v [r, out]` instead of `W [out, in]`, so a dense
checkpoint cannot be loaded into a factorised model as-is. The best rank-`r` start is the
truncated SVD of the dense matrix, split symmetrically: `u = U_r·√S_r`, `v = √S_r·V_rᵀ`.
Every other tensor (norms, embeddings, attention projections) is copied unchanged.

    python tools/convert_tsct.py --src runs/flagship_100m_v2mix/ckpt.pt \
        --config configs/archive/train_100m_tsct_qat.toml --out runs/tsct_init/ckpt.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from dormouse_train.config_load import load_config
from dormouse_train.model.model import DormouseModel


def factorise(weight: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Split `weight [out, in]` into `u [in, r]` and `v [r, out]` with the same product."""
    matrix = weight.float()
    left, singular, right = torch.linalg.svd(matrix, full_matrices=False)
    rank = min(rank, singular.numel())
    root = singular[:rank].sqrt()
    u = left[:, :rank] * root
    v = root[:, None] * right[:rank, :]
    return u.to(weight.dtype), v.to(weight.dtype)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    source = torch.load(args.src, map_location="cpu", weights_only=False)
    dense = source["model"]

    model = DormouseModel(config.model)
    target = model.state_dict()
    converted = {}
    factored = 0
    for name, tensor in target.items():
        base = name[: -len(".u")] if name.endswith(".u") else None
        if base is not None and f"{base}.weight" in dense:
            weight = dense[f"{base}.weight"]
            module = model.get_submodule(base)
            u, v = factorise(weight, module.rank)
            converted[f"{base}.u"] = u
            converted[f"{base}.v"] = v
            factored += 1
            continue
        if name.endswith(".v") and f"{name[:-2]}.weight" in dense:
            continue  # written together with its `.u`
        if name in dense and dense[name].shape == tensor.shape:
            converted[name] = dense[name]
        else:
            raise SystemExit(f"no source tensor for {name} ({tuple(tensor.shape)})")

    missing = set(target) - set(converted)
    if missing:
        raise SystemExit(
            f"converted checkpoint misses {len(missing)} tensors: {sorted(missing)[:4]}"
        )
    model.load_state_dict(converted, strict=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "step": source.get("step", 0), "tsct": True}, args.out)
    params = sum(p.numel() for p in model.parameters())
    print(f"factored {factored} matrices, {params} parameters, wrote {args.out}")


if __name__ == "__main__":
    main()

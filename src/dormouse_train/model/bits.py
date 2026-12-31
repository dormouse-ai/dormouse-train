"""File size of a model, measured on the built modules, before a single step is trained.

An ultra-low-bit model is chosen by its bit budget, not its parameter count: the file is
what ships, and a design that misses the budget is wrong at init. This module buckets a
built model's parameters into what a storage policy treats differently and reports the
file size, so a run can refuse to start when its design does not fit. The accounting is
deliberately conservative: ternary is 2 bits per weight plus one scale per `group`; a
low-rank pair stores `r(m+n)`; embeddings count at the policy width; norms, gates and
biases stay at 16 bits; `scale_overhead` covers scales and headers.

    python -m dormouse_train.model.bits configs/archive/train_100m_tsct.toml
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from torch import nn

__all__ = [
    "Buckets",
    "bits_per_parameter",
    "buckets_of",
    "file_size_mb",
    "weight_bits_for",
]

#: Matrix weights stored at the policy's width; a dense body is 16-bit.
WEIGHT_BITS = {"ternary_native": 2, "int4_native": 4, "nvfp4": 4}


def weight_bits_for(weight_qat: str | None) -> int:
    """Stored bits per matrix weight for a `weight_qat` policy; dense is 16."""
    return 16 if weight_qat is None else WEIGHT_BITS.get(weight_qat, 16)


@dataclass(frozen=True)
class Buckets:
    """Parameter counts by the way a policy stores them."""

    ternary: int
    low_rank: int
    embedding: int
    embedding_factored: int
    other: int

    @property
    def stored(self) -> int:
        """Every parameter the file holds."""
        return self.ternary + self.low_rank + self.embedding + self.embedding_factored + self.other


def buckets_of(model: nn.Module) -> Buckets:
    """Split a built model's parameters into storage classes.

    A low-rank pair is recognised by its name (`.u` / `.v`), the delta experts'
    stacked factors by `experts.down` / `experts.up` (priced at `factor_bits`,
    the width their forward reads), an embedding by the module type, a factorised
    embedding by its `.a` / `.b` names, and everything two-dimensional that is
    left is read at the ternary width. The delta scales (`down_scale`/`up_scale`,
    `[E, 1, 1]`) stay in `other` at 16 bits: `E` scalars per factor.
    """
    ternary = low_rank = embedding = embedding_factored = other = 0
    for name, parameter in model.named_parameters():
        if name.endswith("embed.weight") or name.endswith("head.weight"):
            embedding += parameter.numel()
        elif name.endswith("embed.a") or name.endswith("embed.b"):
            embedding_factored += parameter.numel()
        elif (
            name in ("down", "up")
            or name.endswith(("experts.down", "experts.up"))
            or name.endswith(".u")
            or name.endswith(".v")
        ):
            low_rank += parameter.numel()
        elif parameter.dim() == 2 or (
            parameter.dim() > 2 and parameter.shape[-2] > 1 and parameter.shape[-1] > 1
        ):
            # Stacked MoE experts are 3-D ([E, ffn, dim]) matrix stacks; they are matrix
            # weights at the policy width. Their [E, 1, 1] scales stay in `other`.
            ternary += parameter.numel()
        else:
            other += parameter.numel()
    return Buckets(
        ternary=ternary,
        low_rank=low_rank,
        embedding=embedding,
        embedding_factored=embedding_factored,
        other=other,
    )


def _bits(design: Buckets, *, weight_bits: int, factor_bits: int, embed_bits: int) -> float:
    return (
        design.ternary * weight_bits
        + design.low_rank * factor_bits
        + design.embedding * embed_bits
        + design.embedding_factored * embed_bits
        + design.other * 16
    )


def bits_per_parameter(
    design: Buckets, *, weight_bits: int = 2, factor_bits: int = 4, embed_bits: int = 4
) -> float:
    """Average stored bits per parameter under a storage policy."""
    return _bits(
        design, weight_bits=weight_bits, factor_bits=factor_bits, embed_bits=embed_bits
    ) / max(1, design.stored)


def file_size_mb(
    design: Buckets,
    *,
    weight_bits: int = 2,
    factor_bits: int = 4,
    embed_bits: int = 4,
    scale_overhead: float = 0.03,
    wide_bits: int = 0,
    wide_share: float = 0.0,
) -> float:
    """Megabytes the file occupies, including scales and container headers.

    `wide_bits`/`wide_share` describe a mixed-precision design: the fraction of the matrix
    weights built at a higher width. Without them a mixed model reports the size of a uniform
    one, and the budget gate passes a file that does not fit.
    """
    base = _bits(design, weight_bits=weight_bits, factor_bits=factor_bits, embed_bits=embed_bits)
    if wide_bits > weight_bits and wide_share > 0.0:
        extra = design.ternary * wide_share * (wide_bits - weight_bits)
        base += extra
    return base / 8 / 1e6 * (1.0 + scale_overhead)


def main() -> None:
    """Print the budget for one config, or for a sweep of factor widths."""
    import argparse
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from dormouse_train.config_load import load_config
    from dormouse_train.model.model import DormouseModel

    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--embed-bits", type=int, nargs="+", default=[8, 4, 2])
    args = parser.parse_args()
    config = load_config(args.config)
    model: Any = DormouseModel(config.model)
    design = buckets_of(model)
    print(f"stored {design.stored:,} parameters")
    print(
        f"  ternary {design.ternary:,} | low-rank {design.low_rank:,} | "
        f"embedding {design.embedding:,} | factored {design.embedding_factored:,} | "
        f"other {design.other:,}"
    )
    print(
        f"  this config: factors {config.model.factor_bits}-bit, "
        f"embed rank {config.model.embed_rank}"
    )
    for embed_bits in args.embed_bits:
        for factor_bits in (8, 4, 2):
            mb = file_size_mb(design, factor_bits=factor_bits, embed_bits=embed_bits)
            bpp = bits_per_parameter(design, factor_bits=factor_bits, embed_bits=embed_bits)
            print(
                f"  factors {factor_bits}-bit, embed {embed_bits}-bit: {mb:5.1f} MB, "
                f"{bpp:.2f} bits/param"
            )


if __name__ == "__main__":
    main()

"""Per-layer hashed n-gram embeddings read through a per-channel sigmoid gate.

Port of the validated screen in ``research/ngram_ple_screen.py`` (arXiv:2612.13575):
for every selected layer a hashed n-gram key over tokens ``[t-n+1 .. t]`` (left-padded
at the sequence start) indexes one row of a ``rows x dim`` table, and the row is added
to the hidden state scaled by ``sigmoid(W_g LayerNorm(h))``:

    key_t = rolling_hash(tokens[t-n+1 .. t]) % rows
    g_t   = sigmoid(W_g LayerNorm(h_t))
    h     = h + g_t * out(table[key_t])

The key window ends at ``t``: no token after ``t`` enters ``key_t`` or ``h_t``.
When ``dim == d_model`` the read-out is the identity (the screen formula); a narrower
table is projected back with a bias-free linear read-out.
"""

from __future__ import annotations

from typing import cast

import torch
from torch import nn
from torch.nn import functional as F

__all__ = ["HASH_BASE", "NgramPLE", "ngram_keys", "selected_layers"]

__concepts__ = ("NgramPLE",)

#: Rolling-hash multiplier from the screen (a prime keeps neighbouring n-grams spread).
HASH_BASE = 1_000_003


def ngram_keys(
    tokens: torch.Tensor,
    n: int,
    rows: int,
    *,
    pad_id: int,
) -> torch.Tensor:
    """Causal hashed n-gram key per position: tokens ``[t-n+1 .. t]``, left-padded.

    ``pad_id`` fills positions before the first token of each sequence; pass an id
    outside the vocabulary so a boundary n-gram cannot collide with a real token.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if rows < 1:
        raise ValueError(f"rows must be >= 1, got {rows}")
    batch, length = tokens.shape
    padded = F.pad(tokens.to(torch.int64), (n - 1, 0), value=pad_id)
    keys = torch.zeros((batch, length), dtype=torch.int64, device=tokens.device)
    for offset in range(n):
        token = padded[:, offset : offset + length]
        keys = (keys * HASH_BASE + token) % rows
    return keys


def selected_layers(spec: str, layers: int) -> tuple[int, ...]:
    """Parse ``"all"`` or comma layer indices into the ordered PLE layer list."""
    tokens = spec.strip().lower()
    if tokens in ("", "none", "off"):
        return ()
    if tokens == "all":
        return tuple(range(layers))
    out: list[int] = []
    for part in (piece.strip() for piece in tokens.split(",")):
        if not part:
            raise ValueError(f"ngram_ple_layers={spec!r}: empty layer index")
        if not part.isdigit():
            raise ValueError(f"ngram_ple_layers={spec!r} must be all or comma layer indices")
        index = int(part)
        if not 0 <= index < layers:
            raise ValueError(f"ngram_ple_layers={spec!r}: layer {index} outside [0, {layers})")
        if index not in out:
            out.append(index)
    return tuple(out)


class NgramPLE(nn.Module):
    """One layer's n-gram table read-out: ``h + gate(h) * read(table[key])``.

    A trainable table is an ``nn.Embedding`` parameter named ``embed.weight`` so the
    optimizer routes it to the table arm; a frozen table is a persistent buffer, out
    of ``named_parameters`` so no optimizer, clip or freeze pattern can adopt it.
    """

    table: torch.Tensor

    def __init__(
        self,
        d_model: int,
        dim: int,
        rows: int,
        *,
        init_std: float = 0.02,
        trainable: bool = True,
    ) -> None:
        """Build the table, the per-channel gate and the optional read-out projection."""
        super().__init__()
        if d_model < 1:
            raise ValueError(f"d_model must be >= 1, got {d_model}")
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        if rows < 1:
            raise ValueError(f"rows must be >= 1, got {rows}")
        self.d_model = d_model
        self.dim = dim
        self.rows = rows
        self.trainable = bool(trainable)
        self.embed: nn.Embedding | None = None
        if trainable:
            self.embed = nn.Embedding(rows, dim)
            with torch.no_grad():
                nn.init.normal_(self.embed.weight, mean=0.0, std=init_std)
        else:
            self.register_buffer("table", torch.randn(rows, dim) * float(init_std))
        #: Identity read-out at table width: the screen's exact formula.
        self.out: nn.Linear | None = None if dim == d_model else nn.Linear(dim, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)
        self.gate = nn.Linear(d_model, d_model, bias=False)

    def read(self, keys: torch.Tensor) -> torch.Tensor:
        """Table rows at ``keys`` mapped to d_model (no gate)."""
        row: torch.Tensor = (
            cast(torch.Tensor, self.embed(keys))
            if self.embed is not None
            else F.embedding(keys, self.table)
        )
        if self.out is not None:
            row = cast(torch.Tensor, self.out(row))
        return row

    def forward(self, h: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        """Add the gated n-gram row to ``h [..., d_model]`` at ``keys [...]``."""
        gate = torch.sigmoid(self.gate(self.norm(h)))
        return h + gate * self.read(keys)

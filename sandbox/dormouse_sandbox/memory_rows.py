"""The writable side of the addressed FFN: route, set a row, read it back.

`MemoryFFN` owns the table and its forward; this mixin is the probe API. Keeping it
out of `memory_ffn.py` is not cosmetic: that file's size ratchet is the check that
stops the module growing a second responsibility, and the write path is one.

    address, weight = router.route(x)     # four candidates, candidate 0 is top-1
    router.write_rows(address[:, 0], v)   # W[row] = v, no matmul, no optimizer
    row = router.read_rows(address[:, 0]) # the per-row ternary code * scale

The write is a row assignment. The read is the same `_row_read` the forward uses, so
a probe cannot accidentally measure a different quantisation than the model.
"""

from __future__ import annotations

from typing import cast

import torch
from dormouse_core.errors import LoudError
from torch import nn

from dormouse_train.model import quant

__all__ = ["WritableRows"]


def _row_read(shadow: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """`scale · code` for gathered rows, with straight-through gradients.

    `code` is detached, so the forward carries no fp32 row into the weighted sum. The
    backward sees `shadow` as an identity and `scale` through `Σ grad·code`, which is
    the gradient a dense row holding the same ternary values would receive.
    """
    threshold = shadow.detach().abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
    code = (shadow.detach() / threshold).round().clamp(-1, 1)
    read = scale.unsqueeze(-1) * code
    if torch.is_grad_enabled():
        quant.note_ste_backward()
    return read + shadow - shadow.detach()


class WritableRows:
    """Mixin for `MemoryFFN`: the router names rows, a probe writes and reads them."""

    #: Attributes `MemoryFFN.__init__` sets; declared so mypy can see them on `self`.
    query: nn.Linear
    key_a: torch.Tensor
    key_b: torch.Tensor
    key_usage_a: torch.Tensor
    key_usage_b: torch.Tensor
    values: nn.ParameterList
    scales: nn.ParameterList
    d_model: int
    d_ffn: int
    rows: int
    shards: int
    shard_rows: int
    key_dim: int
    key_rows: int
    topk: int
    track_usage: bool

    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`x [..., d_model]` -> the four candidate rows and their softmax weights.

        The address is `(top-1 left key, top-1 right key)` for candidate 0, then the
        remaining product combinations. `write_rows` uses candidate 0; the forward
        mixes all four. Exposed so a probe can name a row without running the FFN.
        """
        leading = x.shape[:-1]
        flat = x.reshape(-1, self.d_model)
        query = self.query(flat).float()
        left, right = query[:, : self.key_dim], query[:, self.key_dim :]
        scores_a = left @ self.key_a.T
        scores_b = right @ self.key_b.T
        index_a = scores_a.topk(self.topk, dim=-1).indices
        index_b = scores_b.topk(self.topk, dim=-1).indices
        if self.track_usage:
            with torch.no_grad():
                for table, chosen in ((self.key_usage_a, index_a), (self.key_usage_b, index_b)):
                    winners = chosen[:, 0].reshape(-1)
                    table.index_add_(0, winners, torch.ones_like(winners))

        #: Four combinations, in the order (a0,b0), (a0,b1), (a1,b0), (a1,b1).
        pairs_a = index_a[:, [0, 0, 1, 1]]
        pairs_b = index_b[:, [0, 1, 0, 1]]
        score = (scores_a.gather(1, pairs_a) + scores_b.gather(1, pairs_b)) / (
            2.0 * self.key_dim
        ) ** 0.5
        weight = torch.softmax(score, dim=-1)
        #: The product address; the fold is documented at the top of `memory_ffn`.
        address = (pairs_a * self.key_rows + pairs_b) % self.rows
        return address.reshape(*leading, self.topk * self.topk), weight.reshape(
            *leading, self.topk * self.topk
        )

    @torch.no_grad()
    def write_rows(self, address: torch.Tensor, vectors: torch.Tensor) -> None:
        """Set `values[address] = vectors`, quantised through the normal row read.

        `address` is `[n]`, `vectors` is `[n, d_ffn]`. The write is a buffer
        assignment, not a matmul: no optimizer and no gradient see the fact. The
        stored shadow is the fp32 vector; `_row_read` turns it into the per-row
        ternary code and scale, so the read is the best 2-bit version of it.
        Duplicate addresses are last-write-wins.
        """
        if address.ndim != 1 or vectors.shape != (address.numel(), self.d_ffn):
            raise LoudError(
                f"write_rows got {tuple(address.shape)} addresses and "
                f"{tuple(vectors.shape)} vectors",
                f"pass [n] addresses and [n, {self.d_ffn}] vectors",
            )
        if address.numel() and (int(address.min()) < 0 or int(address.max()) >= self.rows):
            raise LoudError(
                f"write_rows address outside [0, {self.rows})",
                "fold the product address with % rows before writing",
            )
        for index, (value, scale) in enumerate(zip(self.values, self.scales, strict=True)):
            selected = torch.div(address, self.shard_rows, rounding_mode="floor") == index
            if not bool(selected.any()):
                continue
            local = address[selected] - index * self.shard_rows
            row = vectors[selected].to(value.dtype)
            value.index_copy_(0, local, row)
            scale.index_copy_(0, local, row.abs().mean(dim=-1).clamp_min(1e-8))

    @torch.no_grad()
    def read_rows(self, address: torch.Tensor) -> torch.Tensor:
        """The ternary content of `address`, one `d_ffn` row per address."""
        if address.ndim != 1:
            raise LoudError(
                f"read_rows got address shape {tuple(address.shape)}",
                "pass a flat [n] address vector",
            )
        out = cast(torch.Tensor, self.values[0].new_zeros((address.numel(), self.d_ffn)))
        for index, (value, scale) in enumerate(zip(self.values, self.scales, strict=True)):
            selected = torch.div(address, self.shard_rows, rounding_mode="floor") == index
            if not bool(selected.any()):
                continue
            local = address[selected] - index * self.shard_rows
            out.index_copy_(
                0,
                selected.nonzero().flatten(),
                _row_read(value.index_select(0, local), scale.index_select(0, local)),
            )
        return out

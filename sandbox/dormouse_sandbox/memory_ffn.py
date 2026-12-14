"""Addressed FFN: a product-key query reads rows of a sharded table instead of a matrix.

    q  = W_q · x                                  two 64-wide halves
    a  = top-2(q_a · K_a)          b = top-2(q_b · K_b)
    c  = {(i, j) : i ∈ a, j ∈ b}                   four candidates
    y  = act(Σ softmax(q·k_c / √d) · rows[c])      `act` after the mix (M)
    y  = Σ softmax(q·k_c / √d) · act(rows[c])      `act` before the mix (M2)
    y  = down(silu(gate(y)) · up(y))               `glu` after the mix (hybrid)

The keys are two frozen `4096 x 64` tables, so the product address space is `4096²`.
The stored table is `memory_ffn_rows` wide rows, which is the capacity the run pays
for; an address is folded into a row with `% rows`. That fold is a deviation forced by
the numbers (4096² addresses, 10^5 stored rows) and is reported as such; with
`memory_ffn_rows = 4096²` it disappears.

SHARDING IS THE POINT. Rows are contiguous blocks of the index space, one parameter
per shard. A forward routes every `(token, candidate)` pair to its shard, gathers only
that shard's rows, and combines the partial sums. No operation reads a row outside the
shard it belongs to, and the loop is written so that a distributed version replaces
`_gather` with an all-to-all dispatch and the combine with the reverse. The table can
therefore grow with the cluster instead of with one card's memory.

STORAGE. Every row is read as `scale[r] · {-1, 0, +1}`; the fp32 row is the
optimizer's shadow, exactly as `quant.NativeTernaryLinear` keeps one. The code is
per-row (`round(row / mean|row|)`), so a gather codes only the rows it touches, and
the straight-through node carries the shadow gradient and the per-row scale gradient.

COUNTERS. `memory_ffn_read` counts the rows gathered in one forward. `usage` and
`usage_all` are non-persistent buffers that count top-1 and all-candidate row hits; a
probe turns them into the entropy that decides whether the addresses collapsed.
"""

from __future__ import annotations

from typing import cast

import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from torch import nn
from torch.nn import functional as F

from dormouse_sandbox.memory_rows import WritableRows, _row_read

__all__ = ["MemoryFFN", "usage_stats"]

#: Rows per product-key half. Two tables give `4096²` addressable combinations.
KEY_ROWS = 4096

#: Width of a query half and of one key row.
KEY_DIM = 64

#: Keys probed per half; `2 x 2` candidates is the read the write path needs.
TOPK = 2

#: Row draw std. The dense SwiGLU's `glu(gate, up)` has RMS ~0.05 on a unit-RMS
#: input; four near-uniform candidates average to half a row's RMS, and `silu` halves
#: that again, so a 0.1 row draw puts the branch on the dense branch's scale.
ROW_STD = 0.1


def usage_stats(usage: torch.Tensor) -> dict[str, float]:
    """Turn one table's hit counts into the collapse test.

    `entropy` is in nats, `normalized` divides by `log(rows)` (1.0 is a uniform read,
    near 0 is every query landing on the same rows), and `effective` is `exp(H)`: the
    number of rows a uniform read with the same entropy would use.
    """
    counts = usage.detach().to(torch.float64)
    total = counts.sum()
    if total <= 0:
        return {
            "reads": 0.0,
            "entropy": 0.0,
            "normalized": 0.0,
            "effective": 0.0,
            "used": 0.0,
            "max_share": 0.0,
        }
    probability = counts / total
    nonzero = probability[probability > 0]
    entropy = float(-(nonzero * nonzero.log()).sum())
    rows = counts.numel()
    return {
        "reads": float(total),
        "entropy": entropy,
        "normalized": entropy / float(torch.log(torch.tensor(float(rows)))),
        "effective": float(torch.exp(torch.tensor(entropy))),
        "used": float((counts > 0).sum()),
        "max_share": float(probability.max()),
    }


class MemoryFFN(WritableRows, nn.Module):
    """A dense FFN replaced by `down(Σ w · rows[c])` over a sharded value table."""

    #: Registered buffers. Declared here because `register_buffer` does not give mypy a
    #: static type, and `self.usage.zero_()` then reads as a Module operand.
    key_a: torch.Tensor
    key_b: torch.Tensor
    usage: torch.Tensor
    usage_all: torch.Tensor

    def __init__(
        self,
        d_model: int,
        d_ffn: int,
        *,
        rows: int,
        shards: int = 8,
        act_before: bool = False,
        glu: bool = False,
        write_std: float = 0.02,
    ) -> None:
        """Allocate `shards` contiguous row blocks and the frozen key tables."""
        super().__init__()
        if rows < 1:
            raise LoudError(
                f"memory_ffn_rows={rows} is an empty table",
                "set memory_ffn_rows > 0, or 0 to keep the dense FFN",
            )
        if shards < 1 or rows % shards:
            raise LoudError(
                f"memory_ffn_rows={rows} does not split into {shards} equal shards",
                "make memory_ffn_rows a multiple of memory_ffn_shards",
            )
        self.d_model = int(d_model)
        self.d_ffn = int(d_ffn)
        self.rows = int(rows)
        self.shards = int(shards)
        self.shard_rows = self.rows // self.shards
        self.act_before = bool(act_before)
        self.glu = bool(glu)
        self.key_dim = KEY_DIM
        self.key_rows = KEY_ROWS
        self.topk = min(TOPK, KEY_ROWS)
        self.track_usage = True

        #: The query is the only learned map into the address space.
        self.query = nn.Linear(d_model, 2 * KEY_DIM, bias=False)
        nn.init.normal_(self.query.weight, std=0.02)
        generator = torch.Generator().manual_seed(0x4D45_4D46)  # "MEMF"
        keys = torch.randn(KEY_ROWS, KEY_DIM, generator=generator)
        keys = F.normalize(keys, dim=-1)
        #: Frozen keys: a trained key table can move every address after every step,
        #: which is the drift the slot memory already measured. The value table learns.
        self.register_buffer("key_a", keys, persistent=False)
        self.register_buffer("key_b", keys.clone(), persistent=False)

        #: One parameter per contiguous index block: the unit a distributed version
        #: places on one device. A shard is never concatenated with another.
        self.values = nn.ParameterList(
            [
                nn.Parameter(torch.randn(self.shard_rows, d_ffn) * ROW_STD)
                for _ in range(self.shards)
            ]
        )
        scales: list[nn.Parameter] = []
        for value in self.values:
            with torch.no_grad():
                threshold = value.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
                code = (value / threshold).round().clamp(-1, 1)
                code_rms = code.square().mean(dim=-1).sqrt().clamp_min(1e-8)
                row_rms = value.square().mean(dim=-1).sqrt()
                scales.append(nn.Parameter(row_rms / code_rms))
        self.scales = nn.ParameterList(scales)
        self.down = nn.Linear(d_ffn, d_model, bias=False)
        nn.init.normal_(self.down.weight, std=write_std)
        #: `glu`: the read is expanded by a SwiGLU before the residual write. The two
        #: projections make the read a function (not a template), which is the design's
        #: "read, then GLU"; the plain path keeps the cheaper one-projection read.
        self.read_gate = nn.Linear(d_ffn, d_ffn, bias=False) if glu else None
        self.read_up = nn.Linear(d_ffn, d_ffn, bias=False) if glu else None
        if self.read_gate is not None and self.read_up is not None:
            nn.init.normal_(self.read_gate.weight, std=0.02)
            nn.init.normal_(self.read_up.weight, std=0.02)

        #: Hit counts, not parameters: top-1 address, all four candidates, and the two
        #: key tables' own argmax winners. The last pair is the computed address itself.
        self.register_buffer("usage", torch.zeros(rows, dtype=torch.int64), persistent=False)
        self.register_buffer("usage_all", torch.zeros(rows, dtype=torch.int64), persistent=False)
        self.register_buffer(
            "key_usage_a", torch.zeros(KEY_ROWS, dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "key_usage_b", torch.zeros(KEY_ROWS, dtype=torch.int64), persistent=False
        )

    def reset_usage(self) -> None:
        """Clear the hit counters before a probe."""
        self.usage.zero_()
        self.usage_all.zero_()
        self.key_usage_a.zero_()
        self.key_usage_b.zero_()

    def _gather(
        self, address: torch.Tensor, weight: torch.Tensor, counters: Counters | None
    ) -> torch.Tensor:
        """Route `[n]` addresses to shards, gather rows, combine the partial sums.

        `address` holds folded row ids in `[0, rows)`; `weight` is the softmax over a
        token's candidates. The output is one `d_ffn` vector per `(token, candidate)`
        pair, summed over the candidates of the same token by the caller's weights.
        """
        flat = address.reshape(-1)
        probability = weight.reshape(-1)
        shard = torch.div(flat, self.shard_rows, rounding_mode="floor")
        out = probability.new_zeros(flat.numel(), self.d_ffn)
        gathered = 0
        for index, (value, scale) in enumerate(zip(self.values, self.scales, strict=True)):
            selected = torch.nonzero(shard == index, as_tuple=False).squeeze(1)
            if selected.numel() == 0:
                continue
            local = flat.index_select(0, selected) - index * self.shard_rows
            read = _row_read(value.index_select(0, local), scale.index_select(0, local))
            if self.act_before:
                #: M2: `Σ w · act(v)`, so the row is activated before it is weighted.
                read = F.silu(read)
            out = out.index_add(
                0, selected, probability.index_select(0, selected).unsqueeze(-1) * read
            )
            gathered += int(selected.numel())
        if counters is not None:
            counters.count("memory_ffn_read", gathered)
        return out

    def forward(self, x: torch.Tensor, counters: Counters | None = None) -> torch.Tensor:
        """`x [batch, seq, d_model]` → the FFN write, same shape."""
        leading = x.shape[:-1]
        address, weight = self.route(x)
        address = address.reshape(-1, self.topk * self.topk)
        weight = weight.reshape(-1, self.topk * self.topk)

        if self.track_usage:
            with torch.no_grad():
                best = weight.argmax(dim=-1)
                top = address.gather(1, best.unsqueeze(-1)).reshape(-1)
                ones = torch.ones_like(top)
                self.usage.index_add_(0, top, ones)
                flat_address = address.reshape(-1)
                self.usage_all.index_add_(0, flat_address, torch.ones_like(flat_address))

        tokens = address.shape[0]
        value = self._gather(address, weight, counters).reshape(
            tokens, self.topk * self.topk, self.d_ffn
        )
        mixed = value.sum(dim=1)
        if self.glu and self.read_gate is not None and self.read_up is not None:
            #: Hybrid: the read is the input of a SwiGLU, so the stored row is a
            #: pattern and the projection is the function that applies it.
            mixed = F.silu(self.read_gate(mixed)) * self.read_up(mixed)
        elif not self.act_before:
            #: M: `act(Σ w · v)`, one activation over the combined read.
            mixed = F.silu(mixed)
        return cast(torch.Tensor, self.down(mixed)).reshape(*leading, self.d_model)

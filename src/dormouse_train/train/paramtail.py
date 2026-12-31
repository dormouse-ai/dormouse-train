"""The descriptor tables the two tail kernels walk, and the launches that wrap them.

`gradclip.py` and `ema.py` each walked the parameter list one tensor at a time, and one
tensor is five to eighteen kernels: about 1,900 launches for the cap and 178 for the
average on the 3-layer arm, measured at 34 ms and 2.8 ms of eager tail. The traffic is
not the problem. At 48M parameters both passes together move under 600 MB, which is
about a millisecond at the card's bandwidth; the launches are.

Both passes become Triton kernels over a device-side descriptor table: a row per
parameter holds its element count and two addresses, and the grid is one program per
4096-element block of the padded concatenation. `param_of_block` maps a block to its
parameter and `starts` to the first block, so a block never straddles two tensors and
nothing is copied into a flat buffer. The cap is three launches (block maxima, the
per-parameter scalar algebra, the scale); the average is one.

THE ORDER IS THE STEP'S, NOT A FUSION. The cap scales gradients before `optimizer.step()`
and the average reads weights after it, so one kernel cannot do both: the optimizer step
sits between them. What is fused is the shape of the work, four launches for the whole
model instead of two thousand.

INTEGER STATE. `state()` keeps the payload shape the old classes wrote, a list of 0-d
tensors per parameter with `None` where no reference was taken yet, and a device flag
tells the kernel the same thing.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch

__all__ = ["BLOCK", "ONE_BITS", "Table", "average_step", "clip_step", "dtype_tables", "write_rows"]

#: Elements one program reads per iteration; see `paramtail_triton`.
BLOCK = 4096

#: `1.0` as the bit pattern of a non-negative float. The running minimum is an integer
#: min over these patterns, because no GPU has an atomic float min and every factor here
#: is positive, where the two orders agree.
ONE_BITS = 0x3F800000

#: The dtypes the kernels know. A floating dtype outside this set keeps the torch loop.
_CODE = {torch.bfloat16: 0, torch.float32: 1}


def available() -> bool:
    """Whether the fused kernels can run here: a CUDA card and an importable Triton."""
    if not torch.cuda.is_available():
        return False
    try:
        import triton  # noqa: F401
    except ImportError:  # pragma: no cover - a torch build without its kernel compiler
        return False
    return True


@dataclass
class Table:
    """One dtype's rows: element count, source address and destination address.

    The block maps are the flat-grid view of the same rows: `starts` is the first padded
    element of each row, `block_start` its first block, `param_of_block` the row of every
    block. They are built once, because neither a parameter's size nor its address moves.
    """

    dtype: torch.dtype
    slots: list[int]
    table: torch.Tensor = field(default_factory=lambda: torch.zeros((0, 3), dtype=torch.int64))
    host: torch.Tensor = field(default_factory=lambda: torch.zeros((0, 3), dtype=torch.int64))
    starts: torch.Tensor = field(default_factory=lambda: torch.zeros(0, dtype=torch.int32))
    block_start: torch.Tensor = field(default_factory=lambda: torch.zeros(0, dtype=torch.int32))
    param_of_block: torch.Tensor = field(default_factory=lambda: torch.zeros(0, dtype=torch.int32))
    #: The cap's scratch: one fp32 maximum per block, and one factor per row.
    block_max: torch.Tensor | None = None
    factors: torch.Tensor | None = None
    #: The cap's per-row state: the running reference and whether it exists.
    ref: torch.Tensor | None = None
    seeded: torch.Tensor | None = None
    #: Transient window reporting: clipped-step count and smallest factor bits.
    clip_count: torch.Tensor | None = None
    clip_min_bits: torch.Tensor | None = None

    @property
    def code(self) -> int:
        """The constexpr the kernels specialise on; -1 means no kernel walks this dtype."""
        return _CODE.get(self.dtype, -1)

    def build(self, sizes: list[int], *, device: torch.device) -> None:
        """Size the tables and the block maps from the row sizes, in row order."""
        rows = len(sizes)
        blocks = [(size + BLOCK - 1) // BLOCK for size in sizes]
        starts = [0]
        for count in blocks:
            starts.append(starts[-1] + count * BLOCK)
        begin = [0]
        for count in blocks:
            begin.append(begin[-1] + count)
        self.table = torch.zeros((rows, 3), dtype=torch.int64, device=device)
        self.host = torch.zeros((rows, 3), dtype=torch.int64, pin_memory=device.type == "cuda")
        self.starts = torch.tensor(starts[:-1], dtype=torch.int32, device=device)
        self.block_start = torch.tensor(begin[:-1], dtype=torch.int32, device=device)
        self.param_of_block = torch.repeat_interleave(
            torch.arange(rows, dtype=torch.int32), torch.tensor(blocks, dtype=torch.int64)
        ).to(device)


def dtype_tables(
    tensors: Sequence[torch.Tensor], *, device: torch.device
) -> tuple[dict[torch.dtype, Table], list[tuple[torch.dtype, int] | None]]:
    """Group tensor indices by dtype; return the tables and each index's row.

    An index whose dtype no kernel knows gets `None`, and the caller keeps its
    per-tensor loop for it. That is also the CPU path.
    """
    tables: dict[torch.dtype, Table] = {}
    slots: list[tuple[torch.dtype, int] | None] = [None] * len(tensors)
    sizes: dict[torch.dtype, list[int]] = {}
    for index, tensor in enumerate(tensors):
        if not tensor.is_floating_point():
            continue
        table = tables.get(tensor.dtype)
        if table is None:
            table = Table(dtype=tensor.dtype, slots=[])
            tables[tensor.dtype] = table
            sizes[tensor.dtype] = []
        slots[index] = (tensor.dtype, len(table.slots))
        table.slots.append(index)
        sizes[tensor.dtype].append(tensor.numel())
    for dtype, table in tables.items():
        table.build(sizes[dtype], device=device)
    return tables, slots


def write_rows(table: Table, rows: list[tuple[int, int, int]]) -> None:
    """Publish rows to the device: one pinned copy of a few kilobytes."""
    host = table.host
    for column in range(3):
        host[:, column] = torch.tensor([row[column] for row in rows], dtype=torch.int64)
    table.table.copy_(host, non_blocking=True)


def clip_step(
    table: Table,
    ref: torch.Tensor,
    seeded: torch.Tensor,
    scaled: torch.Tensor,
    worst: torch.Tensor,
    multiple: float,
    alpha: float,
    clip_count: torch.Tensor,
    clip_min_bits: torch.Tensor,
) -> None:
    """Run the cap over one dtype's rows: block maxima, the scalar algebra, the scale."""
    from .paramtail_triton import factor_kernel, max_finite, peak_kernel, scale_kernel

    assert table.block_max is not None and table.factors is not None
    blocks = len(table.param_of_block)
    peak_kernel[(blocks,)](
        table.table,
        table.starts,
        table.param_of_block,
        table.block_max,
        BLOCK=BLOCK,
        CODE=table.code,
        num_warps=8,
    )
    factor_kernel[(len(table.slots),)](
        table.table,
        table.starts,
        table.block_start,
        table.block_max,
        ref,
        seeded,
        table.factors,
        scaled,
        worst,
        multiple,
        alpha,
        clip_count,
        clip_min_bits,
        BLOCK=BLOCK,
        CODE=table.code,
    )
    scale_kernel[(blocks,)](
        table.table,
        table.starts,
        table.param_of_block,
        table.factors,
        max_finite(table.code),
        BLOCK=BLOCK,
        CODE=table.code,
        num_warps=8,
    )


def average_step(table: Table, *, first: bool, decay: float, alpha: float) -> None:
    """Run the average kernel over one dtype's rows, one program per block."""
    from .paramtail_triton import average_kernel

    average_kernel[(len(table.param_of_block),)](
        table.table,
        table.starts,
        table.param_of_block,
        int(first),
        decay,
        alpha,
        BLOCK=BLOCK,
        CODE=table.code,
        num_warps=8,
    )

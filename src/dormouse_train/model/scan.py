"""Reading a window in slices, one per pass, with the recurrent carry moved forward.

Every other loop form re-reads the same slice, so a second pass has nothing new to add
(one pass beats twelve on heldout BPB). A scan gives each pass new tokens: memory is
O(1) in document length while the cost stays one pass per token. The scan decides only
which tokens and which state a pass sees; the block traversal is `loops.pass_stream`,
the same function the loop path runs, so the two cannot drift in block map, counter
report or checkpointing.
"""

from __future__ import annotations

from typing import Any

import torch
from dormouse_core.counters import Counters

from dormouse_train.model.loops import pass_stream

__all__ = ["scan"]


def scan(
    model: Any,
    h: torch.Tensor,
    counters: Counters | None,
    on_pass: Any = None,
) -> torch.Tensor:
    """Read the window once, in `loop_passes` slices, carrying the state forward.

    Every other loop form re-reads the same slice, so the second pass has nothing new to add
    and the measurement says so: one pass beats twelve on BPB. A scan gives each pass new
    tokens and lets the recurrent carry move information between them, so the cost stays one
    pass per token while the memory of the document is O(1) in its length.
    """
    passes = int(model.loop_passes)
    length = h.shape[1]
    if passes < 1 or length < passes:
        return h
    width = length // passes
    #: The halo must keep every slice a multiple of the KDA chunk, or the kernel refuses it.
    chunk = max(int(model.config.kda_chunk), 1)
    want = min(int(getattr(model.config, "loop_scan_halo", 0)), width // 2)
    #: The halo must keep each slice a multiple of the chunk, so it is rounded to the nearest
    #: chunk value rather than down: a requested 32 with chunk 64 became 0 and the mechanism
    #: silently disappeared.
    halo = max(round(want / chunk), 1) * chunk if want > 0 else 0
    halo = min(halo, max(width // chunk, 1) * chunk)
    body = width * passes
    pieces = h[:, :body].reshape(h.shape[0], passes, width, h.shape[-1])
    carries: list[torch.Tensor | None] | None = [None] * (model.loop_end - model.loop_start)
    out: list[torch.Tensor] = []
    for index in range(passes):
        if halo:
            #: A slice with a halo on each side: the full-attention layer inside it can see
            #: across the boundary, and the middle is what goes forward.
            low = max(index * width - halo, 0)
            high = min((index + 1) * width + halo, length)
            stream = h[:, low:high]
        else:
            stream = pieces[:, index]
        stream, carries = pass_stream(
            model,
            stream,
            counters,
            index,
            carries=carries,
            checkpoint_blocks=bool(getattr(model, "grad_checkpoint", False)),
        )
        if halo:
            offset = index * width - low
            stream = stream[:, offset : offset + width]
        out.append(stream)
        span = (index * width, (index + 1) * width)
        if on_pass is not None:
            on_pass(index, stream, span)
        if counters is not None:
            counters.count("loop_scan")
            #: The scan replaces `run_loop`, so it owes the same report: a run that enables
            #: the loop counter and then counts nothing aborts with MissingReport.
            counters.count("loop_fwd")
    merged = torch.stack(out, dim=1).reshape(h.shape[0], body, h.shape[-1])
    if body < length:
        merged = torch.cat([merged, h[:, body:]], dim=1)
    out_tensor: torch.Tensor = merged
    return out_tensor

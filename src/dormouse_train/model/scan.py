"""Reading a window in slices, one per pass, with the recurrent carry moved forward.

Every other loop form re-reads the same slice, so the second pass has nothing new to add and
the measurement says so: one pass beats twelve on heldout BPB. A scan gives each pass new
tokens, so the memory of the document is O(1) in its length while the cost stays one pass per
token.

The scan decides only *which tokens and which state* a pass sees. The block traversal is
`loops.pass_stream`, the same function the loop path runs, so the two cannot drift apart in
the block map, the counter report or the checkpointing. The pass's supervision is recorded as
a span rather than a whole-window state, and `LossMixin` slices the target with it.
"""

from __future__ import annotations

from typing import Any

import torch
from dormouse_core.counters import Counters

from .loops import pass_stream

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
    carries: list[torch.Tensor | None] | None = [None] * (
        model.loop_end - model.loop_start
    )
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
        #: An attached key store is part of the pass, not a second mechanism: it sees
        #: exactly the slice the blocks produced, and only the last slice's last token
        #: is changed by the read.
        store = getattr(model, "key_store", None)
        if store is not None:
            stream = store.observe(
                stream, first=index == 0, final=index == passes - 1, counters=counters
            )
        out.append(stream)
        span = (index * width, (index + 1) * width)
        states = getattr(model, "pass_states", None)
        keep_state = torch.is_grad_enabled() and isinstance(states, list)
        keep_state = keep_state and bool(
            model.config.loop_loss_weight or model.config.loop_self_distill
        )
        if keep_state:
            assert isinstance(states, list)
            #: The scan is the pass, so its state is what per-pass supervision scores, and
            #: `span` is the only tokens that pass actually read. Without the span the loss
            #: scored the whole window against one slice and raised on the shape.
            states.append(stream)
            model.pass_spans.append(span)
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

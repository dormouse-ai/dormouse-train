"""A compressed key/value store over every token in the window.

The tape addresses a fixed bank softly; this stores one cell per token and addresses it
by top-k. At 256k tokens the state is 2 MB against 943 KB of text, so capacity is not
the limit, averaging is: a full key set reads the token the query asks for.

Keys and values are quantised to `bits` per dimension before they are written, with a
straight-through estimator in training, so the read is trained through the encoding it
will ship with. The packed size is reported by `budget`; the training tensors are fp32
because autograd needs them, so the budget is arithmetic, not `tensor.nbytes`.

    store = KeyStore(768, bits=4)
    store.reset(1, torch.device("cpu"), tokens=hidden.shape[1])
    store.write(hidden); read = store.read(hidden[:, -1:])  # h [batch, tokens, 768]
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from dormouse_core.counters import Counters
from torch import nn

__all__ = ["KeyStore", "causal_ngram"]

#: Symmetric keys and values. A key is cosine-addressed and a value is decoded by the
#: pseudo-inverse of its projection, so both need a zero-centred code: the affine zero
#: point would become a direction the inverse cannot undo.
_ZERO_BITS = 16


def causal_ngram(e: torch.Tensor, window: int = 4) -> torch.Tensor:
    """The mean of the last `window` embeddings at every position.

    The left edge replicates the first embedding, so the key at position 0 is the
    unigram and never an average with zero padding that no later position can match.
    This is the address the retrieval experiment measured: the causal 4-gram.
    """
    pad = nn.functional.pad(e, (0, 0, window - 1, 0), mode="replicate")
    total = pad[:, 0 : e.shape[1]]
    for index in range(1, window):
        total = total + pad[:, index : index + e.shape[1]]
    return total / window


class KeyStore(nn.Module):
    """One layer's keys and values for every token, packed at `bits` per dimension."""

    #: Registered buffers, declared for the type checker: `register_buffer` gives mypy
    #: no static type, and a slice assignment then reads as a Module operand.
    cells_key: torch.Tensor
    cells_value: torch.Tensor
    key_scale: torch.Tensor
    value_scale: torch.Tensor
    written: torch.Tensor
    gate_stat: torch.Tensor
    gate_grad: torch.Tensor
    last_gate: torch.Tensor
    last_read: torch.Tensor

    def __init__(
        self,
        width: int,
        *,
        key_dim: int = 64,
        value_dim: int = 64,
        bits: int = 4,
        top_k: int = 8,
        query_margin: int = 8,
    ) -> None:
        """Build the four projections and the query gate."""
        super().__init__()
        if bits not in (2, 4, 8):
            raise ValueError(f"bits={bits}: the store is measured at 2, 4 or 8")
        if key_dim < 1 or value_dim < 1 or width < 1:
            raise ValueError("every store dimension must be positive")
        if top_k < 1:
            raise ValueError(f"top_k={top_k}: a read selects at least one cell")
        self.width = width
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.bits = bits
        self.top_k = top_k
        self.query_margin = query_margin
        #: An n-gram key is matched against its own quantised code, so the query must
        #: travel through the same quantiser; a learned hidden query leaves this off.
        self.quantize_query = False
        self.key_proj = nn.Linear(width, key_dim, bias=False)
        self.value_proj = nn.Linear(width, value_dim, bias=False)
        self.query_proj = nn.Linear(width, key_dim, bias=False)
        self.out_proj = nn.Linear(value_dim, width, bias=False)
        #: The gate starts half open. A gate that starts at 0.02 scales the read's
        #: gradient by 0.02 too, and the read can never become useful enough to open it.
        #: The natural-text mix is what teaches it to close where there is no question.
        self.gate = nn.Linear(width, 1, bias=True)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.temperature = nn.Parameter(torch.tensor(16.0))
        #: THE CELLS ARE BUFFERS, NOT A PYTHON LIST: a captured graph replays fixed
        #: addresses, and a list grown in the forward points Python at tensors the replay
        #: can never see. `prepare` sizes one cell per window token; a write is a slice.
        #: Persistent, because they are the store's contents and a checkpoint must keep them.
        self.register_buffer("cells_key", torch.zeros(0, 0, key_dim), persistent=True)
        self.register_buffer("cells_value", torch.zeros(0, 0, value_dim), persistent=True)
        #: The per-cell quantiser scale the write used, recorded beside the cell so a
        #: packed export does not have to recompute it from a tensor it no longer has.
        self.register_buffer("key_scale", torch.zeros(0, 0, 1), persistent=True)
        self.register_buffer("value_scale", torch.zeros(0, 0, 1), persistent=True)
        #: How many cells are written. A tensor so a replay carries the count, and
        #: persistent so a reload knows where `read` starts without the host list.
        self.register_buffer("written", torch.zeros((), dtype=torch.int64), persistent=True)
        #: The gate's running sum, squared sum and sample count, on the device. The
        #: eager code did `float(values.sum())` inside the forward, which is a hard
        #: capture failure; the trainer reads this once per step, after the replay.
        self.register_buffer("gate_stat", torch.zeros(3, dtype=torch.float32), persistent=False)
        #: Raw gradient norm of the gate weight, written in place for the same reason.
        self.register_buffer("gate_grad", torch.zeros((), dtype=torch.float32), persistent=False)
        self.last_gate_grad: torch.Tensor | None = None
        self.gate.weight.register_hook(self._record_gate_grad)  # type: ignore[no-untyped-call]
        #: The last read's scaled scores `[batch, queries, cells]`, kept for a
        #: retrieval auxiliary loss and for diagnostics; it is not state.
        self.last_scores: torch.Tensor | None = None
        #: The last read's gate and output, written in place at a fixed address. A
        #: store whose gate cannot be read is a store whose contribution cannot be
        #: reported, and a rebind here would leave a replay writing an orphan.
        self.register_buffer("last_gate", torch.zeros(0, 0, 1), persistent=False)
        self.register_buffer("last_read", torch.zeros(0, 0, width), persistent=False)
        #: The Python append position: a host int, because every slice index is a host
        #: value. A capture freezes it and a replay reuses the same slice, which is right
        #: for a fixed window. `_last_key`/`_last_value` are the same window with the
        #: straight-through gradient; the read uses those, and a graph pool keeps their
        #: addresses stable across replays.
        self._cursor = 0
        self._last_key: torch.Tensor | None = None
        self._last_value: torch.Tensor | None = None
        #: What one capture body reported. A replay runs the kernels but not the
        #: Python that calls `counters.count`; `GraphStep.step` reports these instead.
        self.replayed_reads = 0
        self.replayed_writes = 0
        #: Debug evidence that the captured region never asked for new storage.
        self.builds = 0

    # ---------------------------------------------------------------- diagnostics
    def _record_gate_grad(self, grad: torch.Tensor) -> torch.Tensor:
        """Write the gate's raw gradient norm into a fixed buffer, before clipping."""
        with torch.no_grad():
            self._ensure_stats(grad.device)
            self.gate_grad.copy_(grad.detach().float().norm())
        self.last_gate_grad = self.gate_grad
        return grad

    def _ensure_stats(self, device: torch.device) -> None:
        """Keep the step statistic in fp32: a bf16 cast buffer would round the sum."""
        if self.gate_stat.dtype != torch.float32 or self.gate_stat.device != device:
            if self._capturing():
                raise RuntimeError(
                    "keystore gate statistic was not prepared for this device; "
                    "call prepare_keystore before capture"
                )
            self.gate_stat = torch.zeros(3, dtype=torch.float32, device=device)
            self.builds += 1
        if self.gate_grad.dtype != torch.float32 or self.gate_grad.device != device:
            if self._capturing():
                raise RuntimeError(
                    "keystore gate gradient buffer was not prepared for this device; "
                    "call prepare_keystore before capture"
                )
            self.gate_grad = torch.zeros((), dtype=torch.float32, device=device)
            self.builds += 1

    def _record_gate(self, gate: torch.Tensor) -> None:
        """Accumulate the gate mean and spread across every read since the reset."""
        with torch.no_grad():
            self._ensure_stats(gate.device)
            values = gate.detach().float()
            self.gate_stat[0].add_(values.sum())
            self.gate_stat[1].add_((values * values).sum())
            self.gate_stat[2].add_(float(values.numel()))

    def reset_gate_stats(self) -> None:
        """Start a new gate measurement, one training step or one eval pass."""
        self._ensure_stats(self.gate_stat.device)
        self.gate_stat.zero_()

    def gate_stats(self) -> dict[str, float]:
        """The gate's mean, standard deviation and samples over the last interval.

        ONE DEVICE READ PER STEP. This is the eager tail the journal reads after the
        replay; the forward itself never synchronises.
        """
        total, total_sq, count = self.gate_stat.tolist()
        if count == 0:
            return {"mean": float("nan"), "std": float("nan"), "count": 0.0}
        mean = total / count
        var = max(total_sq / count - mean * mean, 0.0)
        return {"mean": mean, "std": var**0.5, "count": count}

    # ---------------------------------------------------------------- encoding
    @staticmethod
    def _symmetric(
        x: torch.Tensor, bits: int, scale_out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Per-token symmetric quantisation with a straight-through forward.

        Two bits means the three levels -1, 0, 1: the honest encoding, not four levels
        bought by a learned zero point that normalisation would then have to undo.
        The compute stays in `x`'s dtype, exactly as the eager path did; `scale_out`
        only records the scale the write used, and must not change the arithmetic.
        """
        if bits >= 16:
            if scale_out is not None:
                scale_out.fill_(1.0)
            return x
        qmax = float(2 ** (bits - 1) - 1)
        scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
        if scale_out is not None:
            scale_out.copy_(scale)
        code = (x / scale).round().clamp(-qmax, qmax)
        return x + (code * scale - x).detach()

    @staticmethod
    def _affine(x: torch.Tensor, bits: int) -> torch.Tensor:
        """Per-token uniform quantisation over `2**bits` levels, straight-through."""
        if bits >= 16:
            return x
        levels = float(2**bits - 1)
        low = x.detach().amin(dim=-1, keepdim=True)
        high = x.detach().amax(dim=-1, keepdim=True)
        scale = (high - low).clamp_min(1e-8) / levels
        code = ((x - low) / scale).round().clamp(0.0, levels)
        return x + (code * scale + low - x).detach()

    def key_codes(self, hidden: torch.Tensor) -> torch.Tensor:
        """Integer key codes `[batch, tokens, key_dim]` at this store's width."""
        x: torch.Tensor = self.key_proj(hidden)
        if self.bits >= 16:
            return x
        qmax = float(2 ** (self.bits - 1) - 1)
        scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
        codes: torch.Tensor = (x / scale).round().clamp(-qmax, qmax).to(torch.uint8)
        return codes + int(qmax)

    # ---------------------------------------------------------------- writing
    def _capturing(self) -> bool:
        """True while a CUDA graph is recording: a reallocation here is a capture failure."""
        return (
            torch.cuda.is_available()
            and torch.cuda.is_initialized()  # type: ignore[no-untyped-call]
            and torch.cuda.is_current_stream_capturing()
        )

    def _reserve(
        self,
        batch: int,
        tokens: int,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Size the cell buffers for `batch` rows of `tokens` cells, keeping contents.

        Never called inside a capture: a replay holds the address the capture recorded.
        """
        if batch < 1 or tokens < 1:
            return
        current = self.cells_key
        target = device if device is not None else current.device
        storage = dtype if dtype is not None else (current.dtype if current.numel() else None)
        if storage is None:
            storage = next(self.parameters()).dtype
        fits = (
            current.dim() == 3
            and current.shape[0] == batch
            and current.shape[1] >= tokens
            and current.device == target
            and (dtype is None or current.dtype == dtype)
        )
        if fits:
            return
        if self._capturing():
            raise RuntimeError(
                f"keystore holds batch={current.shape[0] if current.dim() == 3 else 0} "
                f"tokens={current.shape[1] if current.dim() == 3 else 0}, the capture asked "
                f"batch={batch} tokens={tokens}; call prepare_keystore before capture"
            )
        capacity = max(tokens, int(current.shape[1]) if current.dim() == 3 else 0)
        cells_key = torch.zeros(batch, capacity, self.key_dim, device=target, dtype=storage)
        cells_value = torch.zeros(batch, capacity, self.value_dim, device=target, dtype=storage)
        key_scale = torch.zeros(batch, capacity, 1, device=target, dtype=storage)
        value_scale = torch.zeros(batch, capacity, 1, device=target, dtype=storage)
        if current.numel() and current.dim() == 3:
            rows = min(batch, int(current.shape[0]))
            cols = min(capacity, int(current.shape[1]))
            cells_key[:rows, :cols].copy_(current[:rows, :cols])
            cells_value[:rows, :cols].copy_(self.cells_value[:rows, :cols])
            key_scale[:rows, :cols].copy_(self.key_scale[:rows, :cols])
            value_scale[:rows, :cols].copy_(self.value_scale[:rows, :cols])
        self.cells_key = cells_key
        self.cells_value = cells_value
        self.key_scale = key_scale
        self.value_scale = value_scale
        self.builds += 1

    def _reserve_diag(
        self, batch: int, queries: int, *, device: torch.device, dtype: torch.dtype
    ) -> None:
        """Size the two diagnostic outputs to a read's query count, once."""
        gate = self.last_gate
        out = self.last_read
        if (
            gate.dim() == 3
            and gate.shape[0] == batch
            and gate.shape[1] >= queries
            and gate.device == device
            and out.dim() == 3
            and out.shape[0] == batch
            and out.shape[1] >= queries
            and out.device == device
        ):
            return
        if self._capturing():
            raise RuntimeError(
                f"read diagnostics hold {gate.shape[1] if gate.dim() == 3 else 0} queries, "
                f"the capture asked for {queries}; call prepare_keystore first"
            )
        capacity = max(queries, int(gate.shape[1]) if gate.dim() == 3 else 0)
        self.last_gate = torch.zeros(batch, capacity, 1, device=device, dtype=dtype)
        self.last_read = torch.zeros(batch, capacity, self.width, device=device, dtype=dtype)
        self.builds += 1

    def prepare(
        self,
        batch: int,
        tokens: int,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Allocate every buffer one forward needs, before any capture starts.

        `tokens` is the window the forward writes and reads; `GraphStep` and the trainer
        call this so a replay only writes slices of state that already exists.
        """
        target = device if device is not None else self.cells_key.device
        storage = dtype if dtype is not None else next(self.parameters()).dtype
        self._reserve(batch, tokens, device=target, dtype=storage)
        self._reserve_diag(batch, tokens, device=target, dtype=storage)
        self._ensure_stats(target)

    def reset(
        self,
        batch: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
        tokens: int | None = None,
    ) -> None:
        """Drop the window's cells; the bank is per-document, not per-run.

        `tokens` is a size hint. Growth is refused during capture; an eager path may
        grow and keeps the cells written so far.
        """
        if tokens is not None:
            self._reserve(batch, tokens, device=device, dtype=None)
        self._cursor = 0
        self._last_key = None
        self._last_value = None
        self.written.zero_()

    @property
    def tokens(self) -> int:
        """How many cells the current window holds."""
        return self._cursor

    def write(self, hidden: torch.Tensor, counters: Counters | None = None) -> int:
        """Append one slice's keys and values, quantised, and return the cell count.

        With grad enabled the straight-through path keeps the encoder's gradient alive.
        """
        return self.write_pair(hidden, hidden, counters)

    def write_pair(
        self,
        keys_in: torch.Tensor,
        values_in: torch.Tensor,
        counters: Counters | None = None,
    ) -> int:
        """Append keys and values that need not come from the same tensor.

        A local n-gram key and a next-token value are different views of the stream.
        """
        if keys_in.dim() != 3 or keys_in.shape != values_in.shape:
            raise ValueError(
                f"write_pair expects equal [batch, tokens, width], got "
                f"{tuple(keys_in.shape)} and {tuple(values_in.shape)}"
            )
        n = int(keys_in.shape[1])
        self._reserve(
            int(keys_in.shape[0]),
            self._cursor + n,
            device=keys_in.device,
            dtype=None,
        )
        end = self._cursor + n
        if torch.is_grad_enabled():
            keys = self._symmetric(
                self.key_proj(keys_in), self.bits, self.key_scale[:, self._cursor : end]
            )
            values = self._symmetric(
                self.value_proj(values_in), self.bits, self.value_scale[:, self._cursor : end]
            )
        else:
            with torch.no_grad():
                keys = self._symmetric(
                    self.key_proj(keys_in), self.bits, self.key_scale[:, self._cursor : end]
                )
                values = self._symmetric(
                    self.value_proj(values_in), self.bits, self.value_scale[:, self._cursor : end]
                )
        self.cells_key[:, self._cursor : end].copy_(keys.detach())
        self.cells_value[:, self._cursor : end].copy_(values.detach())
        self._last_key = keys
        self._last_value = values
        self._cursor = end
        self.written.fill_(self._cursor)
        self.replayed_writes = n
        if counters is not None:
            counters.count("keystore_write", n)
        return self._cursor

    # ---------------------------------------------------------------- reading
    def _cells(self, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """The written cells as fixed-buffer slices; the transient keeps its gradient.

        The read uses the write's own dtype: casting to the residual stream's fp32 would
        run the read in a different precision than the eager path did.
        """
        count = self._cursor
        if count == 0:
            raise ValueError("read before any write: the window has no cells")
        #: One write covers the window on the pretrain path, and its tensor still
        #: carries the encoder's gradient. It is used as written: casting it to the
        #: stream's dtype would run the read in a different precision than the eager
        #: path did (the residual stream is fp32 while the quantiser ran under autocast).
        if self._last_key is not None and self._last_key.shape[1] == count:
            assert self._last_value is not None
            return self._last_key, self._last_value
        keys = self.cells_key[:, :count]
        values = self.cells_value[:, :count]
        if keys.dtype != dtype:
            keys = keys.to(dtype)
            values = values.to(dtype)
        return keys, values

    def _record_read(self, gate: torch.Tensor, out: torch.Tensor, queries: int) -> None:
        """Write the gate and the read's output into fixed diagnostic buffers."""
        self._reserve_diag(int(out.shape[0]), queries, device=out.device, dtype=out.dtype)
        self.last_gate[:, :queries].copy_(gate.detach())
        self.last_read[:, :queries].copy_(out.detach())

    def read(
        self,
        query: torch.Tensor,
        *,
        exclude_last: int = 0,
        counters: Counters | None = None,
    ) -> torch.Tensor:
        """Top-k read `[batch, 1, width]` for a query `[batch, 1, width]`.

        `exclude_last` masks the cells written last: those are the question's own tokens.
        """
        if query.dim() == 2:
            query = query.unsqueeze(1)
        keys, values = self._cells(query.dtype)
        q_in = self.query_proj(query)
        if self.quantize_query:
            q_in = self._symmetric(q_in, self.bits)
        q = nn.functional.normalize(q_in, dim=-1)
        kn = nn.functional.normalize(keys, dim=-1)
        scores = torch.einsum("bod,btd->bot", q, kn) * self.temperature
        if exclude_last:
            scores = scores.clone()
            scores[:, :, -min(exclude_last, scores.shape[-1]) :] = -torch.inf
        self.last_scores = scores
        cells = min(self.top_k, scores.shape[-1])
        top = scores.topk(cells, dim=-1)
        weights = torch.softmax(top.values, dim=-1)
        batch, queries, picked_cells = top.indices.shape
        index = top.indices.reshape(batch, queries * picked_cells, 1).expand(-1, -1, self.value_dim)
        picked: torch.Tensor = torch.gather(values, 1, index).reshape(
            batch, queries, picked_cells, self.value_dim
        )
        read = (weights.unsqueeze(-1) * picked).sum(dim=2)
        gate = torch.sigmoid(self.gate(query))
        self._record_gate(gate)
        out: torch.Tensor = gate * self.out_proj(read)
        self._record_read(gate, out, queries)
        self.replayed_reads = int(query.shape[1])
        if counters is not None:
            counters.count("keystore_read", int(query.shape[1]))
        return out

    def read_soft(
        self,
        query: torch.Tensor,
        *,
        exclude_last: int = 0,
        counters: Counters | None = None,
    ) -> torch.Tensor:
        """A soft read over every cell, for training only.

        Hard top-k removes every unselected cell from the graph, so a query that starts
        on the wrong cell can never learn to move; this keeps every cell in the graph.
        """
        if query.dim() == 2:
            query = query.unsqueeze(1)
        keys, values = self._cells(query.dtype)
        q_in = self.query_proj(query)
        if self.quantize_query:
            q_in = self._symmetric(q_in, self.bits)
        q = nn.functional.normalize(q_in, dim=-1)
        k = nn.functional.normalize(keys, dim=-1)
        scores = torch.einsum("bod,btd->bot", q, k) * self.temperature
        if exclude_last:
            scores = scores.clone()
            scores[:, :, -min(exclude_last, scores.shape[-1]) :] = -torch.inf
        self.last_scores = scores
        weights = torch.softmax(scores, dim=-1)
        read = torch.einsum("bot,btd->bod", weights, values)
        out: torch.Tensor = torch.sigmoid(self.gate(query)) * self.out_proj(read)
        self.replayed_reads = int(query.shape[1])
        if counters is not None:
            counters.count("keystore_read", int(query.shape[1]))
        return out

    def observe(
        self,
        hidden: torch.Tensor,
        *,
        first: bool = False,
        final: bool,
        counters: Counters | None = None,
    ) -> torch.Tensor:
        """The scan hook: write the slice, and on the last slice read at the end.

        Only the final position is changed. That is the query of a NIAH document; the
        other positions are the store's contents and must stay untouched.
        """
        if first:
            self.reset(hidden.shape[0], hidden.device, hidden.dtype, tokens=int(hidden.shape[1]))
        self.write(hidden, counters)
        if not final:
            return hidden
        read = self.read(hidden[:, -1:], exclude_last=self.query_margin, counters=counters)
        out = hidden.clone()
        out[:, -1:] = out[:, -1:] + read
        return out

    def read_all(self, hidden: torch.Tensor, counters: Counters | None = None) -> torch.Tensor:
        """Causal top-k read at every position, `[batch, tokens, width]`.

        Every position queries the cells written before it; this is O(tokens^2).
        """
        n = int(hidden.shape[1])
        keys, values = self._cells(hidden.dtype)
        if keys.shape[1] < n:
            raise ValueError(
                f"read_all has {keys.shape[1]} cells for {n} queries; write the prefix first"
            )
        q = nn.functional.normalize(self.query_proj(hidden), dim=-1)
        kn = nn.functional.normalize(keys[:, :n], dim=-1)
        scores = torch.einsum("bnd,bmd->bnm", q, kn) * self.temperature
        index = torch.arange(n, device=hidden.device)
        #: Key j is readable at query i only when j < i: the current token is not memory.
        #: A finite mask keeps softmax away from -inf: the forward was already zeroed
        #: at position 0 by nan_to_num, but softmax's backward is NaN times zero.
        readable = index[None, :] < index[:, None]
        scores = scores.masked_fill(~readable, -1e9)
        self.last_scores = scores
        kk = min(self.top_k, n)
        top = scores.topk(kk, dim=-1)
        weights = torch.softmax(top.values, dim=-1)
        #: Position 0 has no prior cell; the finite row above is uniform, so zero it.
        has_history = (index > 0).to(weights.dtype)[None, :, None]
        weights = weights * has_history
        batch, queries, picked_cells = top.indices.shape
        index = top.indices.reshape(batch, queries * picked_cells, 1).expand(-1, -1, self.value_dim)
        picked: torch.Tensor = torch.gather(values[:, :n], 1, index).reshape(
            batch, queries, picked_cells, self.value_dim
        )
        read = (weights.unsqueeze(-1) * picked).sum(dim=2)
        gate = torch.sigmoid(self.gate(hidden))
        self._record_gate(gate)
        out: torch.Tensor = gate * self.out_proj(read)
        self._record_read(gate, out, n)
        self.replayed_reads = n
        if counters is not None:
            counters.count("keystore_read", n)
        return out

    # ---------------------------------------------------------------- checkpoint
    def _load_from_state_dict(
        self,
        state_dict: Mapping[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        """Size the cells to the checkpoint's window before loading them.

        The saved cells carry the window and append count; a fresh model has none, so the
        buffers come from the saved shape. An old checkpoint with no store state loads:
        its missing cell keys are filtered.
        """
        saved = state_dict.get(prefix + "cells_key")
        store_names = ("cells_key", "cells_value", "key_scale", "value_scale", "written")
        if isinstance(saved, torch.Tensor) and saved.dim() == 3 and saved.numel():
            self._reserve(
                int(saved.shape[0]),
                int(saved.shape[1]),
                device=self.cells_key.device,
                dtype=saved.dtype,
            )
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        if isinstance(saved, torch.Tensor):
            #: Host-side and outside any capture: a checkpoint load may synchronise.
            self._cursor = int(self.written)
        else:
            for name in store_names:
                full = prefix + name
                if full in missing_keys:
                    missing_keys.remove(full)

    # ---------------------------------------------------------------- accounting
    def budget(self, tokens: int) -> dict[str, float]:
        """Packed bytes and the per-token flops of one read over `tokens` cells.

        Key bytes: `key_dim * bits` plus one fp16 scale per cell; values the same.
        """
        key_bits = self.key_dim * self.bits + _ZERO_BITS
        value_bits = self.value_dim * self.bits + _ZERO_BITS
        key_bytes = tokens * key_bits / 8.0
        value_bytes = tokens * value_bits / 8.0
        flops = 2.0 * tokens * self.key_dim
        flops += tokens  # top-k comparison
        flops += 2.0 * self.top_k * self.value_dim
        return {
            "tokens": float(tokens),
            "key_mb": key_bytes / 1e6,
            "value_mb": value_bytes / 1e6,
            "total_mb": (key_bytes + value_bytes) / 1e6,
            "read_gflop": flops / 1e9,
            "read_mflop_per_token": flops / 1e6 / max(tokens, 1),
        }

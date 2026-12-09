"""A compressed key/value store over every token in the window.

The tape holds a fixed bank of cells and addresses it softly; this holds one cell per
token and addresses it by top-k. The difference is the point: at 256k tokens the state
is 2 MB against 943 KB of text, so capacity is not the limit, averaging is. A store
that keeps every key can read the one token the query asks for instead of a weighted
average of the window.

Keys and values are quantised to `bits` per dimension before they are written, with a
straight-through estimator in training, so the read is trained through the encoding it
will ship with rather than bolted onto fp32. The packed size is reported by `budget`;
the training tensors are fp32 because autograd needs them, and that is why the budget
is arithmetic, not `tensor.nbytes`.

    store = KeyStore(768, bits=4)
    store.reset(batch=1, device=torch.device("cpu"))
    store.write(hidden)                       # h [batch, tokens, 768]
    read = store.read(hidden[:, -1:])         # [batch, 1, 768]
"""

from __future__ import annotations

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
    return sum(pad[:, i : i + e.shape[1]] for i in range(window)) / window


class KeyStore(nn.Module):
    """One layer's keys and values for every token, packed at `bits` per dimension."""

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
        self._keys: list[torch.Tensor] = []
        self._values: list[torch.Tensor] = []
        self._tokens = 0
        #: The last read's scaled scores `[batch, queries, cells]`, kept for a
        #: retrieval auxiliary loss and for diagnostics; it is not state.
        self.last_scores: torch.Tensor | None = None
        #: The last read's gate `[batch, queries, 1]`, detached. A store whose gate
        #: cannot be read is a store whose contribution cannot be reported.
        self.last_gate: torch.Tensor | None = None
        #: Raw gradient norm of the gate weight, captured before any clipping.
        self.last_gate_grad: torch.Tensor | None = None
        self.gate.weight.register_hook(self._record_gate_grad)
        self._gate_sum = 0.0
        self._gate_sumsq = 0.0
        self._gate_count = 0

    # ---------------------------------------------------------------- diagnostics
    def _record_gate_grad(self, grad: torch.Tensor) -> torch.Tensor:
        """Keep the gate's raw gradient norm, before clip_grad_norm_ scales it."""
        self.last_gate_grad = grad.detach().norm()
        return grad

    def _record_gate(self, gate: torch.Tensor) -> None:
        """Accumulate the gate mean and spread across every read since the reset."""
        with torch.no_grad():
            values = gate.detach().to(torch.float32)
            self._gate_sum += float(values.sum())
            self._gate_sumsq += float((values * values).sum())
            self._gate_count += values.numel()

    def reset_gate_stats(self) -> None:
        """Start a new gate measurement, one training step or one eval pass."""
        self._gate_sum = 0.0
        self._gate_sumsq = 0.0
        self._gate_count = 0

    def gate_stats(self) -> dict[str, float]:
        """The gate's mean, standard deviation and samples over the last interval."""
        if self._gate_count == 0:
            return {"mean": float("nan"), "std": float("nan"), "count": 0.0}
        mean = self._gate_sum / self._gate_count
        var = max(self._gate_sumsq / self._gate_count - mean * mean, 0.0)
        return {"mean": mean, "std": var**0.5, "count": float(self._gate_count)}

    # ---------------------------------------------------------------- encoding
    @staticmethod
    def _symmetric(x: torch.Tensor, bits: int) -> torch.Tensor:
        """Per-token symmetric quantisation with a straight-through forward.

        Two bits means the three levels -1, 0, 1: the honest encoding, not four levels
        bought by a learned zero point that normalisation would then have to undo.
        """
        if bits >= 16:
            return x
        qmax = float(2 ** (bits - 1) - 1)
        scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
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
    def reset(self, batch: int, device: torch.device, dtype: torch.dtype = torch.float32) -> None:
        """Drop the window's cells; the bank is per-document, not per-run."""
        del batch, device, dtype
        self._keys = []
        self._values = []
        self._tokens = 0

    @property
    def tokens(self) -> int:
        """How many cells the current window holds."""
        return self._tokens

    def write(self, hidden: torch.Tensor, counters: Counters | None = None) -> int:
        """Append one slice's keys and values, quantised, and return the cell count.

        Under `torch.no_grad` the cell is a plain buffer. With grad enabled the
        quantiser's straight-through path keeps the encoder's gradient alive, because a
        store whose keys are a frozen random projection is not trained into the model.
        """
        return self.write_pair(hidden, hidden, counters)

    def write_pair(
        self,
        keys_in: torch.Tensor,
        values_in: torch.Tensor,
        counters: Counters | None = None,
    ) -> int:
        """Append keys and values that need not come from the same tensor.

        A local n-gram key and a next-token value are different views of the stream; a
        store that forced both through one input could not express that.
        """
        if keys_in.dim() != 3 or keys_in.shape != values_in.shape:
            raise ValueError(
                f"write_pair expects equal [batch, tokens, width], got "
                f"{tuple(keys_in.shape)} and {tuple(values_in.shape)}"
            )
        if torch.is_grad_enabled():
            keys = self._symmetric(self.key_proj(keys_in), self.bits)
            values = self._symmetric(self.value_proj(values_in), self.bits)
        else:
            with torch.no_grad():
                keys = self._symmetric(self.key_proj(keys_in), self.bits)
                values = self._symmetric(self.value_proj(values_in), self.bits)
        self._keys.append(keys)
        self._values.append(values)
        self._tokens += int(keys_in.shape[1])
        if counters is not None:
            counters.count("keystore_write", int(keys_in.shape[1]))
        return self._tokens

    # ---------------------------------------------------------------- reading
    def read(
        self,
        query: torch.Tensor,
        *,
        exclude_last: int = 0,
        counters: Counters | None = None,
    ) -> torch.Tensor:
        """Top-k read `[batch, 1, width]` for a query `[batch, 1, width]`.

        `exclude_last` masks the cells written last: those are the question's own
        tokens, and a key that is the query is a self-match, not retrieval.
        """
        if not self._keys:
            raise ValueError("read before any write: the window has no cells")
        if query.dim() == 2:
            query = query.unsqueeze(1)
        keys = torch.cat(self._keys, dim=1)
        values = torch.cat(self._values, dim=1)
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
        index = top.indices.reshape(batch, queries * picked_cells, 1).expand(
            -1, -1, self.value_dim
        )
        picked: torch.Tensor = torch.gather(values, 1, index).reshape(
            batch, queries, picked_cells, self.value_dim
        )
        read = (weights.unsqueeze(-1) * picked).sum(dim=2)
        gate = torch.sigmoid(self.gate(query))
        self.last_gate = gate.detach()
        self._record_gate(gate)
        out: torch.Tensor = gate * self.out_proj(read)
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
        on the wrong cell can never learn to move: the correct cell's score receives no
        gradient. Attention is trained soft and read sparsely; this is that split.
        """
        if not self._keys:
            raise ValueError("read_soft before any write: the window has no cells")
        if query.dim() == 2:
            query = query.unsqueeze(1)
        keys = torch.cat(self._keys, dim=1)
        values = torch.cat(self._values, dim=1)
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
            self.reset(hidden.shape[0], hidden.device, hidden.dtype)
        self.write(hidden, counters)
        if not final:
            return hidden
        read = self.read(hidden[:, -1:], exclude_last=self.query_margin, counters=counters)
        out = hidden.clone()
        out[:, -1:] = out[:, -1:] + read
        return out

    def read_all(self, hidden: torch.Tensor, counters: Counters | None = None) -> torch.Tensor:
        """Causal top-k read at every position, `[batch, tokens, width]`.

        This is the language-model use: every position may query the cells written
        before it. It is O(tokens^2) in scores, so it is a 2k measurement, not a 256k
        forward; the decode path reads one query at a time with `read`.
        """
        if not self._keys:
            raise ValueError("read_all before any write: the window has no cells")
        keys = torch.cat(self._keys, dim=1)
        values = torch.cat(self._values, dim=1)
        n = int(hidden.shape[1])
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
        index = top.indices.reshape(batch, queries * picked_cells, 1).expand(
            -1, -1, self.value_dim
        )
        picked: torch.Tensor = torch.gather(values[:, :n], 1, index).reshape(
            batch, queries, picked_cells, self.value_dim
        )
        read = (weights.unsqueeze(-1) * picked).sum(dim=2)
        gate = torch.sigmoid(self.gate(hidden))
        self.last_gate = gate.detach()
        self._record_gate(gate)
        out: torch.Tensor = gate * self.out_proj(read)
        if counters is not None:
            counters.count("keystore_read", n)
        return out

    # ---------------------------------------------------------------- accounting
    def budget(self, tokens: int) -> dict[str, float]:
        """Packed bytes and the per-token flops of one read over `tokens` cells.

        Key bytes: `key_dim * bits` plus one fp16 scale per cell. Value bytes: the
        same. Flops count the score (one MAC per key per dimension), the top-k scan,
        and the gathered value sum.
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

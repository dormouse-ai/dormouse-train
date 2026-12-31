"""A tape: the one thing a fixed-size state cannot be.

A stack of 18 layers is a finite automaton: the set of its states is bounded, so no amount
of looping lets it copy a string longer than its own state. A tape changes the class of the
machine, which is why this is the honest route to "unbounded computation" rather than more
passes over the same tensor.

The tape is differentiable. A head reads with a soft distribution over cells, writes with
erase/add vectors, and moves by a shift, all borrowed from the Neural Turing Machine
(Graves et al., 2014). Only the addressing scheme is ours: content addressing with a
cosine key, plus a hard one-hot option for inference, because a soft read of 512 cells
costs a matmul per step and a hard read costs a gather.

    python -m dormouse_train.model.tape     # runs the copy-task smoke test on CPU
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch
from dormouse_core.errors import LoudError
from torch import nn

__all__ = ["Tape", "TapeState"]


@dataclass
class TapeState:
    """What a tape holds between steps: cells and the head's position weights."""

    cells: torch.Tensor
    head: torch.Tensor


class Tape(nn.Module):
    """Read, write and move on a fixed bank of cells; the state travels with the caller."""

    def __init__(
        self, cells: int, width: int, *, hard: bool = False, address_mode: str = "shift"
    ) -> None:
        """Allocate the learnable shift and key projections; cells start empty.

        `address_mode="content"` switches `move()` to pure content addressing
        (the shift and mix heads go unused) and enables `write_sequential` /
        `read_all` as the shared-bank path used by `loops.apply_tape`. It adds
        no parameters: the content path reuses `key` and `add`, so `shift` and
        `content` models with the same `cells` share one state-dict shape and a
        checkpoint warm-starts between them.
        """
        if address_mode not in ("shift", "content"):
            raise ValueError(
                f"address_mode={address_mode!r} is not one of shift, content: a typo "
                "here would silently train the other addressing scheme"
            )
        super().__init__()
        self.cells = cells
        self.width = width
        self.hard = hard
        self.address_mode = address_mode
        self.shift = nn.Linear(width, 3, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.erase = nn.Linear(width, width, bias=False)
        self.add = nn.Linear(width, width, bias=False)
        self.mix = nn.Linear(width, 1, bias=False)
        self.eps = 1e-6

    def init(self, batch: int, device: torch.device, dtype: torch.dtype) -> TapeState:
        """An empty tape with the head on the first cell."""
        cells = torch.zeros(batch, self.cells, self.width, device=device, dtype=dtype)
        head = torch.zeros(batch, self.cells, device=device, dtype=dtype)
        head[:, 0] = 1.0
        return TapeState(cells=cells, head=head)

    def content_address(self, state: TapeState, query: torch.Tensor) -> torch.Tensor:
        """Soft address by cosine similarity between a key and every cell."""
        keys = torch.nn.functional.normalize(self.key(query), dim=-1)
        cells = torch.nn.functional.normalize(state.cells, dim=-1)
        scores = torch.einsum("bd,bcd->bc", keys, cells) * 8.0
        weights = torch.softmax(scores, dim=-1)
        if self.hard:
            index = weights.argmax(dim=-1, keepdim=True)
            weights = torch.zeros_like(weights).scatter_(-1, index, 1.0)
        return weights

    def read(self, state: TapeState, weights: torch.Tensor) -> torch.Tensor:
        """Weighted sum of the cells at the head."""
        return torch.einsum("bc,bcd->bd", weights, state.cells)

    def visible(
        self,
        h: torch.Tensor,
        read: torch.Tensor,
        *,
        mode: str,
        alpha: torch.Tensor | float = 1.0,
    ) -> torch.Tensor:
        """Scale a read to the state's own magnitude so it can move the state.

        The measured failure is scale: a read of norm 700 added to a state of norm 2e6 is
        0.03% of it, so zeroing the read changes nothing. `unit` gives every row a read
        with that row's state norm; `learned` does the same through a per-pass scalar;
        `clip` matches the tensor RMS and then caps each row at its own state norm, so the
        tape cannot dominate. Norms are fp32 because the quotient loses its direction in
        bf16 at these magnitudes.
        """
        if mode == "add":
            return read
        state = h.float()
        value = read.float()
        #: torch's shipped stubs leave `Tensor.norm` untyped; the casts restore the type.
        state_norm = cast(torch.Tensor, state.norm(dim=-1, keepdim=True)).clamp_min(self.eps)
        if mode == "clip":
            state_rms = state.pow(2).mean().sqrt().clamp_min(self.eps)
            value_rms = value.pow(2).mean().sqrt().clamp_min(self.eps)
            scaled = value * (state_rms / value_rms)
            cap = state_norm / cast(torch.Tensor, scaled.norm(dim=-1, keepdim=True)).clamp_min(
                self.eps
            )
            return (scaled * cap.clamp(max=1.0)).to(read.dtype)
        value_norm = cast(torch.Tensor, value.norm(dim=-1, keepdim=True)).clamp_min(self.eps)
        scale = state_norm / value_norm * alpha
        return (value * scale).to(read.dtype)

    def write(self, state: TapeState, weights: torch.Tensor, value: torch.Tensor) -> TapeState:
        """Erase then add, so a write can clear a cell as well as fill it."""
        erase = torch.sigmoid(self.erase(value))
        add = torch.tanh(self.add(value))
        cells = state.cells * (1.0 - weights.unsqueeze(-1) * erase.unsqueeze(1))
        cells = cells + weights.unsqueeze(-1) * add.unsqueeze(1)
        return TapeState(cells=cells, head=weights)

    def write_sequential(self, h: torch.Tensor) -> torch.Tensor:
        """One shared bank per row: position s writes cell s with erase/add.

        `h` is `[batch, seq, width]` (the content path in `loops.apply_tape`);
        returns cells `[batch, cells, width]`. The bank starts at zero, so the
        erase term in `write()` is 0 and each occupied cell is exactly
        `tanh(add(h))` at its position. `seq` must not exceed `cells`: positions
        past the last cell would clamp into it, and a query at that cell would
        then read writes from future positions, so the mismatch refuses.
        """
        batch, seq, _width = h.shape
        # ponytail: seq > cells refuses; upgrade = a rolling/multi-bank tape.
        if seq > self.cells:
            raise LoudError(
                f"tape_cells={self.cells} < seq_len={seq}: positions past the last "
                "cell would clamp into it and be readable by earlier queries; "
                "raise tape_cells to at least seq_len",
                "set model.tape_cells >= model.seq_len for tape_address_mode='content'",
            )
        add = torch.tanh(self.add(h))
        weights = torch.zeros(batch, seq, self.cells, device=h.device, dtype=h.dtype)
        pos = torch.arange(seq, device=h.device).clamp(max=self.cells - 1)
        weights.scatter_(2, pos[None, :, None].expand(batch, seq, 1), 1.0)
        return torch.einsum("bsc,bsd->bcd", weights, add)

    def read_all(
        self, cells: torch.Tensor, h: torch.Tensor, *, temperature: float = 16.0
    ) -> torch.Tensor:
        """Causal content read: every query position softmaxes over written cells.

        `cells` is `[batch, cells, width]` from `write_sequential` and `h` is
        `[batch, seq, width]`. The query is `key(h)`; the keys are the cells
        themselves, cosine-scored at `temperature`. A cell is readable only by
        a query at its own position or later, and cells past the sequence are
        masked, so no future token can shape an earlier read.
        """
        _batch, seq, _width = h.shape
        q = torch.nn.functional.normalize(self.key(h), dim=-1)
        k = torch.nn.functional.normalize(cells.float(), dim=-1)
        scores = torch.einsum("bsd,bcd->bsc", q.float(), k) * temperature
        cell_pos = torch.arange(cells.shape[1], device=h.device)[None, None, :]
        query_pos = torch.arange(seq, device=h.device)[None, :, None]
        readable = (cell_pos <= query_pos) & (cell_pos < seq)
        scores = scores.masked_fill(~readable, -1e9)
        weights = torch.softmax(scores, dim=-1)
        return torch.einsum("bsc,bcd->bsd", weights.to(cells.dtype), cells)

    def move(self, state: TapeState, query: torch.Tensor) -> torch.Tensor:
        """Shift the head left, right or stay, then fall back to content addressing.

        In `content` mode this is pure content addressing (the proto's
        `ContentTape.move`): the shift and mix heads are not used. The shared
        path in `loops.apply_tape` reads through `read_all` instead and does
        not call this.
        """
        if self.address_mode == "content":
            return self.content_address(state, query)
        logits = self.shift(query)
        choice = torch.softmax(logits, dim=-1)
        left = torch.roll(state.head, shifts=1, dims=-1)
        right = torch.roll(state.head, shifts=-1, dims=-1)
        shifted = choice[:, 0:1] * left + choice[:, 1:2] * state.head + choice[:, 2:3] * right
        addressed = self.content_address(state, query)
        #: A learned scalar decides between moving and looking: locomotion and recall are
        #: different operations and the controller has to choose between them.
        gate = torch.sigmoid(self.mix(query)).view(-1, 1)
        return gate * shifted + (1.0 - gate) * addressed


def _copy_task(
    batch: int, length: int, width: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """A random token per step in, the same tokens out after a delay."""
    symbols = torch.randint(0, 4, (batch, length), device=device)
    onehot = torch.nn.functional.one_hot(symbols, 4).to(torch.float32)
    pad = torch.zeros(batch, length, width - 4, device=device)
    tokens = torch.cat([onehot, pad], dim=-1)
    return tokens, symbols


def _smoke(device: torch.device) -> None:
    """Write `length` symbols then read them back; loss must fall well below chance."""
    torch.manual_seed(0)
    width, cells, length = 16, 32, 8
    tape = Tape(cells, width).to(device)
    read = nn.Linear(width, 4).to(device)
    controller = nn.GRULinear(width, width).to(device) if hasattr(nn, "GRULinear") else None
    embed = nn.Linear(width, width).to(device)
    params = list(tape.parameters()) + list(read.parameters()) + list(embed.parameters())
    opt = torch.optim.Adam(params, lr=3e-3)
    for step in range(2500):
        tokens, symbols = _copy_task(16, length, width, device)
        state = tape.init(tokens.shape[0], device, tokens.dtype)
        loss = torch.zeros((), device=device)
        for index in range(length):
            hidden = embed(tokens[:, index])
            weights = tape.move(state, hidden)
            state = tape.write(state, weights, hidden)
        for index in range(length):
            hidden = embed(torch.zeros(tokens.shape[0], width, device=device))
            weights = tape.move(state, hidden)
            value = tape.read(state, weights)
            logits = read(value)
            loss = loss + torch.nn.functional.cross_entropy(logits, symbols[:, index])
        opt.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
        if step % 250 == 0:
            print(f"step {step:3d} loss {float(loss) / length:.4f}")
    per_token = float(loss) / length
    chance = float(torch.log(torch.tensor(4.0)))
    print(f"final {per_token:.4f} nats/token vs chance {chance:.4f}")
    if controller is not None:  # pragma: no cover - never true in torch
        pass
    assert per_token < chance, "the tape did not learn to copy; report it, do not tune it"


if __name__ == "__main__":
    _smoke(torch.device("cpu"))

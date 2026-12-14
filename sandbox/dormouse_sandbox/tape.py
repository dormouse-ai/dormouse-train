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

    python -m dormouse_sandbox.tape     # runs the copy-task smoke test on CPU
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import torch
from dormouse_core.counters import Counters
from torch import nn
from torch.utils.checkpoint import checkpoint

__all__ = ["Tape", "TapeState"]


@dataclass
class TapeState:
    """What a tape holds between steps: cells and the head's position weights."""

    cells: torch.Tensor
    head: torch.Tensor


class Tape(nn.Module):
    """Read, write and move on a fixed bank of cells; the state travels with the caller."""

    def __init__(self, cells: int, width: int, *, hard: bool = False) -> None:
        """Allocate the learnable shift and key projections; cells start empty."""
        super().__init__()
        self.cells = cells
        self.width = width
        self.hard = hard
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

    def move(self, state: TapeState, query: torch.Tensor) -> torch.Tensor:
        """Shift the head left, right or stay, then fall back to content addressing."""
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


def apply_tape(
    model: Any, h: torch.Tensor, counters: Counters | None, pass_index: int = 0
) -> torch.Tensor:
    """One tape step between loop passes, addressed per position.

    A token keeps its own cell across passes, so intermediate results live outside the
    `d_model` numbers of the state itself. `model` is the engine stack; only the tape
    attributes are read, so a sandbox harness can hand in any object with them.
    """
    if model.tape is None:
        return h
    shape = h.shape
    flat = h.reshape(-1, shape[-1])
    state = model.tape_state
    if state is None:
        state = model.tape.init(flat.shape[0], h.device, h.dtype)

    def _step(
        cells: torch.Tensor, head: torch.Tensor, value: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One move/write/read on the cell bank; the state is an explicit input.

        Keeping it explicit is what lets the step be checkpointed: a recompute during
        backward gets the same incoming cells instead of the module's final state.
        """
        current = TapeState(cells=cells, head=head)
        weights = model.tape.move(current, value)
        written = model.tape.write(current, weights, value)
        read = model.tape.read(written, weights)
        alpha = 1.0
        if model.tape_alpha is not None:
            alpha = model.tape_alpha[pass_index].to(h.dtype)
        read = model.tape.visible(value, read, mode=model.tape_read_mode, alpha=alpha)
        return value + read, written.cells, written.head

    if model.grad_checkpoint and torch.is_grad_enabled():
        #: The tape saves four cells-sized intermediates per pass; retaining them for
        #: seven passes is what takes a 16 GiB card out. Recompute is exact.
        flat, cells, head = checkpoint(_step, state.cells, state.head, flat, use_reentrant=False)
    else:
        flat, cells, head = _step(state.cells, state.head, flat)
    model.tape_state = TapeState(cells=cells, head=head)
    if counters is not None:
        counters.count("tape_write")
        counters.count("tape_read")
    out: torch.Tensor = flat.reshape(shape)
    return out

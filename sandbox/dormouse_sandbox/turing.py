"""A one-layer Turing machine: the controller is a finite automaton, the tape is the depth.

The argument this tests: a transformer gets sequential computation from depth, so 18 layers
buy about 18 steps per token. A machine with a tape gets its steps from *time*, not from
layers, so one layer can in principle run an arbitrarily long algorithm.

The controller here is a single GRU cell with a read head and a write head over a bank of
cells. It is deliberately small: if a one-layer machine solves length generalization that
the 106M transformer fails, the result is about the architecture, not the parameter count.

    python -m dormouse_sandbox.turing --train 8 --test 8 16 32 --steps 3000
"""

from __future__ import annotations

import argparse

import torch
from torch import nn

from dormouse_sandbox.tape import Tape

__all__ = ["TuringMachine", "make_copy_batch"]

#: Tokens: symbols 0..V-1, then the separator and the end marker.
VOCAB = 8
SEP = VOCAB
END = VOCAB + 1


class TuringMachine(nn.Module):
    """One recurrent cell, one read head, one write head, one tape."""

    def __init__(self, width: int = 64, cells: int = 256) -> None:
        """Build the controller and the tape; every parameter is in the controller."""
        super().__init__()
        self.width = width
        self.embed = nn.Embedding(VOCAB + 2, width)
        self.controller = nn.GRUCell(width * 2, width)
        self.tape = Tape(cells, width)
        self.out = nn.Linear(width, VOCAB + 1)

    def run(self, tokens: torch.Tensor, max_steps: int) -> torch.Tensor:
        """Read `tokens`, then emit one symbol per step while the tape supplies memory."""
        batch = tokens.shape[0]
        device, dtype = tokens.device, self.embed.weight.dtype
        state = self.tape.init(batch, device, dtype)
        hidden = torch.zeros(batch, self.width, device=device, dtype=dtype)
        for index in range(tokens.shape[1]):
            value = self.embed(tokens[:, index])
            weights = self.tape.move(state, value)
            read = self.tape.read(state, weights)
            hidden = self.controller(torch.cat([value, read], dim=-1), hidden)
            state = self.tape.write(state, weights, hidden)
        emitted = []
        stop = self.embed(torch.full((batch,), SEP, device=device))
        value = stop
        for _ in range(max_steps):
            weights = self.tape.move(state, value)
            read = self.tape.read(state, weights)
            hidden = self.controller(torch.cat([value, read], dim=-1), hidden)
            state = self.tape.write(state, weights, hidden)
            logits = self.out(hidden)
            emitted.append(logits)
            value = self.embed(logits.argmax(dim=-1).detach())
        return torch.stack(emitted, dim=1)


def make_copy_batch(
    batch: int, length: int, device: torch.device, task: str = "copy"
) -> tuple[torch.Tensor, torch.Tensor]:
    """A random string, then a separator; the target is the string transformed by `task`."""
    body = torch.randint(0, VOCAB, (batch, length), device=device)
    tokens = torch.cat([body, torch.full((batch, 1), SEP, device=device)], dim=1)
    if task == "reverse":
        target = torch.flip(body, dims=[1])
    elif task == "sort":
        target = torch.sort(body, dim=1).values
    else:
        target = body
    return tokens, target


def train(
    length: int,
    steps: int,
    device: torch.device,
    curriculum: bool = False,
    task: str = "copy",
) -> TuringMachine:
    """Fit the copy task; with `curriculum` every batch samples a fresh length."""
    torch.manual_seed(0)
    model = TuringMachine().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for step in range(steps):
        span = length if not curriculum else max(4, int(torch.randint(4, length + 1, (1,))))
        tokens, target = make_copy_batch(32, span, device, task)
        logits = model.run(tokens, max_steps=span)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), target.reshape(-1)
        )
        opt.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 250 == 0:
            print(f"step {step:4d} loss {float(loss):.4f}")
    return model


def score(model: TuringMachine, length: int, device: torch.device, trials: int = 8) -> float:
    """Exact-match accuracy of the whole string, which is the only honest metric here."""
    correct = 0
    total = 0
    with torch.no_grad():
        for _ in range(trials):
            tokens, target = make_copy_batch(32, length, device)
            logits = model.run(tokens, max_steps=length)
            guess = logits.argmax(dim=-1)
            correct += int((guess == target).all(dim=1).sum())
            total += guess.shape[0]
    return correct / total


def main() -> None:
    """Train at one length and report exact match at the trained and longer lengths."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=8)
    parser.add_argument("--test", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--curriculum", action="store_true")
    parser.add_argument("--task", default="copy", choices=["copy", "reverse", "sort"])
    args = parser.parse_args()
    device = torch.device(args.device)
    model = train(args.train, args.steps, device, curriculum=args.curriculum, task=args.task)
    for length in args.test:
        accuracy = score(model, length, device)
        print(f"length {length:2d}: exact match {accuracy:.1%}")


if __name__ == "__main__":
    main()

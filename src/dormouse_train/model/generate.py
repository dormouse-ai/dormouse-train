"""One sampling loop, with the padding rule the model actually requires.

Four tools grew their own generate loops and all four were wrong in the same way: they padded a
prompt to a multiple of the KDA chunk and forwarded that. With the scan on, the window is also
cut into `loop_passes` slices, the full-attention layer resets its positions per slice, and the
skip pattern is indexed by slice, so the forward length must be exactly `seq_len` and the slice
width exactly `seq_len / loop_passes`. Anything else changes the logits.

The rule, once:

- forward exactly `seq_len` tokens every step;
- real history left-aligned at positions `0..T-1`, padding at `T..S-1`;
- read the logits at `T-1`;
- when the history exceeds `seq_len`, drop the oldest tokens and re-base positions to zero.
"""

from __future__ import annotations

from typing import Any

import torch

__all__ = ["window_for", "generate"]


def window_for(history: list[int], seq_len: int, pad_id: int = 0) -> tuple[torch.Tensor, int]:
    """The `[1, seq_len]` input and the index whose logits predict the next token."""
    if len(history) > seq_len:
        history = history[-seq_len:]
    real = len(history)
    row = list(history) + [pad_id] * (seq_len - real)
    return torch.tensor([row]), real - 1


def generate(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    tokens: int = 32,
    device: str = "cuda",
    stop: tuple[int, ...] = (),
) -> str:
    """Greedy continuation of `prompt`, honouring the window rule above."""
    seq_len = int(model.config.seq_len)
    history = list(tokenizer.encode(prompt).ids)
    produced: list[int] = []
    for _ in range(tokens):
        x, last = window_for(history, seq_len)
        with torch.no_grad():
            logits = model(x.to(device))
        nxt = int(logits[0, last].argmax())
        if nxt in stop:
            break
        produced.append(nxt)
        history.append(nxt)
    text: str = tokenizer.decode(produced)
    return text

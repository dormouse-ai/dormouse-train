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

__all__ = ["generate", "window_for"]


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
    stop_sequence: tuple[int, ...] = (),
    repetition_penalty: float = 1.0,
    no_repeat_ngram: int = 0,
    top_k: int = 0,
) -> str:
    """Greedy continuation of `prompt`, honouring the window rule above.

    Three controls exist because plain greedy decoding loops: the highest-probability token after
    a repetition is the repetition. `repetition_penalty` divides the logit of every token already
    produced (and multiplies it when negative, which is the CTRL convention); `no_repeat_ngram`
    forbids the token that would complete an n-gram already in the text; `top_k` keeps greedy but
    refuses the long tail. `stop_sequence` ends generation when the produced tail matches it, which
    is how a model trained on literal `<|end|>` markers stops.
    """
    if repetition_penalty < 1.0:
        raise ValueError(f"repetition_penalty must be >= 1.0, got {repetition_penalty}")
    if no_repeat_ngram < 0:
        raise ValueError(f"no_repeat_ngram must be >= 0, got {no_repeat_ngram}")
    seq_len = int(model.config.seq_len)
    history = list(tokenizer.encode(prompt).ids)
    produced: list[int] = []
    for _ in range(tokens):
        x, last = window_for(history, seq_len)
        with torch.no_grad():
            logits = model(x.to(device))
        scores = logits[0, last].float().clone()
        if repetition_penalty > 1.0:
            seen = torch.tensor(sorted(set(produced)), dtype=torch.long, device=scores.device)
            if seen.numel():
                picked = scores[seen]
                scores[seen] = torch.where(
                    picked > 0, picked / repetition_penalty, picked * repetition_penalty
                )
        if no_repeat_ngram > 0 and len(produced) >= no_repeat_ngram:
            tail = tuple(produced[len(produced) - no_repeat_ngram + 1 :])
            banned = {
                produced[index]
                for index in range(no_repeat_ngram - 1, len(produced))
                if tuple(produced[index - no_repeat_ngram + 1 : index]) == tail
            }
            if banned:
                scores[torch.tensor(sorted(banned), dtype=torch.long, device=scores.device)] = -(
                    torch.inf
                )
        if top_k > 0:
            cut = torch.topk(scores, min(top_k, scores.numel())).values[-1]
            scores[scores < cut] = -torch.inf
        nxt = int(scores.argmax())
        if nxt in stop:
            break
        produced.append(nxt)
        history.append(nxt)
        if stop_sequence and tuple(produced[-len(stop_sequence) :]) == stop_sequence:
            produced = produced[: -len(stop_sequence)]
            break
    text: str = tokenizer.decode(produced)
    return text

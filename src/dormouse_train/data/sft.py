"""SFT sampling: the flat token stream plus an assistant-only loss mask.

The SFT bin is built by `build_sft_mix.py`; every document is `format_turn` output, so
each turn opens with `<|system|>`, `<|user|>` or `<|assistant|>` and closes with
`<|end|>`. The loader needs no sidecar for that structure: a position is supervised when
the nearest preceding role marker is `<|assistant|>` and that turn's `<|end|>` has not
been reached. `<|think|>` and `<|/think|>` are content inside the assistant span, so the
reasoning block is trained exactly like the answer.

THE MASK IS BUILT ONCE. Assistant spans are `(assistant marker, next end marker]`, so the
whole file's mask is one difference array and one cumulative sum at open. A window that
starts mid-turn is still labelled correctly, and `(seed, step)` still determines the
batch, which is the property resume relies on.

A WINDOW WITH NO SUPERVISED TOKEN IS REDRAWN, not quiet: a zero denominator would divide
the loss by zero, and a training step that silently reads no assistant turn is the
defect `Counters` exists to refuse. After `REDRAWS` attempts the loader raises instead.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import torch

from .bin import TokenBin
from .tokenizer import Tokenizer

__all__ = ["SFTBin", "assistant_mask"]

#: The role and stop spellings the SFT stream was rendered with.
ASSISTANT = "<|assistant|>"
END = "<|end|>"

#: Redraws for a window that missed every assistant turn; 16 is far past chance.
REDRAWS = 16


def assistant_mask(ids: np.ndarray, *, assistant_id: int, end_id: int) -> np.ndarray:
    """Return a boolean per id: true on assistant content, including its stop token."""
    begins = np.flatnonzero(ids == assistant_id)
    if begins.size == 0:
        return np.zeros(ids.size, dtype=bool)
    ends = np.flatnonzero(ids == end_id)
    stop = np.searchsorted(ends, begins, side="right")
    matched = stop < ends.size
    if not matched.any():
        return np.zeros(ids.size, dtype=bool)
    delta = np.zeros(ids.size + 1, dtype=np.int8)
    delta[begins[matched] + 1] += 1
    delta[ends[stop[matched]] + 1] -= 1
    return np.cumsum(delta[:-1], dtype=np.int8) > 0


class SFTBin:
    """A read-only SFT stream sampled into `(x, y, mask)` windows."""

    def __init__(
        self,
        path: str | Path,
        *,
        assistant_id: int,
        end_id: int,
        dtype: str = "uint16",
    ) -> None:
        self._bin = TokenBin(path, dtype)
        self._mask = assistant_mask(self._bin.tokens, assistant_id=assistant_id, end_id=end_id)
        if not self._mask.any():
            raise ValueError(f"no {ASSISTANT} turn in {self._bin.path}")

    @classmethod
    def from_tokenizer(
        cls, path: str | Path, tokenizer_path: str | Path, dtype: str = "uint16"
    ) -> SFTBin:
        """Build the loader, reading the two role ids from the tokenizer file."""
        tokenizer = Tokenizer.from_json(tokenizer_path)
        return cls(
            path,
            assistant_id=tokenizer.token_to_id(ASSISTANT),
            end_id=tokenizer.token_to_id(END),
            dtype=dtype,
        )

    def __len__(self) -> int:
        """How many tokens the file holds."""
        return len(self._bin)

    def batch_masked(
        self, step: int, batch_size: int, seq_len: int, seed: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(x, y, mask)` of shape `[batch_size, seq_len]`, `int64`.

        Windows come from `numpy.random.default_rng([seed, step])`, exactly like
        `TokenBin`, so a resumed run reads the same tokens. `mask` labels the target
        tokens that belong to an assistant turn; a window with none is redrawn.
        """
        if step < 0:
            raise ValueError(f"step must be >= 0, got {step}")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        if seq_len <= 0:
            raise ValueError(f"seq_len must be > 0, got {seq_len}")
        need = seq_len + 1
        tokens = len(self)
        if tokens < need:
            raise ValueError(f"file holds {tokens} tokens, a window needs {need}")
        rng = np.random.default_rng([seed, step])
        high = tokens - need + 1
        starts = rng.integers(0, high, size=batch_size)
        masks = self._masked(starts, need)
        for _ in range(REDRAWS):
            empty = np.flatnonzero(masks.sum(axis=1) == 0)
            if empty.size == 0:
                break
            starts[empty] = rng.integers(0, high, size=empty.size)
            masks[empty] = self._masked(starts[empty], need)
        if (masks.sum(axis=1) == 0).any():
            raise ValueError(
                f"a {seq_len}-token window has no {ASSISTANT} turn after {REDRAWS} redraws"
            )
        windows = np.stack([np.asarray(self._bin.tokens[s : s + need]) for s in starts])
        window = torch.from_numpy(windows.astype(np.int64))
        return window[:, :-1], window[:, 1:], torch.from_numpy(masks.astype(np.int64))

    def _masked(self, starts: np.ndarray, need: int) -> np.ndarray:
        """Target mask for each window: `mask[start + 1 : start + need]`."""
        return np.stack([self._mask[s + 1 : s + need] for s in starts])

    def eval_batch(
        self, index: int, batch_size: int, seq_len: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return batch `index` of the non-overlapping held-out pass.

        Windows tile the stream from its start with stride `seq_len + 1`, so no position
        is scored twice. A window with no assistant target is skipped rather than
        redrawn: the pass stays deterministic and the denominator never becomes zero.
        """
        if index < 0:
            raise ValueError(f"index must be >= 0, got {index}")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        if seq_len <= 0:
            raise ValueError(f"seq_len must be > 0, got {seq_len}")
        need = seq_len + 1
        if len(self) < need:
            raise ValueError(f"file holds {len(self)} tokens, a window needs {need}")
        starts = self._supervised_starts(need)
        first = index * batch_size
        chosen = starts[first : first + batch_size]
        if chosen.size < batch_size:
            raise ValueError(
                f"only {starts.size} non-overlapping windows carry a {ASSISTANT} target, "
                f"batch {index} asks for windows {first}..{first + batch_size}"
            )
        windows = np.stack([np.asarray(self._bin.tokens[s : s + need]) for s in chosen])
        window = torch.from_numpy(windows.astype(np.int64))
        masks = self._masked(chosen, need)
        return window[:, :-1], window[:, 1:], torch.from_numpy(masks.astype(np.int64))

    def _supervised_starts(self, need: int) -> np.ndarray:
        """Starts of the non-overlapping windows with at least one supervised target."""
        starts: np.ndarray = np.arange(0, len(self) - need + 1, need)
        keep = np.asarray([bool(self._mask[s + 1 : s + need].any()) for s in starts])
        return cast(np.ndarray, starts[keep])

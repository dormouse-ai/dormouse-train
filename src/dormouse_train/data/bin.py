"""Reading a token stream: memmap, arithmetic position, deterministic windows.

The file is never read whole. A batch is a function of `(seed, step)`, so a resumed
run asks for the same step and gets the same tokens without a sidecar cursor.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

__all__ = ["TokenBin"]


class TokenBin:
    """A read-only `uint16` token file sampled into shifted windows."""

    def __init__(self, path: str | Path, dtype: str = "uint16") -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise ValueError(f"no token file at {self.path}")
        self.dtype = np.dtype(dtype)
        self._buf = np.memmap(self.path, dtype=self.dtype, mode="r")

    @property
    def tokens(self) -> np.ndarray:
        """The read-only array, for loaders that derive a mask from the ids."""
        return self._buf

    def __len__(self) -> int:
        """How many tokens the file holds."""
        return int(self._buf.size)

    def batch(
        self, step: int, batch_size: int, seq_len: int, seed: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(x, y)` of shape `[batch_size, seq_len]`, `int64`, shifted by one.

        Start positions come from `numpy.random.default_rng([seed, step])`, so the
        same pair always yields the same windows and different steps yield different
        ones. The target of a window is its input shifted one token left.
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
        starts = rng.integers(0, tokens - need + 1, size=batch_size)
        windows = np.stack([np.asarray(self._buf[start : start + need]) for start in starts])
        window = torch.from_numpy(windows.astype(np.int64))
        return window[:, :-1], window[:, 1:]

    def eval_batch(
        self, index: int, batch_size: int, seq_len: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return batch `index` of the non-overlapping held-out pass.

        Window `j` starts at `j * (seq_len + 1)`, so every position is scored at most
        once and the first `batches * batch` windows tile the stream from its start.
        """
        need = self._window_need(batch_size, seq_len, index)
        first = index * batch_size
        starts = np.arange(first, first + batch_size) * need
        windows = np.stack([np.asarray(self._buf[start : start + need]) for start in starts])
        window = torch.from_numpy(windows.astype(np.int64))
        return window[:, :-1], window[:, 1:]

    def _window_need(self, batch_size: int, seq_len: int, index: int) -> int:
        """Validate a held-out batch and return the tokens one window spans."""
        if index < 0:
            raise ValueError(f"index must be >= 0, got {index}")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        if seq_len <= 0:
            raise ValueError(f"seq_len must be > 0, got {seq_len}")
        need = seq_len + 1
        end = (index + 1) * batch_size * need
        if end > len(self):
            raise ValueError(
                f"batch {index} needs {end} tokens, the file holds {len(self)}; "
                "the held-out pass cannot run past the stream"
            )
        return need

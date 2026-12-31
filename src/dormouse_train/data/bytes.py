"""Raw byte streams: headerless uint8 files, deterministic `(seed, step)` windows."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from dormouse_core.errors import LoudError

__all__ = ["ByteBin"]

__concepts__ = ("ByteBin",)


class ByteBin:
    """A read-only byte file sampled into raw uint8 windows (`int64` ids 0..255)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise LoudError(f"no byte file at {self.path}", "fix the data path")
        self._buf = np.memmap(self.path, dtype=np.uint8, mode="r")
        if self._buf.size == 0:
            raise LoudError(f"byte file {self.path} is empty", "point at a non-empty byte stream")

    def __len__(self) -> int:
        return int(self._buf.size)

    def window_starts(self, step: int, batch_size: int, seq_len: int, seed: int) -> np.ndarray:
        """Validated uniform starts for `(seed, step)`; each window holds `seq_len` bytes."""
        for name, value in (("step", step), ("seed", seed)):
            if value < 0:
                raise LoudError(
                    f"{name} must be >= 0, got {value}",
                    f"pass a non-negative {name}",
                )
        if batch_size <= 0 or seq_len <= 0:
            raise LoudError(
                f"batch_size={batch_size}, seq_len={seq_len} must be positive",
                "pass positive window sizes",
            )
        if len(self) < seq_len:
            raise LoudError(
                f"file holds {len(self)} bytes, a window needs {seq_len}",
                "shorten the byte window",
            )
        starts = np.random.default_rng([seed, step]).integers(
            0, len(self) - seq_len + 1, size=batch_size
        )
        return np.asarray(starts, dtype=np.int64)

    def _read(self, starts: np.ndarray, seq_len: int) -> torch.Tensor:
        rows = np.empty((starts.size, seq_len), dtype=np.int64)
        for row, start in enumerate(starts.tolist()):
            rows[row] = self._buf[start : start + seq_len]
        return torch.from_numpy(rows)

    def batch(
        self, step: int, batch_size: int, seq_len: int, seed: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`(x, y)` `[batch_size, seq_len]` int64; the patcher ignores `y` (x == y)."""
        ids = self._read(self.window_starts(step, batch_size, seq_len, seed), seq_len)
        return ids, ids

    def eval_batch(
        self, index: int, batch_size: int, seq_len: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Batch `index` of the non-overlapping held-out tiling from byte 0."""
        if index < 0:
            raise LoudError(
                f"index must be >= 0, got {index}",
                "pass a non-negative batch index",
            )
        end = (index + 1) * batch_size * seq_len
        if end > len(self):
            raise LoudError(
                f"batch {index} needs {end} bytes, the file holds {len(self)}; "
                "the held-out pass cannot run past the stream",
                "shorten the byte window",
            )
        starts = np.arange(index * batch_size, (index + 1) * batch_size, dtype=np.int64) * seq_len
        ids = self._read(starts, seq_len)
        return ids, ids

"""Flat token streams: headerless native-order ids, deterministic `(seed, step)` windows."""

import os
import threading
from pathlib import Path

import numpy as np
import torch
from dormouse_core.errors import LoudError

__all__ = ["TokenBin"]


class _Refusal(LoudError, ValueError):
    """A data refusal: a `LoudError` that pre-v3 callers still catch as `ValueError`."""


def _span(batch_size: int, seq_len: int) -> int:
    """Validate batch/sequence sizes; return tokens per window (`seq_len + 1`)."""
    if batch_size <= 0:
        raise _Refusal(f"batch_size must be > 0, got {batch_size}", "pass a positive batch_size")
    if seq_len <= 0:
        raise _Refusal(f"seq_len must be > 0, got {seq_len}", "pass a positive seq_len")
    return seq_len + 1


def _shifted(buf: np.ndarray, starts: np.ndarray, need: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy windows at `starts`; return int64 `(x, y)` with `y` shifted one left.

    Slice-copy (M2): one preallocated int64 block, each row widened straight from the
    uint16 stream, so no uint16 stack temporary and no full-block astype temporary.
    """
    rows = np.empty((starts.size, need), dtype=np.int64)
    for row, start in enumerate(starts.tolist()):
        rows[row] = buf[start : start + need]
    window = torch.from_numpy(rows)
    return window[:, :-1], window[:, 1:]


class TokenBin:
    """A read-only token file sampled into shifted windows."""

    def __init__(self, path: str | Path, dtype: str = "uint16") -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise _Refusal(f"no token file at {self.path}", "fix the data path")
        self.dtype = np.dtype(dtype)
        self._buf = np.memmap(self.path, dtype=self.dtype, mode="r")
        self._prefetch_pool: list[threading.Thread] = []
        self._memo: tuple[tuple[int, int, int, int, int], np.ndarray] | None = None

    @property
    def tokens(self) -> np.ndarray:
        return self._buf

    def __len__(self) -> int:
        return int(self._buf.size)

    def _starts(self, step: int, batch_size: int, seq_len: int, seed: int) -> np.ndarray:
        """Raw `default_rng([seed, step])` starts; callers validate bounds first.

        One-entry memo (M2), key `(seed, step, batch, seq, len)`: a step is drawn by
        prefetch and again by batch, and the draw measured ~37 us.
        """
        key = (seed, step, batch_size, seq_len, len(self))
        if self._memo is not None and self._memo[0] == key:
            return self._memo[1].copy()
        starts = np.random.default_rng([seed, step]).integers(
            0, len(self) - seq_len, size=batch_size
        )
        self._memo = (key, starts)
        return starts.copy()

    def window_starts(self, step: int, batch_size: int, seq_len: int, seed: int) -> np.ndarray:
        """Validated starts for `(seed, step)` - the prebuilt-index hook (R4 DESIGN)."""
        for name, value in (("step", step), ("seed", seed)):
            if value < 0:
                raise _Refusal(f"{name} must be >= 0, got {value}", f"pass a non-negative {name}")
        need = _span(batch_size, seq_len)
        if len(self) < need:
            raise _Refusal(
                f"file holds {len(self)} tokens, a window needs {need}", "shorten seq_len"
            )
        return self._starts(step, batch_size, seq_len, seed)

    def prefetch(self, step: int, batch_size: int, seq_len: int, seed: int) -> None:
        """Advise the kernel to read step's windows now (daemon thread, non-blocking).

        DESIGN hook for the pinned double buffer; no-op without `posix_fadvise`.
        """
        advise = getattr(os, "posix_fadvise", None)
        if advise is None:
            return
        starts = self.window_starts(step, batch_size, seq_len, seed)  # validated: _Refusal if short
        try:
            fd = os.open(self.path, os.O_RDONLY)
        except OSError as exc:
            raise _Refusal(
                f"cannot prefetch {self.path}: {exc}",
                "check the token file is present and readable",
            ) from exc
        itemsize = int(self.dtype.itemsize)
        span = (seq_len + 1) * itemsize

        def run() -> None:
            try:
                for start in starts.tolist():  # starts are bounded: offset + span <= file size
                    advise(fd, int(start) * itemsize, span, os.POSIX_FADV_WILLNEED)
            finally:
                os.close(fd)

        try:
            thread = threading.Thread(target=run, daemon=True, name="tokenbin-prefetch")
            thread.start()
            self._prefetch_pool = [t for t in self._prefetch_pool if t.is_alive()]
            self._prefetch_pool.append(thread)
        except RuntimeError as exc:
            os.close(fd)
            raise _Refusal(
                f"cannot prefetch {self.path}: {exc}",
                "check the token file is present and readable",
            ) from exc

    def batch(
        self, step: int, batch_size: int, seq_len: int, seed: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`(x, y)` `[batch_size, seq_len]` int64; `y` is `x` shifted one left."""
        starts = self.window_starts(step, batch_size, seq_len, seed)
        return _shifted(self._buf, starts, seq_len + 1)

    def eval_batch(
        self, index: int, batch_size: int, seq_len: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Batch `index` of the non-overlapping held-out tiling from token 0."""
        if index < 0:
            raise _Refusal(f"index must be >= 0, got {index}", "pass a non-negative batch index")
        need = _span(batch_size, seq_len)
        end = (index + 1) * batch_size * need
        if end > len(self):
            raise _Refusal(
                f"batch {index} needs {end} tokens, the file holds {len(self)}; "
                "the held-out pass cannot run past the stream",
                "shorten seq_len",
            )
        starts = np.arange(index * batch_size, (index + 1) * batch_size) * need
        return _shifted(self._buf, starts, need)

"""Flat token streams: memmap in, deterministic `(seed, step)` windows out.

Layout: headerless native-order `uint16` ids, one file per split (nanoGPT
`train.bin` pattern). A batch is a pure function of `(seed, step)`; the pinned
pipeline lands later behind `prefetch`/`window_starts`, identity unchanged.
"""

from __future__ import annotations

import contextlib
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
    """Copy windows at `starts` (contiguous slices); return int64 `(x, y)`, `y` shifted one left."""
    out = np.empty((starts.size, need), dtype=np.int64)
    for row, start in enumerate(starts.tolist()):
        out[row] = buf[start : start + need]
    window = torch.from_numpy(out)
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
        self._memo: tuple[tuple[int, int, int, int], np.ndarray] | None = None

    @property
    def tokens(self) -> np.ndarray:
        """The read-only array, for loaders that derive a mask from the ids."""
        return self._buf

    def __len__(self) -> int:
        """How many tokens the file holds."""
        return int(self._buf.size)

    def _starts(self, step: int, batch_size: int, seq_len: int, seed: int) -> np.ndarray:
        """Raw `default_rng([seed, step])` starts; callers validate bounds first."""
        rng = np.random.default_rng([seed, step])
        return rng.integers(0, len(self) - seq_len, size=batch_size)

    def window_starts(self, step: int, batch_size: int, seq_len: int, seed: int) -> np.ndarray:
        """Validated starts for `(seed, step)` — the prebuilt-index hook (R4 DESIGN).

        A future epoch prebuild caches these on GPU; today drawn per call here.
        """
        if step < 0:
            raise _Refusal(f"step must be >= 0, got {step}", "pass a non-negative step")
        if seed < 0:
            raise _Refusal(f"seed must be >= 0, got {seed}", "pass a non-negative seed")
        need = _span(batch_size, seq_len)
        if len(self) < need:
            raise _Refusal(
                f"file holds {len(self)} tokens, a window needs {need}", "shorten seq_len"
            )
        key = (seed, step, batch_size, seq_len)  # file/len fixed per instance
        if self._memo is not None and self._memo[0] == key:
            return self._memo[1].copy()  # prefetch(k+1) then batch(k+1): skip the second RNG draw
        starts = self._starts(step, batch_size, seq_len, seed)
        self._memo = (key, starts)
        return starts.copy()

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
        try:
            size = self.path.stat().st_size

            def run() -> None:
                try:
                    for start in starts.tolist():
                        offset = int(start) * itemsize
                        if offset < size:
                            advise(fd, offset, min(span, size - offset), os.POSIX_FADV_WILLNEED)
                finally:
                    os.close(fd)

            thread = threading.Thread(target=run, daemon=True, name="tokenbin-prefetch")
            self._prefetch_pool = [t for t in self._prefetch_pool if t.is_alive()]
            self._prefetch_pool.append(thread)
            thread.start()
        except (OSError, RuntimeError) as exc:
            with contextlib.suppress(OSError):
                os.close(fd)
            self._prefetch_pool = [t for t in self._prefetch_pool if t.is_alive()]
            raise _Refusal(
                f"cannot prefetch {self.path}: {exc}",
                "check the token file is present and readable",
            ) from exc

    def batch(
        self, step: int, batch_size: int, seq_len: int, seed: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(x, y)` `[batch_size, seq_len]` int64; `y` is `x` shifted one left."""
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

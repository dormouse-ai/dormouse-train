"""SFT windows mixed with a slice of the pretraining stream.

Replay rows stay supervised with a plain next-token loss (mask all ones), so they
enter the same mean and denominator as the assistant targets. The share is a quota,
not a Bernoulli draw: `floor(batch * fraction + u)` with `u` a per-window uniform.
"""

import numpy as np
import torch
from dormouse_core.counters import Counters

from .bin import TokenBin
from .sft import SFTBin

__all__ = ["ReplayMix", "replay_rows"]

#: Mixed into the RNG key so the row choice cannot collide with either loader's windows.
_REPLAY_KEY = 0x5EED


def replay_rows(batch: int, fraction: float, rng: np.random.Generator) -> np.ndarray:
    """Indices of the rows drawn from the replay stream for one window."""
    if batch <= 0:
        raise ValueError(f"batch must be > 0, got {batch}")
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"replay fraction must be in [0, 1], got {fraction}")
    count = int(batch * fraction + float(rng.random())) if fraction else 0
    if count <= 0:
        return np.empty(0, dtype=np.int64)
    return rng.choice(batch, size=count, replace=False).astype(np.int64)


class ReplayMix:
    """An SFT stream whose batch mixes in a share of supervised pretraining rows."""

    def __init__(
        self,
        primary: SFTBin,
        replay: TokenBin,
        fraction: float,
        *,
        counters: Counters | None = None,
    ) -> None:
        if not 0.0 < fraction <= 1.0:
            raise ValueError(
                f"replay_fraction={fraction} must be in (0, 1]: 0 builds no mix, and 1 "
                "is a pure base-text step, which belongs in a pretrain config"
            )
        self.primary, self.replay = primary, replay
        self.fraction = float(fraction)
        self.counters = counters  #: proof that the replay share was counted, not merely drawn

    def __len__(self) -> int:
        return len(self.primary)

    def rows(self, step: int, batch_size: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng([seed, step, _REPLAY_KEY])
        return replay_rows(batch_size, self.fraction, rng)

    def batch_masked(
        self, step: int, batch_size: int, seq_len: int, seed: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(x, y, mask)` with the replay rows drawn from the base stream."""
        x, y, mask = self.primary.batch_masked(step, batch_size, seq_len, seed)
        rows = self.rows(step, batch_size, seed)
        if rows.size:
            x[rows], y[rows] = self.replay.batch(step, int(rows.size), seq_len, seed)
            mask[rows] = 1  # replay targets are scored as base text
            if self.counters is not None:
                # `replay_loss_mass` is the mass the loss divides by that came from these rows.
                self.counters.count("replay_rows", int(rows.size))
                self.counters.count("replay_loss_mass", int(rows.size) * seq_len)
        return x, y, mask

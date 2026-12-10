"""SFT windows mixed with a slice of the pretraining stream.

Fine-tuning on the assistant objective alone moves the model away from the language the
base was pretrained on. Replay of a small share of the base distribution is the measured
repair: 1% of the base data cut forgetting 27.7% (arXiv 2610.09835), and self-generated
replay nearly eliminates it (arXiv 2605.26097). The replay rows are supervised with a
plain next-token loss, exactly as pretraining was: their mask is all ones, so they enter
the same mean and the same denominator as the assistant targets. Zeroing it instead (the
first version) left the loss with no term for them at all, and the configured share was
just a smaller SFT batch.

The share is a quota, not a Bernoulli draw: `floor(batch * fraction + u)` with `u` a
per-window uniform, so a 128-row batch draws 12 or 13 rows (9.4% or 10.2%) and the
expected share is exactly the configured fraction without the variance of a coin.
`batch=1` with accumulation still averages 10% over the step by the same rule.
"""

from __future__ import annotations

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
    if fraction == 0.0:
        return np.empty(0, dtype=np.int64)
    count = int(batch * fraction + float(rng.random()))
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
        self.primary = primary
        self.replay = replay
        self.fraction = float(fraction)
        #: The proof that the replay share was counted, not merely drawn.
        self.counters = counters

    def __len__(self) -> int:
        """How many tokens the SFT stream holds; the replay stream is not counted."""
        return len(self.primary)

    def rows(self, step: int, batch_size: int, seed: int) -> np.ndarray:
        """The replay row indices for window `step`; deterministic by `(seed, step)`."""
        rng = np.random.default_rng([seed, step, _REPLAY_KEY])
        return replay_rows(batch_size, self.fraction, rng)

    def batch_masked(
        self, step: int, batch_size: int, seq_len: int, seed: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(x, y, mask)` with the replay rows drawn from the base stream."""
        x, y, mask = self.primary.batch_masked(step, batch_size, seq_len, seed)
        rows = self.rows(step, batch_size, seed)
        if rows.size:
            rx, ry = self.replay.batch(step, int(rows.size), seq_len, seed)
            x[rows] = rx
            y[rows] = ry
            #: All ones: the replay targets are scored as base text, so the loss has a
            #: term for them and the assistant mask still zeroes the SFT prompts.
            mask[rows] = 1
            if self.counters is not None:
                #: `replay_loss_mass` is the mass the loss divides by that came from these
                #: rows: the counter moves only when the gradient does.
                self.counters.count("replay_rows", int(rows.size))
                self.counters.count("replay_loss_mass", int(rows.size) * seq_len)
        return x, y, mask

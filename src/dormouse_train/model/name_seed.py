"""Name-keyed init seeding for paired runs (common random numbers).

`torch.manual_seed(train.seed)` draws every parameter from one sequential stream:
a wider FFN or one more expert shifts every draw after it, so two configs at the
same seed initialize unrelated layers differently. `seeded_init` gives each named
module its own generator seed derived only from `(seed, name)` and restores the
ambient RNG state on exit; opt-in via `[train] paired_init = true`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from contextlib import contextmanager

import torch

__all__ = ["init_seed", "paired_normal_", "seeded_init"]


def init_seed(seed: int, name: str) -> int:
    """Stable 63-bit torch seed for one module name; independent of draw order."""
    digest = hashlib.blake2b(f"{int(seed)}:{name}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") % (1 << 63)


def paired_normal_(
    param: torch.Tensor,
    *,
    seed: int,
    name: str,
    std: float,
    rows_vary: bool,
) -> None:
    """Fill a linear weight from `(seed, name)` with a prefix shared across widths.

    `rows_vary=True` draws flat `[out, in]` (gate/up, varying `d_ffn` rows);
    `rows_vary=False` draws flat `[in, out]` and transposes (down, varying `d_ffn`
    columns). A wider FFN keeps every narrower parameter value bit-identical, so a
    width comparison holds the trained directions fixed instead of redrawing them.
    """
    gen = torch.Generator(device=param.device)
    gen.manual_seed(init_seed(seed, name))
    flat = torch.randn(param.numel(), generator=gen, device=param.device, dtype=param.dtype)
    value = flat.view(param.shape) if rows_vary else flat.view(param.shape[1], param.shape[0]).T
    with torch.no_grad():
        param.copy_(value * std)


@contextmanager
def seeded_init(seed: int, name: str, *, enabled: bool = True) -> Iterator[None]:
    """Draw a module's init from `(seed, name)` and restore the ambient RNG after."""
    if not enabled:
        yield
        return
    cpu_state = torch.random.get_rng_state()
    cuda_states = (
        torch.cuda.get_rng_state_all()
        if torch.cuda.is_initialized()  # type: ignore[no-untyped-call]
        else None
    )
    try:
        torch.manual_seed(init_seed(seed, name))
        yield
    finally:
        torch.random.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)

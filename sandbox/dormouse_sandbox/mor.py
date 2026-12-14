"""Mixture-of-Recursions over the existing middle-window loop (Bae et al. 2025).

EXPERT-CHOICE. Each extra pass has a scalar router and a fixed token budget:

    score_r  = sigmoid(w_r^T h + b_r)
    k_r      = round(seq x (passes - r + 1) / passes)
    active_{r+1} = top-k_r(score_r) among the tokens still active

A token's recursion count is `1 + the number of extra passes it survives`, which
is the per-token depth MoR learns. The schedule is the one MoR calibrates an
expert-choice router to: with perfectly balanced token-choice depths 1..R, step r
serves (R - r + 1)/R of the sequence (MoR §2.2.1).

SHARED KV. The first pass over the window runs every token; its per-block K/V is
cached and the extra passes' queries attend to it (recursive KV sharing, MoR
§2.2.2). Only GQA exposes K/V; a KDA window falls back to recomputing the block on
the active subset, and the `mor_kv_shared` counter stays at zero.

AUXILIARY LOSS. Binary cross-entropy between the router score and the top-k mask,
as in MoD. Top-k already balances the work; the loss teaches the router that a
token's own score is enough to predict its selection at inference.

CAUSALITY. Top-k over a sequence is non-causal, exactly as in MoD and MoR §4.2;
this is a training-time mechanism. With `mor=false` the loop and dense paths are
untouched.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, cast

import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from torch import nn
from torch.nn import functional as F

from dormouse_train.model.block import Block
from dormouse_train.model.gqa import GQA
from dormouse_train.model.kda import KDA

__all__ = ["MoRRouter", "run_mor", "select_by_confidence"]


class MoRRouter(nn.Module):
    """One scalar router per extra recursion step."""

    def __init__(self, d_model: int, passes: int) -> None:
        """Build `passes - 1` routers; the first pass is unconditional."""
        super().__init__()
        if passes < 2:
            raise LoudError(
                f"MoRRouter(passes={passes})",
                "MoR needs at least one extra pass; use loop_passes >= 2",
            )
        self.passes = passes
        self.routers = nn.ModuleList(nn.Linear(d_model, 1) for _ in range(passes - 1))
        for router in self.routers:
            linear = cast(nn.Linear, router)
            nn.init.zeros_(linear.weight)
            nn.init.zeros_(linear.bias)

    def score(self, h: torch.Tensor, step: int) -> torch.Tensor:
        """`[batch, seq]` router probability for extra pass `step + 2`."""
        if not 0 <= step < len(self.routers):
            raise LoudError(
                f"recursion step={step} outside {len(self.routers)} routers",
                "one router per extra pass",
            )
        return torch.sigmoid(cast(nn.Linear, self.routers[step])(h).squeeze(-1))

    def balance(self, probability: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Binary cross-entropy that trains the router toward its own top-k mask.

        The router emits a probability, so this is BCE over probabilities. It runs in
        fp32 with autocast off: under bf16 the small-probability tail that the router
        has to learn would be quantised away.
        """
        with torch.autocast(device_type=probability.device.type, enabled=False):
            return F.binary_cross_entropy(
                probability.float().clamp(1e-6, 1.0 - 1e-6), target.float()
            )


def select_by_confidence(score: torch.Tensor, active: torch.Tensor, k: int) -> torch.Tensor:
    """Top-`k` original positions among `active`, by descending router confidence."""
    if score.shape != active.shape:
        raise LoudError(
            f"score {tuple(score.shape)} and active {tuple(active.shape)} disagree",
            "both are one value per token",
        )
    if not 1 <= k <= score.shape[1]:
        raise LoudError(
            f"token budget k={k} outside [1, {score.shape[1]}]",
            "a pass processes at least one token and at most the window",
        )
    masked = score.masked_fill(~active, float("-inf"))
    return masked.topk(k, dim=1).indices


def run_mor(
    h: torch.Tensor,
    window: Sequence[Block],
    router: MoRRouter,
    first_inputs: Sequence[torch.Tensor],
    *,
    passes: int,
    counters: Counters | None = None,
    adaptive: bool = False,
    threshold: float = 0.5,
    on_pass: Any = None,
) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
    """Route extra passes over `window`; return `(stream, aux losses, recursion counts)`."""
    batch, seq, width = h.shape
    blocks = list(window)
    if router.passes != passes or passes < 2:
        raise LoudError(
            f"run_mor(passes={passes}) does not match router.passes={router.passes}",
            "the router and the loop must agree on the recursion budget",
        )
    if len(first_inputs) != len(blocks):
        raise LoudError(
            f"run_mor got {len(first_inputs)} first-pass inputs for {len(blocks)} blocks",
            "store the input of every window block before the extra passes",
        )
    for block in blocks:
        if not isinstance(block, Block):
            raise LoudError(
                f"run_mor received a {type(block).__name__} in its window",
                "recursive routing needs dense Block layers; a wrapper that "
                "changes the block's return shape cannot share the window",
            )
    shared = [isinstance(block.attn, GQA) for block in blocks]
    cache: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    if all(shared):
        cache = [block.project_kv(first_inputs[index]) for index, block in enumerate(blocks)]
    #: A KDA block tiles its input into fixed chunks, so a routed subset must be a
    #: whole number of chunks. `math.lcm` covers a window that mixes chunk lengths.
    tiles = {block.attn.chunk for block in blocks if isinstance(block.attn, KDA)}
    tile = math.lcm(*tiles) if tiles else 1
    active = torch.ones(batch, seq, dtype=torch.bool, device=h.device)
    recursions = torch.ones(batch, seq, dtype=torch.long, device=h.device)
    auxes: list[torch.Tensor] = []
    for step in range(passes - 1):
        index = select_by_confidence(
            router.score(h, step), active, _budget(seq, step + 2, passes, tile)
        )
        #: Position order, not confidence order: the KDA fallback runs the subset as a
        #: sequence, and a score-sorted gather would put its tokens in the wrong chunk.
        index = torch.sort(index, dim=1).values
        target = torch.zeros_like(active, dtype=h.dtype).scatter(1, index, 1.0)
        auxes.append(router.balance(router.score(h, step), target))
        gather = index.unsqueeze(-1).expand(-1, -1, width)
        selected = torch.gather(h, 1, gather)
        written = selected
        for block_index, block in enumerate(blocks):
            if cache is not None:
                written = block.forward_with_kv(written, cache[block_index], index, counters)
                if counters is not None:
                    counters.count("mor_kv_shared")
            else:
                written = block(written, counters)
        weight = torch.gather(router.score(h, step), 1, index).unsqueeze(-1)
        updated = selected + weight * (written - selected)
        h = h.scatter(1, gather, updated)
        active = torch.zeros_like(active).scatter(1, index, True)
        recursions = recursions + active.long()
        if counters is not None:
            counters.count("mor_fwd")
            counters.count("loop_fwd")
            counters.count("mor_tokens", batch * index.shape[1])
            counters.count("mor_skip", batch * (seq - index.shape[1]))
        if on_pass is not None:
            on_pass(step, h, None)
        if (
            adaptive
            and not torch.is_grad_enabled()
            and float(router.score(h, step).detach().mean()) < threshold
        ):
            break
    return h, auxes, recursions


def _budget(seq: int, step: int, passes: int, tile: int = 1) -> int:
    """Tokens step `step` processes: `(passes - step + 1)/passes` of the window.

    `tile` is KDA's chunk when the window holds a KDA block: a routed subset has to
    be a whole number of chunks, so the budget is rounded down to it (and up to one
    chunk, the smallest runnable subset). A window shorter than the tile is refused.
    """
    k = max(1, min(seq, round(seq * (passes - step + 1) / passes)))
    if tile > 1:
        if seq < tile:
            raise LoudError(
                f"seq={seq} is shorter than the KDA tile {tile}",
                "a routed KDA window rounds its budget to a whole chunk; "
                "shorten kda_chunk or keep the window dense",
            )
        k = max(tile, (k // tile) * tile)
    return min(k, seq)


def run_mor_in_stack(
    model: Any,
    h: torch.Tensor,
    counters: Counters | None,
    on_pass: Any,
) -> torch.Tensor:
    """Route the middle window's extra passes per token, sharing first-pass KV.

    This is the glue `DormouseModel._run_mor` used to be. The engine no longer carries
    MoR, so a sandbox harness must supply the attributes it reads: `mor_router`,
    `_mor_inputs`, `loop_passes`, `mor_aux_coef`, `adaptive_loop`, `adaptive_threshold`,
    `loop_start`/`loop_end`, `blocks`, `_aux` and `last_recursion_count`.
    """
    router = model.mor_router
    assert router is not None
    window = list(model.blocks[model.loop_start : model.loop_end])
    stream, auxes, recursions = run_mor(
        h,
        window,
        router,
        model._mor_inputs,
        passes=model.loop_passes,
        counters=counters,
        adaptive=model.adaptive_loop,
        threshold=model.adaptive_threshold,
        on_pass=on_pass,
    )
    model._aux += [(aux, model.mor_aux_coef) for aux in auxes]
    model.last_recursion_count = recursions
    return stream

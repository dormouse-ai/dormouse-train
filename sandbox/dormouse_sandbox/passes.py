"""Pass scheduling: the depth cascade, the stagger horizon and the halting objective.

`run_loop` runs every pass for every token. These are the policies that decide to run
fewer: the depth cascade gives every token the guaranteed passes and repeats only the
high-entropy ones, the staggered target gives each pass its own horizon, and the halt
head learns from the loss each pass actually saved. They are free functions over the
assembled model, like the loop they schedule.
"""

from __future__ import annotations

from typing import Any

import torch
from dormouse_core.counters import Counters

from dormouse_sandbox.loops_extras import token_entropy
from dormouse_train.model import fused
from dormouse_train.model.kda import KDA
from dormouse_train.model.loss import chunked_loss

__all__ = ["halt_loss", "ramp", "run_cascade", "staggered"]


def _cascade_pass(
    model: Any,
    state: torch.Tensor,
    pass_index: int,
    counters: Counters | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One residual loop pass over the state it is handed; the loop's simple path."""
    gates = model.loop_gates
    assert gates is not None
    beta = gates(state, pass_index)
    inner = state
    every = max(int(getattr(model.config, "loop_gqa_every", 1)), 1)
    for block in model.blocks[model.loop_start : model.loop_end]:
        if every > 1 and getattr(block, "is_gqa", False) and pass_index % every:
            if counters is not None:
                counters.count("gqa_skipped")
            continue
        inner = block(inner, counters)
    write = beta if model.config.loop_contract == 1.0 else beta * model.config.loop_contract
    return fused.residual_scale(state, inner - state, write, counters), beta


def _cascade_report(
    model: Any,
    full: torch.Tensor,
    pass_index: int,
    on_pass: Any,
) -> None:
    """Hand the full-window state to the per-pass loss and its logger."""
    if on_pass is not None:
        on_pass(pass_index, full, None)
    if (
        model.config.loop_loss_weight or model.config.loop_self_distill
    ) and torch.is_grad_enabled():
        model.pass_states.append(full)


def _tick(grad: torch.Tensor, counters: Counters) -> torch.Tensor:
    counters.count("loop_bwd")
    return grad


def run_cascade(
    model: Any,
    h: torch.Tensor,
    counters: Counters | None,
    on_pass: Any,
) -> torch.Tensor:
    """Guaranteed passes for every token, then only the high-entropy minority repeats.

    THE SUBSET IS GATHERED, NOT MASKED. A pass of the loop is `[b, s, d] → [b, s, d]`,
    so the saving only materialises if the hard tokens leave the sequence axis. Each
    row's hard tokens are gathered into one shorter sequence, padded to `kda_chunk`
    (KDA refuses a window that does not tile its chunk; the padding sits after every
    real token, and causal attention and the KDA carry only read backwards, so the
    padded positions cannot change a real one). The repeated window therefore reads
    the hard-token subsequence with compacted positions, not the full prefix: it is
    a sparse-depth update, and BPB is the arbiter of how close it is to the dense loop.

    The easy tokens keep their guaranteed-pass state, and `cascade_stopped` reports
    how many there were. `loop_fwd` stays one count per extra pass, so the average
    passes per token is `1 + (tokens - stopped) / tokens * (loop_passes - 1)` for the
    default split of one.
    """
    config = model.config
    split = int(config.loop_depth_cascade)
    assert 1 <= split < model.loop_passes
    assert model.loop_gates is not None
    state = h
    for pass_index in range(split - 1):
        state, beta = _cascade_pass(model, state, pass_index, counters)
        if counters is not None:
            counters.count("loop_fwd")
            if beta.requires_grad:
                # torch types no `Tensor.register_hook`.
                beta.register_hook(lambda g: _tick(g, counters))  # type: ignore[no-untyped-call]
        _cascade_report(model, state, pass_index, on_pass)
    entropy = token_entropy(model, state)
    threshold = torch.quantile(entropy.reshape(-1).float(), float(config.cascade_easy_frac))
    easy = entropy <= threshold
    stopped = int(easy.sum())
    if counters is not None:
        counters.count("cascade_stopped", stopped)
    hard = ~easy
    rows = [hard[row].nonzero(as_tuple=True)[0] for row in range(h.shape[0])]
    if not any(row.numel() for row in rows):
        return state
    base = state
    tile = (
        max(int(config.kda_chunk), 1)
        if any(
            isinstance(getattr(block, "attn", None), KDA)
            for block in model.blocks[model.loop_start : model.loop_end]
        )
        else 1
    )
    subs: list[torch.Tensor | None] = []
    for row_index, row in enumerate(rows):
        count = int(row.numel())
        if count == 0:
            subs.append(None)
            continue
        sub = base[row_index : row_index + 1].index_select(1, row)
        pad = (-count) % tile
        subs.append(torch.nn.functional.pad(sub, (0, 0, 0, pad)) if pad else sub)
    for pass_index in range(split - 1, model.loop_passes - 1):
        pass_beta: torch.Tensor | None = None
        for row_index, _row in enumerate(rows):
            piece = subs[row_index]
            if piece is None:
                continue
            piece, pass_beta = _cascade_pass(model, piece, pass_index, counters)
            subs[row_index] = piece
        if counters is not None:
            counters.count("loop_fwd")
            if pass_beta is not None and pass_beta.requires_grad:
                # torch types no `Tensor.register_hook`.
                pass_beta.register_hook(lambda g: _tick(g, counters))  # type: ignore[no-untyped-call]
        full = base.clone()
        for row_index, row in enumerate(rows):
            piece = subs[row_index]
            if piece is not None:
                full[row_index, row] = piece[0, : int(row.numel())]
        state = full
        _cascade_report(model, full, pass_index, on_pass)
    return state


def halt_loss(
    model: Any,
    value: torch.Tensor,
    y: torch.Tensor,
    weights: torch.Tensor | None,
    chunk: int,
) -> torch.Tensor:
    """Train the exit head on the loss each pass actually saved."""
    if model.halt_head is None or len(model.pass_states) < 2:
        return value
    gains = []
    with torch.no_grad():
        for state in model.pass_states:
            flat = state.reshape(-1, model.config.d_model)
            gains.append(
                float(chunked_loss(model.head, flat, y.reshape(-1), weights=weights, chunk=chunk))
            )
    predicted = [
        torch.tanh(model.halt_head(state.reshape(-1, model.config.d_model))).mean()
        for state in model.pass_states[:-1]
    ]
    target = torch.tensor(
        [gains[i] - gains[i + 1] for i in range(len(gains) - 1)], device=value.device
    )
    penalty = torch.nn.functional.mse_loss(torch.stack(predicted), target)
    out: torch.Tensor = value + model.config.loop_halt_weight * penalty
    return out


def ramp(model: Any) -> int:
    """How many tokens ahead the last kept pass looks, given training progress.

    Starting every pass on the hardest target makes the early passes useless; ramping the
    stagger in gives the loop an easy version of the problem first and moves the horizon out
    as the model settles.
    """
    horizon: int = int(model.config.loop_passes) - 1
    total = max(model.config.loop_stagger_ramp, 0.0)
    if total <= 0.0 or horizon < 2:
        return horizon
    age = float(getattr(model, "training_step", 0))
    span = max(total * float(getattr(model, "training_total", 1) or 1), 1.0)
    step = min(age / span, 1.0)
    out: int = max(1, round(1 + (horizon - 1) * step))
    return out


def staggered(
    state: torch.Tensor, y: torch.Tensor, ahead: int, d_model: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pass `ahead` is asked for the token `ahead` steps further on.

    Every pass of a plain loop is asked for the same next token, so after the first pass it is
    re-deriving an answer it already has. Staggering gives each pass its own target: pass 1
    the next token, pass 2 the one after, and so on. One head, no new parameters.
    """
    flat = state[:, : state.shape[1] - ahead].reshape(-1, d_model)
    return flat, y[:, ahead:].reshape(-1)

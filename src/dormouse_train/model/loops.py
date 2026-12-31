"""Per-token write gates for the middle-layer loop.

The loop runs the block window `[loop_start, loop_end)` an extra `loop_passes - 1`
times. Each pass writes through a gate measured from the stream it is about to
change:

    beta_p(h) = clamp(sigmoid(W_p h + b_p + exposure), 0.05, 1)
    h        = h + beta_p (window(h) - h)

The floor keeps the write on the gradient's path even when the gate wants to close:
a gate clamped to zero never learns that closing cost it anything. `exposure` is a
non-parameter bias the trainer moves from `loop_bias_start` to `loop_bias_end` over
the run, so the model starts near one pass and grows into the extra work instead of
seeing a fully open loop at step 0.

`score()` is the unclamped probability. Adaptive inference compares it with a
threshold and stops when the pass would write almost nothing; `forward()` is the
clamped value the residual actually uses.
"""

from __future__ import annotations

import os
from typing import Any, cast

import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from torch import nn
from torch.utils.checkpoint import checkpoint

from . import fused
from .block import INIT_STD, Block
from .mod import MoDBlock
from .tape import TapeState
from .vision_encoder import marker_starts

__all__ = ["GATE_CEIL", "GATE_FLOOR", "LoopGates", "StreamExchange"]

__concepts__ = ("LoopGates", "StreamExchange")

GATE_FLOOR = 0.05
GATE_CEIL = 1.0

#: Width of the two-stream exchange's q/k/v; 64 keeps the coupling at ~0.2M numbers.
EXCHANGE_RANK = 64


class LoopGates(nn.Module):
    """One scalar write gate per token and extra pass, plus the curriculum bias."""

    #: Declared for the type checker: `register_buffer` returns nothing.
    exposure: torch.Tensor

    def __init__(self, d_model: int, passes: int) -> None:
        """Build `passes - 1` gates; weights start neutral and exposure starts closed."""
        super().__init__()
        if d_model < 1:
            raise LoudError(
                f"LoopGates(d_model={d_model})",
                "the gate reads the residual width, which must be positive",
            )
        if passes < 2:
            raise LoudError(
                f"LoopGates(passes={passes})",
                "a loop has at least one extra pass; 1 is the flat stack and builds no gate",
            )
        self.passes = passes
        self.gates = nn.ModuleList(nn.Linear(d_model, 1, bias=True) for _ in range(passes - 1))
        for gate in self.gates:
            linear = cast(nn.Linear, gate)
            nn.init.zeros_(linear.weight)
            nn.init.zeros_(linear.bias)
        self.register_buffer("exposure", torch.zeros(()))

    def set_exposure(self, bias: float) -> None:
        """Set the non-parameter logit bias the curriculum moves over the run."""
        self.exposure.fill_(bias)

    def score(self, h: torch.Tensor, pass_index: int) -> torch.Tensor:
        """`[batch, seq, 1]` unclamped write probability for one extra pass."""
        if not 0 <= pass_index < len(self.gates):
            raise LoudError(
                f"pass_index={pass_index} outside {len(self.gates)} gates",
                "one gate per extra pass",
            )
        return torch.sigmoid(self.gates[pass_index](h) + self.exposure)

    def forward(self, h: torch.Tensor, pass_index: int) -> torch.Tensor:
        """`[batch, seq, 1]` write fraction in `[GATE_FLOOR, GATE_CEIL]`."""
        return self.score(h, pass_index).clamp(GATE_FLOOR, GATE_CEIL)

    def extra_repr(self) -> str:
        """Print the pass count, the clamp and the current exposure."""
        return (
            f"passes={self.passes}, floor={GATE_FLOOR}, ceil={GATE_CEIL}, "
            f"exposure={float(self.exposure):.2f}"
        )


def pass_stream(
    model: Any,
    stream: torch.Tensor,
    counters: Counters | None,
    pass_index: int,
    *,
    carries: list[torch.Tensor | None] | None = None,
    checkpoint_blocks: bool = False,
) -> tuple[torch.Tensor, list[torch.Tensor | None] | None]:
    """One traversal of the looped window; the block map every pass form runs.

    `carries` is the scan's per-block recurrent state. When it is a list the blocks
    run through `Block.run`, the KDA state crosses the pass, and every block is
    checkpointed so a slice keeps one input instead of every activation. When it is
    None the pass runs the loop's configured form. The *policy* of a pass (gate
    blend, tape, halting, anchor) belongs to the caller; this is only what a pass
    does to the input it is handed, so the scan and the loop cannot drift apart.
    """
    start, end = model.loop_start, model.loop_end
    window = list(model.blocks[start:end])
    every = max(int(getattr(model.config, "loop_gqa_every", 1)), 1)
    out = stream
    if model.pass_signals is not None:
        #: The pass index is the input the block never had: it says which traversal this
        #: is, so the same weights can compute a different function.
        out = model.pass_signals.add_index(out, pass_index)
    new_carries: list[torch.Tensor | None] | None = None
    if carries is not None:
        new_carries = list(carries)
    for offset, block in enumerate(window):
        index = start + offset
        #: A closed block gate removes the call from every pass, not only the first:
        #: the state is passed through and no GEMM runs. An open gate is still
        #: multiplied by its straight-through mask, so the marginal value of the block
        #: in this pass reaches the gate that chose it.
        if model.selfcost is not None and not model.selfcost.block_executed(index):
            continue
        if every > 1 and getattr(block, "is_gqa", False) and pass_index % every:
            #: A full-attention layer skipped this pass: the linear layers still carry
            #: the state, and the KV work is halved.
            if counters is not None:
                counters.count("gqa_skipped")
            continue
        before = out
        if carries is not None:
            assert new_carries is not None
            state0 = carries[offset]
            if checkpoint_blocks and torch.is_grad_enabled():
                if counters is not None:
                    counters.count("ckpt_blocks")
                outcome = checkpoint(block.run, out, counters, state0, use_reentrant=False)
            else:
                outcome = block.run(out, counters, state0)
            out, new_carries[offset] = cast(tuple[torch.Tensor, torch.Tensor | None], outcome)
            if counters is not None and state0 is not None:
                #: The state crossed the seam: a scan whose carry was always None would
                #: be a short-window model with extra steps.
                counters.count("scan_carry")
        elif model.config.loop_form == "pure" and isinstance(block, Block):
            #: The extra passes must run the same skip-free map as the first one.
            #: `block(...)` is the residual stream, so one `x + ...` per pass would keep
            #: the identity term no matter what `loop_form` said.
            if checkpoint_blocks and torch.is_grad_enabled():
                out = cast(
                    torch.Tensor,
                    checkpoint(
                        lambda x, b=block: b.run_pure(x, counters)[0],
                        out,
                        use_reentrant=False,
                    ),
                )
            else:
                out = block.run_pure(out, counters)[0]
        elif isinstance(block, MoDBlock):
            out, aux = cast(tuple[torch.Tensor, torch.Tensor], block(out, counters))
            model._aux.append((aux, model.mod_aux_coef))
        elif checkpoint_blocks and torch.is_grad_enabled():
            out = cast(torch.Tensor, checkpoint(block, out, counters, use_reentrant=False))
        else:
            out = block(out, counters)
        if model.selfcost is not None and index > 0:
            #: The mask is exactly one in the forward, so this is the ungated value bit
            #: for bit; only the backward sees the gate's slope.
            out = out + (model.selfcost.block_mask(index) - 1.0) * (out - before)
    return out, new_carries


def run_loop(
    model: Any,
    h: torch.Tensor,
    counters: Counters | None,
    on_pass: Any,
    anchor: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run the middle window `loop_passes - 1` extra times, gate-blended.

    With `cascade_entropy_threshold`, pass 1 has already run in the caller and the
    mean per-token entropy over the whole window chooses the rest: below the
    threshold the loop finishes after one more pass (two total), above it runs the
    full budget. One scalar decision per batch, so no position is gathered.
    """
    gates = model.loop_gates
    assert gates is not None
    adaptive = model.adaptive_loop and not torch.is_grad_enabled()
    stop = model.config.loop_residual_stop
    history: list[torch.Tensor] = [h] if model.pass_attention is not None else []
    if model.config.loop_pass_mix:
        history = [h]
    limit = model.loop_passes - 1
    threshold = float(getattr(model.config, "cascade_entropy_threshold", 0.0))
    pass_count = 1
    if threshold:
        entropy = token_entropy(model, h)
        mean_entropy = float(entropy.mean())
        model.last_cascade_entropy = mean_entropy
        easy = mean_entropy < threshold
        if easy:
            #: The easy window still gets a second pass: a one-pass window has no
            #: gradient through the loop and the gates would never learn their job.
            limit = 1
        if counters is not None:
            counters.count("cascade_windows_easy", int(easy))
    for pass_index in range(limit):
        #: The execution gate reads the state the pass would start from. Below one half
        #: the pass is not run and none of its blocks are called, so the saved passes are
        #: real wall-clock. The gate still enters the cost, which is what trains it.
        exec_mask: torch.Tensor | float | None = None
        if model.selfcost is not None:
            pass_input = h
            exec_mask, run = model.selfcost.pass_gate(pass_index, h, counters)
            if not run:
                continue
        if stop and not torch.is_grad_enabled():
            #: Inference-only: a pass that moves the state by less than `stop` has
            #: converged for this token, and further passes would cost compute for
            #: no change. The host read is deliberate; a captured step never sees it.
            with torch.no_grad():
                before = h
        else:
            before = None
        score = gates.score(h, pass_index)
        beta = score.clamp(GATE_FLOOR, 1.0)
        if counters is not None:
            counters.count("loop_fwd")
            if beta.requires_grad:

                def _bwd(grad: torch.Tensor, c: Counters = counters) -> torch.Tensor:
                    c.count("loop_bwd")
                    return grad

                # torch 2.15 ships `Tensor.register_hook` without annotations.
                beta.register_hook(_bwd)
        start = h
        if model.pass_attention is not None:
            start = h + model.pass_attention(h, history)
        if model.config.loop_pass_mix:
            seen = torch.stack(history)
            weights = torch.tanh(model.pass_mix[pass_index, : len(history)])
            start = start + torch.tensordot(weights, seen, dims=1)
        if model.config.loop_pass_film:
            scale = 1.0 + 0.1 * torch.tanh(model.pass_scale[pass_index])
            start = start * scale + 0.1 * torch.tanh(model.pass_shift[pass_index])
        inner = start
        #: In the outer segment's replay every block is checkpointed again: without it the
        #: replay rebuilds all three blocks' saved tensors at once, and the segment saves
        #: forward memory without lowering the backward peak. `fp4` is here for the same
        #: reason as `fp8`: its outer store is one tensor, the peak is the replay.
        block_ckpt = (
            model.grad_checkpoint
            and torch.is_grad_enabled()
            and os.environ.get("DORMOUSE_LOOP_CHECKPOINT", "") in ("full", "fp8", "fp4")
        )

        def _run_pass(
            state: torch.Tensor,
            pass_index: int = pass_index,
            block_ckpt: bool = block_ckpt,
        ) -> torch.Tensor:
            """One traversal of the looped window from the state handed to the pass.

            `pass_index` is bound as a default: a checkpoint recomputes this function
            during backward, after the enclosing loop has moved the variable on. The
            overall index is one higher: the first traversal is pass 0.
            """
            out, _ = pass_stream(
                model,
                state,
                counters,
                pass_index + 1,
                checkpoint_blocks=block_ckpt,
            )
            return out

        #: A captured graph and the loop's recompute are separate paths; this switch is
        #: for a shared card where the uncaptured passes would not fit. The recompute is
        #: exact, so BPB is unchanged and only wall time moves. `full`, `fp8` and `fp4`
        #: replay these pass checkpoints from inside the one segment checkpoint, so the
        #: replay holds one pass input per pass, not every block's activations.
        mode = os.environ.get("DORMOUSE_LOOP_CHECKPOINT", "")
        loop_ckpt = (
            model.grad_checkpoint
            and torch.is_grad_enabled()
            and mode in ("1", "full", "fp8", "fp4")
            and not any(
                isinstance(block, MoDBlock)
                for block in model.blocks[model.loop_start : model.loop_end]
            )
        )
        if loop_ckpt and mode == "fp8":
            stored = start.to(torch.float8_e4m3fn)
            inner = checkpoint(
                lambda state, dtype=start.dtype: _run_pass(state.to(dtype)),
                stored,
                use_reentrant=False,
            )
        elif loop_ckpt:
            inner = checkpoint(_run_pass, start, use_reentrant=False)
        else:
            inner = _run_pass(start)
        if model.pass_signals is not None:
            #: The pass's own scale/shift or rank-4 delta, on the map's output and before
            #: the gate blend. Zero at step 0, so the identity check compares the same
            #: initial function for every arm.
            inner = model.pass_signals.after(inner, pass_index + 1)
        if model.config.loop_form == "krylov":
            #: Keep the norm and add only what the state does not already have.
            #: The component of the update along the state is removed, so a pass cannot
            #: re-derive the direction it came from; the state neither decays to a constant
            #: (measured on the pure form) nor compounds (measured on the residual form).
            unit = torch.nn.functional.normalize(h, dim=-1)
            along = (inner * unit).sum(dim=-1, keepdim=True)
            h = h + model.config.loop_krylov_step * (inner - along * unit)
        elif model.config.loop_form == "pure":
            #: The state is replaced, not added to. Without a normalisation the map drives
            #: the state to a constant within a thousand steps: measured cross-token std 0.0
            #: and one argmax over the whole sequence. Rescaling the output to unit RMS keeps
            #: the map bounded and keeps the state alive.
            if model.loop_omega is not None:
                #: Successive over-relaxation, one learned scalar per extra pass. This is
                #: the plain iteration at one; above one it extrapolates the map's own
                #: direction instead of letting it land on the fixed point.
                omega = model.loop_omega[pass_index].to(h.dtype)
                h = h + omega * (inner - h)
            else:
                h = model.norm(inner) if model.config.loop_pure_norm else inner
        else:
            write = beta if model.config.loop_contract == 1.0 else beta * model.config.loop_contract
            h = fused.residual_scale(h, inner - h, write, counters)
        if model.loop_anchor is not None and anchor is not None:
            #: Learned convex damping, one scalar per pass: the pass output and the window's
            #: input are mixed with weights that sum to one, so no weight rescaling is needed.
            lam = torch.sigmoid(model.loop_anchor[pass_index]).to(h.dtype)
            h = (1.0 - lam) * h + lam * anchor
        if not torch.is_grad_enabled():
            #: Eval-only: the running max the journal and the pass-curve probe read. Never
            #: read under grad, where the host sync would break a captured step.
            value = float(h.detach().abs().max())
            if value > model.state_absmax:
                model.state_absmax = value
        h = apply_tape(model, h, counters, pass_index)
        #: Pass `pass_index` here is the first extra pass at zero; the initial traversal
        #: wrote cell 0, so the overall index is one higher.
        h = apply_scratchpad(model, h, counters, pass_index + 1)
        if exec_mask is not None:
            #: One means the pass is unchanged, exactly; the difference term is zero in
            #: the forward and carries the task gradient in the backward.
            h = h + (exec_mask - 1.0) * (h - pass_input)
        pass_count = pass_index + 2
        if model.halt_head is not None and not torch.is_grad_enabled():
            #: Inference only: leave the loop when the next pass is predicted to save less
            #: than the threshold. The host read is deliberate; a captured step never sees it.
            with torch.no_grad():
                predicted = float(torch.tanh(model.halt_head(h.reshape(-1, h.shape[-1]))).mean())
            if predicted < model.config.loop_halt_threshold:
                break
        if before is not None:
            moved = float((h - before).norm() / (before.norm() + 1e-6))
            if moved < stop:
                break
        if model.config.loop_agree_stop < 1.0 and not torch.is_grad_enabled():
            #: Two consecutive passes that point the same way have converged for this token;
            #: the cosine is a cheaper and steadier signal than the residual norm alone.
            with torch.no_grad():
                cosine = torch.nn.functional.cosine_similarity(
                    h.reshape(-1, h.shape[-1]), start.reshape(-1, start.shape[-1]), dim=-1
                ).mean()
            if float(cosine) > model.config.loop_agree_stop:
                break
        if model.pass_attention is not None or model.config.loop_pass_mix:
            history.append(h)
        passes = pass_index + 1
        if on_pass is not None:
            on_pass(pass_index, h, None)
        if (
            model.config.loop_loss_weight or model.config.loop_self_distill
        ) and torch.is_grad_enabled():
            #: Keep the state so every pass can be scored, or taught by the settled one.
            model.pass_states.append(h)
        # The host read is for inference only: a training forward must not
        # synchronise, or a captured step cannot record the loop.
        if (
            adaptive
            and passes < model.loop_passes - 1
            and float(score.detach().mean()) < model.adaptive_threshold
        ):
            break
    model.last_cascade_passes = pass_count if threshold else None
    model.last_adaptive_passes = pass_count
    if threshold and counters is not None:
        counters.count("cascade_passes", pass_count)
    return h


def run_dual(
    model: Any,
    h: torch.Tensor,
    counters: Counters | None,
    on_pass: Any,
) -> torch.Tensor:
    """Run two states through `loop_passes // loop_streams` window passes, batched.

    The two streams share the block weights and every pass runs both in one call, so
    the step's sequential depth is `loop_passes // loop_streams`, not `loop_passes`.
    Halfway, `StreamExchange` lets each stream read the other at the same position.
    The state handed in is the window's input; this function performs the window's
    first pass too, because the first pass must serve both streams.

    `pass_index == 0` ends unnormalised, matching the plain loop where the outer
    traversal produced that state; every later pass is normalised like `run_loop`.
    """
    config = model.config
    mix = model.stream_exchange
    assert mix is not None
    streams = int(config.loop_streams)
    passes = max(1, model.loop_passes // streams)
    exchange_after = passes // 2
    batch, seq, d_model = h.shape
    x = h.unsqueeze(0).expand(streams, batch, seq, d_model).contiguous() + mix.offset.view(
        streams, 1, 1, d_model
    )
    flat = x.reshape(streams * batch, seq, d_model)
    every = max(int(getattr(config, "loop_gqa_every", 1)), 1)
    loop_ckpt = model.grad_checkpoint and torch.is_grad_enabled()
    combined = flat[:batch]
    for pass_index in range(passes):
        gates = model.loop_gates
        beta = None if pass_index == 0 or gates is None else gates(flat, pass_index - 1)

        def _run_pass(state: torch.Tensor, pass_index: int = pass_index) -> torch.Tensor:
            out = state
            for block in model.blocks[model.loop_start : model.loop_end]:
                if every > 1 and getattr(block, "is_gqa", False) and pass_index % every:
                    if counters is not None:
                        counters.count("gqa_skipped")
                    continue
                if config.loop_form == "pure" and isinstance(block, Block):
                    out = block.run_pure(out, counters)[0]
                else:
                    out = block(out, counters)
            return out

        inner = checkpoint(_run_pass, flat, use_reentrant=False) if loop_ckpt else _run_pass(flat)
        if counters is not None:
            counters.count("loop_fwd")
            if loop_ckpt:
                #: The dual path has no outer traversal to checkpoint, so the flag's
                #: proof is the per-pass segment itself.
                counters.count("ckpt_blocks")
            if inner.requires_grad:
                inner.register_hook(  # type: ignore[no-untyped-call]
                    lambda grad, c=counters: c.count("loop_bwd") or grad
                )
        if config.loop_form == "pure":
            flat = inner if pass_index == 0 else model.norm(inner)
        elif beta is None:
            flat = inner
        else:
            write = beta if config.loop_contract == 1.0 else beta * config.loop_contract
            flat = fused.residual_scale(flat, inner - flat, write, counters)
        x = flat.view(streams, batch, seq, d_model)
        if pass_index + 1 == exchange_after:
            x = mix(x)
        combined = mix.combine(x)
        flat = x.reshape(streams * batch, seq, d_model)
        if on_pass is not None:
            on_pass(pass_index, combined, None)
        if (config.loop_loss_weight or config.loop_self_distill) and torch.is_grad_enabled():
            model.pass_states.append(combined)
    return cast(torch.Tensor, combined)


def token_entropy(model: Any, hidden: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    """Per-token entropy of `head(norm(hidden))`, as a routing signal.

    No gradient is kept: the selection is a fixed quantile, and a pass-1 head graph
    would hold `[tokens, vocab]` logits for the backward. Chunked so the probe does
    not build the full-vocabulary tensor in one allocation.
    """
    rows = hidden.reshape(-1, hidden.shape[-1])
    span = max(1, min(int(chunk), rows.shape[0]))
    out = hidden.new_zeros((rows.shape[0],), dtype=torch.float32)
    with torch.no_grad():
        scored = model.norm(rows.detach())
        for start in range(0, rows.shape[0], span):
            logits = model.head(scored[start : start + span]).float()
            log_probs = torch.log_softmax(logits, dim=-1)
            out[start : start + span] = -(log_probs.exp() * log_probs).sum(dim=-1)
    return out.reshape(hidden.shape[0], hidden.shape[1])


def pass_map(model: Any, hidden: torch.Tensor) -> torch.Tensor:
    """One traversal of the looped window as a pure map, gates bypassed."""
    out = hidden
    for block in model.blocks[model.loop_start : model.loop_end]:
        method = getattr(block, "run_pure", None)
        out = method(out)[0] if method is not None else block(out)
    return out


def measure_lipschitz(model: Any, device: torch.device, eps: float = 1e-3, seed: int = 0) -> float:
    """One forward finite difference of the window map, on a fixed probe state."""
    with torch.no_grad():
        torch.manual_seed(seed)
        length = min(32, model.config.seq_len)
        hidden = torch.randn(1, length, model.config.d_model, device=device) * 0.5
        direction = torch.randn_like(hidden)
        direction = direction / (direction.norm() + 1e-12)
        first = pass_map(model, hidden)
        second = pass_map(model, hidden + eps * direction)
        return float((second - first).norm() / eps)


def calibrate_lipschitz(model: Any, target: float, device: torch.device) -> float:
    """Scale every looped block's output so the measured map sits at `target`."""
    measured = measure_lipschitz(model, device)
    if measured <= 1e-6:
        return measured
    factor = min(1.0, target / measured)
    if factor < 1.0:
        for block in model.blocks[model.loop_start : model.loop_end]:
            if hasattr(block, "pure_scale"):
                block.pure_scale *= factor ** (1.0 / max(1, model.loop_end - model.loop_start))
    return measured


class PassAttention(nn.Module):
    """Let each pass read the whole trajectory, not only the state it was handed.

    A fixed-point iteration that uses only the last iterate converges linearly; using the
    history is what Anderson acceleration does, and here it is one small attention over at
    most `loop_passes` states, so the cost is eight vectors of `d_model` per position.
    """

    def __init__(self, d_model: int) -> None:
        """Four projections, no bias: the mixing must be scale-free at init."""
        super().__init__()
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, hidden: torch.Tensor, history: list[torch.Tensor]) -> torch.Tensor:
        """`hidden [b, s, d]` plus a read of `history`; zero at init, so the loop is unchanged."""
        if not history:
            return hidden.new_zeros(hidden.shape)
        query = self.q(hidden).unsqueeze(2)
        keys = torch.stack([self.k(state) for state in history], dim=2)
        values = torch.stack([self.v(state) for state in history], dim=2)
        scores = (query * keys).sum(-1) / (hidden.shape[-1] ** 0.5)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)
        return cast(torch.Tensor, self.out((weights * values).sum(dim=2)))


class StreamExchange(nn.Module):
    """Couple the two loop streams: a 2-way attention at every position.

    Each stream queries the pair and reads a low-rank value (`d -> rank -> d`), so the
    exchange costs no sequence-axis work. `offset` breaks the symmetry of two streams
    that start from the same embedding: with identical inputs every block would apply
    the same function twice and the pair would stay identical for the whole run. The
    gate mixes the pair into the one state the head reads; zero-init makes the output
    their mean at step 0, so the first pass sees the plain window.
    """

    def __init__(self, d_model: int, streams: int, rank: int = EXCHANGE_RANK) -> None:
        """Four low-rank projections, the stream offset and the output gate."""
        super().__init__()
        self.streams = streams
        self.rank = rank
        self.q = nn.Linear(d_model, rank, bias=False)
        self.k = nn.Linear(d_model, rank, bias=False)
        self.v = nn.Linear(d_model, rank, bias=False)
        self.out = nn.Linear(rank, d_model, bias=False)
        for layer in (self.q, self.k, self.v):
            nn.init.normal_(layer.weight, std=INIT_STD)
        nn.init.zeros_(self.out.weight)
        self.offset = nn.Parameter(torch.zeros(streams, d_model))
        nn.init.normal_(self.offset[1:], std=INIT_STD)
        self.gate = nn.Linear(d_model, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`[streams, batch, seq, d]` plus each stream's read of the other, same shape."""
        query = self.q(x)
        key = self.k(x)
        value = self.v(x)
        scores = torch.einsum("ibsd,jbsd->ijbs", query, key) * self.rank**-0.5
        weights = torch.softmax(scores, dim=0)
        mixed = torch.einsum("ijbs,jbsd->ibsd", weights, value)
        return cast(torch.Tensor, x + self.out(mixed))

    def combine(self, x: torch.Tensor) -> torch.Tensor:
        """The gate-weighted mean of the streams: `[streams, b, s, d] -> [b, s, d]`."""
        gate = torch.sigmoid(self.gate(x))
        return (gate * x).sum(dim=0) / gate.sum(dim=0)


def distill(
    head: torch.nn.Module, teacher: torch.Tensor, student: torch.Tensor, chunk: int
) -> torch.Tensor:
    """Mean KL from the settled pass to an earlier one, over token chunks."""
    #: The caller keeps `pass_states` at [batch, seq, d] while the final state is [batch*seq, d];
    #: both are flattened here so the chunk slices rows of the same axis for every batch item.
    if teacher.dim() == 3:
        teacher = teacher.reshape(-1, teacher.shape[-1])
    if student.dim() == 3:
        student = student.reshape(-1, student.shape[-1])
    total = teacher.new_zeros(())
    tokens = 0
    for start in range(0, teacher.shape[0], chunk):
        t = teacher[start : start + chunk]
        s = student[start : start + chunk]
        total = total + torch.nn.functional.kl_div(
            torch.log_softmax(head(s), dim=-1),
            torch.softmax(head(t), dim=-1),
            reduction="sum",
        )
        tokens += t.shape[0]
    return total / tokens


def project_vision(
    model: Any,
    h: torch.Tensor,
    vision: torch.Tensor | None,
    counters: Any,
) -> torch.Tensor:
    """Replace the leading placeholder embeddings with projected features."""
    projector = model.projector
    assert projector is not None
    if vision is None:
        raise LoudError(
            f"model.vision is on with {model.vision_tokens} placeholders, "
            "but no vision features were passed",
            "pass vision [batch, vision_tokens, d_model], or set model.vision = false",
        )
    want = (h.shape[0], model.vision_tokens, model.config.d_model)
    if tuple(vision.shape) != want:
        raise LoudError(
            f"vision features have shape {tuple(vision.shape)}, the placeholders want {want}",
            "features are [batch, vision_tokens, d_model] in the model's d_model",
        )
    placeholders = h[:, : model.vision_tokens]
    merged = projector(torch.cat((placeholders, vision.to(h.dtype)), dim=-1))
    if counters is not None:
        counters.count("vision_tokens", model.vision_tokens * h.shape[0])
    return torch.cat((merged, h[:, model.vision_tokens :]), dim=1)


def insert_vision_encoder(
    model: Any,
    ids: torch.Tensor,
    h: torch.Tensor,
    images: torch.Tensor | None,
    counters: Any,
) -> torch.Tensor:
    """Write encoder outputs over the patch span after each row's `<|image|>` marker.

    The marker keeps its own embedding; the `num_patches` positions after it are the
    raster patch tokens (their ids are placeholder 0s from the collator, overwritten
    here). Counting rule: `vision_tokens` counts patch positions only, 1024 per row
    at the design point — the marker is a real vocab token and is not counted.
    """
    encoder = model.vision_encoder
    assert encoder is not None
    marker = int(model.config.vision_marker)
    patches = int(encoder.num_patches)
    if images is None:
        raise LoudError(
            f"model.vision_encoder is on (marker {marker}, {patches} patches), "
            "but no images were passed",
            "pass images [batch, patches, 3*patch*patch] in [-1, 1] "
            "(vision_encoder.patchify), or set model.vision_encoder = false",
        )
    counts = (ids == marker).sum(dim=1)
    if int(counts.min()) != 1 or int(counts.max()) != 1:
        raise LoudError(
            f"vision rows need exactly one marker {marker}, got counts {counts.tolist()}",
            "one <|image|> per row in v1; the span length is fixed by the encoder",
        )
    starts = marker_starts(ids, marker)
    if int(starts.max()) + 1 + patches > h.shape[1]:
        raise LoudError(
            f"the {patches}-patch span after the marker at {int(starts.max())} "
            f"exceeds the {h.shape[1]}-wide window",
            "widen seq_len or drop the image",
        )
    try:
        encoded = encoder(images)
    except ValueError as error:
        raise LoudError(
            str(error), "images are [batch, patches, 3*patch*patch] in [-1, 1]"
        ) from error
    if encoded.shape[0] != h.shape[0]:
        raise LoudError(
            f"images have batch {encoded.shape[0]}, the rows want {h.shape[0]}",
            "one image per row",
        )
    index = starts.unsqueeze(1) + 1 + torch.arange(patches, device=h.device).unsqueeze(0)
    if counters is not None:
        counters.count("vision_tokens", patches * h.shape[0])
    return h.scatter(1, index.unsqueeze(-1).expand(-1, -1, h.shape[-1]), encoded.to(h.dtype))


def _apply_content_tape(
    model: Any, h: torch.Tensor, counters: Counters | None, pass_index: int = 0
) -> torch.Tensor:
    """Shared-bank tape step (`tape_address_mode="content"`).

    One bank per sequence, not per position: position s writes cell s through the
    tape's existing erase/add projections (`Tape.write_sequential`), then every
    position reads all causally visible cells by cosine content
    (`Tape.read_all`, cells <= the query position only, so no future token can
    shape an earlier output). The read joins the state through the stock
    `Tape.visible` scaling named by `tape_read_mode`. This is the proto's
    `apply_content_tape` (`tools/tape_reverse_proto.py`) with the production
    scaling and checkpointing kept: counted per token query like the proto's
    `read_all` convention, unlike the stock path's one count per pass.
    """
    if h.ndim != 3:
        raise LoudError(
            f"content tape needs a [batch, seq, width] hidden stream, got shape {tuple(h.shape)}",
            "the shared bank is one per sequence; flatten leading axes before the loop",
        )

    def _step(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One sequential write and causal content read on the shared bank."""
        cells = model.tape.write_sequential(value)
        read = model.tape.read_all(cells, value)
        alpha = 1.0
        tape_alpha = getattr(model, "tape_alpha", None)
        if tape_alpha is not None:
            alpha = tape_alpha[pass_index].to(value.dtype)
        read = model.tape.visible(value, read, mode=model.tape_read_mode, alpha=alpha)
        return value + read, cells

    if model.grad_checkpoint and torch.is_grad_enabled():
        out, cells = checkpoint(_step, h, use_reentrant=False)
    else:
        out, cells = _step(h)
    model.tape_state = TapeState(
        cells=cells,
        head=torch.zeros(cells.shape[0], cells.shape[1], device=h.device, dtype=h.dtype),
    )
    if counters is not None:
        seq = int(h.shape[1])
        counters.count("tape_write", seq)
        counters.count("tape_read", seq)
        counters.count("tape_content_reads", seq)
    return out


def apply_tape(
    model: Any, h: torch.Tensor, counters: Counters | None, pass_index: int = 0
) -> torch.Tensor:
    """One tape step between loop passes, addressed per position.

    A token keeps its own cell across passes, so intermediate results live outside the
    `d_model` numbers of the state itself. With `tape_address_mode="content"` the
    step is instead `_apply_content_tape`: one shared bank per sequence, written
    sequentially and read causally by content.
    """
    if model.tape is None:
        return h
    mode = getattr(model, "tape_address_mode", None) or getattr(model.tape, "address_mode", "shift")
    if mode == "content":
        return _apply_content_tape(model, h, counters, pass_index)
    shape = h.shape
    flat = h.reshape(-1, shape[-1])
    state = model.tape_state
    if state is None:
        state = model.tape.init(flat.shape[0], h.device, h.dtype)

    def _step(
        cells: torch.Tensor, head: torch.Tensor, value: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One move/write/read on the cell bank; the state is an explicit input.

        Keeping it explicit is what lets the step be checkpointed: a recompute during
        backward gets the same incoming cells instead of the module's final state.
        """
        current = TapeState(cells=cells, head=head)
        weights = model.tape.move(current, value)
        written = model.tape.write(current, weights, value)
        read = model.tape.read(written, weights)
        alpha = 1.0
        if model.tape_alpha is not None:
            alpha = model.tape_alpha[pass_index].to(h.dtype)
        read = model.tape.visible(value, read, mode=model.tape_read_mode, alpha=alpha)
        return value + read, written.cells, written.head

    if model.grad_checkpoint and torch.is_grad_enabled():
        #: The tape saves four cells-sized intermediates per pass; retaining them for
        #: seven passes is what takes a 16 GiB card out. Recompute is exact.
        flat, cells, head = checkpoint(_step, state.cells, state.head, flat, use_reentrant=False)
    else:
        flat, cells, head = _step(state.cells, state.head, flat)
    model.tape_state = TapeState(cells=cells, head=head)
    if counters is not None:
        counters.count("tape_write")
        counters.count("tape_read")
    out: torch.Tensor = flat.reshape(shape)
    return out


def apply_scratchpad(
    model: Any, h: torch.Tensor, counters: Counters | None, pass_index: int
) -> torch.Tensor:
    """Write this pass's state to its cell and add the previous pass's entry back.

    The write is the result the block just produced and the read is the entry pass
    `pass_index - 1` wrote, so the two addresses differ by exactly one. Pass t is handed
    the output of pass t-1 plus the output of pass t-2; it is never handed the tensor its
    own block map was applied to, which is the fixed point the loop falls into.

    The read is a tensor from the previous pass, so the backward crosses passes through
    it as well: the extra depth is trainable, not a detached cache.
    """
    pad = model.scratch
    if pad is None:
        return h
    state = model.scratch_state
    if state is None:
        state = pad.init()
        model.scratch_state = state
    shape = h.shape
    flat = h.reshape(-1, shape[-1])
    pad.write(state, pass_index, flat)
    if counters is not None:
        counters.count("scratch_write")
    previous = pad.read(state, pass_index - 1)
    if previous is None:
        return h
    flat = flat + previous
    if counters is not None:
        counters.count("scratch_read")
    out: torch.Tensor = flat.reshape(shape)
    return out

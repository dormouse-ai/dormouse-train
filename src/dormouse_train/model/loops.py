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

from typing import Any, cast

import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from torch import nn

from dormouse_train.model.loss import chunked_loss

from . import fused
from .mod import MoDBlock

__all__ = ["GATE_CEIL", "GATE_FLOOR", "LoopGates"]

GATE_FLOOR = 0.05
GATE_CEIL = 1.0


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


def run_loop(
    model: Any,
    h: torch.Tensor,
    counters: Counters | None,
    on_pass: Any,
) -> torch.Tensor:
    """Run the middle window `loop_passes - 1` extra times, gate-blended."""
    gates = model.loop_gates
    assert gates is not None
    adaptive = model.adaptive_loop and not torch.is_grad_enabled()
    stop = model.config.loop_residual_stop
    history: list[torch.Tensor] = [h] if model.pass_attention is not None else []
    if model.config.loop_pass_mix:
        history = [h]
    for pass_index in range(model.loop_passes - 1):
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
        for block in model.blocks[model.loop_start : model.loop_end]:
            if isinstance(block, MoDBlock):
                inner, aux = cast(tuple[torch.Tensor, torch.Tensor], block(inner, counters))
                model._aux.append((aux, model.mod_aux_coef))
            else:
                inner = block(inner, counters)
        if model.config.loop_form == "pure":
            #: The state is replaced, not added to: this is the form whose Jacobian can
            #: be bounded below one, because it does not carry the identity term.
            h = inner
        else:
            write = beta if model.config.loop_contract == 1.0 else beta * model.config.loop_contract
            h = fused.residual_scale(h, inner - h, write, counters)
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
        if model.pass_attention is not None or model.config.loop_pass_mix:
            history.append(h)
        passes = pass_index + 1
        if on_pass is not None:
            on_pass(pass_index, h)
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
    return h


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


def distill(
    head: torch.nn.Module, teacher: torch.Tensor, student: torch.Tensor, chunk: int
) -> torch.Tensor:
    """Mean KL from the settled pass to an earlier one, over token chunks."""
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


def patch_loss(
    model: Any,
    x: torch.Tensor,
    y: torch.Tensor,
    counters: Any,
    chunk: int | None,
) -> torch.Tensor:
    """Encode each patch, run the global stack over patches, decode the next patch.

    The encoder sees every byte of a patch, so no input is thrown away. The decoder predicts
    all bytes of the following patch in one pass with a causal mask, so byte `j` conditions on
    bytes `< j` without a serial loop. The global stack between them is the looped block and
    may take any number of passes.
    """
    size = model.config.patch_size
    batch, length = x.shape
    patches = length // size
    content = x[:, : patches * size].reshape(batch, patches, size)

    positions = model.local_encoder(content)
    #: The first byte gives the position its identity through the embedding; the encoded
    #: patch is added to it, so every byte of the patch reaches the global stack.
    hidden = model.norm(model._hidden(content[:, :, 0], counters, None, None) + positions)
    step = model.loss_chunk if chunk is None else chunk

    targets = content[:, 1:]
    logits = model.local_decoder(hidden[:, : targets.shape[1]], targets)
    total: torch.Tensor = hidden.new_zeros(())
    for slot in range(size):
        piece = chunked_loss(
            _flat_head(model),
            logits[:, :, slot].reshape(-1, logits.shape[-1]),
            targets[:, :, slot].reshape(-1),
            chunk=step,
        )
        total = total + piece
    for aux, coefficient in model._aux:
        total = total + coefficient * aux
    out: torch.Tensor = total / size
    return out


class _Identity(nn.Module):
    """The decoder already produced logits; this keeps `chunked_loss` on the same path."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def _flat_head(model: Any) -> nn.Module:
    """A head that passes decoder logits through unchanged."""
    if not hasattr(model, "_identity_head"):
        model._identity_head = _Identity()
    head: nn.Module = model._identity_head
    return head

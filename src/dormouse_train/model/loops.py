"""Per-token write gates for the middle-layer loop.

The loop runs the block window `[loop_start, loop_end)` an extra `loop_passes - 1`
times, each pass writing through a gate measured from the stream it is about to
change:

    beta_p(h) = clamp(sigmoid(W_p h + b_p + exposure), 0.05, 1)
    h        = h + beta_p (window(h) - h)

The floor keeps the write on the gradient's path. `exposure` is a non-parameter bias
the trainer moves from `loop_bias_start` to `loop_bias_end`. `score()` is the
unclamped probability; `forward()` is the clamped value the residual uses.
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

__all__ = ["ANCHOR_RANK", "GATE_CEIL", "GATE_FLOOR", "GATE_RANK", "AttnResLoop", "LoopGates"]

__concepts__ = ("LoopGates", "AttnResLoop")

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


#: Bottleneck width of the cross-loop gate (`P in R^{64 x 2d}`, PAPER formula).
GATE_RANK = 64
#: Rank of the FERN anchor's low-rank `W_h` (`d x 64` then `64 x d` per loop site).
ANCHOR_RANK = 64


def _rms(x: torch.Tensor) -> torch.Tensor:
    """Per-token RMS in fp32, `[..., 1]`; the shared eps of every norm here."""
    return torch.sqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)


def _vhat(v: torch.Tensor) -> torch.Tensor:
    """`v / RMS(v)` in fp32 (the depth-mix normalisation, PAPER)."""
    return v.float() / _rms(v)


def _plain_rmsnorm(x: torch.Tensor) -> torch.Tensor:
    """Gain-free RMSNorm in fp32: the gate reads `RMSNorm(x)`, not a learned norm."""
    return x.float() / _rms(x)


def _mix(q: torch.Tensor, candidates: list[torch.Tensor]) -> torch.Tensor:
    """`sum_j alpha_j vhat_j`, `alpha = softmax(q^T vhat_j / sqrt(d))` per token."""
    hats = [_vhat(v) for v in candidates]
    qf = q.float()
    scores = torch.stack([(hat * qf).sum(dim=-1) for hat in hats], dim=-1)
    alpha = torch.softmax(scores / qf.numel() ** 0.5, dim=-1)
    out = hats[0] * alpha[..., 0:1]
    for index, hat in enumerate(hats[1:], start=1):
        out = out + hat * alpha[..., index : index + 1]
    return out.to(candidates[0].dtype)


class AttnResLoop(nn.Module):
    """AttnRes depth reads + gated cross-loop message for the loop arms.

    Per sublayer site a learned depth query mixes the completed block sums
    and the current block's running sum; in loop layers a second query mixes
    the previous pass's block sums into a message `m`, admitted through
    `x' = kappa x + gamma m` with `z = P[RMSNorm(x); RMSNorm(m)]`,
    `kappa = 1 - tanh(Fz)`, `gamma = tanh(Gz)` (PAPER formulas).

    Init: depth/cross queries zero (uniform mix), `P` small-random
    (std 0.02 from the ambient RNG the trainer seeds before build), `F = G =
    0` exactly, so `gamma == 0` and `kappa == 1` at init and the message is
    blocked while gradients to `F`/`G` (through a nonzero `z`) are not.
    All-zero `P` too would deadlock both. The optional FERN anchor frames
    each previous-pass sum per site as `s = x0 + RMS(x0) * Wh RMSNorm(v)`
    with low-rank `Wh` (rank `ANCHOR_RANK`), both factors small-random
    (std 0.02); `s(alpha v) = s(v)`, so the message scale is set by the
    prelude anchor `x0`, not by the carried state. At init `gamma == 0`
    still blocks the framed message, so the P1-twin identity holds for the
    anchor arm too (it need not, per the task, but it does).

    Deviations forced by the allowed file set: the attn-Q/K/V cross-loop
    readers collapse to one attn-input reader, because separate Q/K/V
    mixing would edit `gqa.py`/`kda.py`; the mixed stream feeds `norm1`, so
    Q, K and V all read the gated mixture. Readers are raw `nn.Parameter`
    tensors, never `nn.Linear`, so the block ternarisation cannot reach
    them (QAT exclusion by construction).
    """

    def __init__(
        self,
        d_model: int,
        loop_layers: int,
        coda_layers: int,
        *,
        anchor: bool = False,
    ) -> None:
        """Build depth readers for loop+coda layers, message gates for loop layers."""
        super().__init__()
        if d_model < 1 or loop_layers < 1:
            raise LoudError(
                f"AttnResLoop(d_model={d_model}, loop_layers={loop_layers})",
                "the loop window and the residual width must be positive",
            )
        self.d_model = d_model
        self.loop_layers = loop_layers
        self.coda_layers = coda_layers
        self.anchor = anchor
        #: [attnres layer, sublayer, d]; zero = uniform depth mix at init.
        self.depth_q = nn.Parameter(torch.zeros(loop_layers + coda_layers, 2, d_model))
        #: Final-output reader over v0..v4.
        self.final_q = nn.Parameter(torch.zeros(d_model))
        #: [loop layer, sublayer, d]; zero = uniform message mix at init.
        self.cross_u = nn.Parameter(torch.zeros(loop_layers, 2, d_model))
        #: Gate bottleneck; P small-random, F/G exactly zero (see class docstring).
        self.gate_P = nn.Parameter(torch.empty(loop_layers, 2, GATE_RANK, 2 * d_model))
        nn.init.normal_(self.gate_P, std=0.02)
        self.gate_F = nn.Parameter(torch.zeros(loop_layers, 2, d_model, GATE_RANK))
        self.gate_G = nn.Parameter(torch.zeros(loop_layers, 2, d_model, GATE_RANK))
        self.anchor_down: nn.Parameter | None
        self.anchor_up: nn.Parameter | None
        if anchor:
            self.anchor_down = nn.Parameter(torch.empty(loop_layers, 2, d_model, ANCHOR_RANK))
            nn.init.normal_(self.anchor_down, std=0.02)
            self.anchor_up = nn.Parameter(torch.empty(loop_layers, 2, ANCHOR_RANK, d_model))
            nn.init.normal_(self.anchor_up, std=0.02)
        else:
            self.anchor_down = None
            self.anchor_up = None

    def read_segment(
        self,
        attnres_layer: int,
        loop_layer: int,
        sublayer: int,
        has_prev: int,
        running: torch.Tensor,
        x0: torch.Tensor,
        prev0: torch.Tensor,
        prev1: torch.Tensor,
        *base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One sublayer's depth read plus gated message, as one checkpointable segment.

        `prev0`/`prev1` are the previous pass's two block sums (zeros when
        `has_prev` is 0); `loop_layer` -1 means no message site (coda). The
        training path checkpoints this so the fp32 mixes are recomputed in
        the backward instead of saved per site; `gamma` is returned for
        device-side telemetry accumulated by the caller outside the segment
        (replay must not re-count). No counters are touched in here.
        """
        stream = _mix(self.depth_q[attnres_layer, sublayer], [*base, running])
        gamma = stream.new_zeros((), dtype=torch.float32)
        if loop_layer >= 0 and has_prev:
            stream, got = self.gated_input(loop_layer, sublayer, stream, [prev0, prev1], x0, None)
            assert got is not None
            gamma = got
        return stream, gamma

    def depth_input(
        self, attnres_layer: int, sublayer: int, candidates: list[torch.Tensor]
    ) -> torch.Tensor:
        """Depth-mixed stream for one sublayer of a loop or coda layer."""
        return _mix(self.depth_q[attnres_layer, sublayer], candidates)

    def final_input(self, candidates: list[torch.Tensor]) -> torch.Tensor:
        """Depth mix over v0..v4 for the output reader."""
        return _mix(self.final_q, candidates)

    def _frame(
        self, loop_layer: int, sublayer: int, v: torch.Tensor, x0: torch.Tensor
    ) -> torch.Tensor:
        """FERN anchor framing of one previous-pass sum (scale-invariant in `v`)."""
        assert self.anchor_down is not None and self.anchor_up is not None
        down = self.anchor_down[loop_layer, sublayer].float()
        up = self.anchor_up[loop_layer, sublayer].float()
        framed = _plain_rmsnorm(v) @ down @ up
        return (x0.float() + _rms(x0) * framed).to(v.dtype)

    def gated_input(
        self,
        loop_layer: int,
        sublayer: int,
        x_mix: torch.Tensor,
        prev_sums: list[torch.Tensor] | None,
        x0: torch.Tensor,
        counters: Counters | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """`kappa x + gamma m` for passes >= 2; identity on pass 1 (`prev_sums` None).

        Returns `(x', gamma)` with `gamma` fp32 on `x_mix`'s device; the
        caller accumulates telemetry on device (no host read here).
        """
        if prev_sums is None:
            return x_mix, None
        if counters is not None:
            counters.count("attnres_msg")
        framed = (
            [self._frame(loop_layer, sublayer, v, x0) for v in prev_sums]
            if self.anchor
            else prev_sums
        )
        message = _mix(self.cross_u[loop_layer, sublayer], framed)
        pair = torch.cat(
            [_plain_rmsnorm(x_mix), _plain_rmsnorm(message)], dim=-1
        )  # [B, S, 2d] fp32
        z = pair @ self.gate_P[loop_layer, sublayer].float().T  # [B, S, 64]
        gamma = torch.tanh(z @ self.gate_G[loop_layer, sublayer].float().T)
        kappa = 1.0 - torch.tanh(z @ self.gate_F[loop_layer, sublayer].float().T)
        mixed_f = kappa * x_mix.float() + gamma * message.float()
        return mixed_f.to(x_mix.dtype), gamma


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
    blend, halting, anchor) belongs to the caller; this is only what a pass
    does to the input it is handed, so the scan and the loop cannot drift apart.
    """
    start, end = model.loop_start, model.loop_end
    window = list(model.blocks[start:end])
    out = stream
    new_carries: list[torch.Tensor | None] | None = None
    if carries is not None:
        new_carries = list(carries)
    for offset, block in enumerate(window):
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
        elif checkpoint_blocks and torch.is_grad_enabled():
            out = cast(torch.Tensor, checkpoint(block, out, counters, use_reentrant=False))
        else:
            out = block(out, counters)
    return out, new_carries


def run_loop(
    model: Any,
    h: torch.Tensor,
    counters: Counters | None,
    on_pass: Any,
) -> torch.Tensor:
    """Run the middle window `loop_passes - 1` extra times, gate-blended."""
    gates = model.loop_gates
    assert gates is not None
    for pass_index in range(model.loop_passes - 1):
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
        #: In the outer segment's replay every block is checkpointed again: without it the
        #: replay rebuilds all blocks' saved tensors at once, and the segment saves forward
        #: memory without lowering the backward peak. `fp4` is here for the same reason as
        #: `fp8`: its outer store is one tensor, the peak is the replay.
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
        h = fused.residual_scale(h, inner - h, beta, counters)
        if not torch.is_grad_enabled():
            #: Eval-only: the running max the journal and the pass-curve probe read. Never
            #: read under grad, where the host sync would break a captured step.
            value = float(h.detach().abs().max())
            if value > model.state_absmax:
                model.state_absmax = value
        if on_pass is not None:
            on_pass(pass_index, h, None)
    return h

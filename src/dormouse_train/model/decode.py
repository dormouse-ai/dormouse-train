"""Incremental single-sequence decode: prefill once, then one token per step.

`generate` re-runs the whole window for every token, so a 2048-token answer costs
2048 forwards per token. A decoder is a causal sequence model: after the prefill the
only new information is one token, and everything the stack needs from the past is
either a recurrent KDA state or a GQA key/value pair. Both are carried here.

The loop passes are the subtle part. Pass `p` is its own causal transform over the
token positions, so it needs its own state: a KDA state per (pass, block) and a KV
pool per (pass, block). Carrying them across tokens is exact, not an approximation:
block `b` in pass `p` reads the same input at position `t` whichever way the tokens
were fed.

The step has no host read, so it captures into one CUDA graph and replays as a
single launch-train.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F
from dormouse_core.errors import LoudError

from dormouse_train.model import fused
from dormouse_train.model.gqa import GQA
from dormouse_train.model.kda import KDA
from dormouse_train.model.loops import GATE_FLOOR

if TYPE_CHECKING:
    from dormouse_train.model.model import DormouseModel

#: Additive attention mask for a position the sequence has not reached. Finite, so a
#: fully masked row could only ever come out as a uniform distribution, never a NaN.
MASK = -1e30


class _KDAState:
    """The carried `S` of one KDA slot in one pass, plus the short-conv history."""

    __slots__ = ("S", "conv")

    def __init__(
        self,
        kda: KDA,
        device: torch.device | str,
        batch: int = 1,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        #: The recurrence stays fp32 for a half-precision model so it does not round
        #: the decay; a full-precision model keeps its own dtype.
        state_dtype = torch.float32 if dtype in (torch.bfloat16, torch.float16) else dtype
        self.S = torch.zeros(
            batch, kda.n_heads, kda.head_dim, kda.head_dim, device=device, dtype=state_dtype
        )
        #: The last `conv_width - 1` packed `q|k|v` rows; the conv is causal, so the
        #: single-token form needs exactly that much history and no more. It follows
        #: the model dtype because it feeds the conv weights.
        self.conv = torch.zeros(
            batch, kda.conv.kernel_size[0] - 1, kda.packed, device=device, dtype=dtype
        )


class _GQAState:
    """The carried key/value pool of one GQA slot in one pass."""

    __slots__ = ("k", "v")

    def __init__(
        self,
        gqa: GQA,
        max_seq: int,
        device: torch.device | str,
        batch: int = 1,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        shape = (batch, gqa.n_kv_heads, max_seq, gqa.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)


class DecodeSession:
    """A single-sequence decoder over a trained `DormouseModel`.

    `prefill(ids)` consumes the prompt and returns its logits; `step()` then advances
    one token and returns the next logits. `capture()` turns the step into a CUDA
    graph, which is where the launch reduction comes from: the eager step is ~900
    kernel launches, the replay is one.
    """

    def __init__(
        self,
        model: DormouseModel,
        *,
        max_seq: int | None = None,
        batch: int = 1,
        passes: int | None = None,
    ) -> None:
        """Allocate one state per (pass, block); nothing is computed yet.

        `passes` lets a pure-form model be decoded past its trained budget: the pure map
        is the same on every pass, so the only thing a deeper decode needs is more state
        rows. Other forms read a per-pass gate that has no trained value there, so they
        are refused.
        """
        self.model = model
        config = model.config
        self.pure = config.loop_form == "pure" and config.loop_no_skip
        if config.loop_form != "residual" and not self.pure:
            raise LoudError(
                f"decode carries the residual and pure loops, got loop_form={config.loop_form!r} "
                f"loop_no_skip={config.loop_no_skip}",
                "benchmark the shipped chat config; the krylov form needs its own carry",
            )
        self.passes = int(passes or config.loop_passes)
        omega = model.loop_omega
        if omega is not None and self.passes - 1 > omega.numel():
            raise LoudError(
                f"decode passes={self.passes} needs {self.passes - 1} omega values, "
                f"the checkpoint has {omega.numel()}",
                "decode at or below the trained pass count, or extend the omega vector",
            )
        if passes is not None and self.passes > config.loop_passes and not self.pure:
            raise LoudError(
                f"decode passes={self.passes} > trained {config.loop_passes} on a "
                f"{config.loop_form} loop",
                "only the pure form has a pass-independent map; a gated form has no "
                "trained gate for the extra passes",
            )
        if config.mod or config.mor or config.pass_attention or config.loop_pass_mix:
            raise LoudError(
                "decode does not route: mod/mor/pass_attention/pass_mix are off in chat_v3",
                "a per-token router changes which blocks run, which a captured step "
                "cannot replay; run the config without it",
            )
        if getattr(config, "loop_streams", 1) > 1:
            raise LoudError(
                "decode carries one KDA state per pass; loop_streams=2 needs both states "
                "and the halfway exchange",
                "mirror `run_dual` into `_step`, or decode a single-stream checkpoint",
            )
        if getattr(config, "loop_depth_cascade", False) or getattr(
            config, "cascade_entropy_threshold", 0.0
        ):
            raise LoudError(
                "decode runs `run_loop`; a cascade shortens it from the config, not from "
                "the decoded prefix",
                "mirror the cascade's pass decision into `_step` before decoding it",
            )
        self.max_seq = int(max_seq or config.seq_len)
        self.batch = int(batch)
        if self.batch < 1:
            raise LoudError(f"decode batch={batch} has no sequence", "use batch >= 1")
        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        self.states: list[list[Any]] = []
        for _ in range(self.passes):
            row: list[Any] = []
            for block in cast(Any, model.blocks):
                if isinstance(block.attn, KDA):
                    row.append(_KDAState(block.attn, device, self.batch, dtype))
                else:
                    row.append(_GQAState(block.attn, self.max_seq, device, self.batch, dtype))
            self.states.append(row)
        self.token = torch.zeros(self.batch, 1, dtype=torch.long, device=device)
        self.pos = torch.zeros((), dtype=torch.long, device=device)
        self.keys = torch.arange(self.max_seq, device=device)
        #: Additive mask buffer, rewritten in place each step so the captured step has a
        #: fixed shape and no allocation.
        self.mask = torch.zeros(1, 1, 1, self.max_seq, device=device)
        self.graph: torch.cuda.CUDAGraph | None = None
        self.every = max(int(config.loop_gqa_every), 1)
        self.logits: torch.Tensor | None = None
        #: The KDA kernel tiles the window, so a prefill whose length is not a whole
        #: number of these runs the tiled prefix and steps the rest. All KDA blocks are
        #: built from one `kda_chunk`; the first one names it.
        self.tile = 1
        for block in cast(Any, model.blocks):
            if isinstance(block.attn, KDA):
                self.tile = max(int(block.attn.chunk), 1)
                break

    # ------------------------------------------------------------------ pieces
    def _kda_step(self, kda: KDA, x: torch.Tensor, st: _KDAState) -> torch.Tensor:
        """One position of `KDA.run`, from the carried state instead of a chunk."""
        packed = kda.project(x)
        buf = torch.cat((st.conv, packed), dim=1)
        st.conv.copy_(buf[:, 1:])
        #: Kernel of width `w` over `w` positions: output `w-1` is the one whose
        #: causal window is exactly those `w` positions, which is what the chunked
        #: form's `[..., :seq]` slice keeps.
        conv = kda.conv(buf.transpose(1, 2))
        rows = kda.activation(conv[:, :, buf.shape[1] - 1 : buf.shape[1]]).transpose(1, 2)
        q, k, v = kda.split(rows)
        q = F.normalize(q, dim=-1, eps=1e-6).transpose(1, 2)[:, :, 0]
        k = F.normalize(k, dim=-1, eps=1e-6).transpose(1, 2)[:, :, 0]
        v = v.transpose(1, 2)[:, :, 0]
        #: The recurrence keeps one state per QUERY head, so a shared key/value head is
        #: broadcast to the heads that read it, exactly as `KDA.run` does it.
        groups = kda.n_heads // kda.n_kv_heads
        if groups > 1:
            k = k.repeat_interleave(groups, dim=1)
            v = v.repeat_interleave(groups, dim=1)
        #: `KDA.run` keeps the carried state in fp32; a bf16 model must not round
        #: the decay or the outer products, so promote the factors for the update and
        #: cast the write back to the model dtype before `_write`.
        q, k, v = q.to(st.S.dtype), k.to(st.S.dtype), v.to(st.S.dtype)
        work_x = x.float() if x.dtype in (torch.bfloat16, torch.float16) else x
        with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
            decay = kda.a_up(kda.activation(kda.a_down(work_x))).view(
                x.shape[0], 1, kda.n_heads, kda.head_dim
            )
            alpha = torch.exp(-F.softplus(decay + kda.a_bias)).transpose(1, 2)[:, :, 0]
        alpha = alpha.clamp_min(kda.alpha_floor).unsqueeze(-1)
        beta = torch.sigmoid(kda.beta(x)).to(st.S.dtype).transpose(1, 2).unsqueeze(-1)
        state = st.S * alpha
        state = state - beta * k.unsqueeze(-1) * (k.unsqueeze(-2) @ state)
        state = state + beta * k.unsqueeze(-1) * v.unsqueeze(-2)
        st.S.copy_(state)
        out = torch.einsum("bhdv,bhd->bhv", state, q)
        return kda._write(x, out.to(x.dtype).view(x.shape[0], 1, kda.n_heads, kda.head_dim))

    def _gqa_step(self, gqa: GQA, x: torch.Tensor, st: _GQAState) -> torch.Tensor:
        """One position of `GQA.forward`: write the pool, attend over all of it."""
        batch = x.shape[0]
        q = gqa.q_proj(x).view(batch, 1, gqa.n_heads, gqa.head_dim).transpose(1, 2)
        k = gqa.k_proj(x).view(batch, 1, gqa.n_kv_heads, gqa.head_dim).transpose(1, 2)
        v = gqa.v_proj(x).view(batch, 1, gqa.n_kv_heads, gqa.head_dim).transpose(1, 2)
        #: `cos[pos]` with a tensor index goes through `Tensor.__index__`, which syncs;
        #: `index_select` reads the index on the device and captures.
        at = self.pos.view(1)
        cos = torch.index_select(gqa.cos, 0, at).view(1, 1, 1, -1)
        sin = torch.index_select(gqa.sin, 0, at).view(1, 1, 1, -1)
        q = gqa._rotate(q, cos, sin)
        k = gqa._rotate(k, cos, sin)
        st.k.index_copy_(2, at, k)
        st.v.index_copy_(2, at, v)
        #: One query per key/value head, `groups` queries reading it: written this way
        #: the key/value pools are read once instead of broadcast into eight heads.
        #: SDPA at this shape picked the 64x64 CUTLASS tile and cost 243 us a call.
        groups = gqa.n_heads // gqa.n_kv_heads
        heads = q.view(batch, gqa.n_kv_heads, groups, gqa.head_dim)
        scores = torch.matmul(heads.float() * gqa.scale, st.k.float().transpose(-2, -1)).reshape(
            batch, gqa.n_heads, 1, self.max_seq
        )
        #: The pool is full length on every step so the step has one shape; positions
        #: the sequence has not reached yet are masked out, not shrunk away.
        self.mask.fill_(MASK)
        self.mask.masked_fill_(self.keys <= self.pos, 0.0)
        probs = torch.softmax(scores + self.mask, dim=-1)
        out = torch.matmul(
            probs.view(batch, gqa.n_kv_heads, groups, self.max_seq), st.v.float()
        ).to(q.dtype)
        out = out.reshape(batch, gqa.n_heads, 1, gqa.head_dim)
        return cast(
            torch.Tensor,
            gqa.o_proj(out.transpose(1, 2).reshape(batch, 1, gqa.d_kv)),
        )

    def _block_step(self, block: Any, x: torch.Tensor, st: Any) -> torch.Tensor:
        """`Block.run` for one position."""
        if self.pure:
            #: The skip-free map: no residual write, so the block replaces the state and
            #: `run_loop` applies the RMSNorm between applications, exactly as training.
            normed = block.norm1(x)
            if isinstance(block.attn, KDA):
                attn = self._kda_step(block.attn, normed, st)
            else:
                attn = self._gqa_step(block.attn, normed, st)
            return cast(torch.Tensor, block.mlp(block.norm2(attn)) * block.pure_scale)
        normed = block.norm1(x)
        if isinstance(block.attn, KDA):
            attn = self._kda_step(block.attn, normed, st)
        else:
            attn = self._gqa_step(block.attn, normed, st)
        x, normed = fused.residual_norm(x, attn, block.norm2.weight, block.norm2.eps)
        return cast(torch.Tensor, x + block.mlp(normed))

    # ------------------------------------------------------------------ steps
    def _step(self) -> torch.Tensor:
        """Consume `self.token` at `self.pos`, advance every state, return the logits."""
        model = self.model
        h = model.embed(self.token)
        if self.pure:
            pad = getattr(model, "scratch", None)
            pad_state = pad.init() if pad is not None else None
            for index in range(self.passes):
                inner = h
                for block, st in zip(model.blocks, self.states[index], strict=True):
                    inner = self._block_step(block, inner, st)
                if index and model.loop_omega is not None:
                    #: Successive over-relaxation, the same update `run_loop` applies
                    #: between extra passes; `omega` has one entry per extra pass.
                    omega = model.loop_omega[index - 1].to(h.dtype)
                    h = h + omega * (inner - h)
                else:
                    #: Pass 1 is the stack's traversal and is not normed; every extra
                    #: pass ends with the same RMSNorm `run_loop` applies.
                    h = model.norm(inner) if index and model.config.loop_pure_norm else inner
                if pad is not None and pad_state is not None:
                    #: The lag-one scratchpad, same order as training: write this pass,
                    #: then add the previous pass's entry back.
                    pad.write(pad_state, index, h)
                    previous = pad.read(pad_state, index - 1)
                    if previous is not None:
                        h = h + previous
        else:
            for index in range(self.passes):
                if index == 0:
                    #: The first pass writes the residual stream itself; only the extra passes
                    #: are blended by a gate.
                    for block, st in zip(model.blocks, self.states[0], strict=True):
                        h = self._block_step(block, h, st)
                    continue
                gates = model.loop_gates
                assert gates is not None
                beta = gates.score(h, index - 1).clamp(GATE_FLOOR, 1.0)
                inner = h
                for block, st in zip(model.blocks, self.states[index], strict=True):
                    if self.every > 1 and block.is_gqa and (index - 1) % self.every:
                        continue
                    inner = self._block_step(block, inner, st)
                h = fused.residual_scale(h, inner - h, beta)
        h = model._tail(h)
        model._aux = []
        logits = model.head(h)
        self.token.copy_(logits[:, -1].argmax(-1).view(self.batch, 1))
        return cast(torch.Tensor, logits)

    @torch.no_grad()
    def step(self) -> torch.Tensor:
        """Advance one token; the next token is already in `self.token`."""
        if self.graph is not None:
            self.graph.replay()
            logits = self.logits
        else:
            logits = self._step()
        self.pos.add_(1)
        assert logits is not None
        return logits

    @torch.no_grad()
    def prefill(self, ids: torch.Tensor, on_pass: Any = None) -> torch.Tensor:
        """Run the prompt and leave every state at the last real position.

        The KDA kernel tiles the window: a length that is not a whole number of chunks
        is run as the largest tiled prefix plus one exact recurrence step per leftover
        token. Right-padding the window instead would feed the pad id through the
        recurrence. The logits at the real positions are causal-invariant, but the
        carried `S` would summarise pad tokens the user never wrote, so the next
        token would be read from a state that saw sixty fake positions.
        """
        if ids.shape[1] > self.max_seq:
            raise LoudError(
                f"prefill of {ids.shape[1]} exceeds max_seq={self.max_seq}",
                "shorten the prompt or build the session with the window it needs",
            )
        if ids.shape[1] < 1:
            raise LoudError(
                "prefill of an empty prompt has no position to read",
                "pass at least one token",
            )
        for row in self.states:
            for st in row:
                if isinstance(st, _GQAState):
                    st.k.zero_()
                    st.v.zero_()
                else:
                    st.S.zero_()
                    st.conv.zero_()
        self.pos.zero_()
        seq = ids.shape[1]
        head = (seq // self.tile) * self.tile
        pieces: list[torch.Tensor] = []
        if head:
            pieces.append(self._prefill_window(ids[:, :head], on_pass))
            self.pos.fill_(head)
            self.token.copy_(pieces[-1][:, -1].argmax(-1).view(self.batch, 1))
        for index in range(head, seq):
            self.token.copy_(ids[:, index : index + 1])
            pieces.append(self._step())
            self.pos.add_(1)
        return torch.cat(pieces, dim=1)

    def _prefill_window(self, ids: torch.Tensor, on_pass: Any) -> torch.Tensor:
        """One chunked forward over a window whose length tiles the KDA chunk."""
        model = self.model
        seq = ids.shape[1]
        h = model.embed(ids)
        if self.pure:
            pad = getattr(model, "scratch", None)
            pad_state = pad.init() if pad is not None else None
            for index in range(self.passes):
                inner = h
                for block, st in zip(model.blocks, self.states[index], strict=True):
                    inner = self._block_prefill_pure(block, inner, st, seq)
                if index and model.loop_omega is not None:
                    omega = model.loop_omega[index - 1].to(h.dtype)
                    h = h + omega * (inner - h)
                else:
                    h = model.norm(inner) if index and model.config.loop_pure_norm else inner
                if pad is not None and pad_state is not None:
                    pad.write(pad_state, index, h)
                    previous = pad.read(pad_state, index - 1)
                    if previous is not None:
                        h = h + previous
                if on_pass is not None:
                    on_pass(index, h)
        else:
            for index in range(self.passes):
                if index == 0:
                    for block, st in zip(model.blocks, self.states[0], strict=True):
                        h = self._block_prefill(block, h, st, seq)
                    if on_pass is not None:
                        on_pass(index, h)
                    continue
                gates = model.loop_gates
                assert gates is not None
                beta = gates.score(h, index - 1).clamp(GATE_FLOOR, 1.0)
                inner = h
                for block, st in zip(model.blocks, self.states[index], strict=True):
                    if self.every > 1 and block.is_gqa and (index - 1) % self.every:
                        continue
                    inner = self._block_prefill(block, inner, st, seq)
                h = fused.residual_scale(h, inner - h, beta)
                if on_pass is not None:
                    on_pass(index, h)
        h = model._tail(h)
        model._aux = []
        return cast(torch.Tensor, model.head(h))

    def _block_prefill(self, block: Any, x: torch.Tensor, st: Any, seq: int) -> torch.Tensor:
        """`Block.run` over the prompt, filling the state the step will carry."""
        normed = block.norm1(x)
        if isinstance(block.attn, KDA):
            #: `state0=None` is literal: a prefill starts a fresh window, so the fused
            #: kernel is the same one a training or eval forward runs, and the state it
            #: returns is the one the step continues from.
            attn, state = block.attn.run(normed, None, None)
            st.S.copy_(state)
            #: Three positions, so re-projecting them beats plumbing the conv's input
            #: out of `_project`; the cost is 1.8 MFLOP once per prefill.
            st.conv.copy_(block.attn.project(normed[:, -st.conv.shape[1] :]))
        else:
            attn = block.attn(normed)
            k, v = block.attn.project_kv(normed)
            st.k[:, :, :seq].copy_(k)
            st.v[:, :, :seq].copy_(v)
        x, normed = fused.residual_norm(x, attn, block.norm2.weight, block.norm2.eps)
        return cast(torch.Tensor, x + block.mlp(normed))

    def _block_prefill_pure(self, block: Any, x: torch.Tensor, st: Any, seq: int) -> torch.Tensor:
        """`Block.run_pure` over the prompt: fill the carried state, no residual write."""
        normed = block.norm1(x)
        if isinstance(block.attn, KDA):
            attn, state = block.attn.run(normed, None, None)
            st.S.copy_(state)
            st.conv.copy_(block.attn.project(normed[:, -st.conv.shape[1] :]))
        else:
            attn = block.attn(normed)
            k, v = block.attn.project_kv(normed)
            st.k[:, :, :seq].copy_(k)
            st.v[:, :, :seq].copy_(v)
        return cast(torch.Tensor, block.mlp(block.norm2(attn)) * block.pure_scale)

    # ------------------------------------------------------------------ graph
    @torch.no_grad()
    def capture(self) -> None:
        """Record one step into a replayable CUDA graph.

        Captured on a zero state, which `prefill` overwrites afterwards; capturing
        after the prompt would need a state snapshot and a restore for the warmup
        pass, and buys nothing.
        """
        if self.graph is not None:
            return
        torch.cuda.synchronize()
        stream = torch.cuda.Stream()  # type: ignore[no-untyped-call]
        stream.wait_stream(torch.cuda.current_stream())
        saved = (self.pos.clone(), self.token.clone())
        with torch.cuda.stream(stream):
            self._step()
        stream.synchronize()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.logits = self._step()
        self.graph = graph
        self.pos.copy_(saved[0])
        self.token.copy_(saved[1])
        torch.cuda.synchronize()

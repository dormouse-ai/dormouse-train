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

from collections import OrderedDict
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


class _PrefixSnapshot:
    """One session's carried state after a whole number of prefix blocks.

    Per (pass, block): a KDA state is `(S, conv)` clones, a GQA state is the
    `(k, v)` pool slices up to the block boundary. `token` is the greedy next
    token the boundary logits already chose, so a restored session continues
    exactly where the storing prefill left off.
    """

    __slots__ = ("nbytes", "states", "token")

    def __init__(self, states: list[list[tuple[torch.Tensor, torch.Tensor]]], token: torch.Tensor):
        self.states = states
        self.token = token
        self.nbytes = sum(
            part.numel() * part.element_size() for row in states for pair in row for part in pair
        )


class PrefixCache:
    """Exact-prefix decode-state cache, LRU under a byte budget.

    Keys are the raw token ids of a prefix (`int64` bytes), so a hit is an
    exact token-for-token prefix match by construction: no hash, no fuzzy
    reuse, nothing to leak across different prompts. Entries live at block
    boundaries (a whole number of KDA tiles); a lookup returns the longest
    stored boundary strictly inside the prompt, and the caller recomputes
    only the suffix from there with the same window kernels a cold prefill
    uses. A cache is bound to the first model that stores into it: states
    from other weights are never served, even at identical shapes. Not
    thread-safe; callers hold their own lock (the server's engine lock does).
    `ponytail: one device/dtype per cache; a session on another device
    simply misses.`
    """

    def __init__(self, max_bytes: int, block: int = 64) -> None:
        if int(max_bytes) < 1:
            raise LoudError(
                f"prefix cache budget {max_bytes} holds nothing",
                "give the cache at least one snapshot's bytes, or disable it",
            )
        if int(block) < 1:
            raise LoudError(f"prefix block {block} holds no tokens", "use a positive block")
        self.max_bytes = int(max_bytes)
        self.block = int(block)
        self.hits = 0
        self.misses = 0
        self._bytes = 0
        self._entries: OrderedDict[bytes, _PrefixSnapshot] = OrderedDict()
        self._owner: int | None = None

    @property
    def bytes_used(self) -> int:
        return self._bytes

    def __len__(self) -> int:
        return len(self._entries)

    def lookup(self, id_bytes: bytes, seq: int) -> tuple[int, _PrefixSnapshot | None]:
        """Longest stored block boundary `< seq` that prefixes `id_bytes`, else `(0, None)`."""
        length = ((seq - 1) // self.block) * self.block if seq > self.block else 0
        while length >= self.block:
            key = id_bytes[: length * 8]
            snap = self._entries.get(key)
            if snap is not None:
                self._entries.move_to_end(key)
                self.hits += 1
                return length, snap
            length -= self.block
        self.misses += 1
        return 0, None

    def store(self, key: bytes, snap: _PrefixSnapshot) -> None:
        """Keep `snap` unless it alone exceeds the budget; evict LRU until it fits."""
        if snap.nbytes > self.max_bytes:
            return
        old = self._entries.pop(key, None)
        if old is not None:
            self._bytes -= old.nbytes
        self._entries[key] = snap
        self._bytes += snap.nbytes
        while self._bytes > self.max_bytes:
            _, evicted = self._entries.popitem(last=False)
            self._bytes -= evicted.nbytes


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

    # ------------------------------------------------------------ prefix cache
    def _snapshot(self, length: int) -> _PrefixSnapshot:
        rows: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
        for row in self.states:
            out: list[tuple[torch.Tensor, torch.Tensor]] = []
            for st in row:
                if isinstance(st, _KDAState):
                    out.append((st.S.clone(), st.conv.clone()))
                else:
                    out.append((st.k[:, :, :length].clone(), st.v[:, :, :length].clone()))
            rows.append(out)
        return _PrefixSnapshot(rows, self.token.clone())

    def _restore(self, snap: _PrefixSnapshot, length: int) -> bool:
        """Copy a snapshot into the carried states; `False` (a miss) on any mismatch."""
        if len(snap.states) != len(self.states):
            return False
        for row, srow in zip(self.states, snap.states, strict=True):
            if len(row) != len(srow):
                return False
            for st, pair in zip(row, srow, strict=True):
                if isinstance(st, _KDAState):
                    if st.S.shape != pair[0].shape or st.conv.shape != pair[1].shape:
                        return False
                    if pair[0].device != st.S.device or pair[0].dtype != st.S.dtype:
                        return False
                    if pair[1].device != st.conv.device or pair[1].dtype != st.conv.dtype:
                        return False
                else:
                    if pair[0].shape[2] != length or pair[0].shape[:2] != st.k.shape[:2]:
                        return False
                    if pair[0].device != st.k.device or pair[0].dtype != st.k.dtype:
                        return False
        for row, srow in zip(self.states, snap.states, strict=True):
            for st, pair in zip(row, srow, strict=True):
                if isinstance(st, _KDAState):
                    st.S.copy_(pair[0])
                    st.conv.copy_(pair[1])
                else:
                    st.k.zero_()
                    st.v.zero_()
                    st.k[:, :, :length].copy_(pair[0])
                    st.v[:, :, :length].copy_(pair[1])
        self.pos.fill_(length)
        self.token.copy_(snap.token)
        return True

    def _attn_window(self, block: Any, normed: torch.Tensor, st: Any, start: int) -> torch.Tensor:
        """`Block` attention over one tile-aligned chunk, continuing the carried state.

        KDA reads the carried `S` and the packed conv history; GQA writes the
        chunk's rotated KV at its absolute positions and attends over the pool
        up to the chunk end. At `start=0` both are the fresh-window forms.
        """
        seq = int(normed.shape[1])
        if isinstance(block.attn, KDA):
            attn, state = block.attn.run(normed, None, st.S, st.conv)
            st.S.copy_(state)
            st.conv.copy_(block.attn.project(normed[:, -st.conv.shape[1] :]))
            return attn
        positions = (
            torch.arange(start, start + seq, device=normed.device)
            .unsqueeze(0)
            .expand(self.batch, -1)
        )
        _, k, v = block.attn._project(normed, positions)
        st.k[:, :, start : start + seq].copy_(k)
        st.v[:, :, start : start + seq].copy_(v)
        kv = (st.k[:, :, : start + seq], st.v[:, :, : start + seq])
        return cast(torch.Tensor, block.attn.attend_from(normed, kv, positions))

    def _block_window(self, block: Any, x: torch.Tensor, st: Any, start: int) -> torch.Tensor:
        """`_block_prefill` for a chunk at absolute `start`, state already carried."""
        normed = block.norm1(x)
        attn = self._attn_window(block, normed, st, start)
        if self.pure:
            return cast(torch.Tensor, block.mlp(block.norm2(attn)) * block.pure_scale)
        x, normed = fused.residual_norm(x, attn, block.norm2.weight, block.norm2.eps)
        return cast(torch.Tensor, x + block.mlp(normed))

    def _prefill_chunk(self, ids: torch.Tensor, start: int) -> torch.Tensor:
        """One cache-block of `_prefill_window` at absolute `start` (tile-aligned)."""
        model = self.model
        h = model.embed(ids)
        if self.pure:
            for index in range(self.passes):
                inner = h
                for block, st in zip(model.blocks, self.states[index], strict=True):
                    inner = self._block_window(block, inner, st, start)
                if index and model.loop_omega is not None:
                    omega = model.loop_omega[index - 1].to(h.dtype)
                    h = h + omega * (inner - h)
                else:
                    h = model.norm(inner) if index and model.config.loop_pure_norm else inner
        else:
            for index in range(self.passes):
                if index == 0:
                    for block, st in zip(model.blocks, self.states[0], strict=True):
                        h = self._block_window(block, h, st, start)
                    continue
                gates = model.loop_gates
                assert gates is not None
                beta = gates.score(h, index - 1).clamp(GATE_FLOOR, 1.0)
                inner = h
                for block, st in zip(model.blocks, self.states[index], strict=True):
                    if self.every > 1 and block.is_gqa and (index - 1) % self.every:
                        continue
                    inner = self._block_window(block, inner, st, start)
                h = fused.residual_scale(h, inner - h, beta)
        h = model._tail(h)
        model._aux = []
        return cast(torch.Tensor, model.head(h))

    @torch.no_grad()
    def prefill_cached(self, ids: torch.Tensor, cache: PrefixCache) -> tuple[torch.Tensor, int]:
        """Prefill reusing the longest exact cached prefix; returns `(suffix_logits, hit)`.

        The returned logits cover only the recomputed suffix `[hit, seq)`; the
        last row is the next-token logits, and the session is left exactly as
        `prefill` leaves it (states at `seq`, `pos == seq`, greedy `token` set),
        so `step` continues unchanged. Every block boundary crossed is stored,
        so a later prompt sharing this prefix resumes from the longest one.
        Batch 1 only: a snapshot is one sequence's state.
        """
        if self.batch != 1 or ids.shape[0] != 1:
            raise LoudError(
                "the prefix cache carries one sequence", "decode the cached prompt at batch 1"
            )
        if getattr(self.model, "scratch", None) is not None:
            raise LoudError(
                "the prefix cache cannot carry a lag-one scratchpad state",
                "serve the scratchpad form without the cache",
            )
        if cache.block % self.tile:
            raise LoudError(
                f"prefix block {cache.block} does not tile the KDA chunk {self.tile}",
                f"use a block that is a multiple of {self.tile}",
            )
        if ids.shape[1] > self.max_seq:
            raise LoudError(
                f"prefill of {ids.shape[1]} exceeds max_seq={self.max_seq}",
                "shorten the prompt or build the session with the window it needs",
            )
        if ids.shape[1] < 1:
            raise LoudError(
                "prefill of an empty prompt has no position to read", "pass at least one token"
            )
        seq = int(ids.shape[1])
        id_bytes = ids.detach().cpu().contiguous().numpy().tobytes()
        if cache._owner is None:
            cache._owner = id(self.model)
        elif cache._owner != id(self.model):
            cache._entries.clear()
            cache._bytes = 0
            cache._owner = id(self.model)
        hit, snap = cache.lookup(id_bytes, seq)
        if snap is None or not self._restore(snap, hit):
            hit = 0
            for row in self.states:
                for st in row:
                    if isinstance(st, _GQAState):
                        st.k.zero_()
                        st.v.zero_()
                    else:
                        st.S.zero_()
                        st.conv.zero_()
            self.pos.zero_()
        head = (seq // self.tile) * self.tile
        pieces: list[torch.Tensor] = []
        start = hit
        while start < head:
            end = min(start + cache.block, head)
            chunk_logits = self._prefill_chunk(ids[:, start:end], start)
            pieces.append(chunk_logits)
            start = end
            self.pos.fill_(start)
            self.token.copy_(chunk_logits[:, -1].argmax(-1).view(self.batch, 1))
            #: Block-at-a-time is also the parity contract: each chunk runs the
            #: same 64-token kernel calls a cold window runs internally, which
            #: is what makes a hit bit-identical to a miss on CPU. A miss stores
            #: every boundary it crosses; a hit stores only its final boundary
            #: (the one a longer extension of this prompt will resume from) and
            #: saves the snapshot clones in between.
            if not hit or start == head == seq:
                cache.store(id_bytes[: start * 8], self._snapshot(start))
        for index in range(start, seq):
            self.token.copy_(ids[:, index : index + 1])
            pieces.append(self._step())
            self.pos.add_(1)
        return torch.cat(pieces, dim=1), hit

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

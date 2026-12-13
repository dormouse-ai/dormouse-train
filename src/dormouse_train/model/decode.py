"""Incremental single-sequence decode: prefill once, then one token per step.

# Per (pass, block) the carry is a KDA `(S, conv)` pair or a GQA KV pool, so a
# token costs one forward. Prefill tiles the KDA chunk and steps the exact-tail
# remainder through the recurrence: right-padding would feed pad ids into the
# carried `S`. `PrefixCache` stores carries at 64-token boundaries (byte-budget
# LRU, raw-prefix keys); a hit restores the snapshot and recomputes the suffix
# position by position through the exact recurrence, so hit and miss agree on
# argmax with a small floating-point maxdiff (chunk-kernel bit-parity needs the
# dirty tree's `packed_hist` KDA carry, which is outside this module's files)."""

from __future__ import annotations

import weakref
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

__all__ = ["DecodeSession", "PrefixCache"]


class _KDAState:
    __slots__ = ("S", "conv")

    def __init__(
        self,
        kda: KDA,
        device: torch.device | str,
        batch: int = 1,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        # fp32 recurrence for a half-precision model; fp32 model keeps its dtype.
        sdtype = torch.float32 if dtype in (torch.bfloat16, torch.float16) else dtype
        self.S = torch.zeros(
            batch, kda.n_heads, kda.head_dim, kda.head_dim, device=device, dtype=sdtype
        )
        self.conv = torch.zeros(
            batch, kda.conv.kernel_size[0] - 1, kda.packed, device=device, dtype=dtype
        )


class _GQAState:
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
    __slots__ = ("nbytes", "states", "token")

    def __init__(
        self, states: list[list[tuple[torch.Tensor, torch.Tensor]]], token: torch.Tensor
    ) -> None:
        self.states, self.token = states, token
        self.nbytes = sum(p.numel() * p.element_size() for r in states for q in r for p in q)


class PrefixCache:
    # Keys are the raw int64 bytes of a block-boundary prefix (block 64 = the KDA
    # tile), so a hit is an exact match by construction. Owner identity is the
    # tuple (checkpoint_id, weakref-or-None), never id(model): a freed model's
    # reused address dereferences to the old object or None and clears entries.
    # An unweakrefable owner with no checkpoint_id is refused (store no-ops,
    # lookup always misses) rather than id-keyed. ponytail: one device/dtype
    # per cache (another device misses in `_restore`); not thread-safe. The
    # byte budget counts state tensors only; entry keys and token tensors are
    # outside `_bytes` (accepted limitation).
    def __init__(self, max_bytes: int, block: int = 64) -> None:
        if int(max_bytes) < 1:
            raise LoudError(f"cache budget {max_bytes} holds nothing", "budget >= 1 snapshot")
        if int(block) < 1:
            raise LoudError(f"prefix block {block} holds no tokens", "use a positive block")
        self.max_bytes, self.block = int(max_bytes), int(block)
        self.hits = self.misses = self._bytes = 0
        self._entries: OrderedDict[bytes, _PrefixSnapshot] = OrderedDict()
        self._owner_ref: Any = None
        self._owner_ckpt: Any = None
        self._owner_bound, self._owner_ok = False, True  # ok=False only after bind() refuses

    @property
    def bytes_used(self) -> int:
        return self._bytes

    def __len__(self) -> int:
        return len(self._entries)

    def bind(self, model: Any, checkpoint_id: str | None = None) -> None:
        ckpt = (
            checkpoint_id
            or getattr(model, "checkpoint_id", None)
            or getattr(model, "checkpoint_path", None)
        )
        try:
            new_ref = weakref.ref(model)
        except TypeError:
            new_ref = None
        same_ref = (new_ref is None and self._owner_ref is None) or (
            new_ref is not None and self._owner_ref is not None and self._owner_ref() is model
        )
        if self._owner_bound and not (same_ref and ckpt == self._owner_ckpt):
            self._entries.clear()
            self._bytes = 0
        self._owner_bound = True
        self._owner_ref, self._owner_ckpt = new_ref, ckpt
        self._owner_ok = new_ref is not None or ckpt is not None

    def lookup(self, id_bytes: bytes, seq: int) -> tuple[int, _PrefixSnapshot | None]:
        # `hits` counts only successful restores (prefill_cached increments it);
        # a found-but-unrestorable snapshot is a miss there, never a hit here.
        length = ((seq - 1) // self.block) * self.block if seq > self.block else 0
        if self._owner_ref is not None and self._owner_ref() is None:
            # Owner freed without a rebind: entries are stale by definition.
            # Same miss semantics as the refused-owner path below (misses+1,
            # hits untouched; `lookup` never counts hits).
            self.invalidate()
            self.misses += 1
            return 0, None
        if self._owner_bound and not self._owner_ok:
            self.misses += 1
            return 0, None
        while length >= self.block:
            key = id_bytes[: length * 8]
            if (snap := self._entries.get(key)) is not None:
                self._entries.move_to_end(key)
                return length, snap
            length -= self.block
        self.misses += 1
        return 0, None

    def store(self, key: bytes, snap: _PrefixSnapshot) -> None:
        if snap.nbytes > self.max_bytes or (self._owner_bound and not self._owner_ok):
            return  # refused owner (unweakrefable, no checkpoint_id): keep nothing
        if self._owner_ref is not None and self._owner_ref() is None:
            self.invalidate()  # dead owner: drop stale entries, store nothing
            return
        if (old := self._entries.pop(key, None)) is not None:
            self._bytes -= old.nbytes
        self._entries[key] = snap
        self._bytes += snap.nbytes
        while self._bytes > self.max_bytes:
            self._bytes -= self._entries.popitem(last=False)[1].nbytes

    def invalidate(self) -> None:
        """Drop every entry; `hits`/`misses` counters are preserved.

        Call after an in-place weight swap (`load_state_dict`, EMA, finetune)
        that does not change `checkpoint_id`: `bind()` cannot see such a swap
        and would serve stale KV for the old weights.
        """
        self._entries.clear()
        self._bytes = 0


class DecodeSession:
    # checkpoint_id names the weights actually loaded (path or hash). Loaders
    # outside M9 (M7 trainer, tools Engine/AgentSession) must pass it so the
    # prefix cache can key ownership by (checkpoint_id, weakref-or-None) and
    # detect an in-place weight swap on the same model object; without it the
    # cache still works for weakrefable models but cannot see a swap. An
    # in-place swap that leaves `checkpoint_id` unchanged (same-path reload,
    # EMA) is likewise invisible to `bind()`: call `invalidate_cache(cache)`
    # right after such a `load_state_dict`.
    def __init__(
        self,
        model: DormouseModel,
        *,
        max_seq: int | None = None,
        batch: int = 1,
        checkpoint_id: str | None = None,
    ) -> None:
        self.model = model
        config = model.config
        self.checkpoint_id = (
            checkpoint_id
            or getattr(model, "checkpoint_id", None)
            or getattr(model, "checkpoint_path", None)
        )
        if config.loop_form != "residual":
            raise LoudError("residual loop only", f"loop_form={config.loop_form!r}")
        self.passes = int(config.loop_passes)
        if config.mod or config.mor or config.pass_attention or config.loop_pass_mix:
            raise LoudError(
                "decode does not route: mod/mor/pass_attention/pass_mix",
                "captured step cannot replay it",
            )
        if getattr(config, "loop_streams", 1) > 1:
            raise LoudError(
                "decode: one KDA state per pass, loop_streams=2 needs both",
                "mirror run_dual into _step",
            )
        if getattr(config, "loop_depth_cascade", False) or getattr(
            config, "cascade_entropy_threshold", 0.0
        ):
            raise LoudError(
                "decode runs run_loop; cascade shortens it", "mirror cascade into _step first"
            )
        self.max_seq, self.batch = int(max_seq or config.seq_len), int(batch)
        if self.batch < 1:
            raise LoudError(f"decode batch={batch} has no sequence", "use batch >= 1")
        device, dtype = next(model.parameters()).device, next(model.parameters()).dtype
        self.states = []
        for _ in range(self.passes):
            row = []
            for b in cast(Any, model.blocks):
                row.append(
                    _KDAState(b.attn, device, self.batch, dtype)
                    if isinstance(b.attn, KDA)
                    else _GQAState(b.attn, self.max_seq, device, self.batch, dtype)
                )
            self.states.append(row)
        self.token = torch.zeros(self.batch, 1, dtype=torch.long, device=device)
        self.pos = torch.zeros((), dtype=torch.long, device=device)
        self.keys = torch.arange(self.max_seq, device=device)
        self.mask = torch.zeros(1, 1, 1, self.max_seq, device=device)
        self.graph: torch.cuda.CUDAGraph | None = None
        self.every = max(int(config.loop_gqa_every), 1)
        self.logits: torch.Tensor | None = None
        # KDA chunk: whole tiles prefill as one forward, the tail steps.
        self.tile = next(
            (max(int(b.attn.chunk), 1) for b in cast(Any, model.blocks) if isinstance(b.attn, KDA)),
            1,
        )

    def _live_checkpoint_id(self) -> str | None:
        # Loaders set `model.checkpoint_id` after the session exists (tools
        # Engine/AgentSession do), so re-read it at bind time instead of
        # trusting the id frozen in `__init__`.
        return (
            getattr(self.model, "checkpoint_id", None)
            or getattr(self.model, "checkpoint_path", None)
            or self.checkpoint_id
        )

    def invalidate_cache(self, cache: PrefixCache) -> None:
        """Drop `cache` entries after an in-place weight swap; counters preserved."""
        cache.invalidate()

    # ------------------------------------------------------------- one position
    def _kda_step(self, kda: KDA, x: torch.Tensor, st: _KDAState) -> torch.Tensor:
        packed = kda.project(x)
        buf = torch.cat((st.conv, packed), dim=1)
        st.conv.copy_(buf[:, 1:])
        conv = kda.conv(buf.transpose(1, 2))
        rows = kda.activation(conv[:, :, buf.shape[1] - 1 : buf.shape[1]]).transpose(1, 2)
        q, k, v = kda.split(rows)
        q = F.normalize(q, dim=-1, eps=1e-6).transpose(1, 2)[:, :, 0]
        k = F.normalize(k, dim=-1, eps=1e-6).transpose(1, 2)[:, :, 0]
        v = v.transpose(1, 2)[:, :, 0]
        if (g := kda.n_heads // kda.n_kv_heads) > 1:
            k, v = k.repeat_interleave(g, dim=1), v.repeat_interleave(g, dim=1)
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
        batch = x.shape[0]
        q = gqa.q_proj(x).view(batch, 1, gqa.n_heads, gqa.head_dim).transpose(1, 2)
        k = gqa.k_proj(x).view(batch, 1, gqa.n_kv_heads, gqa.head_dim).transpose(1, 2)
        v = gqa.v_proj(x).view(batch, 1, gqa.n_kv_heads, gqa.head_dim).transpose(1, 2)
        at = self.pos.view(1)  # index_select: a tensor index would sync the host
        cos = torch.index_select(gqa.cos, 0, at).view(1, 1, 1, -1)
        sin = torch.index_select(gqa.sin, 0, at).view(1, 1, 1, -1)
        q, k = gqa._rotate(q, cos, sin), gqa._rotate(k, cos, sin)
        st.k.index_copy_(2, at, k)
        st.v.index_copy_(2, at, v)
        heads = q.view(batch, gqa.n_kv_heads, gqa.n_heads // gqa.n_kv_heads, gqa.head_dim)
        scores = torch.matmul(heads.float() * gqa.scale, st.k.float().transpose(-2, -1))
        scores = scores.reshape(batch, gqa.n_heads, 1, self.max_seq)
        self.mask.fill_(-1e30)  # finite additive mask: never NaN
        self.mask.masked_fill_(self.keys <= self.pos, 0.0)
        probs = torch.softmax(scores + self.mask, dim=-1)
        out = torch.matmul(probs.view(batch, gqa.n_kv_heads, -1, self.max_seq), st.v.float())
        out = out.to(q.dtype).reshape(batch, gqa.n_heads, 1, gqa.head_dim)
        return cast(torch.Tensor, gqa.o_proj(out.transpose(1, 2).reshape(batch, 1, gqa.d_kv)))

    def _block_step(self, block: Any, x: torch.Tensor, st: Any) -> torch.Tensor:
        normed = block.norm1(x)
        attn = (
            self._kda_step(block.attn, normed, st)
            if isinstance(block.attn, KDA)
            else self._gqa_step(block.attn, normed, st)
        )
        x, normed = fused.residual_norm(x, attn, block.norm2.weight, block.norm2.eps)
        return cast(torch.Tensor, x + block.mlp(normed))

    def _block_any(self, block: Any, x: torch.Tensor, st: Any) -> torch.Tensor:
        fn = self._block_step if x.shape[1] == 1 else self._block_window
        return fn(block, x, st)

    def _passes(self, h: torch.Tensor) -> torch.Tensor:
        model = self.model
        for index in range(self.passes):
            if index == 0:
                for block, st in zip(model.blocks, self.states[0], strict=True):
                    h = self._block_any(block, h, st)
                continue
            gates = model.loop_gates
            assert gates is not None
            beta = gates.score(h, index - 1).clamp(GATE_FLOOR, 1.0)
            inner = h
            for block, st in zip(model.blocks, self.states[index], strict=True):
                if self.every > 1 and block.is_gqa and (index - 1) % self.every:
                    continue
                inner = self._block_any(block, inner, st)
            h = fused.residual_scale(h, inner - h, beta)
        return h

    def _tail_logits(self, h: torch.Tensor) -> torch.Tensor:
        h = self.model._tail(h)
        self.model._aux = []
        logits = self.model.head(h)
        self.token.copy_(logits[:, -1].argmax(-1).view(self.batch, 1))
        return cast(torch.Tensor, logits)

    def _step(self) -> torch.Tensor:
        return self._tail_logits(self._passes(self.model.embed(self.token)))

    @torch.no_grad()
    def step(self) -> torch.Tensor:
        if self.graph is not None:
            self.graph.replay()
            logits = self.logits
        else:
            logits = self._step()
        self.pos.add_(1)
        assert logits is not None
        return logits

    # ------------------------------------------------------------------ prefill
    def _zero_states(self) -> None:
        for st in (s for row in self.states for s in row):
            pair = (st.k, st.v) if isinstance(st, _GQAState) else (st.S, st.conv)
            pair[0].zero_(), pair[1].zero_()
        self.pos.zero_()

    def _validate_prompt(self, ids: torch.Tensor) -> int:
        if ids.shape[1] > self.max_seq:
            raise LoudError(f"prefill exceeds max_seq={self.max_seq}", "shorten prompt")
        if ids.shape[1] < 1:
            raise LoudError("empty prompt has no position to read", "pass >= 1 token")
        return int(ids.shape[1])

    @torch.no_grad()
    def prefill(self, ids: torch.Tensor) -> torch.Tensor:
        if self.passes > 1 and getattr(self.model, "scratch", None) is not None:
            raise LoudError(
                "incremental decode cannot carry scratchpad state over multiple passes",
                "use loop_passes=1 or the full forward",
            )
        seq = self._validate_prompt(ids)
        self._zero_states()
        head = (seq // self.tile) * self.tile
        pieces: list[torch.Tensor] = []
        if head:  # `_tail_logits` already wrote the greedy next token
            pieces.append(self._run_window(ids[:, :head]))
            self.pos.fill_(head)
        for index in range(head, seq):
            self.token.copy_(ids[:, index : index + 1])
            pieces.append(self._step())
            self.pos.add_(1)
        return torch.cat(pieces, dim=1)

    def _run_window(self, ids: torch.Tensor) -> torch.Tensor:
        return self._tail_logits(self._passes(self.model.embed(ids)))

    def _block_window(self, block: Any, x: torch.Tensor, st: Any) -> torch.Tensor:
        seq = int(x.shape[1])
        normed = block.norm1(x)
        if isinstance(block.attn, KDA):
            attn, state = block.attn.run(normed, None, None)
            st.S.copy_(state)
            st.conv.copy_(block.attn.project(normed[:, -st.conv.shape[1] :]))
        else:
            attn = block.attn(normed)
            k, v = block.attn.project_kv(normed)
            st.k[:, :, :seq].copy_(k), st.v[:, :, :seq].copy_(v)
        x, normed = fused.residual_norm(x, attn, block.norm2.weight, block.norm2.eps)
        return cast(torch.Tensor, x + block.mlp(normed))

    def _block_prefill(self, block: Any, x: torch.Tensor, st: Any, seq: int) -> torch.Tensor:
        return self._block_window(block, x, st)

    # ------------------------------------------------------------ prefix cache
    def _snapshot(self, length: int) -> _PrefixSnapshot:
        rows = [
            [
                (st.S.clone(), st.conv.clone())
                if isinstance(st, _KDAState)
                else (st.k[:, :, :length].clone(), st.v[:, :, :length].clone())
                for st in row
            ]
            for row in self.states
        ]
        return _PrefixSnapshot(rows, self.token.clone())

    def _restore(self, snap: _PrefixSnapshot, length: int) -> bool:
        tok = snap.token
        if (
            tok.shape != self.token.shape
            or tok.dtype != self.token.dtype
            or tok.device != self.token.device
        ):
            return False  # bad token: refuse before any state is copied
        if len(snap.states) != len(self.states) or any(
            len(a) != len(b) for a, b in zip(self.states, snap.states, strict=True)
        ):
            return False
        flat = [
            (st, pair)
            for row, srow in zip(self.states, snap.states, strict=True)
            for st, pair in zip(row, srow, strict=True)
        ]

        def ok(st: Any, pair: tuple[torch.Tensor, torch.Tensor]) -> bool:
            parts = (st.S, st.conv) if isinstance(st, _KDAState) else (st.k, st.v)
            for p, s in zip(pair, parts, strict=True):
                if p.device != s.device or p.dtype != s.dtype:
                    return False
                sliced = (
                    not isinstance(st, _KDAState)
                    and p.ndim == 4
                    and p.shape[:2] == s.shape[:2]
                    and p.shape[3:] == s.shape[3:]
                )
                if p.shape != s.shape and not (sliced and p.shape[2] == length):
                    return False
            return True

        if not all(ok(st, pair) for st, pair in flat):
            return False
        for st, pair in flat:  # validate-all-then-copy: a miss never half-restores
            if isinstance(st, _KDAState):
                st.S.copy_(pair[0])
                st.conv.copy_(pair[1])
            else:  # tail beyond `length` keeps stale KV; `_gqa_step` masks keys
                # > pos, but a NaN/Inf tail propagates (accepted limitation)
                st.k[:, :, :length].copy_(pair[0]), st.v[:, :, :length].copy_(pair[1])
        self.pos.fill_(length)
        self.token.copy_(snap.token)
        return True

    @torch.no_grad()
    def prefill_cached(self, ids: torch.Tensor, cache: PrefixCache) -> tuple[torch.Tensor, int]:
        # One host copy per prefill keys the cache; the decode loop adds no
        # per-token host sync and the hit path copies state device-side only.
        # The suffix recomputes through the exact per-position recurrence.
        # Return shape: a miss is full-sequence logits, a hit is suffix-only.
        if self.batch != 1 or ids.shape[0] != 1:
            raise LoudError("the prefix cache carries one sequence", "decode it at batch 1")
        if getattr(self.model, "scratch", None) is not None:
            raise LoudError("prefix cache cannot carry scratchpad state", "serve it uncached")
        if cache.block % self.tile:
            raise LoudError(
                f"prefix block {cache.block} does not tile chunk {self.tile}",
                "use a block multiple of the chunk",
            )
        seq = self._validate_prompt(ids)
        self.checkpoint_id = self._live_checkpoint_id()
        cache.bind(self.model, self.checkpoint_id)
        id_bytes = ids.detach().cpu().contiguous().numpy().tobytes()
        hit, snap = cache.lookup(id_bytes, seq)
        if snap is not None and self._restore(snap, hit):
            cache.hits += 1  # only a successful restore is a hit
        else:  # miss semantics (found-but-unrestorable counts miss, no shorter retry)
            if snap is not None:
                cache.misses += 1
            hit = 0
            self._zero_states()
        pieces: list[torch.Tensor] = []
        start = hit
        if start == 0:
            # Cold miss opens with one fresh window over the first block (or the
            # tiled head when it is shorter); boundaries crossed by the exact
            # per-position suffix below are snapshotted as they are reached.
            end = min(cache.block, (seq // self.tile) * self.tile)
            if end:
                pieces.append(self._run_window(ids[:, :end]))
                self.pos.fill_(end)
                cache.store(id_bytes[: end * 8], self._snapshot(end))
                start = end
        while start < seq:
            self.token.copy_(ids[:, start : start + 1])
            pieces.append(self._step())
            self.pos.add_(1)
            start += 1
            if start % cache.block == 0:
                cache.store(id_bytes[: start * 8], self._snapshot(start))
        return torch.cat(pieces, dim=1), hit

    # ------------------------------------------------------------------ graph
    @torch.no_grad()
    def capture(self) -> None:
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
        self.pos.copy_(saved[0]), self.token.copy_(saved[1])
        torch.cuda.synchronize()

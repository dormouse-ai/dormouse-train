"""Radix prefix cache v2: hashed block tree, host-RAM pages, chunked prefill.

The tree keys a prefix by 16-byte blake2b hashes over ``parent_hash || block_ids``;
the leaf-ish snapshot nodes hold shared GQA KV pages, KDA ``(S, conv)`` snapshots
(every checkpoint interval and at exact prompt ends) and the MoE router prefix.
All tensors live in host RAM; a decode session keeps only its active state.

``prefill_cached(session, ids, cache)`` restores the longest restorable prefix
atomically, then runs the suffix in KDA/GQA chunks through
``_prefill_chunk`` (KDA FLA initial_state + conv carry, GQA attend_from over the
cached KV + chunk).  A remainder shorter than the KDA chunk still steps one token
at a time; everything longer runs as whole chunks (~57 ms per 2048 instead of
~5.4 s per-token steps).
"""

from __future__ import annotations

import hashlib
import time
import weakref
from collections.abc import Callable
from typing import Any, cast

import torch
from dormouse_core.errors import LoudError

from dormouse_train.model import actstore, fused
from dormouse_train.model.gqa import GQA
from dormouse_train.model.kda import KDA
from dormouse_train.model.loops import GATE_FLOOR

__all__ = ["RadixPrefixCache", "prefill_cached"]

HASH_SIZE = 16
_CHECKPOINT_TOKENS = 1024


def _ids_bytes(ids: torch.Tensor) -> bytes:
    """Raw little-endian int64 bytes of a 1-D token tensor."""
    flat = ids.detach().to(device="cpu", dtype=torch.int64).contiguous().view(-1)
    return flat.numpy().tobytes()


def _hash(parent: bytes, token_bytes: bytes) -> bytes:
    return hashlib.blake2b(parent + token_bytes, digest_size=HASH_SIZE).digest()


def _bytes_of(obj: Any) -> int:
    if torch.is_tensor(obj):
        return int(obj.numel()) * int(obj.element_size())
    if isinstance(obj, (tuple, list)):
        return sum(_bytes_of(item) for item in obj)
    if isinstance(obj, dict):
        return sum(_bytes_of(item) for item in obj.values())
    return 0


class _Tail:
    """Exact/off-grid snapshot attached to the aligned block node before it."""

    __slots__ = (
        "checkpoint",
        "hash",
        "hits",
        "kda",
        "kv",
        "last_used",
        "length",
        "logits",
        "moe",
        "node",
        "pinned",
        "reused_bytes",
        "token",
    )

    def __init__(
        self,
        node: _Node,
        length: int,
        tail_hash: bytes,
        now: float,
        checkpoint: bool,
    ) -> None:
        self.node, self.length, self.hash = node, int(length), tail_hash
        self.kda: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None
        self.moe: Any = None
        self.kv: tuple[tuple[torch.Tensor, ...], ...] | None = None
        self.token: torch.Tensor | None = None
        self.logits: torch.Tensor | None = None
        self.checkpoint, self.hits, self.reused_bytes = checkpoint, 0, 0
        self.pinned, self.last_used = False, now

    def nbytes(self) -> int:
        return (
            _bytes_of(self.kda)
            + _bytes_of(self.moe)
            + _bytes_of(self.kv)
            + _bytes_of(self.token)
            + _bytes_of(self.logits)
        )


class _Node:
    __slots__ = (
        "checkpoint",
        "children",
        "depth",
        "hash",
        "hits",
        "kda",
        "kv",
        "last_used",
        "logits",
        "moe",
        "parent",
        "pinned",
        "reused_bytes",
        "tails",
        "token",
    )

    def __init__(self, parent: _Node | None, depth: int, key: bytes, now: float) -> None:
        self.parent, self.depth, self.hash = parent, int(depth), key
        self.children: dict[bytes, _Node] = {}
        self.kv: tuple[tuple[torch.Tensor, ...], ...] | None = None
        self.kda: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None
        self.moe: Any = None
        self.token: torch.Tensor | None = None
        self.logits: torch.Tensor | None = None
        self.tails: dict[int, dict[bytes, _Tail]] = {}
        self.pinned, self.checkpoint = False, False
        self.hits, self.reused_bytes, self.last_used = 0, 0, now

    def nbytes(self) -> int:
        return (
            _bytes_of(self.kv)
            + _bytes_of(self.kda)
            + _bytes_of(self.moe)
            + _bytes_of(self.token)
            + _bytes_of(self.logits)
            + sum(tail.nbytes() for by_len in self.tails.values() for tail in by_len.values())
        )


def _flat_cpu(t: torch.Tensor) -> torch.Tensor:
    return t.detach().to(device="cpu", copy=True).contiguous()


def _page(state: Any, start: int, end: int) -> tuple[torch.Tensor, ...]:
    state.flush()
    return tuple(_flat_cpu(part[:, :, start:end]) for part in state.parts())


def _kda_page(state: Any) -> tuple[torch.Tensor, torch.Tensor]:
    S, conv = state.parts()
    return _flat_cpu(S), _flat_cpu(conv)


def _tensor_size(obj: Any) -> int:
    return _bytes_of(obj)


class RadixPrefixCache:
    """Hash-linked prefix tree with host-RAM KV pages and KDA/MoE snapshots."""

    def __init__(
        self,
        max_bytes: int,
        block: int = 64,
        *,
        checkpoint_interval: int = _CHECKPOINT_TOKENS,
        ttl_s: float = 72.0 * 3600.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if int(max_bytes) < 1:
            raise LoudError(f"cache budget {max_bytes} holds nothing", "budget >= 1 byte")
        if int(block) < 1:
            raise LoudError(f"prefix block {block} holds no tokens", "use a positive block")
        self.max_bytes, self.block = int(max_bytes), int(block)
        self.checkpoint_interval = int(checkpoint_interval)
        self.ttl_s = float(ttl_s)
        self._clock: Callable[[], float] = clock or time.monotonic
        self.hits, self.misses = 0, 0
        self.requests, self.hit_requests = 0, 0
        self.prompt_tokens, self.hit_tokens = 0, 0
        self.restore_ms: list[float] = []
        self.prefill_ms: list[float] = []
        self.evictions = 0
        self._bytes = 0
        self._owner_ref: Any = None
        self._owner_ckpt: Any = None
        self._owner_bound, self._owner_ok = False, True
        self._gqa_slots: list[tuple[int, int]] = []
        self._kda_slots: list[tuple[int, int]] = []
        self._has_kda = False
        self._has_moe = False
        self._reset_tree()

    # ----------------------------------------------------------- ownership
    def _reset_tree(self) -> None:
        root = _Node(None, 0, b"\x00" * HASH_SIZE, self._clock())
        root.pinned = True
        self.root = root
        self._bytes = 0

    def invalidate(self) -> None:
        """Drop every cached prefix; request/hit counters are preserved."""
        self._reset_tree()

    def bind(self, model: Any, checkpoint_id: str | None = None) -> None:
        ckpt = (
            checkpoint_id
            or getattr(model, "checkpoint_id", None)
            or getattr(model, "checkpoint_path", None)
        )
        try:
            new_ref: Any = weakref.ref(model)
        except TypeError:
            new_ref = None
        same = (new_ref is None and self._owner_ref is None) or (
            new_ref is not None and self._owner_ref is not None and self._owner_ref() is model
        )
        if self._owner_bound and not (same and ckpt == self._owner_ckpt):
            self.invalidate()
        self._owner_bound = True
        self._owner_ref, self._owner_ckpt = new_ref, ckpt
        self._owner_ok = new_ref is not None or ckpt is not None
        if same and self._owner_bound and self._gqa_slots:
            return
        blocks = list(cast(Any, model.blocks))
        passes = int(getattr(getattr(model, "config", None), "loop_passes", 1))
        self._gqa_slots = [
            (p, i) for p in range(passes) for i, b in enumerate(blocks) if isinstance(b.attn, GQA)
        ]
        self._kda_slots = [
            (p, i) for p in range(passes) for i, b in enumerate(blocks) if isinstance(b.attn, KDA)
        ]
        self._has_kda = bool(self._kda_slots)
        self._has_moe = any(
            hasattr(getattr(b, "mlp", None), "enable_decode_prefix")
            and getattr(getattr(b, "mlp", None), "sg_top1", False)
            and not getattr(getattr(b, "mlp", None), "static_route", False)
            for b in blocks
        )

    def _owner_live(self) -> bool:
        if self._owner_ref is not None and self._owner_ref() is None:
            self.invalidate()
            return False
        return not (self._owner_bound and not self._owner_ok)

    # ------------------------------------------------------------ accounting
    @property
    def bytes_used(self) -> int:
        return self._bytes

    def __len__(self) -> int:
        count = 0
        for node in self._nodes():
            if node.kda is not None or node.logits is not None:
                count += 1
            count += sum(len(by_len) for by_len in node.tails.values())
        return count

    def _nodes(self) -> list[_Node]:
        out: list[_Node] = []
        stack = [self.root]
        while stack:
            node = stack.pop()
            out.append(node)
            stack.extend(node.children.values())
        return out

    def _recount(self) -> None:
        self._bytes = sum(node.nbytes() for node in self._nodes())

    # ---------------------------------------------------------------- hashing
    def _walk(self, ids_bytes: bytes, seq: int) -> tuple[list[_Node], _Node, bool]:
        """Node path up to the deepest hash match; returns (path, node, kv_ok)."""
        node, depth = self.root, 0
        path = [node]
        kv_ok = True
        while depth + self.block <= seq:
            block_bytes = ids_bytes[depth * 8 : (depth + self.block) * 8]
            child = node.children.get(_hash(node.hash, block_bytes))
            if child is None:
                break
            node = child
            depth += self.block
            path.append(node)
            if self._gqa_slots and node.kv is None:
                kv_ok = False
        return path, node, kv_ok

    def pin(self, ids: torch.Tensor) -> int:
        """Protect the cached path of a system prompt (or any shared prefix)."""
        ids_bytes, seq = _ids_bytes(ids), int(ids.numel())
        path, node, _ = self._walk(ids_bytes, (seq // self.block) * self.block)
        for item in path:
            item.pinned = True
        # Also pin tails matching the exact prompt length.
        rem = seq - int(node.depth)
        if 0 < rem < self.block:
            h = _hash(node.hash, ids_bytes[int(node.depth) * 8 : seq * 8])
            tail = node.tails.get(rem, {}).get(h)
            if tail is not None:
                tail.pinned = True
        return len(path) - 1

    # ----------------------------------------------------------------- lookup
    def _source_ok(self, node: _Node, tail: _Tail | None, kv_ok: bool, seq: int) -> bool:
        if not kv_ok:
            return False
        src: Any = tail if tail is not None else node
        if tail is not None and self._gqa_slots and tail.kv is None:
            return False
        if self._has_kda and src.kda is None:
            return False
        if self._has_moe and src.moe is None:
            return False
        hit = node.depth + (tail.length if tail is not None else 0)
        return not (hit == seq and src.logits is None)

    def lookup(
        self, ids: torch.Tensor, seq: int | None = None
    ) -> tuple[int, tuple[_Node, _Tail | None]]:
        """Longest restorable prefix; does not mutate state or count hits."""
        if self._owner_ref is not None and self._owner_ref() is None:
            self.invalidate()
            return 0, (self.root, None)
        if self._owner_bound and not self._owner_ok:
            return 0, (self.root, None)
        n = int(ids.numel()) if seq is None else int(seq)
        ids_bytes = _ids_bytes(ids)[: n * 8]
        self._expire()
        node, depth, kv_ok = self.root, 0, True
        best: tuple[int, _Node, _Tail | None] = (0, self.root, None)
        path_nodes = [self.root]
        while True:
            # tails at current node (exact/off-grid snapshots)
            rem = n - depth
            if node.tails and rem > 0:
                for r, by_hash in node.tails.items():
                    if r > rem or r >= self.block:
                        continue
                    h = _hash(node.hash, ids_bytes[depth * 8 : (depth + r) * 8])
                    tail = by_hash.get(h)
                    if (
                        tail is not None
                        and depth + r > best[0]
                        and self._source_ok(node, tail, kv_ok, n)
                    ):
                        best = (depth + r, node, tail)
            if self._source_ok(node, None, kv_ok, n) and depth > best[0]:
                best = (depth, node, None)
            if depth + self.block > n:
                break
            block_bytes = ids_bytes[depth * 8 : (depth + self.block) * 8]
            child = node.children.get(_hash(node.hash, block_bytes))
            if child is None:
                break
            node = child
            depth += self.block
            path_nodes.append(node)
            if self._gqa_slots and child.kv is None:
                kv_ok = False
        if best[0] <= 0:
            return 0, (self.root, None)
        self._mark_used(best[1], best[2], path_nodes)
        return best[0], (best[1], best[2])

    def _mark_used(self, node: _Node, tail: _Tail | None, path: list[_Node]) -> None:
        now = self._clock()
        src: Any = tail if tail is not None else node
        src.hits += 1
        src.last_used = now
        src.reused_bytes += max(1, src.nbytes())
        for item in path:
            item.last_used = now
            if item is node:
                break

    def restore(
        self, session: Any, hit: int, source: tuple[_Node, _Tail | None]
    ) -> tuple[bool, torch.Tensor | None]:
        """Validate and restore a lookup plan into `session`.

        Returns `(ok, cached_last_logits_or_None)`; a failed validation never
        mutates live session state.
        """
        node, tail = source
        if hit <= 0 and node is self.root and tail is None:
            return False, None
        # Collect path pages from root to the snapshot parent/tail.
        chain: list[_Node] = []
        cur: _Node | None = node
        while cur is not None and cur is not self.root:
            chain.append(cur)
            cur = cur.parent
        chain.reverse()
        pages: list[tuple[int, int, Any]] = []
        for item in chain:
            pages.append((item.depth - self.block, item.depth, item))
        if tail is not None:
            pages.append((node.depth, node.depth + tail.length, tail))
        # Validate state slots match the cache's bound layout.
        gqa_states = [
            session.states[p][b]
            for p, b in self._gqa_slots
            if p < len(session.states) and b < len(session.states[p])
        ]
        kda_states = [
            session.states[p][b]
            for p, b in self._kda_slots
            if p < len(session.states) and b < len(session.states[p])
        ]
        if len(gqa_states) != len(self._gqa_slots) or len(kda_states) != len(self._kda_slots):
            return False, None
        src: Any = tail if tail is not None else node
        if self._has_kda:
            if src.kda is None or len(src.kda) != len(kda_states):
                return False, None
            for (S, conv), st in zip(src.kda, kda_states, strict=True):
                if (
                    S.shape != st.S.shape
                    or S.dtype != st.S.dtype
                    or conv.shape != st.conv.shape
                    or conv.dtype != st.conv.dtype
                ):
                    return False, None
        if self._has_moe:
            if src.moe is None or len(src.moe) != session.passes:
                return False, None
            live_rows = session._prefix_state()
            for pass_index, row in enumerate(src.moe):
                if len(row) != len(live_rows[pass_index]):
                    return False, None
                for b, entry in enumerate(row):
                    live = live_rows[pass_index][b]
                    if (entry is None) != (live is None):
                        return False, None
                    if (
                        entry is not None
                        and live is not None
                        and (
                            entry[0].shape != live[0].shape
                            or entry[0].dtype != live[0].dtype
                            or entry[1].shape != live[1].shape
                            or entry[1].dtype != live[1].dtype
                        )
                    ):
                        return False, None
        token = src.token
        if token is not None and (
            token.shape != session.token.shape or token.dtype != session.token.dtype
        ):
            return False, None
        # Validate all GQA pages before touching live state.
        frames: list[tuple[int, int, Any]] = []
        if self._gqa_slots:
            for st in gqa_states:
                st.flush()
            if len(pages) == 0:
                return False, None
            expected = 0
            for start, end, holder in pages:
                if start != expected or end <= start:
                    return False, None
                page = holder.kv
                if page is None or len(page) != len(gqa_states):
                    return False, None
                for entry, st in zip(page, gqa_states, strict=True):
                    live_parts = st.parts()
                    if len(entry) != len(live_parts):
                        return False, None
                    for p_cpu, p_live in zip(entry, live_parts, strict=True):
                        if p_cpu.dtype != p_live.dtype or p_cpu.shape[:2] != p_live.shape[:2]:
                            return False, None
                        if p_cpu.shape[2] != end - start or p_cpu.shape[3:] != p_live.shape[3:]:
                            return False, None
                frames.append((start, end, page))
                expected = end
            if expected != hit:
                return False, None
        # Copy phase.
        if self._has_kda:
            for (S, conv), st in zip(src.kda, kda_states, strict=True):
                st.S.copy_(S.to(st.S.device))
                st.conv.copy_(conv.to(st.conv.device))
        if self._has_moe:
            rows_gpu: list[list[tuple[torch.Tensor, torch.Tensor] | None]] = []
            for row in src.moe:
                out_row: list[tuple[torch.Tensor, torch.Tensor] | None] = []
                for entry in row:
                    if entry is None:
                        out_row.append(None)
                    else:
                        out_row.append(
                            (
                                entry[0].to(session.token.device),
                                entry[1].to(session.token.device),
                            )
                        )
                rows_gpu.append(out_row)
            session._set_prefix_state(rows_gpu)
        if self._gqa_slots:
            for slot_idx, st in enumerate(gqa_states):
                for part_idx, p_live in enumerate(st.parts()):
                    pieces = [entry[slot_idx][part_idx] for _, _, entry in frames]
                    joined = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=2)
                    p_live[:, :, :hit].copy_(joined.to(p_live.device))
        session.pos.fill_(hit)
        if src.token is not None:
            session.token.copy_(src.token.to(session.token.device))
        logits = src.logits
        if hit == int(session.pos) and logits is not None:
            return True, cast(torch.Tensor, logits.to(session.token.device))
        return True, None

    # ----------------------------------------------------------------- store
    def ensure_path(self, ids_bytes: bytes, depth: int) -> list[_Node]:
        """Create/find every block node up to `depth` (a block multiple)."""
        now = self._clock()
        node, pos, path = self.root, 0, [self.root]
        while pos + self.block <= depth:
            block_bytes = ids_bytes[pos * 8 : (pos + self.block) * 8]
            h = _hash(node.hash, block_bytes)
            child = node.children.get(h)
            if child is None:
                child = _Node(node, pos + self.block, h, now)
                node.children[h] = child
            child.last_used = now
            node = child
            pos += self.block
            path.append(node)
        return path

    def put_aligned_pages(
        self,
        session: Any,
        ids_bytes: bytes,
        from_depth: int,
        to_depth: int,
    ) -> None:
        """Copy aligned block pages [from_depth:to_depth] from live session states."""
        if to_depth <= from_depth:
            return
        if not self._gqa_slots:
            self.ensure_path(ids_bytes, to_depth)
            return
        path = self.ensure_path(ids_bytes, to_depth)
        nodes = [n for n in path[1:] if from_depth < n.depth <= to_depth]
        missing = [n for n in nodes if n.kv is None]
        if not missing:
            return
        # One GPU->CPU copy per GQA state over the whole new span, then split.
        for s_idx, (p, b) in enumerate(self._gqa_slots):
            st = session.states[p][b]
            st.flush()
            whole = [
                part[:, :, from_depth:to_depth].detach().to("cpu", copy=True) for part in st.parts()
            ]
            for node in missing:
                off = node.depth - self.block - from_depth
                page = tuple(t[:, :, off : off + self.block].contiguous() for t in whole)
                current = () if node.kv is None else node.kv
                if len(current) == s_idx:
                    node.kv = (*current, page)
        self._recount()

    def put_snapshot(
        self,
        session: Any,
        ids_bytes: bytes,
        pos: int,
        *,
        logits: torch.Tensor | None,
        checkpoint: bool,
        exact: bool,
    ) -> tuple[_Node, _Tail | None]:
        """Store KDA/MoE/token (+logits) at `pos`; aligned page or tail snapshot."""
        now = self._clock()
        aligned = (pos // self.block) * self.block
        path = self.ensure_path(ids_bytes, aligned)
        node = path[-1]
        kda = (
            tuple(_kda_page(session.states[p][b]) for p, b in self._kda_slots)
            if self._kda_slots
            else None
        )
        moe = _clone_prefix(session._prefix_state()) if self._has_moe else None
        token = _flat_cpu(session.token)
        last = None if logits is None else _flat_cpu(logits[:, -1:])
        tail: _Tail | None = None
        rem = pos - aligned
        if rem == 0:
            node.kda, node.moe, node.token = kda, moe, token
            node.logits = last
            node.checkpoint = node.checkpoint or checkpoint or exact
            node.last_used = now
        else:
            tail_hash = _hash(node.hash, ids_bytes[aligned * 8 : pos * 8])
            by_hash = node.tails.setdefault(rem, {})
            tail = by_hash.get(tail_hash)
            if tail is None:
                tail = _Tail(node, rem, tail_hash, now, checkpoint or exact)
                by_hash[tail_hash] = tail
            tail.kda, tail.moe, tail.token, tail.logits = kda, moe, token, last
            tail.checkpoint = tail.checkpoint or checkpoint or exact
            tail.last_used = now
            if self._gqa_slots:
                tail.kv = tuple(
                    _page(session.states[p][b], aligned, pos) for p, b in self._gqa_slots
                )
        self._recount()
        self._enforce_budget()
        return node, tail

    # ------------------------------------------------------------- eviction
    def _expire(self) -> None:
        if self.ttl_s <= 0:
            return
        now = self._clock()
        nodes = sorted(self._nodes(), key=lambda n: -n.depth)
        changed = False
        for node in nodes:
            for r in list(node.tails):
                for h, tail in list(node.tails[r].items()):
                    if not tail.pinned and now - tail.last_used > self.ttl_s:
                        del node.tails[r][h]
                        changed = True
                if not node.tails[r]:
                    del node.tails[r]
            if (
                node is not self.root
                and not node.children
                and not node.pinned
                and now - node.last_used > self.ttl_s
                and node.parent is not None
            ):
                node.parent.children.pop(node.hash, None)
                node.parent = None
                changed = True
        if changed:
            self._recount()

    def _enforce_budget(self) -> None:
        self._expire()
        while self._bytes > self.max_bytes:
            leaves = [
                n for n in self._nodes() if n is not self.root and not n.children and not n.pinned
            ]
            if leaves:
                leaves.sort(key=lambda n: (n.checkpoint, n.reused_bytes, n.hits, n.last_used))
                victim = leaves[0]
                if victim.parent is not None:
                    victim.parent.children.pop(victim.hash, None)
                    victim.parent = None
                self.evictions += 1
                self._recount()
                continue
            tails: list[tuple[_Node, _Tail]] = []
            for node in self._nodes():
                if node.pinned:
                    continue
                for by_len in node.tails.values():
                    for tail in by_len.values():
                        if not tail.pinned:
                            tails.append((node, tail))
            if tails:
                tails.sort(
                    key=lambda pair: (
                        pair[1].checkpoint,
                        pair[1].reused_bytes,
                        pair[1].last_used,
                    )
                )
                node, tail = tails[0]
                by_hash = node.tails.get(tail.length, {})
                by_hash.pop(tail.hash, None)
                if not by_hash and tail.length in node.tails:
                    del node.tails[tail.length]
                self.evictions += 1
                self._recount()
                continue
            # All remaining nodes are pinned/protected: keep them.
            break

    # --------------------------------------------------------------- metrics
    def record(
        self,
        seq: int,
        hit: int,
        restore_s: float,
        prefill_s: float,
        *,
        restored: bool,
    ) -> None:
        self.requests += 1
        self.prompt_tokens += seq
        self.hit_tokens += hit
        if hit > 0:
            self.hit_requests += 1
        if restored:
            self.hits += 1
        else:
            self.misses += 1
        self.restore_ms.append(restore_s * 1000.0)
        self.prefill_ms.append(prefill_s * 1000.0)

    @property
    def request_hit_rate(self) -> float:
        return self.hit_requests / self.requests if self.requests else 0.0

    @property
    def token_hit_rate(self) -> float:
        return self.hit_tokens / self.prompt_tokens if self.prompt_tokens else 0.0

    @staticmethod
    def _pct(samples: list[float], q: float) -> float:
        if not samples:
            return 0.0
        ordered = sorted(samples)
        index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
        return ordered[index]

    def restore_ms_p50(self) -> float:
        return self._pct(self.restore_ms, 0.5)

    def restore_ms_p95(self) -> float:
        return self._pct(self.restore_ms, 0.95)

    def prefill_ms_p50(self) -> float:
        return self._pct(self.prefill_ms, 0.5)

    def prefill_ms_p95(self) -> float:
        return self._pct(self.prefill_ms, 0.95)


def _clone_prefix(prefixes: Any) -> Any:
    if isinstance(prefixes, list):
        return [_clone_prefix(item) for item in prefixes]
    if isinstance(prefixes, tuple):
        return tuple(_clone_prefix(item) for item in prefixes)
    return _flat_cpu(prefixes)


def _read_gqa_prefix(state: Any, length: int) -> tuple[torch.Tensor, torch.Tensor] | None:
    if length <= 0:
        return None
    mode = state.mode
    if mode == "bf16":
        return state.k[:, :, :length], state.v[:, :, :length]
    if mode == "int8":
        from dormouse_train.model.decode import _load_int8

        return (
            _load_int8(state.k[:, :, :length], state.ks[:, :, :length], state.dtype),
            _load_int8(state.v[:, :, :length], state.vs[:, :, :length], state.dtype),
        )
    if mode in ("iso3", "iso3k"):
        state.flush()
        assert state.codec is not None and state.kn is not None
        k = state.codec.decode(state.k[:, :, :length], state.kn[:, :, :length], dtype=state.dtype)
        if mode == "iso3k":
            return k, state.v[:, :, :length]
        assert state.vn is not None
        v = state.codec.decode(state.v[:, :, :length], state.vn[:, :, :length], dtype=state.dtype)
        return k, v
    packed_k, packed_v = state.k[:, :, :length], state.v[:, :, :length]
    scales_k, scales_v = state.ks[:, :, :length], state.vs[:, :, :length]
    shape = (state.shape[0], state.shape[1], length, state.shape[3])
    return (
        actstore.load_fp4(packed_k, scales_k, shape, state.dtype),
        actstore.load_fp4(packed_v, scales_v, shape, state.dtype),
    )


def _write_gqa_range(state: Any, start: int, k: torch.Tensor, v: torch.Tensor) -> None:
    end = start + k.shape[2]
    if state.mode == "bf16":
        state.k[:, :, start:end].copy_(k)
        state.v[:, :, start:end].copy_(v)
        return
    if state.mode in ("iso3", "iso3k"):
        state.flush()
        assert state.codec is not None and state.kn is not None
        kc, kn = state.codec.encode(k)
        state.k[:, :, start:end].copy_(kc)
        state.kn[:, :, start:end].copy_(kn)
        if state.mode == "iso3k":
            state.v[:, :, start:end].copy_(v.to(dtype=state.v.dtype))
        else:
            assert state.vn is not None
            vc, vn = state.codec.encode(v)
            state.v[:, :, start:end].copy_(vc)
            state.vn[:, :, start:end].copy_(vn)
        return
    kc, ks, vc, vs = state._encode(k, v)
    state.k[:, :, start:end].copy_(kc)
    state.v[:, :, start:end].copy_(vc)
    state.ks[:, :, start:end].copy_(ks)
    state.vs[:, :, start:end].copy_(vs)


def _gqa_chunk(
    gqa: GQA,
    normed: torch.Tensor,
    state: Any,
    positions: torch.Tensor,
    start: int,
) -> torch.Tensor:
    attn: torch.Tensor
    if start == 0:
        attn = cast(torch.Tensor, gqa(normed))
        k, v = gqa.project_kv(normed)
    else:
        k, v = gqa.project_kv(normed, positions)
        pref = _read_gqa_prefix(state, start)
        if pref is not None:
            k_all = torch.cat((pref[0], k), dim=2)
            v_all = torch.cat((pref[1], v), dim=2)
        else:
            k_all, v_all = k, v
        attn = gqa.attend_from(normed, (k_all, v_all), positions)
    _write_gqa_range(state, start, k, v)
    return attn


def _attn_chunk(
    block: Any, stream: torch.Tensor, state: Any, positions: torch.Tensor, start: int
) -> torch.Tensor:
    normed = block.norm1(stream)
    if isinstance(block.attn, KDA):
        attn, anew = block.attn.run(normed, None, state.S, conv0=state.conv)
        state.S.copy_(anew)
        width = state.conv.shape[1]
        state.conv.copy_(block.attn.project(normed[:, -width:]))
        return attn
    return _gqa_chunk(block.attn, normed, state, positions, start)


def _block_chunk(
    block: Any, x: torch.Tensor, state: Any, positions: torch.Tensor, start: int
) -> torch.Tensor:
    normed = block.norm1(x)
    if isinstance(block.attn, KDA):
        attn, anew = block.attn.run(normed, None, state.S, conv0=state.conv)
        state.S.copy_(anew)
        width = state.conv.shape[1]
        state.conv.copy_(block.attn.project(normed[:, -width:]))
    else:
        attn = _gqa_chunk(block.attn, normed, state, positions, start)
    x, normed = fused.residual_norm(x, attn, block.norm2.weight, block.norm2.eps)
    return cast(torch.Tensor, x + block.mlp(normed))


def _passes_chunk(
    session: Any, h: torch.Tensor, positions: torch.Tensor, start: int
) -> torch.Tensor:
    model = session.model
    for moe in session._prefix_moes:
        moe._decode_owner = session._prefix_owner
        moe._decode_pass = 0
    for index in range(session.passes):
        if index:
            for moe in session._prefix_moes:
                moe._decode_pass = index
        row = session.states[index]
        if index == 0:
            for block, st in zip(cast(Any, model.blocks), row, strict=True):
                h = _block_chunk(block, h, st, positions, start)
            continue
        gates = model.loop_gates
        assert gates is not None
        beta = gates.score(h, index - 1).clamp(GATE_FLOOR, 1.0)
        inner = h
        for block, st in zip(cast(Any, model.blocks), row, strict=True):
            inner = _block_chunk(block, inner, st, positions, start)
        h = fused.residual_scale(h, inner - h, beta)
    for moe in session._prefix_moes:
        moe._decode_owner = None
    return h


def _attnres_block_chunk(
    session: Any,
    block: Any,
    state: Any,
    loop: Any,
    layer: int,
    loop_layer: int | None,
    base: list[torch.Tensor],
    running: torch.Tensor,
    prev_sums: list[torch.Tensor] | None,
    x0: torch.Tensor,
    positions: torch.Tensor,
    start: int,
) -> torch.Tensor:
    stream = loop.depth_input(layer, 0, [*base, running])
    if loop_layer is not None:
        stream, _ = loop.gated_input(loop_layer, 0, stream, prev_sums, x0, None)
    attn = _attn_chunk(block, stream, state, positions, start)
    running = running + attn.to(running.dtype)
    stream = loop.depth_input(layer, 1, [*base, running])
    if loop_layer is not None:
        stream, _ = loop.gated_input(loop_layer, 1, stream, prev_sums, x0, None)
    mlp = cast(torch.Tensor, block.mlp(block.norm2(stream)))
    return running + mlp.to(running.dtype)


def _passes_attnres_chunk(
    session: Any, h: torch.Tensor, positions: torch.Tensor, start: int
) -> torch.Tensor:
    model = session.model
    loop = model.attnres_loop
    assert loop is not None
    blocks = list(cast(Any, model.blocks))
    prelude_end, loop_end = int(model.loop_start), int(model.loop_end)
    loop_blocks = blocks[prelude_end:loop_end]
    coda = blocks[loop_end:]
    half = (len(loop_blocks) + 1) // 2
    for moe in session._prefix_moes:
        moe._decode_owner = session._prefix_owner
        moe._decode_pass = 0
    v0 = h
    stream = v0
    v1 = torch.zeros_like(v0)
    for index in range(prelude_end):
        block, st = blocks[index], session.states[0][index]
        attn = _attn_chunk(block, stream, st, positions, start)
        residual, normed = fused.residual_norm(stream, attn, block.norm2.weight, block.norm2.eps)
        mlp = block.mlp(normed)
        stream = residual + mlp
        v1 = v1 + attn.to(v1.dtype)
        v1 = v1 + mlp.to(v1.dtype)
    x0 = v1
    prev_sums: list[torch.Tensor] | None = None
    final = v0
    for pass_index in range(session.passes):
        if pass_index:
            for moe in session._prefix_moes:
                moe._decode_pass = pass_index
        row = session.states[pass_index]
        running2 = torch.zeros_like(v0)
        base2: list[torch.Tensor] = [v0, v1]
        for offset in range(half):
            index = prelude_end + offset
            running2 = _attnres_block_chunk(
                session,
                blocks[index],
                row[index],
                loop,
                offset,
                offset,
                base2,
                running2,
                prev_sums,
                x0,
                positions,
                start,
            )
        running3 = torch.zeros_like(v0)
        base3: list[torch.Tensor] = [v0, v1, running2]
        for offset in range(len(loop_blocks) - half):
            index = prelude_end + half + offset
            layer = half + offset
            running3 = _attnres_block_chunk(
                session,
                blocks[index],
                row[index],
                loop,
                layer,
                layer,
                base3,
                running3,
                prev_sums,
                x0,
                positions,
                start,
            )
        running4 = torch.zeros_like(v0)
        base4: list[torch.Tensor] = [v0, v1, running2, running3]
        for offset in range(len(coda)):
            index = loop_end + offset
            layer = len(loop_blocks) + offset
            running4 = _attnres_block_chunk(
                session,
                blocks[index],
                row[index],
                loop,
                layer,
                None,
                base4,
                running4,
                None,
                x0,
                positions,
                start,
            )
        final = loop.final_input([v0, v1, running2, running3, running4])
        prev_sums = [running2, running3]
    for moe in session._prefix_moes:
        moe._decode_owner = None
    return final


def _prefill_chunk(session: Any, ids_chunk: torch.Tensor, start: int) -> torch.Tensor:
    """One chunk forward with carried KDA/conv state, GQA cached KV and Chunk MoE prefix."""
    seq = int(ids_chunk.shape[1])
    h = session.model.embed(ids_chunk)
    positions = torch.arange(start, start + seq, device=h.device, dtype=torch.long).unsqueeze(0)
    if session._attnres:
        h = _passes_attnres_chunk(session, h, positions, start)
    else:
        h = _passes_chunk(session, h, positions, start)
    return cast(torch.Tensor, session._tail_logits(h))


@torch.no_grad()
def prefill_cached(
    session: Any, ids: torch.Tensor, cache: RadixPrefixCache
) -> tuple[torch.Tensor, int]:
    """Radix-cached prefill: restore longest prefix, run suffix in chunks."""
    if session.batch != 1 or ids.shape[0] != 1:
        raise LoudError("the prefix cache carries one sequence", "decode it at batch 1")
    if int(session.tile) % cache.block:
        raise LoudError(
            f"prefix block {cache.block} does not tile chunk {session.tile}",
            "use a block divisor of the chunk",
        )
    seq = session._validate_prompt(ids)
    session.checkpoint_id = session._live_checkpoint_id()
    cache.bind(session.model, session.checkpoint_id)
    ids_cpu = ids.detach().to(device="cpu", dtype=torch.int64).contiguous()
    ids_bytes = _ids_bytes(ids_cpu)
    t_restore_start = time.perf_counter()
    hit, source = cache.lookup(ids_cpu, seq)
    restored = False
    logits: torch.Tensor | None = None
    if hit > 0:
        restored, logits = cache.restore(session, hit, source)
        if not restored:
            hit = 0
    if not restored:
        hit = 0
        session._zero_states()
    restore_elapsed = time.perf_counter() - t_restore_start if restored else 0.0
    if restored and hit == seq and logits is not None:
        cache.record(seq, hit, restore_elapsed, 0.0, restored=True)
        return logits, hit
    pieces: list[torch.Tensor] = []
    pos = hit
    copied_aligned = (pos // cache.block) * cache.block
    last_snap = pos
    exact_stored = False
    t_forward = time.perf_counter()
    while pos < seq:
        remaining = seq - pos
        if remaining < int(session.tile):
            break
        chunk_len = min(
            cache.checkpoint_interval, (remaining // int(session.tile)) * int(session.tile)
        )
        if pos % cache.checkpoint_interval:
            nxt = ((pos // cache.checkpoint_interval) + 1) * cache.checkpoint_interval
            diff = nxt - pos
            if 0 < diff <= cache.checkpoint_interval and diff % int(session.tile) == 0:
                chunk_len = diff
        ids_chunk = ids[:, pos : pos + chunk_len].to(session.token.device)
        out = _prefill_chunk(session, ids_chunk, pos)
        pieces.append(out)
        pos += chunk_len
        session.pos.fill_(pos)
        new_aligned = (pos // cache.block) * cache.block
        if new_aligned > copied_aligned:
            cache.put_aligned_pages(session, ids_bytes, copied_aligned, new_aligned)
            copied_aligned = new_aligned
        is_end = pos == seq
        if is_end or pos - last_snap >= cache.checkpoint_interval:
            cache.put_snapshot(
                session,
                ids_bytes,
                pos,
                logits=out[:, -1:],
                checkpoint=not is_end,
                exact=is_end,
            )
            last_snap = pos
            exact_stored = exact_stored or is_end
    while pos < seq:
        session.token.copy_(ids[:, pos : pos + 1])
        pieces.append(session._step())
        pos += 1
        session.pos.fill_(pos)
        new_aligned = (pos // cache.block) * cache.block
        if new_aligned > copied_aligned:
            cache.put_aligned_pages(session, ids_bytes, copied_aligned, new_aligned)
            copied_aligned = new_aligned
    if not exact_stored:
        final = pieces[-1] if pieces else logits
        cache.put_snapshot(
            session,
            ids_bytes,
            seq,
            logits=final,
            checkpoint=False,
            exact=True,
        )
    forward_elapsed = time.perf_counter() - t_forward
    result = torch.cat(pieces, dim=1) if pieces else cast(torch.Tensor, logits)
    cache.record(seq, hit, restore_elapsed, forward_elapsed, restored=restored)
    return result, hit

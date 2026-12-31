"""Standalone byte patcher: causal encoder, boundary head, full-patch pool, local decoder.

Spec: `train/research/BYTE-PATCHER-SPEC.md` Sec. 2.1 and 6.1. The byte alphabet is
0..255, `EOS=256`, with input-only modality tags 257..259 that the byte head never
scores. The local encoder is causal and runs over raw bytes; the local decoder is
causal, conditioned on the trunk state `u_m` through FiLM, sees only teacher-forced
target prefixes, and shares the 257-row byte table with the encoder. This module is
not wired into `DormouseModel` yet; it is the CPU-parity prototype.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import cast

import torch
from torch import nn
from torch.nn import functional as F

__all__ = [
    "BYTE_VOCAB",
    "EOS",
    "MAX_SYMBOL",
    "N_TABLE",
    "TAG_AUDIO",
    "TAG_IMAGE",
    "TAG_TEXT",
    "BytePatcher",
    "byte_window_bytes",
    "target_T_at",
]

BYTE_VOCAB = 256
EOS = 256
TAG_TEXT = 257
TAG_IMAGE = 258
TAG_AUDIO = 259
N_TABLE = 257
N_TAGS = 3
MAX_SYMBOL = N_TABLE + N_TAGS

#: One public class; the block helpers are private implementation details.
__concepts__ = ("BytePatcher",)

EPS = 1e-6
INIT_STD = 0.02


def _rms_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """`x * rsqrt(mean(x^2) + eps) * weight` along the last axis."""
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + EPS) * weight


class _RMSNorm(nn.Module):
    """RMSNorm with a learnable gain."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _rms_norm(x, self.weight)


class _GatedMLP(nn.Module):
    """`down(silu(gate(x)) * up(x))`, bias-free."""

    def __init__(self, d_l: int, d_ffn: int) -> None:
        super().__init__()
        self.gate = nn.Linear(d_l, d_ffn, bias=False)
        self.up = nn.Linear(d_l, d_ffn, bias=False)
        self.down = nn.Linear(d_ffn, d_l, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.down(F.silu(self.gate(x)) * self.up(x)))


class _LocalAttention(nn.Module):
    """Causal multi-head attention with a local window of `window` symbols."""

    def __init__(self, d_l: int, n_heads: int, window: int) -> None:
        super().__init__()
        if d_l % n_heads:
            raise ValueError(f"d_l={d_l} is not divisible by n_heads={n_heads}")
        self.n_heads = n_heads
        self.head_dim = d_l // n_heads
        self.window = window
        self.qkv = nn.Linear(d_l, 3 * d_l, bias=False)
        self.out = nn.Linear(d_l, d_l, bias=False)

    def _bias(
        self,
        length: int,
        device: torch.device,
        dtype: torch.dtype,
        valid: torch.Tensor | None,
    ) -> torch.Tensor:
        rows = torch.arange(length, device=device)[:, None]
        cols = torch.arange(length, device=device)[None, :]
        allowed = (cols <= rows) & ((rows - cols) < self.window)
        if valid is not None:
            # Keys must be valid; the diagonal always stays open so padded rows
            # never produce an all-masked softmax (NaN).
            key_valid = valid.bool().unsqueeze(1)
            allowed = allowed.unsqueeze(0) & (key_valid | (rows == cols).unsqueeze(0))
        else:
            allowed = allowed.unsqueeze(0)
        allowed = allowed.unsqueeze(1)
        bias = torch.zeros(*allowed.shape, device=device, dtype=dtype)
        bias.masked_fill_(~allowed, float("-inf"))
        return bias

    def forward(self, x: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        batch, length, d_l = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        #: Blocked causal local attention: queries in block b read keys from blocks
        #: b-1 and b only, so memory is O(N * window) instead of O(N^2). Short
        #: decoder rows (L <= window) use block=L instead of padding to 256.
        block = max(self.window, 256) if length > self.window else max(1, length)
        pad = (-length) % block
        n_blocks = (length + pad) // block
        if pad:
            q = F.pad(q, (0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, pad))
            if valid is not None:
                valid = F.pad(valid.bool(), (0, pad))
        q_b = q.reshape(batch, self.n_heads, n_blocks, block, self.head_dim)
        k_b = k.reshape(batch, self.n_heads, n_blocks, block, self.head_dim)
        v_b = v.reshape(batch, self.n_heads, n_blocks, block, self.head_dim)
        zeros_k = k_b.new_zeros(batch, self.n_heads, 1, block, self.head_dim)
        zeros_v = v_b.new_zeros(batch, self.n_heads, 1, block, self.head_dim)
        k_cat = torch.cat([torch.cat([zeros_k, k_b[:, :, :-1]], dim=2), k_b], dim=3)
        v_cat = torch.cat([torch.cat([zeros_v, v_b[:, :, :-1]], dim=2), v_b], dim=3)
        scores = torch.matmul(q_b, k_cat.transpose(-1, -2)) * (self.head_dim**-0.5)
        i = torch.arange(block, device=x.device)[:, None]
        j = torch.arange(2 * block, device=x.device)[None, :]
        j_cur = j - block
        is_cur = j >= block
        allowed_cur = is_cur & (j_cur <= i) & ((i - j_cur) < self.window)
        allowed_prev = (~is_cur) & ((i + block - j) < self.window)
        block_idx = torch.arange(n_blocks, device=x.device)[:, None, None]
        allowed = allowed_cur | (allowed_prev & (block_idx > 0))
        diag = is_cur & (j_cur == i)
        allowed = allowed[None, None, :, :, :]
        if valid is not None:
            valid_b = valid.reshape(batch, n_blocks, block).bool()
            prev_valid = torch.cat([valid_b.new_zeros(batch, 1, block), valid_b[:, :-1]], dim=1)
            key_valid = torch.cat([prev_valid, valid_b], dim=2)[:, None, :, None, :]
            allowed = allowed & (key_valid | diag[None, None, None, :, :])
        scores = scores.masked_fill(~allowed, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        out = torch.matmul(weights, v_cat)
        out = out.reshape(batch, self.n_heads, n_blocks * block, self.head_dim)
        out = out.transpose(1, 2)[:, :length].reshape(batch, length, d_l)
        return cast(torch.Tensor, self.out(out))


class _EncoderLayer(nn.Module):
    """Pre-norm causal local attention + gated MLP."""

    def __init__(self, d_l: int, d_ffn: int, n_heads: int, window: int) -> None:
        super().__init__()
        self.norm1 = _RMSNorm(d_l)
        self.attn = _LocalAttention(d_l, n_heads, window)
        self.norm2 = _RMSNorm(d_l)
        self.mlp = _GatedMLP(d_l, d_ffn)

    def forward(self, x: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), valid)
        return cast(torch.Tensor, x + self.mlp(self.norm2(x)))


class _DecoderLayer(nn.Module):
    """FiLM-conditioned pre-norm causal local attention + gated MLP."""

    def __init__(self, d_l: int, d_ffn: int, n_heads: int, window: int) -> None:
        super().__init__()
        self.film = nn.Linear(d_l, 2 * d_l, bias=False)
        self.norm1 = _RMSNorm(d_l)
        self.attn = _LocalAttention(d_l, n_heads, window)
        self.norm2 = _RMSNorm(d_l)
        self.mlp = _GatedMLP(d_l, d_ffn)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        x = x * (1.0 + gamma[:, None, :].to(x.dtype)) + beta[:, None, :].to(x.dtype)
        x = x + self.attn(self.norm1(x), valid)
        return cast(torch.Tensor, x + self.mlp(self.norm2(x)))


def _sinusoidal(index: torch.Tensor, d_l: int) -> torch.Tensor:
    """Fixed sinusoidal position embedding for patch positions `index [P]`."""
    half = d_l // 2
    if half == 0:
        return torch.zeros(index.shape[0], d_l, device=index.device)
    freqs = torch.exp(
        torch.arange(half, device=index.device, dtype=torch.float32) * (-math.log(10000.0) / half)
    )
    angles = index.to(torch.float32)[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
    if emb.shape[-1] < d_l:
        emb = F.pad(emb, (0, d_l - emb.shape[-1]))
    return emb


def _validate_ids(ids: torch.Tensor, *, allow_tags: bool, what: str) -> None:
    if ids.numel() == 0:
        return
    low = int(ids.min().item())
    high = int(ids.max().item())
    high_bound = MAX_SYMBOL if allow_tags else N_TABLE
    if low < 0 or high >= high_bound:
        raise ValueError(f"{what} ids must lie in [0, {high_bound}); got [{low}, {high}]")


def byte_window_bytes(
    seq_len: int,
    target_T: float,
    pack_docs: int = 1,
    margin: float = 0.85,
) -> int:
    """Bytes per window giving ~margin * seq_len patches (leaves room for pad/cap)."""
    if seq_len <= 0 or target_T <= 1.0 or pack_docs <= 0 or margin <= 0.0:
        raise ValueError("seq_len, pack_docs, margin and target_T must be valid")
    return max(2, round(seq_len * pack_docs * target_T * margin))


def target_T_at(
    step: int,
    total: int,
    *,
    start_T: float = 24.0,
    final_T: float = 4.5,
) -> float:
    """Giant-patch curriculum (spec Sec. 2.2): 5% start, 15% log anneal, 80% final."""
    if total <= 0:
        raise ValueError("total steps must be positive")
    if start_T <= final_T:
        return final_T
    done = max(0.0, min(1.0, (step + 0.5) / total))
    if done < 0.05:
        return start_T
    if done < 0.20:
        alpha = (done - 0.05) / 0.15
        return math.exp(math.log(start_T) + alpha * (math.log(final_T) - math.log(start_T)))
    return final_T


class BytePatcher(nn.Module):
    """Byte-native patcher: causal encoder, boundary head, full-patch pool, decoder.

    Default shapes are the spec's CPU prototype: `d_l=256`, 2 encoder and 2 decoder
    layers, `d_model=1280`, `W_in` 256x1280, `W_cond` 1280x256, local window 64,
    `L_max=64`.
    """

    def __init__(
        self,
        *,
        d_l: int = 256,
        d_model: int = 1280,
        d_ffn: int = 512,
        n_heads: int = 4,
        layers: int = 2,
        window: int = 64,
        max_patch_len: int = 64,
    ) -> None:
        super().__init__()
        if layers < 1 or n_heads < 1 or window < 1 or max_patch_len < 1:
            raise ValueError("layers, n_heads, window and max_patch_len must be positive")
        if d_l < 2:
            raise ValueError("d_l must be at least 2")
        self.d_l = d_l
        self.d_model = d_model
        self.n_heads = n_heads
        self.window = window
        self.max_patch_len = max_patch_len

        #: One 257-row byte+EOS table shared by encoder input, decoder input and
        #: the output head. Modality tags have their own input-only rows.
        self.byte_embed = nn.Embedding(N_TABLE, d_l)
        nn.init.normal_(self.byte_embed.weight, std=1.0 / math.sqrt(d_l))
        self.tag_embed = nn.Parameter(torch.randn(N_TAGS, d_l) * INIT_STD)

        self.encoder = nn.ModuleList(
            _EncoderLayer(d_l, d_ffn, n_heads, window) for _ in range(layers)
        )

        #: Boundary head: per-byte scalar logit from the encoder state.
        self.boundary_head = nn.Sequential(
            nn.Linear(d_l, d_l // 2, bias=False),
            nn.SiLU(),
            nn.Linear(d_l // 2, 1, bias=False),
        )

        #: Full-patch attention pool: learned query, length embedding, RMSNorm.
        self.pool_query = nn.Parameter(torch.randn(d_l) * INIT_STD)
        self.len_embed = nn.Embedding(max_patch_len, d_l)
        nn.init.normal_(self.len_embed.weight, std=INIT_STD)
        self.pool_norm = _RMSNorm(d_l)
        self.w_in = nn.Linear(d_l, d_model, bias=False)

        #: Trunk-state conditioning `c_m = W_cond u_m` and decoder.
        self.cond_proj = nn.Linear(d_model, d_l, bias=False)
        self.decoder_start = nn.Parameter(torch.randn(d_l) * INIT_STD)
        self.decoder = nn.ModuleList(
            _DecoderLayer(d_l, d_ffn, n_heads, window) for _ in range(layers)
        )

        #: Learned initial conditioning state `u_0` for predicting the first patch.
        self.u0 = nn.Parameter(torch.zeros(d_model))

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=INIT_STD)

    def embed_ids(self, ids: torch.Tensor) -> torch.Tensor:
        """Embed symbols `0..259`; tags 257..259 read their input-only rows."""
        _validate_ids(ids, allow_tags=True, what="symbol")
        safe = ids.clamp(max=EOS)
        out = cast(torch.Tensor, self.byte_embed(safe))
        if ids.numel() and int(ids.max().item()) > EOS:
            tag_index = (ids - N_TABLE).clamp(min=0, max=N_TAGS - 1)
            out = torch.where((ids > EOS).unsqueeze(-1), self.tag_embed[tag_index], out)
        return out

    def encode(self, ids: torch.Tensor, *, valid: torch.Tensor | None = None) -> torch.Tensor:
        """`ids [B, N]` raw symbols -> causal encoder states `h [B, N, d_l]`."""
        if ids.dim() != 2:
            raise ValueError("encode expects ids of shape [B, N]")
        if valid is not None and valid.shape != ids.shape:
            raise ValueError("valid must match ids shape")
        h = self.embed_ids(ids)
        for layer in self.encoder:
            h = layer(h, valid)
        return h

    def boundary_logits(self, h: torch.Tensor) -> torch.Tensor:
        """Per-byte boundary logit `[B, N]` from encoder states."""
        return cast(torch.Tensor, self.boundary_head(h).squeeze(-1))

    def next_byte_logits(self, h: torch.Tensor) -> torch.Tensor:
        """Tied byte head `[B, N, 257]` from hidden states."""
        return h @ self.byte_embed.weight.T

    def entropy(self, logits: torch.Tensor) -> torch.Tensor:
        """Predictive entropy `-sum p log p` of byte logits, fp32."""
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        probs = log_probs.exp()
        return -(probs * log_probs).sum(dim=-1)

    def local_lm_loss(
        self,
        h: torch.Tensor,
        ids: torch.Tensor,
        *,
        valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Next-byte CE of the causal local predictor on the same encoder."""
        if ids.shape[1] < 2:
            raise ValueError("local_lm_loss needs at least two symbols per row")
        logits = self.next_byte_logits(h[:, :-1])
        targets = ids[:, 1:]
        mask = targets <= EOS
        if valid is not None:
            if valid.shape != ids.shape:
                raise ValueError("valid must match ids shape")
            mask = mask & valid.bool()[:, 1:] & valid.bool()[:, :-1]
        safe = targets.clamp(min=0, max=EOS)
        ce = F.cross_entropy(
            logits.reshape(-1, N_TABLE), safe.reshape(-1), reduction="none"
        ).reshape(targets.shape)
        ce = ce * mask.to(ce.dtype)
        return ce.sum() / mask.sum().clamp_min(1)

    def _threshold_from_entropy(
        self,
        entropy: torch.Tensor,
        target_T: float,
        valid: torch.Tensor | None,
    ) -> torch.Tensor:
        if target_T <= 1.0:
            raise ValueError("target_T must be greater than 1 byte per patch")
        flat = entropy.reshape(-1).float() if valid is None else entropy[valid.bool()].float()
        if flat.numel() == 0:
            raise ValueError("no valid positions to calibrate the boundary threshold")
        return torch.quantile(flat, 1.0 - 1.0 / float(target_T))

    def boundary_threshold(
        self,
        h: torch.Tensor,
        target_T: float,
        *,
        valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Entropy threshold `tau_T` giving boundary rate about `1/target_T`."""
        entropy = self.entropy(self.next_byte_logits(h)).detach()
        return self._threshold_from_entropy(entropy, target_T, valid)

    def boundary_targets(
        self,
        h: torch.Tensor,
        target_T: float,
        *,
        ids: torch.Tensor | None = None,
        valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """BCE targets `1[s_i > tau_T]` with forced cuts after EOS positions."""
        entropy = self.entropy(self.next_byte_logits(h)).detach()
        tau = self._threshold_from_entropy(entropy, target_T, valid)
        targets = (entropy > tau).to(entropy.dtype)
        if ids is not None:
            if ids.shape != h.shape[:2]:
                raise ValueError("ids must match the encoder state shape")
            targets = torch.where(ids == EOS, torch.ones_like(targets), targets)
        if valid is not None:
            targets = targets * valid.to(targets.dtype)
        return targets

    def boundary_loss(
        self,
        h: torch.Tensor,
        *,
        target_T: float | None = None,
        ids: torch.Tensor | None = None,
        targets: torch.Tensor | None = None,
        valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Masked BCE between boundary logits and rate-calibrated targets."""
        if targets is None:
            if target_T is None:
                raise ValueError("boundary_loss needs target_T or targets")
            targets = self.boundary_targets(h, target_T, ids=ids, valid=valid)
        logits = self.boundary_logits(h)
        if targets.shape != logits.shape:
            raise ValueError("targets must match boundary logit shape")
        bce = F.binary_cross_entropy_with_logits(logits, targets.to(logits.dtype), reduction="none")
        if valid is None:
            return bce.mean()
        weights = valid.to(bce.dtype)
        return (bce * weights).sum() / weights.sum().clamp_min(1)

    def _calibrate_cut_threshold(
        self,
        cut_probs: torch.Tensor,
        target_T: float,
        valid: torch.Tensor | None,
    ) -> float:
        if target_T <= 1.0:
            raise ValueError("target_T must be greater than 1 byte per patch")
        flat = cut_probs.reshape(-1).float() if valid is None else cut_probs[valid.bool()].float()
        if flat.numel() == 0:
            raise ValueError("no valid positions to calibrate cut threshold")
        return float(torch.quantile(flat, 1.0 - 1.0 / float(target_T)).item())

    def make_patches(
        self,
        ids: torch.Tensor,
        cut_probs: torch.Tensor | None = None,
        *,
        target_T: float | None = None,
        threshold: float | None = None,
        valid: torch.Tensor | None = None,
        max_patch_len: int | None = None,
        min_patch_len: int = 1,
    ) -> list[list[tuple[int, int]]]:
        """Deterministic cuts from boundary probabilities, EOS and length bounds.

        `cut_probs [B, N]` are probabilities of cutting after position `i`.
        `threshold=...` applies a fixed threshold; `target_T=...` instead picks the
        quantile threshold whose cut rate is `1/target_T`. Cuts are forced after
        EOS, at `max_patch_len`, and at the end of each row; cuts are suppressed
        before `min_patch_len`. A final short patch of length >=1 is allowed.
        """
        if ids.dim() != 2:
            raise ValueError("make_patches expects ids of shape [B, N]")
        if cut_probs is not None and cut_probs.shape != ids.shape:
            raise ValueError("cut_probs must match ids shape")
        if valid is not None and valid.shape != ids.shape:
            raise ValueError("valid must match ids shape")
        limit = self.max_patch_len if max_patch_len is None else int(max_patch_len)
        if limit < 1 or min_patch_len < 1 or min_patch_len > limit:
            raise ValueError("require 1 <= min_patch_len <= max_patch_len")
        threshold_value: float | None = None
        if cut_probs is not None:
            if threshold is None:
                if target_T is None:
                    raise ValueError("pass threshold or target_T with cut_probs")
                threshold_value = self._calibrate_cut_threshold(cut_probs, target_T, valid)
            else:
                threshold_value = float(threshold)
        ids_rows = ids.tolist()
        prob_rows = cut_probs.tolist() if cut_probs is not None else None
        valid_rows = valid.tolist() if valid is not None else None
        batch, width = ids.shape
        result: list[list[tuple[int, int]]] = []
        for row in range(batch):
            length = width
            if valid_rows is not None:
                length = 0
                while length < width and bool(valid_rows[row][length]):
                    length += 1
                if length < width and any(bool(flag) for flag in valid_rows[row][length:]):
                    raise ValueError("valid must be a contiguous prefix per row")
            spans: list[tuple[int, int]] = []
            if length == 0:
                result.append(spans)
                continue
            start = 0
            for position in range(length):
                symbol = int(ids_rows[row][position])
                span_len = position - start + 1
                cut_score = False
                if prob_rows is not None and threshold_value is not None:
                    cut_score = float(prob_rows[row][position]) > threshold_value
                forced = symbol == EOS or position == length - 1
                if forced or span_len >= limit or (cut_score and span_len >= min_patch_len):
                    spans.append((start, position + 1))
                    start = position + 1
            if start < length:
                spans.append((start, length))
            result.append(spans)
        return result

    def pool(
        self,
        h: torch.Tensor,
        spans: Sequence[Sequence[tuple[int, int]]],
        *,
        first_byte_only: bool = False,
    ) -> tuple[torch.Tensor, list[tuple[int, int, int]]]:
        """Attention-pool ALL encoder states in each patch -> `z_m [P, d_l]`.

        `first_byte_only=True` is the explicit negative-control arm: it pools only
        `h[start]` instead of every state in the span.
        """
        if h.dim() != 3:
            raise ValueError("pool expects h of shape [B, N, d_l]")
        batch, width, d_l = h.shape
        if len(spans) != batch:
            raise ValueError("spans must provide one row per batch entry")
        flat: list[tuple[int, int, int]] = []
        rows: list[int] = []
        starts: list[int] = []
        ends: list[int] = []
        positions: list[int] = []
        for row, row_spans in enumerate(spans):
            for patch_index, (start, end) in enumerate(row_spans):
                if not (0 <= start < end <= width):
                    raise ValueError(f"bad span ({start}, {end}) for row {row} width {width}")
                if end - start > self.max_patch_len:
                    raise ValueError(
                        f"span ({start}, {end}) exceeds max_patch_len={self.max_patch_len}"
                    )
                flat.append((row, start, end))
                rows.append(row)
                starts.append(start)
                ends.append(end)
                positions.append(patch_index)
        count = len(flat)
        if count == 0:
            return torch.zeros(0, d_l, device=h.device, dtype=h.dtype), []
        device = h.device
        lengths = torch.tensor(
            [end - start for start, end in zip(starts, ends, strict=True)],
            device=device,
            dtype=torch.long,
        )
        offsets = torch.arange(self.max_patch_len, device=device)[None, :]
        starts_t = torch.tensor(starts, device=device, dtype=torch.long)[:, None]
        gather_pos = (starts_t + offsets).clamp(max=width - 1)
        mask = offsets < lengths[:, None]
        row_index = torch.tensor(rows, device=device, dtype=torch.long)[:, None]
        gathered = h[row_index, gather_pos]  # [P, Lmax, d_l]
        if first_byte_only:
            pooled = gathered[:, 0]
        else:
            query_scores = (gathered * self.pool_query).sum(dim=-1)
            query_scores = query_scores.masked_fill(~mask, float("-inf"))
            alpha = torch.softmax(query_scores, dim=-1)
            pooled = (alpha.unsqueeze(-1) * gathered).sum(dim=1)
        len_emb = self.len_embed(lengths - 1)
        pos_emb = _sinusoidal(torch.tensor(positions, device=device, dtype=torch.long), d_l).to(
            h.dtype
        )
        z = self.pool_norm(pooled + len_emb + pos_emb)
        return z, flat

    def pool_embeddings(
        self,
        h: torch.Tensor,
        spans: Sequence[Sequence[tuple[int, int]]],
        *,
        first_byte_only: bool = False,
    ) -> tuple[torch.Tensor, list[tuple[int, int, int]]]:
        """Pool encoder states and project `z_m` into trunk width via `W_in`."""
        z, flat = self.pool(h, spans, first_byte_only=first_byte_only)
        return self.w_in(z), flat

    def patch_embeddings(
        self,
        ids: torch.Tensor,
        spans: Sequence[Sequence[tuple[int, int]]],
        *,
        valid: torch.Tensor | None = None,
        first_byte_only: bool = False,
    ) -> tuple[torch.Tensor, list[tuple[int, int, int]]]:
        """Raw byte ids -> `(W_in z_m [P, d_model], flat span metadata)`."""
        h = self.encode(ids, valid=valid)
        return self.pool_embeddings(h, spans, first_byte_only=first_byte_only)

    def _scored_symbols(
        self, ids: torch.Tensor, spans: Sequence[Sequence[tuple[int, int]]]
    ) -> tuple[list[list[int]], list[tuple[int, int]]]:
        """Pack scored symbols (bytes + EOS, tags filtered) for each span."""
        if ids.dim() != 2:
            raise ValueError("ids must have shape [B, N]")
        if len(spans) != ids.shape[0]:
            raise ValueError("spans must provide one row per batch entry")
        rows_out: list[list[int]] = []
        meta: list[tuple[int, int]] = []
        for row, row_spans in enumerate(spans):
            width = ids.shape[1]
            for patch_index, (start, end) in enumerate(row_spans):
                if not (0 <= start < end <= width):
                    raise ValueError(f"bad span ({start}, {end}) for row {row} width {width}")
                symbols = [
                    int(symbol) for symbol in ids[row, start:end].tolist() if int(symbol) <= EOS
                ]
                rows_out.append(symbols)
                meta.append((row, patch_index))
        return rows_out, meta

    def _pad_rows(self, rows: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        count = len(rows)
        max_len = max((len(row) for row in rows), default=0)
        max_len = max(1, max_len)
        targets = torch.zeros(count, max_len, dtype=torch.long)
        mask = torch.zeros(count, max_len, dtype=torch.bool)
        for index, row in enumerate(rows):
            if row:
                targets[index, : len(row)] = torch.tensor(row, dtype=torch.long)
                mask[index, : len(row)] = True
        return targets, mask

    def pack_targets(
        self,
        ids: torch.Tensor,
        spans: Sequence[Sequence[tuple[int, int]]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pack each patch's scored target bytes into padded `(targets, mask)`."""
        rows, _ = self._scored_symbols(ids, spans)
        return self._pad_rows(rows)

    def next_patch_targets(
        self,
        ids: torch.Tensor,
        spans: Sequence[Sequence[tuple[int, int]]],
    ) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]]]:
        """Patch alignment: slot k predicts patch k; the trailing slot predicts EOS.

        Slot `k` on row `r` expects conditioning `u` = `u_0` for `k=0` and the
        trunk state after patch `k-1` for `k>=1`. Meta returns `(row, slot)` in
        row-major order.
        """
        if len(spans) != ids.shape[0]:
            raise ValueError("spans must provide one row per batch entry")
        rows: list[list[int]] = []
        meta: list[tuple[int, int]] = []
        for row, row_spans in enumerate(spans):
            width = ids.shape[1]
            for slot, (start, end) in enumerate(row_spans):
                if not (0 <= start < end <= width):
                    raise ValueError(f"bad span ({start}, {end}) for row {row} width {width}")
                symbols = [
                    int(symbol) for symbol in ids[row, start:end].tolist() if int(symbol) <= EOS
                ]
                rows.append(symbols)
                meta.append((row, slot))
            rows.append([EOS])
            meta.append((row, len(row_spans)))
        return (*self._pad_rows(rows), meta)

    def initial_condition(self, batch: int) -> torch.Tensor:
        """Learned `u_0` expanded to `[batch, d_model]`."""
        return self.u0.unsqueeze(0).expand(batch, -1)

    def _decode_core(self, u: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Decoder over a homogeneous batch: every row has the same target length."""
        count, _length = targets.shape
        cond = self.cond_proj(u)
        emb = self.embed_ids(targets)
        start = self.decoder_start.unsqueeze(0).expand(count, 1, -1).to(emb.dtype)
        x = torch.cat([start, emb[:, :-1]], dim=1)
        for layer in self.decoder:
            x = layer(x, cond, valid=None)
        return self.next_byte_logits(x)

    def decode(
        self,
        u: torch.Tensor,
        targets: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Conditioned causal decoder -> byte logits `[P, L, 257]`.

        Inputs are only the trunk condition `u [P, d_model]` and the teacher-forced
        target prefix; logits at position `t` predict `targets[:, t]` from
        `[start, targets[0:t]]`. Padded positions must be marked in `mask` or via
        `lengths`; tags are not valid decoder targets. Rows are grouped into short
        length buckets so a batch of short patches does not run at max_len=64.
        """
        if u.dim() != 2 or u.shape[-1] != self.d_model:
            raise ValueError(f"u must have shape [P, {self.d_model}]")
        if targets.dim() != 2 or targets.shape[0] != u.shape[0]:
            raise ValueError("targets must have shape [P, L] matching u rows")
        _validate_ids(targets, allow_tags=False, what="decoder target")
        count, length = targets.shape
        if length == 0:
            return torch.zeros(count, 0, N_TABLE, device=u.device, dtype=u.dtype)
        if mask is not None and lengths is not None:
            raise ValueError("pass mask or lengths, not both")
        arange = torch.arange(length, device=u.device)
        if lengths is not None:
            if lengths.shape != (count,):
                raise ValueError("lengths must have shape [P]")
            row_lengths = lengths.to(u.device).long().clamp(min=0, max=length)
        elif mask is not None:
            if mask.shape != targets.shape:
                raise ValueError("mask must match targets shape")
            valid = mask.to(u.device).bool()
            row_lengths = valid.sum(dim=1).long()
            if not torch.equal(valid, arange[None, :] < row_lengths[:, None]):
                #: Non-prefix masks keep the plain padded path.
                cond = self.cond_proj(u)
                emb = self.embed_ids(targets)
                start = self.decoder_start.unsqueeze(0).expand(count, 1, -1).to(emb.dtype)
                x = torch.cat([start, emb[:, :-1]], dim=1)
                for layer in self.decoder:
                    x = layer(x, cond, valid=valid)
                return self.next_byte_logits(x)
        else:
            row_lengths = torch.full((count,), length, dtype=torch.long, device=u.device)
        out = torch.zeros(count, length, N_TABLE, device=u.device, dtype=u.dtype)
        bounds = (4, 8, 16, 32, 64)
        lower = 0
        for upper in (*bounds, length):
            if upper <= lower and upper != length:
                continue
            hi = min(upper, length)
            if hi <= lower:
                continue
            idx = ((row_lengths > lower) & (row_lengths <= hi)).nonzero(as_tuple=False)
            if idx.numel():
                rows = idx.squeeze(1)
                width = int(row_lengths[rows].max().item())
                sub = targets[rows, :width].clone()
                keep = arange[:width][None, :] < row_lengths[rows][:, None]
                sub = torch.where(keep, sub, torch.zeros_like(sub))
                logits = self._decode_core(u[rows], sub)
                out[rows, :width] = logits
            lower = hi
            if lower >= length:
                break
        return out

    def decode_loss(
        self,
        u: torch.Tensor,
        targets: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Masked next-byte CE for the teacher-forced target patch."""
        if mask is not None and lengths is not None:
            raise ValueError("pass mask or lengths, not both")
        logits = self.decode(u, targets, mask=mask, lengths=lengths)
        count, length = targets.shape
        if length == 0:
            return logits.new_zeros(())
        if lengths is not None:
            arange = torch.arange(length, device=targets.device)
            valid = arange[None, :] < lengths.to(targets.device)[:, None]
        elif mask is not None:
            valid = mask.to(targets.device).bool()
        else:
            valid = torch.ones(count, length, dtype=torch.bool, device=targets.device)
        ce = F.cross_entropy(logits.reshape(-1, N_TABLE), targets.reshape(-1), reduction="none")
        ce = ce * valid.reshape(-1).to(ce.dtype)
        return ce.sum() / valid.sum().clamp_min(1)

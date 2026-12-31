"""Standalone Binder (VSA) layer screen for the EXPONENT HUNT L3 line.

Two matched arms, equal parameters and equal analytic training FLOPs per token:
  baseline : causal multi-head self-attention block (SDPA) + GELU MLP
  binder   : Holographic Reduced Representation (HRR) block + GELU MLP
             bind   = circular convolution via rFFT  (r * v in Fourier domain)
             write  : state_t = decay * state_{t-1} + rfft(r) * rfft(v)
             unbind = circular correlation with learned query: conj(q) * state_t
             cleanup: RMSNorm + linear layer D -> d
             no softmax over history; state is a single fixed-size complex vector
             (D//2 + 1 complex = D real degrees of freedom).

Tasks:
  lm   : byte LM on /home/sehaxe/dormouse2/train/data-bytes-v3, heldout BPB on
         eval-contract-heldout.bytes (601,884 bytes).
  role : synthetic one-shot role->value association. Each episode has n_pairs
         distinct role tokens paired with distinct value tokens, then SEP, then
         a query role; the model predicts the value. Accuracy on heldout episodes.

No checkpoints are written. All numbers are printed to stdout and optionally to
a small JSON file. Nothing outside this script and the result markdown is touched.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path("/home/sehaxe/dormouse2/train/data-bytes-v3")
TRAIN_BYTES = DATA_DIR / "train.bytes"
HELDOUT_BYTES = DATA_DIR / "eval-contract-heldout.bytes"
DEFAULT_OUT = WT_ROOT / "research"

# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class MLP(nn.Module):
    def __init__(self, d: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class CausalDepthwiseConv(nn.Module):
    """Causal depthwise 1D conv, left-padded so output_t sees inputs <= t."""

    def __init__(self, d: int, k: int = 4) -> None:
        super().__init__()
        self.k = k
        self.conv = nn.Conv1d(d, d, kernel_size=k, groups=d, bias=False)
        nn.init.normal_(self.conv.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.pad(x.transpose(1, 2), (self.k - 1, 0))
        return self.conv(y).transpose(1, 2)


class AttentionBlock(nn.Module):
    def __init__(self, d: int, heads: int, mlp_hidden: int, conv_k: int = 0) -> None:
        super().__init__()
        assert d % heads == 0
        self.heads = heads
        self.head_dim = d // heads
        self.norm1 = RMSNorm(d)
        self.conv = CausalDepthwiseConv(d, conv_k) if conv_k > 0 else None
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.norm2 = RMSNorm(d)
        self.mlp = MLP(d, mlp_hidden)

    def forward(self, x: torch.Tensor, tok_ids: torch.Tensor | None = None) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        if self.conv is not None:
            h = h + self.conv(h)
        qkv = self.qkv(h).view(b, t, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).reshape(b, t, d)
        x = x + self.proj(y)
        x = x + self.mlp(self.norm2(x))
        return x


def linear_recurrence_scan(
    bind: torch.Tensor, decay: torch.Tensor, chunk: int = 32
) -> torch.Tensor:
    """S_t = decay * S_{t-1} + bind_t for every t, O(T/chunk) launch depth.

    Within each chunk of `chunk` steps the scan runs in parallel over all chunks;
    chunk carry states are then propagated sequentially over T/chunk chunks.
    """
    b, t, f = bind.shape
    if t < 2 * chunk:
        state = torch.zeros_like(bind[:, 0])
        outs = []
        for i in range(t):
            state = decay * state + bind[:, i]
            outs.append(state)
        return torch.stack(outs, dim=1)
    pad = (chunk - t % chunk) % chunk
    if pad:
        bind = F.pad(bind, (0, 0, 0, pad))
    tp = bind.shape[1]
    nchunks = tp // chunk
    ch = bind.reshape(b, nchunks, chunk, f)
    acc = torch.zeros_like(ch[:, :, 0])
    runs = []
    for c in range(chunk):
        acc = decay * acc + ch[:, :, c]
        runs.append(acc)
    local = torch.stack(runs, dim=2)  # (b, nchunks, chunk, f)
    chunk_last = local[:, :, -1, :]
    carry = torch.zeros_like(chunk_last[:, 0])
    prevs = []
    decay_chunk = decay ** chunk
    for n in range(nchunks):
        prevs.append(carry)
        carry = decay_chunk * carry + chunk_last[:, n]
    prev = torch.stack(prevs, dim=1)  # (b, nchunks, f)
    steps = torch.arange(1, chunk + 1, device=bind.device, dtype=decay.dtype)
    decay_pows = decay[None, :] ** steps[:, None]  # (chunk, f)
    out = local + prev[:, :, None, :] * decay_pows[None, None, :, :]
    return out.reshape(b, tp, f)[:, :t]


class BinderBlock(nn.Module):
    """HRR binder state: fixed-size complex vector of D//2+1 frequencies."""

    def __init__(self, d: int, D: int, mlp_hidden: int, decay_init: float = 4.0) -> None:
        super().__init__()
        assert D % 2 == 0, "FFT length D must be even"
        self.D = D
        self.norm1 = RMSNorm(d)
        self.to_role = nn.Linear(d, D, bias=False)
        self.to_value = nn.Linear(d, D, bias=False)
        self.to_query = nn.Linear(d, D, bias=False)
        self.decay_logit = nn.Parameter(torch.full((D // 2 + 1,), decay_init))
        self.read_norm = RMSNorm(D)
        self.cleanup = nn.Linear(D, d, bias=False)
        self.norm2 = RMSNorm(d)
        self.mlp = MLP(d, mlp_hidden)

    def forward(self, x: torch.Tensor, tok_ids: torch.Tensor | None = None) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        # unit-norm hypervectors keep bind/unbind norm-preserving in the
        # unnormalised rFFT convention (|FFT(q)|^2 ~ 1 for unit random q).
        role = F.normalize(self.to_role(h), dim=-1)
        value = F.normalize(self.to_value(h), dim=-1)
        query = F.normalize(self.to_query(h), dim=-1)
        r_hat = torch.fft.rfft(role, dim=-1)
        v_hat = torch.fft.rfft(value, dim=-1)
        q_hat = torch.fft.rfft(query, dim=-1)
        bind = r_hat * v_hat  # (b, t, F) complex
        decay = torch.sigmoid(self.decay_logit).to(bind.real.dtype)
        states = linear_recurrence_scan(bind, decay)
        read_hat = torch.conj(q_hat) * states
        read = torch.fft.irfft(read_hat, n=self.D, dim=-1)
        y = self.cleanup(self.read_norm(read))
        x = x + y
        x = x + self.mlp(self.norm2(x))
        return x


class MAPBinderBlock(nn.Module):
    """Binder v2: MAP elementwise-product bind with a shared bipolar codebook.

    Role code = codebook[previous_token_id] (token-shift role binding);
    value = W_v * causal_local_mix(h); bind = role * value; state accumulates
    with per-dim decay; query = codebook[current_token_id]; read = query * state;
    cleanup = linear + cosine dictionary (both). No FFT projections.
    Optional pos_bind="roll" adds a cyclic-roll positional memory channel.
    """

    def __init__(
        self,
        d: int,
        D: int,
        mlp_hidden: int,
        conv_k: int = 4,
        local_mix: str = "conv",
        pos_bind: str = "none",
        cleanup: str = "both",
        dict_size: int = 64,
        decay_init: float = 4.0,
    ) -> None:
        super().__init__()
        self.D = D
        self.local_mix = local_mix
        self.pos_bind = pos_bind
        self.cleanup_mode = cleanup
        self.norm1 = RMSNorm(d)
        self.conv = CausalDepthwiseConv(d, conv_k) if conv_k > 0 else None
        self.to_value = nn.Linear(d, D, bias=False)
        self.decay_logit = nn.Parameter(torch.full((D,), decay_init))
        self.read_norm = RMSNorm(D)
        self.cleanup_lin = (
            nn.Linear(D, d, bias=False) if cleanup in ("linear", "both") else None
        )
        if cleanup in ("cosine", "both"):
            self.dict_keys = nn.Parameter(torch.randn(dict_size, D) * 0.02)
            self.dict_vals = nn.Parameter(torch.randn(dict_size, d) * 0.02)
            self.dict_logit_scale = nn.Parameter(torch.tensor(2.0))
        else:
            self.dict_keys = None
            self.dict_vals = None
            self.dict_logit_scale = None
        self.norm2 = RMSNorm(d)
        self.mlp = MLP(d, mlp_hidden)

    def _roll_rows(self, base: torch.Tensor, shifts: torch.Tensor) -> torch.Tensor:
        # roll(base, shifts[t]) for each t: out[t, j] = base[(j - shifts[t]) % D]
        D = base.shape[0]
        j = torch.arange(D, device=base.device)[None, :] - shifts[:, None]
        return base[j % D]

    def forward(
        self, x: torch.Tensor, tok_ids: torch.Tensor, codebook: torch.Tensor
    ) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        if self.conv is not None:
            h = h + self.conv(h)
        if self.local_mix == "shift":
            prev_h = torch.cat(
                [torch.zeros(b, 1, d, device=x.device, dtype=x.dtype), h[:, :-1]],
                dim=1,
            )
            h = h + prev_h
        bos = codebook.shape[0] - 1
        prev_ids = torch.cat(
            [torch.full((b, 1), bos, device=tok_ids.device, dtype=tok_ids.dtype), tok_ids[:, :-1]],
            dim=1,
        )
        role = codebook[prev_ids]  # (b, t, D) fixed bipolar token-shift roles
        query = codebook[tok_ids]
        value = self.to_value(h)
        bind = role * value
        decay = torch.sigmoid(self.decay_logit).to(bind.dtype)
        states = linear_recurrence_scan(bind, decay)
        read = query * states
        if self.pos_bind == "roll":
            pos = torch.arange(t, device=x.device)
            base = codebook[bos]
            pos_role = self._roll_rows(base, pos)[None, :, :]
            pos_bind = pos_role * value
            pos_states = linear_recurrence_scan(pos_bind, decay)
            prev_pos = torch.clamp(pos - 1, min=0)
            q_pos = self._roll_rows(base, prev_pos)[None, :, :]
            read = read + q_pos * pos_states
        rn = self.read_norm(read)
        y = torch.zeros_like(x)
        if self.cleanup_lin is not None:
            y = y + self.cleanup_lin(rn)
        if self.dict_keys is not None:
            rnn = F.normalize(rn, dim=-1)
            dk = F.normalize(self.dict_keys, dim=-1)
            sims = torch.matmul(rnn, dk.t())
            scale = self.dict_logit_scale.exp().clamp(0.1, 100.0)
            w = F.softmax(sims * scale, dim=-1)
            y = y + torch.matmul(w, self.dict_vals)
        x = x + y
        x = x + self.mlp(self.norm2(x))
        return x


class ParallelHybridBlock(nn.Module):
    """Binder v2 added in parallel to causal attention in every layer."""

    def __init__(
        self,
        d: int,
        heads: int,
        mlp_hidden: int,
        D: int,
        conv_k: int = 4,
        local_mix: str = "conv",
        pos_bind: str = "none",
        cleanup: str = "both",
        dict_size: int = 64,
        decay_init: float = 4.0,
    ) -> None:
        super().__init__()
        assert d % heads == 0
        self.heads = heads
        self.head_dim = d // heads
        self.D = D
        self.local_mix = local_mix
        self.pos_bind = pos_bind
        self.norm1 = RMSNorm(d)
        self.conv = CausalDepthwiseConv(d, conv_k) if conv_k > 0 else None
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.to_value = nn.Linear(d, D, bias=False)
        self.decay_logit = nn.Parameter(torch.full((D,), decay_init))
        self.read_norm = RMSNorm(D)
        self.cleanup_lin = (
            nn.Linear(D, d, bias=False) if cleanup in ("linear", "both") else None
        )
        if cleanup in ("cosine", "both"):
            self.dict_keys = nn.Parameter(torch.randn(dict_size, D) * 0.02)
            self.dict_vals = nn.Parameter(torch.randn(dict_size, d) * 0.02)
            self.dict_logit_scale = nn.Parameter(torch.tensor(2.0))
        else:
            self.dict_keys = None
            self.dict_vals = None
            self.dict_logit_scale = None
        self.norm2 = RMSNorm(d)
        self.mlp = MLP(d, mlp_hidden)

    def _roll_rows(self, base: torch.Tensor, shifts: torch.Tensor) -> torch.Tensor:
        D = base.shape[0]
        j = torch.arange(D, device=base.device)[None, :] - shifts[:, None]
        return base[j % D]

    def forward(
        self, x: torch.Tensor, tok_ids: torch.Tensor, codebook: torch.Tensor
    ) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        if self.conv is not None:
            h = h + self.conv(h)
        if self.local_mix == "shift":
            prev_h = torch.cat(
                [torch.zeros(b, 1, d, device=x.device, dtype=x.dtype), h[:, :-1]],
                dim=1,
            )
            h = h + prev_h
        qkv = self.qkv(h).view(b, t, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        y_attn = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        y_attn = self.proj(y_attn.transpose(1, 2).reshape(b, t, d))
        bos = codebook.shape[0] - 1
        prev_ids = torch.cat(
            [torch.full((b, 1), bos, device=tok_ids.device, dtype=tok_ids.dtype), tok_ids[:, :-1]],
            dim=1,
        )
        role = codebook[prev_ids]
        query = codebook[tok_ids]
        value = self.to_value(h)
        bind = role * value
        decay = torch.sigmoid(self.decay_logit).to(bind.dtype)
        states = linear_recurrence_scan(bind, decay)
        read = query * states
        if self.pos_bind == "roll":
            pos = torch.arange(t, device=x.device)
            base = codebook[bos]
            pos_role = self._roll_rows(base, pos)[None, :, :]
            pos_states = linear_recurrence_scan(pos_role * value, decay)
            prev_pos = torch.clamp(pos - 1, min=0)
            q_pos = self._roll_rows(base, prev_pos)[None, :, :]
            read = read + q_pos * pos_states
        rn = self.read_norm(read)
        y_binder = torch.zeros_like(x)
        if self.cleanup_lin is not None:
            y_binder = y_binder + self.cleanup_lin(rn)
        if self.dict_keys is not None:
            rnn = F.normalize(rn, dim=-1)
            dk = F.normalize(self.dict_keys, dim=-1)
            sims = torch.matmul(rnn, dk.t())
            scale = self.dict_logit_scale.exp().clamp(0.1, 100.0)
            w = F.softmax(sims * scale, dim=-1)
            y_binder = y_binder + torch.matmul(w, self.dict_vals)
        x = x + y_attn + y_binder
        x = x + self.mlp(self.norm2(x))
        return x


class TinyLM(nn.Module):
    def __init__(
        self,
        vocab: int,
        d: int,
        layers: int,
        heads: int,
        max_len: int,
        arm: str,
        mlp_hidden: int,
        binder_D: int = 0,
        decay_init: float = 4.0,
        tie_embeddings: bool = True,
        v2: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.vocab = vocab
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab, d)
        self.pos_emb = nn.Embedding(max_len, d)
        if v2 is None:
            if arm == "baseline":
                blocks = [AttentionBlock(d, heads, mlp_hidden) for _ in range(layers)]
            elif arm == "binder":
                blocks = [
                    BinderBlock(d, binder_D, mlp_hidden, decay_init=decay_init)
                    for _ in range(layers)
                ]
            else:
                raise ValueError(f"unknown arm {arm!r}")
        else:
            kinds = v2["layer_kinds"]
            conv_k = v2.get("conv_k", 0)
            local_mix = v2.get("local_mix", "conv")
            pos_bind = v2.get("pos_bind", "none")
            cleanup = v2.get("cleanup", "both")
            dict_size = v2.get("dict_size", 64)
            D = binder_D
            if any(k == "map" for k in kinds) or v2.get("parallel"):
                assert D > 0
                g = torch.Generator().manual_seed(12345)
                cb = (
                    torch.randint(0, 2, (vocab + 1, D), generator=g).float() * 2.0 - 1.0
                )
                self.register_buffer("role_codebook", cb, persistent=False)
            blocks = []
            if v2.get("parallel"):
                blocks = [
                    ParallelHybridBlock(
                        d,
                        heads,
                        mlp_hidden,
                        D,
                        conv_k=conv_k,
                        local_mix=local_mix,
                        pos_bind=pos_bind,
                        cleanup=cleanup,
                        dict_size=dict_size,
                        decay_init=decay_init,
                    )
                    for _ in range(layers)
                ]
            else:
                for kind in kinds:
                    if kind == "attn":
                        blocks.append(AttentionBlock(d, heads, mlp_hidden, conv_k=conv_k))
                    elif kind == "map":
                        blocks.append(
                            MAPBinderBlock(
                                d,
                                D,
                                v2.get("mlp_hidden_map", mlp_hidden),
                                conv_k=conv_k,
                                local_mix=local_mix,
                                pos_bind=pos_bind,
                                cleanup=cleanup,
                                dict_size=dict_size,
                                decay_init=decay_init,
                            )
                        )
                    else:
                        raise ValueError(f"unknown layer kind {kind!r}")
        self.blocks = nn.ModuleList(blocks)
        self.norm = RMSNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        if tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Conv1d):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        b, t = idx.shape
        assert t <= self.max_len
        pos = torch.arange(t, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)[None]
        for block in self.blocks:
            if isinstance(block, (MAPBinderBlock, ParallelHybridBlock)):
                x = block(x, idx, self.role_codebook)
            else:
                x = block(x, idx)
        return self.lm_head(self.norm(x))


# --------------------------------------------------------------------------- #
# Analytics: params + analytic MACs/token (used to match the two arms)
# --------------------------------------------------------------------------- #


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def analytic_macs_per_token(cfg: dict[str, Any], t: int, vocab: int) -> dict[str, float]:
    """Multiplier-accumulate estimate per token, forward pass."""
    d = cfg["d"]
    layers = cfg["layers"]
    if cfg.get("layer_kinds") or cfg.get("parallel"):
        conv_k = cfg.get("conv_k", 0)
        D = cfg.get("binder_D", 0)
        K = cfg.get("dict_size", 64)
        cleanup = cfg.get("cleanup", "both")
        conv_macs = d * conv_k if conv_k > 0 else 0
        if cfg.get("parallel"):
            attn = 4 * d * d + d * (t + 1) + conv_macs
            binder = d * D + (d * D if cleanup in ("linear", "both") else 0)
            if cleanup in ("cosine", "both"):
                binder += K * D + K * d
            binder += 4 * D
            if cfg.get("pos_bind") == "roll":
                binder += 4 * D
            per_layer = attn + binder + 2 * d * cfg["mlp_hidden"]
            parts = {"attn_per_layer": attn, "binder_per_layer": binder}
            parts["total_layers"] = layers * per_layer
            per_layer = per_layer  # already per layer
            head = d * vocab
            parts["lm_head"] = head
            parts["total"] = layers * per_layer + head
            return parts
        kinds = cfg["layer_kinds"]
        per_kind: dict[str, float] = {}
        for kind in set(kinds):
            if kind == "attn":
                proj = 4 * d * d
                core = d * (t + 1)
                mlp = 2 * d * cfg["mlp_hidden"]
                per_kind[kind] = proj + core + mlp + conv_macs
            else:
                val = d * D
                clean = d * D if cleanup in ("linear", "both") else 0
                dic = 0
                if cleanup in ("cosine", "both"):
                    dic = K * D + K * d
                rec = 4 * D
                if cfg.get("pos_bind") == "roll":
                    rec += 4 * D
                mlp = 2 * d * cfg.get("mlp_hidden_map", cfg["mlp_hidden"])
                per_kind[kind] = val + clean + dic + rec + mlp + conv_macs
        per_layer = sum(per_kind[k] for k in kinds)
        parts = {f"{k}_per_layer": v for k, v in per_kind.items()}
        parts["total_layers"] = per_layer
    elif cfg["arm"] == "baseline":
        proj = 4 * d * d
        # causal attention: avg keys attended per token = (t + 1) / 2
        core = 2 * d * (t + 1) / 2.0
        mlp = 2 * d * cfg["mlp_hidden"]
        per_layer = proj + core + mlp
        parts = {"attn_proj": proj, "attn_core_causal": core, "mlp": mlp}
    else:
        D = cfg["binder_D"]
        proj = 3 * d * D
        cleanup = D * d
        # 4 real FFTs (3 rfft + 1 irfft) of length D: ~2.5*D*log2(D) real FLOPs
        # each / 2 = MACs, plus complex pointwise bind/unbind (~2 * 3 * D real MAC).
        fft = 4 * (2.5 * D * math.log2(D)) / 2.0
        pointwise = 2 * 3 * D
        mlp = 2 * d * cfg["mlp_hidden"]
        per_layer = proj + cleanup + fft + pointwise + mlp
        parts = {
            "proj": proj,
            "cleanup": cleanup,
            "fft_est": fft,
            "pointwise": pointwise,
            "mlp": mlp,
        }
    head = d * vocab  # tied lm_head
    parts["lm_head"] = head
    if cfg.get("layer_kinds") or cfg.get("parallel"):
        parts["total"] = per_layer + head
    else:
        parts["total"] = layers * per_layer + head
    return parts


def cfg_for(task: str, arm: str) -> dict[str, Any]:
    if task == "lm":
        cfg = {
            "task": task,
            "arm": arm,
            "vocab": 256,
            "d": 512,
            "layers": 4,
            "heads": 8,
            "max_len": 256,
            "tie_embeddings": True,
        }
        if arm == "baseline":
            cfg["mlp_hidden"] = 3584
        elif arm == "binder":
            cfg["binder_D"] = 2048
            cfg["mlp_hidden"] = 512
        elif arm in (
            "conv",
            "mapbinder",
            "mapbinder_noconv",
            "hybrid",
            "mapbinder_roll",
            "hybrid_roll",
            "parallel",
            "parallel_roll",
        ):
            cfg["mlp_hidden"] = 3584
            cfg["binder_D"] = 1024
            cfg["conv_k"] = 0 if arm == "mapbinder_noconv" else 4
            cfg["local_mix"] = "conv"
            cfg["cleanup"] = "both"
            cfg["dict_size"] = 64
            cfg["pos_bind"] = "roll" if arm.endswith("_roll") else "none"
            if arm == "conv":
                cfg["layer_kinds"] = ["attn"] * 4
            elif arm in ("mapbinder", "mapbinder_roll", "mapbinder_noconv"):
                cfg["layer_kinds"] = ["map"] * 4
                cfg["mlp_hidden_map"] = 3520
            elif arm in ("parallel", "parallel_roll"):
                cfg["parallel"] = True
                cfg["layer_kinds"] = ["attn"] * 4  # only for cfg validation
                cfg["mlp_hidden"] = 2432
            else:
                cfg["layer_kinds"] = ["attn", "map", "map", "map"]
                cfg["mlp_hidden_map"] = 3520
        else:
            raise ValueError(f"unknown arm {arm!r}")
        return cfg
    if task == "role":
        cfg = {
            "task": task,
            "arm": arm,
            "vocab": ROLE_VOCAB,
            "d": 128,
            "layers": 2,
            "heads": 4,
            "max_len": 48,
            "tie_embeddings": True,
        }
        if arm == "baseline":
            cfg["mlp_hidden"] = 512
        elif arm == "binder":
            cfg["binder_D"] = 256
            cfg["mlp_hidden"] = 224
        elif arm in (
            "conv",
            "mapbinder",
            "mapbinder_noconv",
            "hybrid",
            "mapbinder_roll",
            "hybrid_roll",
            "parallel",
            "parallel_roll",
        ):
            cfg["mlp_hidden"] = 512
            cfg["mlp_hidden_map"] = 168
            cfg["binder_D"] = 512
            cfg["conv_k"] = 0 if arm == "mapbinder_noconv" else 4
            cfg["local_mix"] = "conv"
            cfg["cleanup"] = "both"
            cfg["dict_size"] = 32
            cfg["pos_bind"] = "roll" if arm.endswith("_roll") else "none"
            if arm == "conv":
                cfg["layer_kinds"] = ["attn"] * 2
            elif arm in ("mapbinder", "mapbinder_roll", "mapbinder_noconv"):
                cfg["layer_kinds"] = ["map"] * 2
            elif arm in ("parallel", "parallel_roll"):
                cfg["parallel"] = True
                cfg["layer_kinds"] = ["attn"] * 2
                cfg["binder_D"] = 256
                cfg["mlp_hidden"] = 192
            else:
                cfg["layer_kinds"] = ["attn", "map"]
        else:
            raise ValueError(f"unknown arm {arm!r}")
        return cfg
    raise ValueError(task)


# --------------------------------------------------------------------------- #
# Role-binding synthetic task
# --------------------------------------------------------------------------- #

ROLE_N_ROLES = 32
ROLE_N_VALUES = 32
ROLE_SEP = ROLE_N_ROLES + ROLE_N_VALUES
ROLE_VOCAB = ROLE_SEP + 1
ROLE_N_PAIRS = 4  # training episodes: 4 pairs + 4 teacher-forced queries


def role_batch(
    batch: int,
    gen: torch.Generator,
    device: torch.device,
    n_pairs: int = ROLE_N_PAIRS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Multi-query associative recall episode.

    Tokens: [r_1, v_1, ..., r_n, v_n, SEP, q_1, ..., q_n].
    All n roles are queried in random order; targets are the n answers (value
    tokens), read out directly at each query position. Answers are NOT fed as
    input tokens (that would leak remaining values by elimination).
    """
    roles = torch.stack(
        [torch.randperm(ROLE_N_ROLES, generator=gen)[:n_pairs] for _ in range(batch)]
    )
    vals = ROLE_N_VALUES + torch.stack(
        [torch.randperm(ROLE_N_VALUES, generator=gen)[:n_pairs] for _ in range(batch)]
    )
    perm = torch.stack(
        [torch.randperm(n_pairs, generator=gen)[:n_pairs] for _ in range(batch)]
    )
    rq = torch.gather(roles, 1, perm)
    aq = torch.gather(vals, 1, perm)
    pairs = torch.stack([roles, vals], dim=-1).reshape(batch, 2 * n_pairs)
    sep = torch.full((batch, 1), ROLE_SEP, dtype=torch.long)
    seq = torch.cat([pairs, sep, rq], dim=1)
    qpos = 2 * n_pairs + 1 + torch.arange(n_pairs)
    return seq.to(device), aq.to(device), qpos.to(device)


@torch.no_grad()
def eval_role(
    model: nn.Module,
    device: torch.device,
    seed: int,
    batches: int = 16,
    batch: int = 64,
    n_pairs: int = ROLE_N_PAIRS,
) -> float:
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    correct = 0
    total = 0
    for _ in range(batches):
        seq, target, qpos = role_batch(batch, gen, device, n_pairs=n_pairs)
        logits = model(seq).index_select(1, qpos)
        pred = logits.argmax(dim=-1)
        correct += int((pred == target).sum().item())
        total += target.numel()
    model.train()
    return correct / total


# --------------------------------------------------------------------------- #
# Byte LM data + eval
# --------------------------------------------------------------------------- #


def load_train_memmap() -> np.memmap:
    return np.memmap(TRAIN_BYTES, dtype=np.uint8, mode="r")


def lm_batch(
    data: np.memmap | np.ndarray,
    starts: np.ndarray,
    idx: int,
    batch: int,
    t: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    s = starts[idx]
    win = np.stack([data[s_i : s_i + t + 1] for s_i in s]).astype(np.int64)
    x = torch.from_numpy(win[:, :t]).to(device)
    y = torch.from_numpy(win[:, 1:]).to(device)
    return x, y


@torch.no_grad()
def eval_lm_bpb(
    model: nn.Module, device: torch.device, t: int = 256, batch: int = 64
) -> dict[str, float]:
    model.eval()
    data = np.memmap(HELDOUT_BYTES, dtype=np.uint8, mode="r")
    n = len(data)
    n_win = (n - 1) // t
    total_nats = 0.0
    total_bytes = 0
    for w0 in range(0, n_win, batch):
        w1 = min(w0 + batch, n_win)
        win = np.empty((w1 - w0, t + 1), dtype=np.int64)
        for k, w in enumerate(range(w0, w1)):
            win[k] = data[w * t : w * t + t + 1]
        x = torch.from_numpy(win[:, :t]).to(device)
        y = torch.from_numpy(win[:, 1:]).to(device)
        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1), reduction="sum"
        )
        total_nats += float(loss.item())
        total_bytes += y.numel()
    model.train()
    ce_nats = total_nats / total_bytes
    return {
        "heldout_bytes": total_bytes,
        "windows": n_win,
        "ce_nats": ce_nats,
        "bpb": ce_nats / math.log(2.0),
        "ppl": math.exp(ce_nats),
    }


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #


def lr_at(step: int, steps: int, base_lr: float, warmup: int) -> float:
    if step < warmup:
        return base_lr * (step + 1) / warmup
    frac = (step - warmup) / max(1, steps - warmup)
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, frac))))


def train_lm(args: argparse.Namespace, cfg: dict[str, Any]) -> dict[str, Any]:
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    v2 = cfg if cfg.get("layer_kinds") else None
    model = TinyLM(
        vocab=cfg["vocab"],
        d=cfg["d"],
        layers=cfg["layers"],
        heads=cfg["heads"],
        max_len=cfg["max_len"],
        arm=cfg["arm"],
        mlp_hidden=cfg["mlp_hidden"],
        binder_D=cfg.get("binder_D", 0),
        v2=v2,
    ).to(device)
    data = load_train_memmap()
    n_data = len(data)
    rng = np.random.default_rng(args.seed)
    steps = args.steps
    t = cfg["max_len"]
    starts = rng.integers(0, n_data - t - 1, size=(steps, args.batch), dtype=np.int64)
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=args.wd
    )
    flops = analytic_macs_per_token(cfg, t, cfg["vocab"])
    info: dict[str, Any] = {
        "task": "lm",
        "cfg": cfg,
        "args": vars(args),
        "params": count_params(model),
        "macs_per_token": flops,
        "eval": [],
    }
    print(
        f"[lm {cfg['arm']}] params={info['params']:,} "
        f"macs/tok={flops['total']:,.0f} steps={steps} batch={args.batch} T={t}",
        flush=True,
    )
    t0 = time.time()
    running = 0.0
    running_n = 0
    eval_steps = set(args.eval_at)
    model.train()
    for step in range(steps):
        lr = lr_at(step, steps, args.lr, args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = lm_batch(data, starts, step, args.batch, t, device)
        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running += float(loss.item())
        running_n += 1
        if (step + 1) % args.log_every == 0 or step + 1 == steps:
            dt = time.time() - t0
            print(
                f"  step {step + 1:5d}/{steps} lr={lr:.2e} "
                f"train_ce={running / running_n:.4f} "
                f"train_bpb={running / running_n / math.log(2):.4f} "
                f"elapsed={dt:.1f}s",
                flush=True,
            )
            running = 0.0
            running_n = 0
        if (step + 1) in eval_steps or step + 1 == steps:
            ev = eval_lm_bpb(model, device, t=t, batch=args.eval_batch)
            ev["step"] = step + 1
            ev["elapsed_s"] = time.time() - t0
            for blk in model.blocks:
                if hasattr(blk, "decay_logit"):
                    decays = torch.sigmoid(blk.decay_logit.detach().float()).cpu()
                    ev["layer0_decay_mean"] = float(decays.mean())
                    ev["layer0_decay_min"] = float(decays.min())
                    break
            info["eval"].append(ev)
            print(
                f"  EVAL step={step + 1} bpb={ev['bpb']:.4f} ce={ev['ce_nats']:.4f} "
                f"ppl={ev['ppl']:.3f} bytes={ev['heldout_bytes']} "
                f"elapsed={ev['elapsed_s']:.1f}s",
                flush=True,
            )
    info["wall_s"] = time.time() - t0
    return info


def train_role(args: argparse.Namespace, cfg: dict[str, Any]) -> dict[str, Any]:
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    v2 = cfg if cfg.get("layer_kinds") else None
    model = TinyLM(
        vocab=cfg["vocab"],
        d=cfg["d"],
        layers=cfg["layers"],
        heads=cfg["heads"],
        max_len=cfg["max_len"],
        arm=cfg["arm"],
        mlp_hidden=cfg["mlp_hidden"],
        binder_D=cfg.get("binder_D", 0),
        v2=v2,
    ).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=args.wd
    )
    n_pairs = args.n_pairs
    seq_len = 3 * n_pairs + 1  # 2n pair tokens + SEP + n query tokens
    flops = analytic_macs_per_token(cfg, seq_len, cfg["vocab"])
    info: dict[str, Any] = {
        "task": "role",
        "cfg": cfg,
        "args": vars(args),
        "params": count_params(model),
        "macs_per_token": flops,
        "n_pairs": n_pairs,
        "seq_len": seq_len,
        "eval": [],
    }
    print(
        f"[role {cfg['arm']}] params={info['params']:,} "
        f"macs/tok={flops['total']:,.0f} steps={args.steps} batch={args.batch} "
        f"n_pairs={n_pairs} seq_len={seq_len}",
        flush=True,
    )
    gen = torch.Generator().manual_seed(args.seed + 12345)
    t0 = time.time()
    model.train()
    for step in range(args.steps):
        lr = lr_at(step, args.steps, args.lr, args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        seq, target, qpos = role_batch(args.batch, gen, device, n_pairs=n_pairs)
        logits = model(seq).index_select(1, qpos)
        loss = F.cross_entropy(logits.reshape(-1, cfg["vocab"]).float(), target.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % args.log_every == 0 or step + 1 == args.steps:
            dt = time.time() - t0
            train_acc = (
                (logits.detach().argmax(-1) == target).float().mean().item()
            )
            print(
                f"  step {step + 1:5d}/{args.steps} lr={lr:.2e} loss={loss.item():.4f} "
                f"batch_acc={train_acc:.3f} elapsed={dt:.1f}s",
                flush=True,
            )
        if (step + 1) in args.eval_at or step + 1 == args.steps:
            acc = eval_role(model, device, seed=args.seed + 777, n_pairs=n_pairs)
            ood_pairs = n_pairs * 2
            ood_acc = (
                eval_role(
                    model,
                    device,
                    seed=args.seed + 888,
                    batches=8,
                    n_pairs=ood_pairs,
                )
                if 3 * ood_pairs + 1 <= cfg["max_len"]
                else float("nan")
            )
            ev = {
                "step": step + 1,
                "acc": acc,
                "acc_ood_n2x": ood_acc,
                "elapsed_s": time.time() - t0,
            }
            for blk in model.blocks:
                if hasattr(blk, "decay_logit"):
                    decays = torch.sigmoid(blk.decay_logit.detach().float()).cpu()
                    ev["layer0_decay_mean"] = float(decays.mean())
                    break
            info["eval"].append(ev)
            print(
                f"  EVAL step={step + 1} acc={acc:.4f} ood_n8_acc={ood_acc:.4f} "
                f"elapsed={ev['elapsed_s']:.1f}s",
                flush=True,
            )
    info["wall_s"] = time.time() - t0
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["lm", "role"])
    ap.add_argument(
        "--arm",
        choices=[
            "baseline",
            "binder",
            "conv",
            "mapbinder",
            "hybrid",
            "mapbinder_roll",
            "mapbinder_noconv",
            "hybrid_roll",
            "parallel",
            "parallel_roll",
        ],
        required=True,
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-batch", type=int, default=64)
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--eval-at", type=int, nargs="*", default=[])
    ap.add_argument("--n-pairs", type=int, default=4)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()
    if args.lr is None:
        args.lr = 3e-4 if args.task == "lm" else 1e-3
    cfg = cfg_for(args.task, args.arm)
    if args.task == "lm":
        info = train_lm(args, cfg)
    else:
        info = train_role(args, cfg)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(info, indent=1))
        print(f"WROTE {out}", flush=True)
    print("SUMMARY " + json.dumps({k: v for k, v in info.items() if k != "args"}))


if __name__ == "__main__":
    main()

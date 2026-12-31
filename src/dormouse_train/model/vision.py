"""Native image tokens: a patch projection entering the same sequence as text.

Design (224 / 16 default):

* resize the image to `R x R` (224), split into `P x P` (16) patches -> 14x14 = 196
  visual tokens; each patch is linearly projected to `d_model` (`Conv2d` with
  kernel=stride=P is the patch linear layer) and gets a learned position embedding.
  A learned class token can be prepended (`cls_token=True` -> 197 tokens), off by
  default because grounding needs the patch grid; no vision transformer stack sits
  before the trunk: the trunk's bidirectional block mask mixes the patches.
* the sequence is the prefix `<image> <text>`: `[visual tokens, text tokens]`. Text
  tokens are normal vocab ids + a learned text position embedding (starts at 0
  regardless of the image prefix). Visual tokens occupy no vocab rows.
* attention is a single additive mask: a visual query sees every visual key and
  no text key (patches see each other fully, never the future text); a text query
  sees every visual key and causally earlier/equal text keys; padded text keys are
  closed.
* loss is scored only on caller-selected text answer positions (`loss_mask`),
  never on visual tokens or prompt tokens. With the image active the logit at the
  last visual position predicts text token 0, and the logit at text token `t-1`
  predicts text token `t`.
* vision off (`images=None` or `use_vision=False`) drops the visual prefix and runs
  the plain causal text path. Text modules are built before the encoder, so a
  vision-on and a vision-off model at the same seed hold bitwise-identical text
  weights and produce bitwise-identical text logits.

Isolated from `model.py`/`block.py`/`gqa.py` while those files are being edited:
hookup there is (a) merge `VisionEncoder(images)` in front of `embed(x)` in
`DormouseModel._hidden`, (b) pass the additive visual/text block mask through
`Block`/`GQA` (`sdpa` already takes `attn_mask`; KDA needs the text-only fallback),
(c) zero the loss weights on the `Nv` visual positions. This module is the
standalone implementation trained by `research/vision/screen.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch
from torch import nn
from torch.nn import functional as F

__all__ = ["VisionConfig", "VisionEncoder", "VisionLanguageModel"]

__concepts__ = ("VisionConfig", "VisionEncoder", "VisionLanguageModel")

INIT_STD = 0.02


@dataclass(frozen=True)
class VisionConfig:
    """Shapes of the visual prefix and the text trunk it joins."""

    image_size: int = 224
    patch_size: int = 16
    d_model: int = 384
    n_heads: int = 6
    layers: int = 8
    d_ffn: int = 1536
    vocab: int = 32768
    max_text_len: int = 64
    cls_token: bool = False
    use_vision: bool = True

    @property
    def grid(self) -> int:
        """Patches along one side."""
        if self.image_size <= 0 or self.patch_size <= 0 or self.image_size % self.patch_size:
            raise ValueError(
                f"image_size={self.image_size} must be a positive multiple of "
                f"patch_size={self.patch_size}"
            )
        return self.image_size // self.patch_size

    @property
    def n_patches(self) -> int:
        """Patch tokens per image before the optional class token."""
        return self.grid * self.grid


class VisionEncoder(nn.Module):
    """Pixels `[B, 3, R, R]` in [-1, 1] -> patch tokens `[B, Nv, d_model]`."""

    def __init__(self, config: VisionConfig) -> None:
        super().__init__()
        if config.d_model % config.n_heads:
            raise ValueError(
                f"d_model={config.d_model} is not divisible by n_heads={config.n_heads}"
            )
        self.config = config
        self.patch_proj = nn.Conv2d(
            3, config.d_model, kernel_size=config.patch_size, stride=config.patch_size
        )
        self.pos_embed = nn.Parameter(torch.empty(1, self.n_tokens, config.d_model))
        self.cls_token: nn.Parameter | None = None
        nn.init.normal_(self.patch_proj.weight, std=INIT_STD)
        assert self.patch_proj.bias is not None
        nn.init.zeros_(self.patch_proj.bias)
        if config.cls_token:
            self.cls_token = nn.Parameter(torch.empty(1, 1, config.d_model))
            nn.init.normal_(self.cls_token, std=INIT_STD)
        nn.init.normal_(self.pos_embed, std=INIT_STD)

    @property
    def n_tokens(self) -> int:
        """Visual tokens per image: 196 patches at 224/16, plus 1 for a class token."""
        return self.config.n_patches + int(self.config.cls_token)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Validate the image tensor, patchify, project and add position embeddings."""
        cfg = self.config
        expected = (3, cfg.image_size, cfg.image_size)
        if images.dim() != 4 or tuple(images.shape[1:]) != expected:
            raise ValueError(
                f"images must have shape [B, 3, {cfg.image_size}, {cfg.image_size}], "
                f"got {tuple(images.shape)}"
            )
        patches = self.patch_proj(images).flatten(2).transpose(1, 2)
        if self.cls_token is not None:
            cls = self.cls_token.expand(patches.shape[0], -1, -1)
            patches = torch.cat([cls, patches], dim=1)
        return cast(torch.Tensor, patches + self.pos_embed)


class _RMSNorm(nn.Module):
    """Scale-free RMS normalisation with a learned gain."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


class _SwiGLU(nn.Module):
    """Bias-free SwiGLU feed-forward."""

    def __init__(self, d_model: int, d_ffn: int) -> None:
        super().__init__()
        self.gate = nn.Linear(d_model, d_ffn, bias=False)
        self.up = nn.Linear(d_model, d_ffn, bias=False)
        self.down = nn.Linear(d_ffn, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.down(F.silu(self.gate(x)) * self.up(x)))


class _SelfAttention(nn.Module):
    """Multi-head attention over a caller-supplied additive mask `[B, 1, S, S]`."""

    def __init__(self, config: VisionConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.out = nn.Linear(config.d_model, config.d_model, bias=False)

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        if bias.dtype != x.dtype:
            bias = bias.to(x.dtype)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        y = y.transpose(1, 2).reshape(batch, length, width)
        return cast(torch.Tensor, self.out(y))


class _Block(nn.Module):
    """Pre-norm attention + SwiGLU block over the shared sequence."""

    def __init__(self, config: VisionConfig) -> None:
        super().__init__()
        self.norm1 = _RMSNorm(config.d_model)
        self.attn = _SelfAttention(config)
        self.norm2 = _RMSNorm(config.d_model)
        self.mlp = _SwiGLU(config.d_model, config.d_ffn)

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        x = cast(torch.Tensor, x + self.attn(self.norm1(x), bias))
        return cast(torch.Tensor, x + self.mlp(self.norm2(x)))


class VisionLanguageModel(nn.Module):
    """Image patch tokens as a prefix of a causal text decoder with a visual/text mask."""

    def __init__(self, config: VisionConfig, *, use_vision: bool | None = None) -> None:
        super().__init__()
        self.config = config
        enabled = config.use_vision if use_vision is None else use_vision
        self.embed = nn.Embedding(config.vocab, config.d_model)
        nn.init.normal_(self.embed.weight, std=1.0 / (config.d_model**0.5))
        self.text_pos = nn.Embedding(config.max_text_len, config.d_model)
        nn.init.normal_(self.text_pos.weight, std=INIT_STD)
        self.blocks = nn.ModuleList(_Block(config) for _ in range(config.layers))
        for block in self.blocks:
            for module in block.modules():
                if isinstance(module, nn.Linear):
                    nn.init.normal_(module.weight, std=INIT_STD)
        self.norm = _RMSNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab, bias=False)
        #: Tied head: the logits' matrix is the token table, one parameter.
        self.head.weight = self.embed.weight
        #: Built last so vision-off and vision-on twins share the text init stream.
        self.vision: VisionEncoder | None = VisionEncoder(config) if enabled else None

    def _safe_bias(
        self,
        n_vis: int,
        text_valid: torch.Tensor,
    ) -> torch.Tensor:
        """Additive `[B, 1, S, S]` bias: 0 attend, -inf closed."""
        batch, n_text = text_valid.shape
        total = n_vis + n_text
        allowed = torch.zeros(batch, total, total, dtype=torch.bool, device=text_valid.device)
        causal = torch.tril(torch.ones(n_text, n_text, dtype=torch.bool, device=text_valid.device))
        eye = torch.eye(n_text, dtype=torch.bool, device=text_valid.device)
        #: The diagonal stays open even on a padded query so no row is all -inf.
        text_ok = causal[None] & (text_valid[:, None, :] | eye[None])
        if n_vis:
            allowed[:, :n_vis, :n_vis] = True
            allowed[:, n_vis:, :n_vis] = True
            allowed[:, n_vis:, n_vis:] = text_ok
        else:
            allowed[:, :, :] = text_ok
        bias = torch.zeros(batch, 1, total, total, dtype=torch.float32, device=text_valid.device)
        bias.masked_fill_(~allowed.unsqueeze(1), float("-inf"))
        return bias

    def forward(
        self,
        images: torch.Tensor | None,
        text_ids: torch.Tensor,
        *,
        text_valid: torch.Tensor | None = None,
        use_vision: bool = True,
    ) -> torch.Tensor:
        """Token ids `[B, Lt]` (+ images `[B, 3, R, R]`) -> logits `[B, Nv+Lt, vocab]`.

        With the image active the output sequence starts with `Nv` visual logits
        followed by `Lt` text logits; without it the output is the text-only causal
        stream `[B, Lt, vocab]`. Padded text queries stay finite and masked keys are
        closed.
        """
        if text_ids.dim() != 2:
            raise ValueError(f"text_ids must have shape [B, Lt], got {tuple(text_ids.shape)}")
        batch, n_text = text_ids.shape
        if n_text < 1 or n_text > self.config.max_text_len:
            raise ValueError(f"text length {n_text} is outside [1, {self.config.max_text_len}]")
        if text_valid is None:
            valid = torch.ones(batch, n_text, dtype=torch.bool, device=text_ids.device)
        else:
            if text_valid.shape != text_ids.shape:
                raise ValueError("text_valid must match text_ids shape")
            valid = text_valid.to(device=text_ids.device, dtype=torch.bool)
        active = use_vision and images is not None
        if active and self.vision is None:
            raise ValueError("images were passed but this model was built with use_vision=False")
        positions = torch.arange(n_text, device=text_ids.device)
        text = cast(torch.Tensor, self.embed(text_ids) + self.text_pos(positions)[None])
        if active:
            assert images is not None and self.vision is not None
            visual = self.vision(images).to(text.dtype)
            n_vis = int(visual.shape[1])
            h = torch.cat([visual, text], dim=1)
        else:
            n_vis = 0
            h = text
        bias = self._safe_bias(n_vis, valid)
        for block in self.blocks:
            h = block(h, bias)
        return cast(torch.Tensor, self.head(self.norm(h)))

    def loss(
        self,
        images: torch.Tensor | None,
        text_ids: torch.Tensor,
        *,
        loss_mask: torch.Tensor,
        text_valid: torch.Tensor | None = None,
        use_vision: bool = True,
    ) -> torch.Tensor:
        """Masked next-token CE on the text answer positions only.

        `loss_mask` is aligned with `text_ids` (True = score the token at this text
        position). With an active image, text position `t` is predicted by the logit
        at full-sequence position `Nv - 1 + t`; text-only drops position 0. Visual
        positions are never scored.
        """
        if loss_mask.shape != text_ids.shape:
            raise ValueError("loss_mask must match text_ids shape")
        if loss_mask.dtype != torch.bool:
            raise ValueError("loss_mask must be bool")
        batch, n_text = text_ids.shape
        active = use_vision and images is not None
        if active and self.vision is None:
            raise ValueError("images were passed but this model was built with use_vision=False")
        if text_valid is None:
            valid = torch.ones(batch, n_text, dtype=torch.bool, device=text_ids.device)
        else:
            if text_valid.shape != text_ids.shape:
                raise ValueError("text_valid must match text_ids shape")
            valid = text_valid.to(device=text_ids.device, dtype=torch.bool)
        logits = self.forward(images, text_ids, text_valid=valid, use_vision=use_vision)
        if active:
            assert self.vision is not None
            n_vis = self.vision.n_tokens
            scored = logits[:, n_vis - 1 : n_vis - 1 + n_text, :]
            targets = text_ids
            weights = loss_mask & valid
        else:
            if n_text < 2:
                return logits.sum() * 0.0
            scored = logits[:, :-1, :]
            targets = text_ids[:, 1:]
            weights = loss_mask[:, 1:] & valid[:, 1:]
        ce = F.cross_entropy(
            scored.float().reshape(-1, scored.shape[-1]),
            targets.reshape(-1),
            reduction="none",
        )
        flat_weights = weights.reshape(-1).to(ce.dtype)
        return (ce * flat_weights).sum() / flat_weights.sum().clamp_min(1.0)

    @torch.no_grad()
    def generate(
        self,
        images: torch.Tensor | None,
        prompt_ids: torch.Tensor,
        *,
        max_new_tokens: int = 16,
        eos_id: int = 2,
        prompt_valid: torch.Tensor | None = None,
        use_vision: bool = True,
    ) -> list[list[int]]:
        """Greedy decode up to `max_new_tokens` (or EOS) after the prompt ids."""
        if prompt_ids.dim() != 2 or prompt_ids.shape[1] < 1:
            raise ValueError("prompt_ids must have shape [B, Lp] with Lp >= 1")
        batch, start = prompt_ids.shape
        if prompt_valid is None:
            valid = torch.ones(batch, start, dtype=torch.bool, device=prompt_ids.device)
        else:
            if prompt_valid.shape != prompt_ids.shape:
                raise ValueError("prompt_valid must match prompt_ids shape")
            valid = prompt_valid.to(device=prompt_ids.device, dtype=torch.bool)
        budget = self.config.max_text_len - start
        if budget < 1:
            raise ValueError("prompt already fills max_text_len; no room to generate")
        steps = min(int(max_new_tokens), budget)
        ids = prompt_ids
        done = torch.zeros(batch, dtype=torch.bool, device=prompt_ids.device)
        out: list[list[int]] = [[] for _ in range(batch)]
        for _ in range(steps):
            logits = self.forward(images, ids, text_valid=valid, use_vision=use_vision)
            next_ids = logits[:, -1, :].argmax(dim=-1)
            next_ids = torch.where(done, torch.full_like(next_ids, eos_id), next_ids)
            for row, token in enumerate(next_ids.tolist()):
                if not bool(done[row]):
                    out[row].append(int(token))
                    if int(token) == int(eos_id):
                        done[row] = True
            ids = torch.cat([ids, next_ids[:, None]], dim=1)
            valid = torch.cat([valid, torch.ones(batch, 1, dtype=torch.bool, device=ids.device)], 1)
        return out

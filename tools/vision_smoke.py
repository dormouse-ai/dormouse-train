"""Native multimodal smoke (research/NATIVE-MULTIMODAL.md §7): transcribe the highlighted line.

Arms share init and data order. B sees the rendered image; A sees a constant blank
image, so its exact-match accuracy must collapse to chance. B-shuffled (B evaluated
with val images permuted against labels) proves the answer comes from pixels.

Data: tools/gen_ocr_smoke.py output (greyscale [N,512,512] + jsonl manifest). The
greyscale plane is replicated to RGB and patchified to [1024, 768] in [-1, 1].

    .venv/bin/python tools/vision_smoke.py --steps 500 --batch 16

Prints the loss curve and exact-match-at-checkpoints, writes results JSON under
--out. Screening defaults (500 steps, from-scratch small stack) are labelled as such
in the output; the doc's full gate is 2000 steps from a text checkpoint.

Norm-fix probe (`--norm-fix`, follow-up to research/VISION-SMOKE2.md): the trained
encoder's output vectors had norm ~181 vs token embeddings ~5-15 and the backbone
ignored image identity (val TF loss real 6.42 ~ shuffled 6.43). With `--norm-fix` the
encoder output is RMSNormed per token (no affine) and scaled by a learned per-channel
gain initialised per channel to `token_rms / pre_norm_rms_c`, where `token_rms` is the
RMS over all entries of the init checkpoint's token table (`a@b`) and `pre_norm_rms_c`
is the per-channel RMS of the per-token-normalised encoder output on a calibration
batch (val[:16]) at init. The marker row is rescaled so its embedding vector has the
same RMS instead of the plain std redraw. Everything else (init, curriculum, LRs,
batch, grad-checkpoint) is identical to the B run.
Pre-registered decisive gates at step 2000: (i) val128 teacher-forced loss
shuffled - real >= 1.0 nat, and (ii) encoder output RMS within 2x the init token RMS.
Both must pass to continue to 8000 under the original exact gates; if either fails the
run stops at 2000 (`stopped_diagnostic`) and reports the losses — norm not binding.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dormouse_train.config import ModelConfig
from dormouse_train.data.tokenizer import Tokenizer
from dormouse_train.model import DormouseModel
from dormouse_train.model.block import INIT_STD, RMSNorm
from dormouse_train.model.vision_encoder import patchify

MARKER = 32773  # first reserved row past tokenizer32k_special's five added tokens
VOCAB = 32774
PROMPT = "Transcribe the highlighted line."


def smoke_config(seq_len: int = 1152, ckpt_model_cfg: dict | None = None) -> ModelConfig:
    """Small dense stack for the screening run; encoder at the doc's design point.

    With `ckpt_model_cfg` (a checkpoint's `config.model` dict) the backbone geometry is
    taken from the checkpoint so `--init-from` shapes match exactly; only vocab (marker
    row), seq_len and the vision fields are overridden.
    """
    if ckpt_model_cfg is not None:
        fields = {field.name for field in dataclasses.fields(ModelConfig)}
        kw = {key: value for key, value in ckpt_model_cfg.items() if key in fields}
        kw["attn_pattern"] = tuple(kw.get("attn_pattern") or ())
        kw.update(
            vocab=VOCAB,
            seq_len=seq_len,
            vision_encoder=True,
            vision_marker=MARKER,
            vision_image_size=512,
            vision_patch=16,
            vision_encoder_dim=256,
            vision_encoder_layers=2,
        )
        return ModelConfig(**kw)
    return ModelConfig(
        layers=9,  # kda,kda,gqa tiled three times
        d_model=512,
        n_heads=8,
        n_kv_heads=2,
        head_dim=64,
        d_ffn=2048,
        vocab=VOCAB,
        seq_len=seq_len,
        attn_pattern=("kda", "kda", "gqa"),
        weight_qat="none",
        vision_encoder=True,
        vision_marker=MARKER,
        vision_image_size=512,
        vision_patch=16,
        vision_encoder_dim=256,
        vision_encoder_layers=2,
    )


def measure_token_rms(ckpt_sd: dict) -> float:
    """RMS over all entries of the checkpoint token table (`a@b`, or dense weight)."""
    if "embed.a" in ckpt_sd and "embed.b" in ckpt_sd:
        table = ckpt_sd["embed.a"].float() @ ckpt_sd["embed.b"].float()
    elif "embed.weight" in ckpt_sd:
        table = ckpt_sd["embed.weight"].float()
    else:
        raise SystemExit("norm-fix: checkpoint holds no embed.a/embed.b or embed.weight")
    return float(table.pow(2).mean().sqrt())


MONO_ADVANCE_PX = 9.640625  # measured: DejaVuSansMono @16px PIL getlength per char (constant, mono)
THEME_BAND = (72, 90)  # gen_ocr_smoke THEMES band greys per theme index


class TowerV2(nn.Module):
    """RESEARCH50 section 4 arm B2, tools-only wrapper around the intact patch encoder.

    Taps the encoder after its mixer + RMSNorm(256) (the 1,989,376-param inner keeps
    in_proj/row/col/mixer/norm; its out_proj is dropped unused), merges each 2x2 patch
    neighbourhood (4x256=1024 ch) with Linear(1024->768, bias=False) init at INIT_STD,
    adds learned post-merge 2D row/col embeddings @768 on the 16x16 macro grid, then
    applies the norm-fix hygiene at stream width (per-token RMSNorm x learned gain,
    init token_rms/pre_norm_rms_c calibrated on val[:16]). Exposes num_patches=256 so
    insert/loss-mask span the merged tokens. `last` caches the merged output of the
    most recent forward (graph-carrying) so the training loop can add span-aux CE.
    Char/highlight heads live here (vision_encoder.* prefix -> encoder LR group).
    """

    def __init__(self, inner: nn.Module, gain_init: torch.Tensor) -> None:
        super().__init__()
        self.inner = inner
        self.inner.out_proj = nn.Identity()  # merge linear replaces out_proj (spec 4.1)
        self.merge = nn.Linear(1024, 768, bias=False)
        nn.init.normal_(self.merge.weight, std=INIT_STD)
        self.macro_row_emb = nn.Embedding(16, 768)
        self.macro_col_emb = nn.Embedding(16, 768)
        nn.init.normal_(self.macro_row_emb.weight, std=INIT_STD)
        nn.init.normal_(self.macro_col_emb.weight, std=INIT_STD)
        self.char_head = nn.Linear(768, 96)  # blank + 95 printable ASCII
        self.hl_head = nn.Linear(768, 2)
        self.gain = nn.Parameter(gain_init.clone())
        self.num_patches = 256
        self.patch = int(inner.patch)  # type: ignore[attr-defined]
        self.d_model = 768
        self.image_size = int(inner.image_size)  # type: ignore[attr-defined]
        rows = torch.arange(16).repeat_interleave(16)
        cols = torch.arange(16).repeat(16)
        self.register_buffer("macro_rows", rows, persistent=False)
        self.register_buffer("macro_cols", cols, persistent=False)
        self.last: torch.Tensor | None = None

    def tap256(self, patches: torch.Tensor) -> torch.Tensor:
        """Encoder up to and including its RMSNorm(256): [B,1024,768] -> [B,1024,256]."""
        inner = self.inner
        h = inner.in_proj(patches)
        h = h + inner.row_emb(inner.patch_rows.to(h.device)) + inner.col_emb(inner.patch_cols.to(h.device))
        h = inner.mixer(h)
        return inner.norm(h)

    def merged(self, patches: torch.Tensor) -> torch.Tensor:
        """Tap -> 2x2 merge -> +2D emb (pre-hygiene): [B,256,768]."""
        h = self.tap256(patches)
        batch = h.shape[0]
        x = h.view(batch, 16, 2, 16, 2, 256).permute(0, 1, 3, 2, 4, 5).reshape(batch, 256, 1024)
        y = self.merge(x)
        y = y + self.macro_row_emb(self.macro_rows.to(y.device)) + self.macro_col_emb(self.macro_cols.to(y.device))
        return y

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """[B,1024,768] patches -> [B,256,768] merged tokens at token scale."""
        y = self.merged(patches)
        rms = y.pow(2).mean(dim=-1, keepdim=True).sqrt()
        out = (y / rms) * self.gain
        self.last = out
        return out


class CrossAttnLayer(nn.Module):
    """One TrOCR/Donut-form cross-attention sublayer (arm C graft).

    Query = RMSNorm(hidden state); K/V = merged encoder tokens (@768, already at
    token scale from the tower hygiene). 12 heads x 64d (backbone GQA geometry),
    no mask (all 256 macro tokens are valid, encoder mixing is bidirectional).
    Wo is zero-initialised: at init the graft contributes exactly zero, so arm C
    starts identical to B2 and the readout must be learned (LoRA-style B-zero).
    """

    def __init__(self, d_model: int = 768, heads: int = 12) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = d_model // heads
        self.qnorm = RMSNorm(d_model)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        for lin in (self.wq, self.wk, self.wv):
            nn.init.normal_(lin.weight, std=INIT_STD)
        nn.init.zeros_(self.wo.weight)

    def forward(self, x: torch.Tensor, toks: torch.Tensor) -> torch.Tensor:
        """x [B,T,768] hidden, toks [B,256,768] merged tokens -> x + cross-attn(x, toks)."""
        batch, seq = x.shape[0], x.shape[1]
        q = self.wq(self.qnorm(x)).view(batch, seq, self.heads, self.head_dim).transpose(1, 2)
        k = self.wk(toks).view(batch, toks.shape[1], self.heads, self.head_dim).transpose(1, 2)
        v = self.wv(toks).view(batch, toks.shape[1], self.heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(batch, seq, self.heads * self.head_dim)
        return x + self.wo(out)


class CrossAttnGraft(nn.Module):
    """Two grafted cross-attention sublayers for the last two blocks (spec arm C)."""

    def __init__(self, n_layers: int = 2, d_model: int = 768, heads: int = 12) -> None:
        super().__init__()
        self.layers = nn.ModuleList([CrossAttnLayer(d_model, heads) for _ in range(n_layers)])
        self.calls = 0  # python counter: proves the patch fires under every _hidden path

    def apply(self, layer_idx: int, x: torch.Tensor, toks: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return self.layers[layer_idx](x, toks)


def graft_cross_attention(model: DormouseModel, tower: nn.Module, n_layers: int = 2) -> CrossAttnGraft:
    """Attach the graft to the tower (encoder LR group) and patch the last blocks.

    Patches instance `run`/`run_pure` (Block.forward delegates to run; the looped
    segment checkpoints run_pure) so the graft fires on every block-call path,
    including gradient-checkpoint recompute. Reads merged tokens from the tower's
    `last` cache, set by insert_vision_encoder before any block runs.
    """
    graft = CrossAttnGraft(n_layers=n_layers, d_model=int(model.config.d_model)).to(next(model.parameters()).device)
    tower.graft = graft  # type: ignore[attr-defined]  -> vision_encoder.graft.* (encoder lr)
    blocks = model.blocks
    targets = list(range(len(blocks) - n_layers, len(blocks)))
    for layer_idx, blk_idx in enumerate(targets):
        blk = blocks[blk_idx]
        orig_run = blk.run
        orig_pure = blk.run_pure

        def make_run(orig, li):
            def wrapped(x, counters=None, state0=None, positions=None):
                out, state = orig(x, counters, state0=state0, positions=positions)
                toks = tower.last  # type: ignore[attr-defined]
                if toks is None:
                    return out, state
                return graft.apply(li, out, toks), state

            return wrapped

        def make_pure(orig, li):
            def wrapped(x, counters=None, state0=None):
                out, state = orig(x, counters, state0=state0)
                toks = tower.last  # type: ignore[attr-defined]
                if toks is None:
                    return out, state
                return graft.apply(li, out, toks), state

            return wrapped

        blk.run = make_run(orig_run, layer_idx)  # type: ignore[attr-defined]
        blk.run_pure = make_pure(orig_pure, layer_idx)  # type: ignore[attr-defined]
    return graft


def init_format_rows(model: DormouseModel, tokenizer: Tokenizer, token_rms: float, seed: int) -> list[dict]:
    """Redraw zero special rows (user/assistant/end) at token RMS (spec 4.3).

    Checkpoint special rows are exactly zero; a zero row scaled is still zero, so draw
    at the embed.a table std (seeded per row), then rescale so a@b (or the dense row)
    has RMS = measured token_rms. Non-zero rows are left untouched and reported.
    """
    ids: list[int] = []
    for text in ("<|user|>", "<|assistant|>", "<|end|>"):
        ids += tokenizer.encode(text)
    infos: list[dict] = []
    with torch.no_grad():
        return _init_format_rows_inner(model, tokenizer, token_rms, seed, ids, infos)


def _init_format_rows_inner(model, tokenizer, token_rms, seed, ids, infos):
    table = getattr(model.embed, "a", None)
    for row_id in ids:
        if table is not None:
            row = table[row_id]
            was_zero = bool((row == 0).all())
            if was_zero:
                gen = torch.Generator().manual_seed(seed + 999 + row_id)
                row.normal_(0.0, float(table.float().std()), generator=gen)
                vec = row.float() @ model.embed.b.float()
                rms_before = float(vec.pow(2).mean().sqrt())
                scale = token_rms / rms_before if rms_before > 0 else 1.0
                row.mul_(scale)
                infos.append({"id": row_id, "was_zero": True, "rms_before": rms_before, "scale": scale})
            else:
                infos.append({"id": row_id, "was_zero": False})
        else:
            row = model.embed.weight[row_id]  # type: ignore[attr-defined]
            was_zero = bool((row == 0).all())
            if was_zero:
                gen = torch.Generator().manual_seed(seed + 999 + row_id)
                row.normal_(0.0, float(model.embed.weight.float().std()), generator=gen)  # type: ignore[attr-defined]
                rms_before = float(row.float().pow(2).mean().sqrt())
                scale = token_rms / rms_before if rms_before > 0 else 1.0
                row.mul_(scale)
                infos.append({"id": row_id, "was_zero": True, "rms_before": rms_before, "scale": scale})
            else:
                infos.append({"id": row_id, "was_zero": False})
    return infos


class EncNormFix(nn.Module):
    """Wrap the vision encoder: per-token RMSNorm (no affine) x learned per-channel gain.

    Exposes the attributes `insert_vision_encoder` reads (`num_patches`, `patch`,
    `d_model`) so the model treats the wrapper as its encoder. Named parameters keep
    the `vision_encoder.` prefix, so `--encoder-lr` grouping is unchanged.
    """

    def __init__(self, inner: nn.Module, gain_init: torch.Tensor) -> None:
        super().__init__()
        self.inner = inner
        self.gain = nn.Parameter(gain_init.clone())
        self.num_patches = int(inner.num_patches)  # type: ignore[attr-defined]
        self.patch = int(inner.patch)  # type: ignore[attr-defined]
        self.d_model = int(inner.d_model)  # type: ignore[attr-defined]
        self.image_size = int(inner.image_size)  # type: ignore[attr-defined]

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """[B, num_patches, 3p^2] -> [B, num_patches, d_model] at token scale."""
        y = self.inner(patches)
        rms = y.pow(2).mean(dim=-1, keepdim=True).sqrt()
        y = y / rms
        return y * self.gain


def load_init(model: DormouseModel, ckpt_sd: dict, seed: int, marker_target_rms: float | None = None) -> dict:
    """Partial-load a text checkpoint into the vision model; return an info dict.

    Every checkpoint tensor must land at the same shape, except the token table's
    first factor (`embed.a`, or dense `embed.weight`), where the checkpoint may hold
    fewer vocab rows: overlapping rows copy, and rows past the checkpoint (the
    `<|image|>` marker) are redrawn at the checkpoint table's own std so their
    embedding norm matches trained rows instead of the construction draw (which is
    ~11x smaller in row norm at rank 128). Missing keys are allowed only for
    `vision_encoder.*` (freshly initialised by construction); anything else missing
    or unexpected is refused loudly rather than trained from a random draw.
    """
    state = model.state_dict()
    loaded, partial = 0, []
    for key, value in ckpt_sd.items():
        if key not in state:
            raise SystemExit(f"init-from: unexpected tensor {key!r}; checkpoint holds a different shape")
        target = state[key]
        if target.shape == value.shape:
            target.copy_(value)
        elif (
            key in ("embed.a", "embed.weight")
            and value.ndim == 2
            and target.shape[1:] == value.shape[1:]
            and target.shape[0] > value.shape[0]
        ):
            target[: value.shape[0]].copy_(value)
            gen = torch.Generator().manual_seed(seed + 999)
            std = float(value.float().std())
            target[value.shape[0] :].normal_(0.0, std, generator=gen)
            partial.append(
                {"key": key, "ckpt_rows": int(value.shape[0]), "model_rows": int(target.shape[0]), "new_row_std": std}
            )
        else:
            raise SystemExit(
                f"init-from: shape mismatch on {key!r}: checkpoint {tuple(value.shape)} vs model {tuple(target.shape)}"
            )
        loaded += 1
    missing = [
        key
        for key in state
        if key not in ckpt_sd and not key.startswith("vision_encoder.")
    ]
    if missing:
        raise SystemExit(f"init-from: {len(missing)} model tensor(s) absent from checkpoint: {missing[:5]}")
    marker_info = None
    if marker_target_rms is not None and partial and "embed.a" in state and "embed.b" in state:
        info = partial[0]
        rows = state["embed.a"][info["ckpt_rows"] :]
        vec = rows.float() @ state["embed.b"].float()
        rms_before = float(vec.pow(2).mean().sqrt())
        scale = marker_target_rms / rms_before if rms_before > 0 else 1.0
        rows.mul_(scale)
        marker_info = {"rms_before": rms_before, "scale": scale, "target_rms": marker_target_rms}
        info["marker_rescale"] = marker_info
    model.load_state_dict(state)
    fresh = sum(1 for key in state if key.startswith("vision_encoder."))
    return {"loaded_tensors": loaded, "fresh_vision_tensors": fresh, "partial_rows": partial}


class Data:
    """Tokenized rows: prompt + marker + 1024 placeholders + assistant + answer."""

    def __init__(self, directory: Path, split: str, tokenizer: Tokenizer, n_patch: int = 1024) -> None:
        self.n_patch = n_patch
        self._span_cache: tuple[np.ndarray, np.ndarray] | None = None
        self.images = np.load(directory / f"{split}_images.npy", mmap_mode="r")
        self.rows = [
            json.loads(line) for line in (directory / f"{split}.jsonl").read_text().splitlines()
        ]
        self.texts = [row["text"] for row in self.rows]
        self.user = tokenizer.encode("<|user|>") + tokenizer.encode(PROMPT)
        self.assistant = tokenizer.encode("<|assistant|>")
        self.end = tokenizer.encode("<|end|>")
        self.tokenizer = tokenizer
        self.answers = [tokenizer.encode(text) for text in self.texts]

    def __len__(self) -> int:
        return len(self.rows)

    def prefix(self, index: int) -> list[int]:
        """Everything before the answer: user, marker, placeholders, assistant."""
        return self.user + [MARKER] + [0] * self.n_patch + self.assistant

    def full(self, index: int) -> tuple[list[int], int]:
        """(ids, answer_start) with the answer and end marker appended."""
        ids = self.prefix(index) + self.answers[index] + self.end
        return ids, len(ids) - len(self.answers[index]) - len(self.end)

    def patches(self, indices: list[int], blank: bool) -> torch.Tensor:
        """[B, 1024, 768] float patches in [-1, 1]; blank is the constant-mean control."""
        if blank:
            gray = np.full((len(indices), 512, 512), 128, dtype=np.uint8)
        else:
            gray = np.asarray(self.images[indices])
        rgb = torch.from_numpy(np.repeat(gray[:, None], 3, axis=1))
        return patchify(rgb, 16)

    def span_labels(self) -> tuple[np.ndarray, np.ndarray]:
        """Renderer span supervision derived from the manifest (spec 4.5).

        The smoke manifest carries no per-char spans, but they are exactly derivable:
        per-row `text` + `highlight_line` + `theme`, mono advance MONO_ADVANCE_PX from
        x=8 (gen_ocr_smoke render), and the highlight band located in the image itself
        (rows dominated by the theme band grey; exact despite the renderer's unknown
        0/4px jitter). Char label per 32x32 macro cell: non-space char of the
        highlighted line with max x-overlap (v3 max-overlap rule), else blank=0;
        char id = ord(ch)-32+1 (printable 32..126 -> 1..95; space skipped, id 1 unused).
        Highlight label: 1 iff the cell row intersects the detected band.
        Returns (char[N,256] int64, highlight[N,256] int64) in macro raster order.
        """
        if self._span_cache is not None:
            return self._span_cache
        count = len(self.rows)
        chars = np.zeros((count, 256), dtype=np.int64)
        hl = np.zeros((count, 256), dtype=np.int64)
        for n, row in enumerate(self.rows):
            image = np.asarray(self.images[n])
            band_val = THEME_BAND[int(row.get("theme", 0))]
            band_rows = np.flatnonzero((image == band_val).sum(axis=1) > 256)
            if len(band_rows):
                band_top, band_bot = int(band_rows.min()), int(band_rows.max()) + 1
            else:  # nominal render geometry fallback (jitter 0)
                y = 4 + int(row["highlight_line"]) * 24
                band_top, band_bot = y - 2, y + 20
            text_y = band_top + 2  # draw.text y (band rect starts at y-2)
            glyph_top, glyph_bot = text_y + 3, text_y + 15  # PIL bbox offsets @16px (approx)
            spans = [(8.0 + i * MONO_ADVANCE_PX, 8.0 + (i + 1) * MONO_ADVANCE_PX) for i in range(len(row["text"]))]
            for mr in range(16):
                y0, y1 = mr * 32, mr * 32 + 32
                in_band = band_top < y1 and y0 < band_bot
                y_overlap = max(0, min(y1, glyph_bot) - max(y0, glyph_top))
                for mc in range(16):
                    cell = mr * 16 + mc
                    hl[n, cell] = 1 if in_band else 0
                    if y_overlap <= 0:
                        continue
                    x0, x1 = mc * 32, mc * 32 + 32
                    best, best_ov = -1, 0.0
                    for ci, ch in enumerate(row["text"]):
                        if ch == " " or not (33 <= ord(ch) <= 126):
                            continue  # 19/6000 train rows hold non-ASCII (—, ·, Cyrillic): outside the 96-class head
                        ov = min(x1, spans[ci][1]) - max(x0, spans[ci][0])
                        if ov > best_ov:
                            best, best_ov = ci, ov
                    if best >= 0:
                        chars[n, cell] = ord(row["text"][best]) - 32 + 1
        self._span_cache = (chars, hl)
        return self._span_cache

    def batch(
        self, indices: list[int], blank: bool, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Padded (x, y, mask, images) on the 64-token KDA chunk grid."""
        seqs = [self.full(index) for index in indices]
        width = max(len(ids) for ids, _ in seqs) - 1  # x width, on the 64 grid
        width = -(-width // 64) * 64
        x = torch.zeros(len(indices), width, dtype=torch.long)
        y = torch.zeros(len(indices), width, dtype=torch.long)
        mask = torch.zeros(len(indices), width, dtype=torch.long)
        for row, (ids, answer_start) in enumerate(seqs):
            padded = ids + [0] * (width + 1 - len(ids))
            full = torch.tensor(padded)
            x[row] = full[:-1]
            y[row] = full[1:]
            mask[row, answer_start - 1 : len(ids) - 1] = 1
        images = self.patches(indices, blank)
        return x.to(device), y.to(device), mask.to(device), images.to(device)


def greedy_rows(model: DormouseModel, data: Data, indices: list[int], blank: bool) -> list[bool]:
    """Per-row exact-match booleans over `indices`, greedy decoding of the answer span only.

    Rows share one prefix length and every row appends one token per round (finished
    rows append the end id), so the last real position is uniform and the logits there
    are the next-token distribution. Right padding only fills the KDA chunk grid.
    """
    model.eval()
    rows_ok: list[bool] = []
    device = next(model.parameters()).device
    with torch.no_grad():
        for start in range(0, len(indices), 16):
            chunk = indices[start : start + 16]
            seqs = [data.prefix(index) for index in chunk]
            generated: list[list[int]] = [[] for _ in chunk]
            finished = [False] * len(chunk)
            images = data.patches(chunk, blank).to(device)
            for _ in range(48):
                length = len(seqs[0])
                width = -(-length // 64) * 64
                batch = torch.zeros(len(chunk), width, dtype=torch.long, device=device)
                for row, seq in enumerate(seqs):
                    batch[row, :length] = torch.tensor(seq, device=device)
                logits = model(batch, images=images)
                nxt = logits[:, length - 1].argmax(dim=-1).tolist()
                for row, token in enumerate(nxt):
                    if finished[row]:
                        seqs[row].append(data.end[0])
                    elif token == data.end[0] or token == MARKER:
                        # A generated marker would make the next forward see two markers
                        # and refuse the row; treat it as end-of-answer.
                        finished[row] = True
                        seqs[row].append(data.end[0])
                    else:
                        generated[row].append(token)
                        seqs[row].append(token)
                if all(finished):
                    break
            for row, index in enumerate(chunk):
                rows_ok.append(data.tokenizer.decode(generated[row]) == data.texts[index])
    model.train()
    return rows_ok


def greedy_exact(model: DormouseModel, data: Data, indices: list[int], blank: bool) -> float:
    """Exact line match fraction over `indices` (see `greedy_rows`)."""
    rows = greedy_rows(model, data, indices, blank)
    return sum(rows) / len(rows) if rows else 0.0


def tf_loss(
    model: DormouseModel, data: Data, indices: list[int], blank: bool, device: torch.device, shuffle: bool = False
) -> float:
    """Teacher-forced val loss over `indices` (row-weighted); shuffle permutes images by one."""
    model.eval()
    total, count = 0.0, 0
    rolled = None
    if shuffle:
        rolled = Data.__new__(Data)
        rolled.__dict__ = dict(data.__dict__)
        rolled.images = np.roll(data.images, 1, axis=0)
    with torch.no_grad():
        for start in range(0, len(indices), 16):
            chunk = indices[start : start + 16]
            x, y, mask, images = data.batch(chunk, blank, device)
            if rolled is not None:
                images = rolled.patches(chunk, False).to(device)
            total += float(model.loss(x, y, mask=mask, images=images)) * len(chunk)
            count += len(chunk)
    model.train()
    return total / count if count else float("nan")


def _save_arm(model: DormouseModel, args: argparse.Namespace, arm: str, step: int) -> Path:
    """Save a resumable vision checkpoint (weights + full model config) under --save-dir."""
    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{arm}-step{step}.pt"
    payload = {
        "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "config": {"model": dataclasses.asdict(model.config)},
    }
    torch.save(payload, path)
    return path


def train_arm(
    arm: str,
    args: argparse.Namespace,
    data: Data,
    val: Data,
    init_payload: dict | None = None,
) -> dict:
    """One arm from an identical init (fresh, or --init-from); returns its result row."""
    blank = arm == "A"
    torch.manual_seed(args.seed)
    ckpt_cfg = init_payload["config"]["model"] if init_payload else None
    model = DormouseModel(smoke_config(ckpt_model_cfg=ckpt_cfg), grad_checkpoint=args.grad_checkpoint)
    init_info = None
    token_rms: float | None = None
    tower_info: dict | None = None
    graft_mod: CrossAttnGraft | None = None
    if init_payload is not None:
        token_rms = measure_token_rms(init_payload["model"]) if (args.norm_fix or args.tower_v2) else None
        init_info = load_init(model, init_payload["model"], args.seed, marker_target_rms=token_rms)
        if args.tower_v2:
            assert token_rms is not None
            init_info["format_rows"] = init_format_rows(model, val.tokenizer, token_rms, args.seed)
            print(f"arm {arm} tower-v2 format rows: {init_info['format_rows']}", flush=True)
    model = model.to(args.device)
    norm_info: dict | None = None
    if args.tower_v2:
        if token_rms is None or model.vision_encoder is None:
            raise SystemExit("--tower-v2 needs --init-from (token RMS) and a vision encoder")
        device = torch.device(args.device)
        inner = model.vision_encoder
        model.eval()
        calib_patches = val.patches(list(range(16)), False).to(device)
        with torch.no_grad():
            probe = TowerV2(inner, torch.ones(model.config.d_model)).to(device)
            tap_out = probe.tap256(calib_patches)
            tap_rms = float(tap_out.pow(2).mean().sqrt())
            merged_out = probe.merged(calib_patches)
            merged_rms = float(merged_out.pow(2).mean().sqrt())
            merged_normed = merged_out / merged_out.pow(2).mean(dim=-1, keepdim=True).sqrt()
            pre_rms_c = merged_normed.pow(2).mean(dim=(0, 1)).sqrt()
            gain_init = token_rms / pre_rms_c
            probe.gain.data.copy_(gain_init)
            tower_out = probe(calib_patches)
            tower_out_rms0 = float(tower_out.pow(2).mean().sqrt())
        model.vision_encoder = probe
        model.train()
        tower_info = {
            "token_rms_measured": token_rms,
            "tap256_rms_init": tap_rms,
            "merged_pre_gain_rms_init": merged_rms,
            "gain_init_mean": float(gain_init.mean()),
            "gain_init_min": float(gain_init.min()),
            "gain_init_max": float(gain_init.max()),
            "tower_out_rms_calib_init": tower_out_rms0,
            "merge_params": 1024 * 768,
            "macro2d_params": 2 * 16 * 768,
            "span_supervision": "derived from manifest text/highlight/theme + mono advance 9.640625px + band detected in image (see Data.span_labels)",
        }
        print(f"arm {arm} tower-v2: {tower_info}", flush=True)
        if args.tower_v2_armc:
            graft_mod = graft_cross_attention(model, model.vision_encoder)
            graft_params = sum(p.numel() for p in graft_mod.parameters())
            n_blocks = len(model.blocks)
            tower_info["armc_graft"] = {
                "layers": 2,
                "block_indices": list(range(n_blocks - 2, n_blocks)),
                "params": graft_params,
                "heads": 12,
                "head_dim": 64,
                "wo_zero_init": True,
                "kv_source": "TowerV2.last merged 256 tokens",
                "lr_group": "vision_encoder.graft.* (encoder lr)",
            }
            print(f"arm {arm} tower-v2-armc graft: {tower_info['armc_graft']}", flush=True)
    elif args.norm_fix:
        if token_rms is None or model.vision_encoder is None:
            raise SystemExit("--norm-fix needs --init-from (token RMS) and a vision encoder")
        device = torch.device(args.device)
        inner = model.vision_encoder
        model.eval()
        with torch.no_grad():
            calib = inner(val.patches(list(range(16)), False).to(device))
            calib_normed = calib / calib.pow(2).mean(dim=-1, keepdim=True).sqrt()
            pre_rms_c = calib_normed.pow(2).mean(dim=(0, 1)).sqrt()
            gain_init = token_rms / pre_rms_c
            wrapped = EncNormFix(inner, gain_init.cpu()).to(device)
            out_calib = wrapped(val.patches(list(range(16)), False).to(device))
            out_rms0 = float(out_calib.pow(2).mean().sqrt())
        model.vision_encoder = wrapped
        model.train()
        norm_info = {
            "token_rms_init": token_rms,
            "pre_norm_rms_mean": float(pre_rms_c.mean()),
            "pre_norm_rms_min": float(pre_rms_c.min()),
            "pre_norm_rms_max": float(pre_rms_c.max()),
            "gain_init_mean": float(gain_init.mean()),
            "gain_init_min": float(gain_init.min()),
            "gain_init_max": float(gain_init.max()),
            "out_rms_calib_init": out_rms0,
        }
        print(f"arm {arm} norm-fix: {norm_info}", flush=True)
    params = sum(param.numel() for param in model.parameters())
    enc_params = sum(
        param.numel()
        for name, param in model.named_parameters()
        if name.startswith("vision_encoder.")
    )
    enc_lr = args.lr if args.encoder_lr is None else args.encoder_lr
    print(
        f"arm {arm}: params={params:,} encoder={enc_params:,} blank={blank} "
        f"d_model={model.config.d_model} layers={model.config.layers} "
        f"lr={args.lr:g} encoder_lr={enc_lr:g} grad_checkpoint={args.grad_checkpoint} "
        f"curriculum={args.curriculum} init={init_info}"
    )
    enc_group = [p for n, p in model.named_parameters() if n.startswith("vision_encoder.")]
    back_group = [p for n, p in model.named_parameters() if not n.startswith("vision_encoder.")]
    opt = torch.optim.AdamW(
        [{"params": back_group, "lr": args.lr}, {"params": enc_group, "lr": enc_lr}],
        weight_decay=0.01,
    )
    rng = np.random.default_rng(args.seed)
    # Curriculum pools by target char length (data min is 8 chars by construction):
    # first third of the first half of steps draws <=15 chars, next third <=30, then all.
    pools = [
        [i for i, text in enumerate(data.texts) if len(text) <= 15],
        [i for i, text in enumerate(data.texts) if len(text) <= 30],
        list(range(len(data))),
    ]
    pool_order = [rng.permutation(pool) if pool else np.empty(0, dtype=int) for pool in pools]
    pool_cursor = [0, 0, 0]
    order = rng.permutation(len(data))
    cursor = 0
    curve: list[dict] = []
    loss_tail: deque[float] = deque(maxlen=50)
    started = time.time()
    save_at = {int(s) for s in str(args.save_at).split(",") if s.strip()} if args.save_at else set()
    probe = list(range(128))
    stopped_diagnostic = False
    diag2000: dict | None = None
    span_acc = [0, 0, 0, 0]  # char correct, char nonblank n, hl correct, hl n (since last eval)
    for step in range(1, args.steps + 1):
        if args.tower_v2 or (args.curriculum and step * 2 <= args.steps):
            # tower-v2: spec 4.6 thirds over the full run; legacy curriculum: thirds of first half
            pool_idx = (
                min(2, (step - 1) * 3 // max(1, args.steps))
                if args.tower_v2
                else min(2, (step - 1) * 3 // max(1, args.steps // 2))
            )
            pool = pools[pool_idx]
            if pool_cursor[pool_idx] + args.batch > len(pool):
                pool_order[pool_idx] = rng.permutation(pool)
                pool_cursor[pool_idx] = 0
            indices = [int(i) for i in pool_order[pool_idx][pool_cursor[pool_idx] : pool_cursor[pool_idx] + args.batch]]
            pool_cursor[pool_idx] += args.batch
        else:
            if cursor + args.batch > len(order):
                order = rng.permutation(len(data))
                cursor = 0
            indices = [int(i) for i in order[cursor : cursor + args.batch]]
            cursor += args.batch
        x, y, mask, images = data.batch(indices, blank, torch.device(args.device))
        if args.tower_v2 and not blank:
            # input-char corruption (targets intact, spec 4.6): corrupt answer-token
            # INPUT positions only (assistant/marker/span untouched), 15% phases 1-2, 10% phase 3
            rate = 0.15 if step <= (2 * args.steps) // 3 else 0.10
            ans0 = len(data.user) + 1 + data.n_patch + len(data.assistant)
            for row_i, idx in enumerate(indices):
                ids_len = ans0 + len(data.answers[idx]) + len(data.end)
                seg = x[row_i, ans0 : ids_len - 1]
                corrupt = torch.rand(seg.shape, device=seg.device) < rate
                if bool(corrupt.any()):
                    seg[corrupt] = torch.randint(0, 32768, (int(corrupt.sum()),), device=seg.device)
        loss = model.loss(x, y, mask=mask, images=images)
        if args.tower_v2 and not blank and isinstance(model.vision_encoder, TowerV2):
            toks = model.vision_encoder.last
            if toks is None or toks.shape[0] != len(indices):
                raise SystemExit(f"tower-v2 span-aux: encoder cache batch mismatch {None if toks is None else toks.shape} vs {len(indices)}")
            char_logits = model.vision_encoder.char_head(toks)
            hl_logits = model.vision_encoder.hl_head(toks)
            all_char, all_hl = data.span_labels()
            tgt_char = torch.from_numpy(np.ascontiguousarray(all_char[indices])).to(toks.device)
            tgt_hl = torch.from_numpy(np.ascontiguousarray(all_hl[indices])).to(toks.device)
            char_w = 1.0 if step <= 1000 else 0.3
            loss = loss + char_w * F.cross_entropy(char_logits.reshape(-1, 96), tgt_char.reshape(-1)) + 0.5 * F.cross_entropy(hl_logits.reshape(-1, 2), tgt_hl.reshape(-1))
            with torch.no_grad():
                pred_c = char_logits.argmax(dim=-1)
                nonblank = tgt_char > 0
                span_acc[0] += int((pred_c[nonblank] == tgt_char[nonblank]).sum())
                span_acc[1] += int(nonblank.sum())
                span_acc[2] += int((hl_logits.argmax(dim=-1) == tgt_hl).sum())
                span_acc[3] += int(tgt_hl.numel())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        loss_tail.append(float(loss.detach()))
        if step == 1 and graft_mod is not None and graft_mod.calls == 0:
            raise SystemExit("armc graft never fired in step 1: block patch missed the _hidden call path")
        if step % 20 == 0 or step == 1:
            tokens = int(mask.sum())
            print(f"  {arm} step {step} loss {float(loss):.4f} supervised {tokens}", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            score = greedy_exact(model, val, probe, blank)
            enc_grad_now = float(
                sum(
                    param.grad.abs().sum()
                    for name, param in model.named_parameters()
                    if name.startswith("vision_encoder.") and param.grad is not None
                )
            )
            table = getattr(model.embed, "a", None)
            marker_param = table if table is not None else model.embed.weight
            marker_grad = (
                float(marker_param.grad[MARKER].abs().sum())
                if marker_param.grad is not None
                else 0.0
            )
            tail = sum(loss_tail) / len(loss_tail) if loss_tail else float("nan")
            entry: dict = {
                "step": step,
                "exact128": score,
                "loss_tail50": tail,
                "encoder_grad_abs": enc_grad_now,
                "marker_grad_abs": marker_grad,
            }
            if span_acc[1] > 0:
                entry["span_char_acc_nonblank_since_eval"] = span_acc[0] / span_acc[1]
            if span_acc[3] > 0:
                entry["span_hl_acc_since_eval"] = span_acc[2] / span_acc[3]
            span_acc = [0, 0, 0, 0]
            if (args.norm_fix or args.tower_v2) and model.vision_encoder is not None:
                model.eval()
                with torch.no_grad():
                    out_now = model.vision_encoder(val.patches(list(range(16)), False).to(args.device))
                    entry["encoder_out_rms"] = float(out_now.pow(2).mean().sqrt())
                model.train()
            if (args.norm_fix or args.tower_v2) and not blank and step == 2000 and token_rms is not None:
                device = torch.device(args.device)
                real = tf_loss(model, val, probe, False, device)
                blank_loss = tf_loss(model, val, probe, True, device)
                shuffled_loss = tf_loss(model, val, probe, False, device, shuffle=True)
                out_rms_now = float(entry.get("encoder_out_rms", float("nan")))
                diag2000 = {
                    "val128_tf_real": real,
                    "val128_tf_blank": blank_loss,
                    "val128_tf_shuffled": shuffled_loss,
                    "delta_shuffled_minus_real": shuffled_loss - real,
                    "delta_blank_minus_real": blank_loss - real,
                    "gate_blank_delta_ge_1nat": bool(blank_loss - real >= 1.0),
                    "encoder_out_rms": out_rms_now,
                    "token_rms_init": token_rms,
                    "gate_i_delta_ge_1nat": bool(shuffled_loss - real >= 1.0),
                    "gate_ii_out_rms_within_2x": bool(0.5 * token_rms <= out_rms_now <= 2.0 * token_rms),
                }
                entry["diag2000"] = diag2000
                if args.tower_v2:  # spec 5 mechanism gate: BOTH TF deltas >= 1.0 nat
                    passed = diag2000["gate_i_delta_ge_1nat"] and diag2000["gate_blank_delta_ge_1nat"]
                else:
                    passed = diag2000["gate_i_delta_ge_1nat"] and diag2000["gate_ii_out_rms_within_2x"]
                print(f"  {arm} step 2000 DIAGNOSTIC {diag2000} gates_pass={passed}", flush=True)
                if not passed:
                    stopped_diagnostic = True
            curve.append(entry)
            print(
                f"  {arm} step {step} exact@128 {score:.3f} loss_tail50 {tail:.4f} "
                f"enc_grad {enc_grad_now:.3f} marker_grad {marker_grad:.5f} ({time.time() - started:.0f}s)",
                flush=True,
            )
            if args.save_dir and (step in save_at or step == args.steps):
                saved = _save_arm(model, args, arm, step)
                print(f"  {arm} step {step} saved {saved}", flush=True)
                model.train()
            if stopped_diagnostic:
                print(f"  {arm} STOPPED-DIAGNOSTIC at step {step}; norm not binding, not continuing", flush=True)
                break
    final_rows = (
        greedy_rows(model, val, list(range(len(val))), blank)
        if not args.no_final_eval and not stopped_diagnostic
        else []
    )
    final = sum(final_rows) / len(final_rows) if final_rows else None
    by_len: dict[str, dict] = {}
    if final_rows:
        for label, lo, hi in (("<=25", 0, 25), ("26-40", 26, 40), (">40", 41, 10**9)):
            sel = [ok for ok, text in zip(final_rows, val.texts, strict=True) if lo <= len(text) <= hi]
            by_len[label] = {"n": len(sel), "exact": (sum(sel) / len(sel) if sel else None)}
        print(f"  {arm} final exact by target length: {by_len}", flush=True)
    enc_grad = float(
        sum(
            param.grad.abs().sum()
            for name, param in model.named_parameters()
            if name.startswith("vision_encoder.") and param.grad is not None
        )
    )
    result = {
        "arm": arm,
        "blank": blank,
        "params": params,
        "encoder_params": enc_params,
        "d_model": model.config.d_model,
        "layers": model.config.layers,
        "init_from": str(args.init_from) if args.init_from else None,
        "init_info": init_info,
        "lr": args.lr,
        "encoder_lr": enc_lr,
        "grad_checkpoint": args.grad_checkpoint,
        "curriculum": args.curriculum,
        "norm_fix": args.norm_fix,
        "tower_v2": args.tower_v2,
        "tower_v2_armc": args.tower_v2_armc,
        "tower_info": tower_info,
        "norm_info": norm_info,
        "diag2000": diag2000,
        "stopped_diagnostic": stopped_diagnostic,
        "curriculum_pool_sizes": [len(pool) for pool in pools],
        "steps": args.steps,
        "curve": curve,
        "exact_val": final,
        "exact_val_by_len": by_len,
        "encoder_grad_abs_sum_last_step": enc_grad,
        "wall_s": time.time() - started,
    }
    if args.tower_v2 and arm == "B":
        # spec 5 controls on the 128 probe (eval-only arms on the trained model)
        result["exact128_blank_control"] = greedy_exact(model, val, list(range(128)), True)
        shuf_data = Data.__new__(Data)
        shuf_data.__dict__ = dict(val.__dict__)
        shuf_data.images = np.roll(val.images, 1, axis=0)
        result["exact128_shuffled_control"] = greedy_exact(model, shuf_data, list(range(128)), False)
        print(f"  {arm} controls exact128 blank={result['exact128_blank_control']:.3f} shuffled={result['exact128_shuffled_control']:.3f}", flush=True)
    if arm == "B" and final_rows:
        shuffled = Data.__new__(Data)
        shuffled.__dict__ = dict(val.__dict__)
        permuted = np.roll(val.images, 1, axis=0)
        shuffled.images = permuted
        result["exact_val_shuffled"] = greedy_exact(model, shuffled, list(range(len(val))), False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data-ocr-smoke")
    parser.add_argument("--tokenizer", default="tokenizer32k_special.json")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--encoder-lr", type=float, default=None, help="vision_encoder group LR (default: --lr)")
    parser.add_argument("--init-from", default=None, help="text checkpoint to warm-start the backbone from")
    parser.add_argument("--grad-checkpoint", action="store_true", help="gradient-checkpoint blocks (d768 batch16 fits)")
    parser.add_argument("--curriculum", action="store_true", help="target-length pools for the first half of steps")
    parser.add_argument("--save-at", default="", help="comma steps at which to save --save-dir checkpoints")
    parser.add_argument("--save-dir", default="", help="save arm checkpoints here (also saves the final step)")
    parser.add_argument("--no-final-eval", action="store_true", help="skip full-val greedy at the end (probes)")
    parser.add_argument(
        "--norm-fix",
        action="store_true",
        help="encoder output RMSNorm+gain to init token RMS; stop at 2000 unless gates (i)+(ii) pass",
    )
    parser.add_argument(
        "--tower-v2",
        "--merge2x2",
        "--span-aux",
        "--format-rms",
        dest="tower_v2",
        action="store_true",
        help="RESEARCH50 arm B2: 2x2 merge to 256 tok/img + span-aux CE + 2D emb + RMS hygiene + format-row RMS init (needs --init-from)",
    )
    parser.add_argument(
        "--tower-v2-armc",
        dest="tower_v2_armc",
        action="store_true",
        help="RESEARCH50 arm C: tower-v2 + cross-attention graft in last two blocks (implies --tower-v2)",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", default="runs/vision-smoke/results.json")
    parser.add_argument("--arms", default="B,A")
    args = parser.parse_args()
    if args.tower_v2_armc:
        args.tower_v2 = True

    root = Path(__file__).resolve().parents[1]
    tokenizer = Tokenizer.from_json(root / args.tokenizer)
    n_patch = 256 if args.tower_v2 else 1024
    train = Data(root / args.data, "train", tokenizer, n_patch=n_patch)
    val = Data(root / args.data, "val", tokenizer, n_patch=n_patch)
    print(f"train={len(train)} val={len(val)} device={args.device} steps={args.steps} tower_v2={args.tower_v2} n_patch={n_patch}")

    init_payload = None
    if args.init_from:
        ckpt_path = Path(args.init_from)
        if not ckpt_path.is_absolute():
            ckpt_path = root / ckpt_path
        init_payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if not isinstance(init_payload, dict) or "model" not in init_payload or "config" not in init_payload:
            raise SystemExit("--init-from wants a checkpoint dict with 'model' and 'config' keys")
        print(f"init-from {ckpt_path}: step={init_payload.get('step')} tensors={len(init_payload['model'])}")

    results = []
    model_results = {}
    for arm in args.arms.split(","):
        result = train_arm(arm.strip(), args, train, val, init_payload)
        model_results[arm.strip()] = result
        results.append(result)
    payload = {"config": vars(args), "results": results}
    out = root / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1))
    print("\nSMOKE TABLE (exact-match on held-out val, file-disjoint)")
    for result in results:
        exact_str = f"{result['exact_val']:.3f}" if result["exact_val"] is not None else "skipped"
        line = f"  arm {result['arm']}: exact={exact_str} curve={result['curve']}"
        if "exact_val_shuffled" in result:
            line += f" shuffled={result['exact_val_shuffled']:.3f}"
        print(line)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

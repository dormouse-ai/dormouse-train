"""CPU-only measurements for research/NATIVE-AV.md (no GPU, no src edits).

Counts the existing VisionEncoder by instantiation plus the proposed audio /
video-tubelet encoders from NATIVE-AV.md (template dims: width 256, 2 mixer
layers, ff 1024, 4 heads), times PIL moving-shape frame rendering (system
python has PIL; venv python does not) and numpy tone generation, and prints
the token arithmetic. Run: .venv/bin/python tools/native_av_bench.py
(system python3 tools/native_av_bench.py for the PIL/numpy parts; torch parts
are skipped when torch is absent).
"""

from __future__ import annotations

import time

try:
    import torch
    from torch import nn
except ImportError:  # system python may lack torch; counts need the venv python
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


def mixer() -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        d_model=256, nhead=4, dim_feedforward=1024, batch_first=True, activation="gelu", dropout=0.0
    )
    return nn.TransformerEncoder(layer, num_layers=2)


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def param_counts() -> None:
    from dormouse_train.model.vision_encoder import VisionEncoder

    d = 768
    vision = VisionEncoder(d_model=d)
    print(f"vision existing (d={d})               {count_params(vision):>12,}")  # MEASURED by instantiation

    # Proposed audio encoder: in_proj over one (time10 x freq16) mel patch,
    # factorised time(200 per 20 s segment) + freq(5) embeddings, template mixer.
    # The 256-wide RMSNorm is counted as its 256 params (same convention as VisionEncoder).
    audio_parts = {
        "in_proj": nn.Linear(10 * 16, 256, bias=False),
        "time_emb": nn.Embedding(200, 256),
        "freq_emb": nn.Embedding(5, 256),
        "mixer": mixer(),
        "out_proj": nn.Linear(256, d, bias=False),
    }
    audio_total = sum(count_params(m) for m in audio_parts.values()) + 256
    audio_delta = sum(count_params(audio_parts[k]) for k in ("in_proj", "time_emb", "freq_emb"))
    print(f"audio separate (mel patch 10x16)     {audio_total:>12,}  (in+pos delta if mixer shared: {audio_delta:,})")

    # Proposed video encoder: in_proj over one tubelet patch (2 frames x 16x16 x 3),
    # 32x32 spatial row/col, template mixer.
    video_parts = {
        "in_proj": nn.Linear(2 * 3 * 16 * 16, 256, bias=False),
        "row_emb": nn.Embedding(32, 256),
        "col_emb": nn.Embedding(32, 256),
        "mixer": mixer(),
        "out_proj": nn.Linear(256, d, bias=False),
    }
    video_total = sum(count_params(m) for m in video_parts.values()) + 256
    print(f"video separate (tubelet 2x16x16x3)   {video_total:>12,}  (in_proj only if mixer+pos shared: "
          f"{count_params(video_parts['in_proj']):,})")


def token_arithmetic() -> None:
    audio_tok_s = 50  # 100 mel frames/s, patch time 10 -> 10 steps/s x 5 freq bands
    print(f"audio  @50 tok/s: 1 min {audio_tok_s*60:,}, 1 h {audio_tok_s*3600:,}, fills 4M at {4_000_000/audio_tok_s/3600:.1f} h")
    for fps in (1.0, 0.25):
        total = int(512 * fps * 3600)
        print(f"video  @{fps:g} fps x512 tok/frame eff: 1 h {total:,} ({total/4_000_000:.1%} of 4M), inline max {4_000_000/(512*fps)/3600:.2f} h")
    print(f"video+audio 1 h @1fps: {512*3600 + audio_tok_s*3600:,}; re-examine 8 s @8fps: {32*1024:,} tok")


def time_tones(n: int = 200) -> None:
    import numpy as np

    sr = 16000
    t = np.arange(sr // 2, dtype=np.float32) / sr  # 0.5 s per digit tone
    started = time.time()
    for i in range(n):  # DTMF-style two-tone digit (row+col freqs), harness for the audio smoke tier-0
        f1, f2 = 697 + 77 * (i % 4), 1209 + 163 * ((i // 4) % 4)
        tone = (np.sin(2 * np.pi * f1 * t) + np.sin(2 * np.pi * f2 * t)).astype(np.float32)
        _ = tone[:1600]  # touch the buffer so the work is not optimised away
    dt = time.time() - started
    print(f"tone gen (numpy, 0.5 s utterances): {n / dt:.1f} utt/s single-proc")


def time_frames(n: int = 1000) -> None:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        print("PIL absent in this python (venv); rerun under system python3 for the frame rate")
        return
    started = time.time()
    for i in range(n):  # one 512x512 moving-shape frame, greyscale like gen_ocr_smoke.py
        img = Image.new("L", (512, 512), 24)
        draw = ImageDraw.Draw(img)
        x = (i * 7) % 440
        draw.ellipse([x, 200, x + 72, 272], fill=220)
        _ = img.tobytes()  # materialise pixels (no PNG/npy write in this timing)
    dt = time.time() - started
    print(f"frame render (PIL 512x512 moving shape): {n / dt:.1f} frames/s single-proc")


if __name__ == "__main__":
    if torch is not None:
        param_counts()
    else:
        print("torch absent in this python; rerun under .venv/bin/python for param counts")
    token_arithmetic()
    time_tones()
    time_frames()

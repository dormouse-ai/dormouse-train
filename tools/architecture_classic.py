# ruff: noqa: E501, RUF001
"""Classic transformer-figure style diagram of the Dormouse 100M hybrid.

Same visual language as the canonical encoder/decoder figure: boxes, Add &
Norm residuals, an Nx block, a head on top. Ours is decoder-only, with
KDA/GQA attention, loop2, MoD routing and TSCT in the FFN sublayer.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK = "#1b1b1f"
MUTED = "#5f6368"
EMB = "#f6d9ee"
ATTN = "#f7d2e8"
KDA = "#cfe8f3"
FFN = "#fde8c8"
MOD = "#ffe9a8"
NORM = "#fff6c9"
HEAD = "#d9d4f7"
EDGE = "#3a3a42"
GROUP = "#eef7ee"


def box(ax, x, y, w, h, text, fill, *, fs=13, bold=True):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.10",
            facecolor=fill,
            edgecolor=EDGE,
            linewidth=2.2,
            zorder=3,
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight="bold" if bold else "normal",
        color=INK,
        zorder=4,
        linespacing=1.25,
    )


def arrow(ax, x1, y1, x2, y2, *, lw=2.2, color=INK, rad=0.0):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=18,
            linewidth=lw,
            color=color,
            zorder=2,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=1,
            shrinkB=1,
        )
    )


fig, ax = plt.subplots(figsize=(11, 16))
ax.set_xlim(0, 10)
ax.set_ylim(0, 23)
ax.axis("off")
fig.patch.set_facecolor("#fafafa")

ax.text(5.0, 22.4, "Dormouse 100M · hybrid loop transformer", ha="center", fontsize=17,
        fontweight="bold", color=INK)
ax.text(5.0, 22.0, "decoder-only · 14 KDA + 4 GQA · loop2 · MoD · TSCT",
        ha="center", fontsize=10.5, color=MUTED)

# ---- input ---------------------------------------------------------------
box(ax, 3.6, 0.35, 2.8, 0.62, "Tokens\n[B, 8192]", EMB, fs=12)
box(ax, 3.6, 1.25, 2.8, 0.62, "BPE tokenizer · 32k", EMB, fs=12)
box(ax, 3.6, 2.15, 2.8, 0.70, "Embedding\n32k × 640", EMB, fs=12)
arrow(ax, 5.0, 0.97, 5.0, 1.25)
arrow(ax, 5.0, 1.87, 5.0, 2.15)

# ---- Nx block ------------------------------------------------------------
ax.add_patch(
    FancyBboxPatch(
        (1.55, 3.25),
        6.9,
        14.55,
        boxstyle="round,pad=0.03,rounding_size=0.18",
        facecolor=GROUP,
        edgecolor=EDGE,
        linewidth=2.2,
        zorder=1,
    )
)
ax.text(1.35, 12.0, "Nx = 18", ha="center", va="center", rotation=90, fontsize=15,
        fontweight="bold", color=INK)

# attention sublayer
box(ax, 3.0, 4.05, 4.0, 0.65, "RMSNorm", NORM, fs=12)
box(ax, 3.0, 4.95, 4.0, 1.05, "KDA  (layers 1–3, 5–8, 10–12, 14–17)\nGQA  (layers 4, 9, 13, 18)",
    ATTN, fs=10.5)
box(ax, 3.0, 6.25, 4.0, 0.62, "Add", NORM, fs=12)

# ffn sublayer
box(ax, 3.0, 7.35, 4.0, 0.65, "RMSNorm", NORM, fs=12)
box(ax, 3.0, 8.25, 4.0, 0.85, "MoD router · top-k tokens", MOD, fs=11)
box(ax, 3.0, 9.35, 4.0, 1.05, "SwiGLU FFN\nTSCT: ternary + low-rank r256", FFN, fs=11)
box(ax, 3.0, 10.65, 4.0, 0.62, "Add", NORM, fs=12)

# vertical flow inside the block
arrow(ax, 5.0, 2.85, 5.0, 4.05)
arrow(ax, 5.0, 4.70, 5.0, 4.95)
arrow(ax, 5.0, 6.00, 5.0, 6.25)
arrow(ax, 5.0, 6.87, 5.0, 7.35)
arrow(ax, 5.0, 8.00, 5.0, 8.25)
arrow(ax, 5.0, 9.10, 5.0, 9.35)
arrow(ax, 5.0, 10.40, 5.0, 10.65)

# residual skips
arrow(ax, 2.55, 4.37, 2.55, 6.56, rad=0.0, lw=1.8)
arrow(ax, 2.55, 6.56, 3.0, 6.56, lw=1.8)
arrow(ax, 2.55, 7.67, 2.55, 10.96, lw=1.8)
arrow(ax, 2.55, 10.96, 3.0, 10.96, lw=1.8)

# loop bracket over the repeating window
ax.add_patch(
    FancyBboxPatch(
        (2.75, 4.0),
        4.55,
        7.35,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        facecolor="none",
        edgecolor="#8b5cf6",
        linewidth=2.4,
        linestyle=(0, (5, 2)),
        zorder=5,
    )
)
ax.text(7.5, 7.7, "loop2\nlayers 4–13\nadaptive exit 1–8", ha="left", va="center",
        fontsize=10.5, color="#6d28d9", fontweight="bold", linespacing=1.4)

# loop feedback arrow
arrow(ax, 7.15, 10.95, 7.15, 4.4, rad=-0.32, lw=1.8, color="#8b5cf6")

# ---- head ---------------------------------------------------------------
box(ax, 3.0, 11.95, 4.0, 0.62, "RMSNorm", NORM, fs=12)
box(ax, 3.0, 12.85, 4.0, 0.95, "Tied head\n640 × 32k", HEAD, fs=12)
box(ax, 3.0, 14.05, 4.0, 0.62, "Softmax", HEAD, fs=12)
ax.text(5.0, 15.1, "Output probabilities", ha="center", fontsize=13, fontweight="bold", color=INK)

arrow(ax, 5.0, 11.27, 5.0, 11.95)
arrow(ax, 5.0, 12.57, 5.0, 12.85)
arrow(ax, 5.0, 13.80, 5.0, 14.05)
arrow(ax, 5.0, 14.67, 5.0, 15.0)

# ---- notes --------------------------------------------------------------
notes = [
    ("Training", "2B tokens · 8k context · AdamW · WSD\nCUDA graph 1.17x · fused pointwise +5.9%"),
    ("Attention", "KDA: chunked linear, O(1) state, FLA 24.9k tok/s\nGQA: 10 q / 2 kv heads, KV 4 KB/token"),
    ("Adaptive", "MoD: top-k blocks per token, +30% tok/s\nMoR: routed recursions, 21.0k tok/s"),
]
for i, (title, body) in enumerate(notes):
    ax.text(0.15, 20.7 - i * 0.62, title, fontsize=11, fontweight="bold", color=INK)
    ax.text(1.30, 20.7 - i * 0.62, body, fontsize=9.5, color=MUTED, va="baseline")

ax.text(0.15, 18.5, "Loop", fontsize=11, fontweight="bold", color=INK)
ax.text(1.30, 18.5, "repeat layers 4–13 twice, gate β per pass", fontsize=9.5, color=MUTED)

fig.savefig("docs/architecture_classic.png", dpi=200, bbox_inches="tight", facecolor="#fafafa")
fig.savefig("docs/architecture_classic.svg", bbox_inches="tight", facecolor="#fafafa")
print("wrote docs/architecture_classic.png and .svg")

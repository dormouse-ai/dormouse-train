# ruff: noqa: E501, RUF001
"""One-page poster of the Dormouse 100M hybrid.

Everything about the model on one PNG: the data stack, the 18-layer pattern,
the loop, the block internals, the training recipe, the technology panel and
the measured numbers. Rendered to ``docs/model_poster.png`` / ``.svg``.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK, MUTED, PANEL = "#141b24", "#6a7381", "#f7f9fc"
KDA, GQA, MOD, FFN, LOOP, HEAD, DATA = (
    "#0f8b8d",
    "#e3645a",
    "#e0a526",
    "#3d6ea8",
    "#8b5cf6",
    "#c0392b",
    "#55607a",
)
DARK = "#2f3b4c"


def rbox(ax, x, y, w, h, text, color, *, fs=12, tc="white", alpha=1.0, z=3):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.004,rounding_size=0.03",
            facecolor=color,
            edgecolor="none",
            alpha=alpha,
            zorder=z,
        )
    )
    if text:
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            color=tc,
            fontsize=fs,
            fontweight="bold",
            zorder=z + 1,
        )


def link(ax, p, q, *, lw=1.6, color=MUTED, rad=0.0):
    ax.add_patch(
        FancyArrowPatch(
            p,
            q,
            arrowstyle="-|>",
            mutation_scale=14,
            linewidth=lw,
            color=color,
            zorder=2,
            shrinkA=2,
            shrinkB=2,
            connectionstyle=f"arc3,rad={rad}",
        )
    )


def stack(ax):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.text(0.0, 9.6, "1  Data and stack", fontsize=17, fontweight="bold", color=INK)

    chips = [
        ("SYNTH 60%", KDA),
        ("web 20%", FFN),
        ("rus 10%", MOD),
        ("code 7%", LOOP),
        ("math 3%", GQA),
    ]
    for i, (name, color) in enumerate(chips):
        rbox(ax, i * 2.0, 8.55, 1.85, 0.55, name, color, fs=10)

    rbox(ax, 1.5, 7.55, 7.0, 0.6, "BPE tokenizer · 32k vocabulary", DARK, fs=12)
    rbox(ax, 1.5, 6.65, 7.0, 0.6, "embedding 32k × 640", DARK, fs=12)

    for i in range(18):
        kind = "gqa" if i in (4, 9, 13, 17) else "kda"
        color = GQA if kind == "gqa" else KDA
        rbox(ax, 0.55 + i * 0.52, 5.65, 0.46, 0.5, str(i + 1), color, fs=8.5)

    ax.add_patch(
        FancyBboxPatch(
            (0.5 + 3 * 0.52, 5.5),
            11 * 0.52 + 0.06,
            0.8,
            boxstyle="round,pad=0.004,rounding_size=0.04",
            facecolor="none",
            edgecolor=LOOP,
            linewidth=2.2,
            linestyle=(0, (4, 2)),
            zorder=1,
        )
    )
    ax.text(
        0.55 + 8.5 * 0.52,
        5.32,
        "loop2 · layers 4–13 · adaptive exit 1–8",
        ha="center",
        va="top",
        fontsize=10,
        color=LOOP,
        fontweight="bold",
    )

    rbox(ax, 1.5, 4.35, 7.0, 0.55, "tied head 640 × 32k · chunked cross-entropy", DARK, fs=11.5)
    rbox(ax, 1.5, 3.5, 7.0, 0.55, "loss → 2B tokens · WSD schedule", HEAD, fs=11.5)

    link(ax, (5.0, 8.55), (5.0, 8.15))
    link(ax, (5.0, 7.55), (5.0, 7.25))
    link(ax, (5.0, 6.65), (5.0, 6.15))
    link(ax, (5.0, 5.65), (5.0, 4.9))
    link(ax, (5.0, 4.35), (5.0, 4.05))

    ax.text(9.95, 5.9, "14 KDA + 4 GQA\n18 layers × 640\nd_ffn 2560\n10 q / 2 kv heads",
            ha="right", va="center", fontsize=9.5, color=MUTED, linespacing=1.55)


def block(ax):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.text(0.0, 9.6, "2  Inside a block", fontsize=17, fontweight="bold", color=INK)

    y = 6.6
    boxes = [
        (0.0, 0.40, "h", DARK, 12),
        (0.90, 1.00, "RMSNorm", DARK, 9),
        (2.40, 1.40, "KDA / GQA", KDA, 10),
        (4.30, 0.40, "+", DARK, 15),
        (5.20, 1.00, "RMSNorm", DARK, 9),
        (6.70, 1.20, "SwiGLU", FFN, 10),
        (8.40, 0.40, "+", DARK, 15),
        (9.30, 0.40, "h'", DARK, 12),
    ]
    for x, w, text, color, fs in boxes:
        rbox(ax, x, y, w, 0.55, text, color, fs=fs)
    for i in range(len(boxes) - 1):
        link(ax, (boxes[i][0] + boxes[i][1], y + 0.275), (boxes[i + 1][0], y + 0.275))

    link(ax, (0.20, y), (4.30, y), rad=-0.32, lw=1.4)
    ax.text(1.7, y - 0.95, "residual", fontsize=9, color=MUTED, ha="center")
    link(ax, (4.50, y), (8.40, y), rad=-0.32, lw=1.4)

    rbox(ax, 2.40, y - 1.75, 1.40, 0.5, "MoD router · top-k", MOD, fs=9)
    link(ax, (3.10, y - 1.25), (3.10, y - 0.02), lw=1.3)
    ax.text(3.95, y - 1.50, "skipped tokens keep residual", fontsize=9, color=MUTED, va="center")

    rbox(ax, 6.70, y - 1.75, 1.20, 0.5, "TSCT r256", FFN, fs=9, alpha=0.85)
    link(ax, (7.30, y - 1.25), (7.30, y - 0.02), lw=1.3)

    ax.text(0.0, 2.55, "loop gate: h ← h + β · (f(h) − h)\nβ learned per extra pass, clamped [0.05, 1]",
            fontsize=9.5, color=MUTED, linespacing=1.5)
    ax.text(0.0, 1.35, "Ternary weights in forward, fp32 shadow + STE in backward.\n"
                       "TSCT = ternary + low-rank FFN, 0.5–1 bit per weight.",
            fontsize=9.5, color=MUTED, linespacing=1.5)




def recipe(ax):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.text(0.0, 9.6, "3  Training recipe", fontsize=17, fontweight="bold", color=INK)

    rows = [
        ("optimizer", "AdamW · Muon refused (+0.016 BPB)", DATA),
        ("precision", "bf16 · FP8 rejected (quality-neutral, +1.5%)", DATA),
        ("schedule", "WSD · warmup 1% · 2B tokens", DATA),
        ("graph", "CUDA graph 1.17x · fused pointwise +5.9%", FFN),
        ("hardware", "1× RTX 5070 Ti 16 GB · 46 GB RAM", DATA),
        ("throughput", "18.8k eager · 21.9k graph · 38.9k MoD", HEAD),
    ]
    for i, (name, value, color) in enumerate(rows):
        yy = 8.3 - i * 1.15
        rbox(ax, 0.0, yy, 1.75, 0.62, name, color, fs=10)
        ax.text(2.0, yy + 0.31, value, fontsize=9.8, color=INK, va="center")


def tech(ax):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 20)
    ax.axis("off")
    ax.text(0.0, 19.2, "4  Technologies", fontsize=17, fontweight="bold", color=INK)

    cards = [
        ("KDA", "chunked linear attention\nO(1) state · long context\nFLA 24.9k tok/s", KDA),
        ("GQA", "4 full-attention layers\n10 q / 2 kv heads\nKV 4 KB per token", GQA),
        ("CSA / HCA", "sparse long-context branch\n2 + 2 layers in product form", GQA),
        ("loop2", "repeat layers 4–13\ngate β per pass\nadaptive exit 1–8", LOOP),
        ("MoD", "top-k blocks per token\nskipped keep residual\n38.9k tok/s · +30%", MOD),
        ("MoR", "routed recursions\nper-token depth\n21.0k tok/s", MOD),
        ("TSCT", "ternary + low-rank FFN\n0.5–1 bit per weight\n8–13 MB file target", FFN),
        ("Muon", "Newton–Schulz polar\nspectral bound fixed\nstill +0.016 BPB → off", DATA),
        ("context", "8k now → 32k → 128k\n256k on 32 GB", HEAD),
        ("eval", "heldout BPB + 7 probes\nMMLU · GSM8K · ARC\nvs SmolLM2 · Monad · Qwen3", HEAD),
        ("hallucination", "SFT refusal + grounding\nretrieval-SFT, verifier\nfactuality-DPO → RLVR", HEAD),
        ("multimodal", "frozen SigLIP 2 ViT-B/16\n576 tokens per 384px image\nDINOv3 second stream", FFN),
    ]
    for i, (title, body, color) in enumerate(cards):
        col, row = i % 2, i // 2
        x, yy = col * 5.05, 16.9 - row * 2.62
        rbox(ax, x, yy, 4.85, 0.55, title, color, fs=10.5)
        ax.text(x + 0.12, yy - 0.15, body, fontsize=8.6, color=MUTED, va="top", linespacing=1.5)


fig = plt.figure(figsize=(24, 17), facecolor="white")
gs = fig.add_gridspec(
    3,
    3,
    width_ratios=[1.0, 1.0, 1.02],
    height_ratios=[1.0, 0.92, 0.72],
    left=0.025,
    right=0.975,
    top=0.90,
    bottom=0.025,
    hspace=0.30,
    wspace=0.10,
)
stack(fig.add_subplot(gs[0:2, 0]))
block(fig.add_subplot(gs[0:2, 1]))
tech(fig.add_subplot(gs[:, 2]))
recipe(fig.add_subplot(gs[2, 0:2]))

fig.text(0.025, 0.965, "Dormouse 100M · hybrid loop transformer", fontsize=28, fontweight="bold", color=INK)
fig.text(0.025, 0.935, "127M parameters · 18 layers × 640 · 14 KDA + 4 GQA · loop2 · 2B tokens · 8k context",
         fontsize=13, color=MUTED)

for suffix in ("png", "svg"):
    fig.savefig(
        f"docs/model_poster.{suffix}",
        dpi=200 if suffix == "png" else None,
        bbox_inches="tight",
        facecolor="white",
    )
print("wrote docs/model_poster.png and docs/model_poster.svg")

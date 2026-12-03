# ruff: noqa: E501, RUF001
"""The Dormouse 100M hybrid: overall stack, block detail, technology panel.

Rendered to ``docs/architecture.png`` and ``docs/architecture.svg``.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK, MUTED, PANEL = "#15202b", "#68727f", "#f6f8fb"
KDA, GQA, MOD, FFN, LOOP, HEAD, DATA = (
    "#0f8b8d",
    "#e3645a",
    "#e0a526",
    "#3d6ea8",
    "#8b5cf6",
    "#c0392b",
    "#55607a",
)
CHIP = ["#0f8b8d", "#3d6ea8", "#e0a526", "#8b5cf6", "#e3645a"]


def rbox(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    color: str,
    *,
    fs: float = 10,
    tc: str = "white",
    z: int = 3,
    alpha: float = 1.0,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.003,rounding_size=0.02",
            facecolor=color,
            edgecolor="none",
            alpha=alpha,
            zorder=z,
        )
    )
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


def link(ax: plt.Axes, p: tuple[float, float], q: tuple[float, float], *, lw: float = 1.5) -> None:
    ax.add_patch(
        FancyArrowPatch(
            p,
            q,
            arrowstyle="-|>",
            mutation_scale=13,
            linewidth=lw,
            color=MUTED,
            zorder=2,
            shrinkA=2,
            shrinkB=2,
        )
    )


def overall(ax: plt.Axes) -> None:
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.4)
    ax.axis("off")
    ax.text(0.1, 6.05, "A. The stack", fontsize=15, fontweight="bold", color=INK)

    chips = [("SYNTH 60%", CHIP[0]), ("web 20%", CHIP[1]), ("rus 10%", CHIP[2]),
             ("code 7%", CHIP[3]), ("math 3%", CHIP[4])]
    for i, (label, color) in enumerate(chips):
        rbox(ax, 0.1 + i * 1.97, 5.15, 1.82, 0.55, label, color, fs=9)

    rbox(ax, 2.6, 4.05, 4.8, 0.62, "BPE tokenizer · 32k vocab", "#2f4858", fs=11)
    rbox(ax, 2.6, 3.05, 4.8, 0.62, "embedding 32k × 640", "#2f4858", fs=11)

    layers = 18
    left, width, gap = 0.35, 0.455, 0.075
    for i in range(layers):
        kind = "GQA" if i in (4, 9, 13, 17) else "KDA"
        color = GQA if kind == "GQA" else KDA
        rbox(ax, left + i * (width + gap), 2.1, width, 0.5, f"L{i + 1}", color, fs=7.5)

    ax.add_patch(
        FancyBboxPatch(
            (left + 3 * (width + gap) - 0.03, 1.95),
            10 * (width + gap) + 0.06,
            0.82,
            boxstyle="round,pad=0.003,rounding_size=0.03",
            facecolor="none",
            edgecolor=LOOP,
            linewidth=2.2,
            linestyle=(0, (4, 2)),
            zorder=1,
        )
    )
    ax.text(
        left + 8 * (width + gap),
        1.72,
        "loop2 · repeat layers 4–13 · adaptive exit",
        ha="center",
        va="top",
        fontsize=9,
        color=LOOP,
        fontweight="bold",
    )

    rbox(ax, 2.6, 0.85, 4.8, 0.55, "tied head 640 × 32k · chunked CE", "#2f4858", fs=10.5)
    rbox(ax, 2.6, 0.05, 4.8, 0.5, "loss → 2B tokens · WSD schedule", HEAD, fs=10.5)

    link(ax, (5.0, 5.15), (5.0, 4.67))
    link(ax, (5.0, 4.05), (5.0, 3.67))
    link(ax, (5.0, 3.05), (5.0, 2.82))
    link(ax, (5.0, 2.1), (5.0, 1.4))
    link(ax, (5.0, 0.85), (5.0, 0.55))

    ax.text(9.9, 2.85, "14 KDA + 4 GQA\n18 × 640\nd_ffn 2560",
            ha="right", va="center", fontsize=9, color=MUTED, linespacing=1.5)


def block(ax: plt.Axes) -> None:
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.text(0.1, 5.85, "B. Inside a block", fontsize=15, fontweight="bold", color=INK)

    y = 3.7
    rbox(ax, 0.1, y, 0.7, 0.6, "h", "#2f4858", fs=11)
    rbox(ax, 1.05, y, 1.0, 0.6, "RMSNorm", "#2f4858", fs=9)
    rbox(ax, 2.3, y, 2.0, 0.6, "KDA / GQA", KDA, fs=10)
    rbox(ax, 4.55, y, 0.55, 0.6, "+", "#2f4858", fs=13)
    rbox(ax, 5.35, y, 1.0, 0.6, "RMSNorm", "#2f4858", fs=9)
    rbox(ax, 6.6, y, 1.4, 0.6, "SwiGLU", FFN, fs=9)
    rbox(ax, 8.25, y, 0.55, 0.6, "+", "#2f4858", fs=13)
    rbox(ax, 9.05, y, 0.7, 0.6, "h'", "#2f4858", fs=11)

    for a, b in [(0.8, 1.05), (2.05, 2.3), (4.3, 4.55), (5.1, 5.35), (6.35, 6.6), (8.0, 8.25), (8.8, 9.05)]:
        link(ax, (a, y + 0.3), (b, y + 0.3))

    ax.annotate(
        "",
        xy=(4.55, y + 0.05),
        xytext=(0.45, y - 0.55),
        arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 1.5,
                    "connectionstyle": "arc3,rad=-0.25"},
    )
    ax.text(2.5, y - 0.95, "residual", fontsize=9, color=MUTED, ha="center")
    ax.annotate(
        "",
        xy=(8.25, y + 0.05),
        xytext=(4.8, y - 0.55),
        arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 1.5,
                    "connectionstyle": "arc3,rad=-0.25"},
    )

    rbox(ax, 2.3, y - 1.55, 2.0, 0.55, "MoD router · top-k", MOD, fs=9)
    ax.text(4.45, y - 1.27, "skipped tokens keep residual", fontsize=8.5, color=MUTED, va="center")
    link(ax, (3.3, y - 1.0), (3.3, y - 0.05), lw=1.2)

    rbox(ax, 6.6, y - 1.55, 1.4, 0.55, "TSCT r256", FFN, fs=9, alpha=0.8)
    ax.annotate(
        "",
        xy=(7.3, y - 1.55),
        xytext=(7.3, y - 0.05),
        arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 1.2},
    )
    ax.text(0.1, 0.6, "loop gate: h ← h + β·(f(h) − h), β learned per pass, clamped [0.05, 1]",
            fontsize=9, color=MUTED)



def tech(ax: plt.Axes) -> None:
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    ax.axis("off")
    ax.text(0.05, 11.6, "C. Technologies and measured numbers", fontsize=15, fontweight="bold", color=INK)

    cards = [
        ("KDA · 14 layers", "chunked linear attention\nO(1) state, long context\nFLA: 24.9k tok/s", KDA),
        ("GQA · 4 layers", "10 query / 2 KV heads\nfull attention, 8k window\nKV 4 KB per token", GQA),
        ("CSA / HCA", "sparse full attention\nlong-context branch\n(2 + 2 in the product form)", GQA),
        ("loop2 + adaptive", "repeat layers 4–13\ngate β per pass, exit 1–8\n23.2k tok/s", LOOP),
        ("MoD", "top-k blocks per token\nskipped tokens keep residual\n38.9k tok/s (+30%)", MOD),
        ("MoR", "routed recursions\nper-token depth\n21.0k tok/s", MOD),
        ("TSCT", "ternary weights + low-rank FFN\n0.5–1 bit per weight\n1-byte file target", FFN),
        ("data", "SYNTH 60 / web 20 / rus 10\ncode 7 / math 3\n2B tokens, WSD", DATA),
        ("optimizer", "AdamW default (Muon +0.016 BPB,\nrefused); 8-bit moments\nfor 1B", DATA),
        ("step time", "eager 18.8k · graph 21.9k\n+ fused pointwise +5.9%\nall modes 1 BPB parity", HEAD),
        ("context", "8k training now\nextension to 128k\n256k on 32 GB", HEAD),
        ("eval", "BPB + 7 chat probes\nMMLU / GSM8K / ARC\nSmolLM2 · Monad · Qwen3", HEAD),
    ]
    for i, (title, body, color) in enumerate(cards):
        col, row = i % 3, i // 3
        x, y = 0.05 + col * 3.3, 8.6 - row * 2.85
        rbox(ax, x, y, 3.1, 0.5, title, color, fs=10)
        ax.text(x + 0.12, y - 0.15, body, fontsize=8.2, color=MUTED, va="top", linespacing=1.45)


fig = plt.figure(figsize=(21, 13), facecolor="white")
gs = fig.add_gridspec(
    2, 2, width_ratios=[1.0, 1.05], height_ratios=[1.0, 1.0],
    left=0.02, right=0.98, top=0.92, bottom=0.03, hspace=0.18, wspace=0.06,
)
overall(fig.add_subplot(gs[0, 0]))
block(fig.add_subplot(gs[1, 0]))
tech(fig.add_subplot(gs[:, 1]))

fig.text(0.02, 0.965, "Dormouse 100M · hybrid loop transformer", fontsize=22, fontweight="bold", color=INK)
fig.text(0.02, 0.94, "127M parameters · 18 layers × 640 · 2B tokens · 8k context",
         fontsize=11, color=MUTED)

for suffix in ("png", "svg"):
    fig.savefig(f"docs/architecture.{suffix}", dpi=200 if suffix == "png" else None,
                bbox_inches="tight", facecolor="white")
print("wrote docs/architecture.png and docs/architecture.svg")

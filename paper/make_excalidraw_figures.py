"""Excalidraw-style figures: hand-drawn strokes, pastel fills, Caveat lettering.

The style is deliberate: these are concept diagrams, so the caption says what is
measured and what is illustrative. Numbers that appear in them come from the same
runs and tables as the rest of the paper.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

_FONT = Path.home() / ".local" / "share" / "fonts" / "Caveat.ttf"
if _FONT.exists():
    font_manager.fontManager.addfont(str(_FONT))

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)

INK = "#1e1e1e"
BLUE = "#a5d8ff"
YELLOW = "#ffec99"
GREEN = "#b2f2bb"
RED = "#ffc9c9"
PURPLE = "#e9d8fd"
GREY = "#f1f3f5"

plt.rcParams.update(
    {
        "font.family": "Caveat",
        "font.size": 13,
        "axes.linewidth": 0,
        "path.sketch": (1.0, 120.0, 2.0),
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
        "savefig.facecolor": "white",
    }
)


def box(ax, x, y, w, h, text, fill=BLUE, size=13, weight="normal"):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        linewidth=1.4,
        edgecolor=INK,
        facecolor=fill,
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, weight=weight, zorder=3
    )
    return patch


def arrow(ax, start, end, color=INK, style="-|>", width=1.4, curve=0.0):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=13,
            linewidth=width,
            color=color,
            connectionstyle=f"arc3,rad={curve}",
            zorder=1,
        )
    )


def new_canvas(width, height):
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print(name)


def figure_architecture() -> None:
    fig, ax = new_canvas(7.4, 4.2)
    ax.text(0.01, 0.96, "(a) the stack: 18 blocks, 8k window", fontsize=15, color=INK)

    box(ax, 0.02, 0.70, 0.058, 0.11, "tok", fill=GREY, size=11)
    width, step = 0.028, 0.034
    for index in range(18):
        x = 0.10 + index * step
        fill = BLUE if index < 14 else YELLOW
        box(ax, x, 0.70, width, 0.11, str(index + 1), fill=fill, size=9)
    box(ax, 0.752, 0.70, 0.072, 0.11, "head", fill=GREY, size=11)
    arrow(ax, (0.079, 0.755), (0.098, 0.755))
    arrow(ax, (0.719, 0.755), (0.750, 0.755))

    ax.plot([0.10, 0.576], [0.666, 0.666], color=INK, linewidth=1.0)
    ax.text(0.338, 0.628, "14 x KDA: constant state, no KV growth", fontsize=12, ha="center")
    ax.plot([0.586, 0.720], [0.666, 0.666], color=INK, linewidth=1.0)
    ax.text(0.653, 0.628, "4 x GQA", fontsize=12, ha="center")

    arrow(ax, (0.60, 0.83), (0.30, 0.83), color="#0b7285", width=1.6, curve=0.28)
    ax.text(
        0.45,
        0.885,
        "second pass over the middle ten, gate beta",
        fontsize=12,
        color="#0b7285",
        ha="center",
    )

    ax.text(0.01, 0.55, "(b) one block: what may sit in each slot", fontsize=15)
    box(ax, 0.02, 0.31, 0.125, 0.13, "RMSNorm", fill=GREY, size=11)
    box(ax, 0.17, 0.31, 0.175, 0.13, "KDA / GQA\nParallax", fill=BLUE, size=10)
    box(ax, 0.37, 0.31, 0.05, 0.13, "+", fill="white", size=16)
    box(ax, 0.44, 0.31, 0.125, 0.13, "RMSNorm", fill=GREY, size=11)
    box(ax, 0.59, 0.31, 0.155, 0.13, "TSCT SwiGLU\nrank 256", fill=GREEN, size=10)
    box(ax, 0.765, 0.31, 0.05, 0.13, "+", fill="white", size=16)
    arrow(ax, (0.146, 0.375), (0.168, 0.375))
    arrow(ax, (0.346, 0.375), (0.368, 0.375))
    arrow(ax, (0.421, 0.375), (0.438, 0.375))
    arrow(ax, (0.566, 0.375), (0.588, 0.375))
    arrow(ax, (0.746, 0.375), (0.763, 0.375))
    arrow(ax, (0.816, 0.375), (0.86, 0.375))
    ax.text(0.87, 0.363, "y", fontsize=13)
    arrow(ax, (0.08, 0.45), (0.394, 0.45), color="#868e96", width=1.0, curve=0.25)
    ax.text(0.10, 0.492, "residual", fontsize=11, color="#868e96")

    box(ax, 0.585, 0.10, 0.175, 0.12, "MoD: top-50% tokens,\nevery 2nd block", fill=YELLOW, size=9)
    arrow(ax, (0.667, 0.225), (0.667, 0.305), color="#c92a2a", width=1.1)
    ax.text(0.02, 0.19, "sleep: carry the KDA state between chunks,", fontsize=11, color="#5f3dc4")
    ax.text(
        0.02, 0.14, "discard the hidden, keep the gradient through S", fontsize=11, color="#5f3dc4"
    )
    arrow(ax, (0.30, 0.196), (0.257, 0.305), color="#5f3dc4", width=1.1, curve=-0.2)
    save(fig, "sk_arch.png")


def figure_sleep() -> None:
    fig, ax = new_canvas(6.6, 3.4)
    ax.text(
        0.01, 0.93, "loop2: re-read the window, state starts at zero", fontsize=15, weight="bold"
    )
    for index, label in enumerate(["chunk 1", "chunk 2", "chunk 3"]):
        x = 0.06 + index * 0.30
        box(ax, x, 0.62, 0.24, 0.16, f"{label}\nS₀ = 0", fill=PURPLE, size=11)
        if index < 2:
            arrow(ax, (x + 0.245, 0.70), (x + 0.295, 0.70))
    ax.text(
        0.06, 0.52, "each chunk forgets what the previous one saw", fontsize=11, color="#a61e4d"
    )

    ax.text(0.01, 0.40, "sleep: carry S, discard h", fontsize=15, weight="bold")
    for index, label in enumerate(["chunk 1", "chunk 2", "chunk 3"]):
        x = 0.06 + index * 0.30
        box(ax, x, 0.10, 0.24, 0.16, label, fill=GREEN, size=11)
        if index < 2:
            arrow(ax, (x + 0.245, 0.18), (x + 0.295, 0.18), color="#2b8a3e", width=1.6)
            ax.text(x + 0.268, 0.205, "S", fontsize=14, color="#2b8a3e")
    ax.text(
        0.06,
        0.02,
        "the carried S is what the second pass currently throws away",
        fontsize=9,
        color="#868e96",
    )
    save(fig, "sk_sleep.png")


def figure_posttrain() -> None:
    fig, ax = new_canvas(7.4, 3.6)
    ax.text(0.01, 0.94, "post-training: what each stage is allowed to fix", fontsize=15)
    stages = [
        ("pretrain\n2B", BLUE),
        ("SFT\ncite | refuse", YELLOW),
        ("DPO\nrefusal >\nerror", YELLOW),
        ("RLVR\nhidden\ntests", GREEN),
        ("verifier\n+ retrieval", PURPLE),
    ]
    width, gap = 0.155, 0.032
    for index, (label, fill) in enumerate(stages):
        x = 0.012 + index * (width + gap)
        box(ax, x, 0.56, width, 0.22, label, fill=fill, size=9)
        if index:
            arrow(ax, (x - gap + 0.004, 0.67), (x - 0.006, 0.67))

    box(
        ax,
        0.55,
        0.10,
        0.30,
        0.26,
        "ES / EGGROLL\nforward only, no graph\nM <- M + alpha*g\npopulation from a seed",
        fill=RED,
        size=9,
    )
    arrow(ax, (0.70, 0.37), (0.70, 0.55), color="#c92a2a", width=1.3)
    ax.text(0.725, 0.43, "optional last stage", fontsize=9, color="#c92a2a")

    box(
        ax,
        0.06,
        0.10,
        0.30,
        0.26,
        "abstention gate\ncoverage\nrefusal rate\nunsupported claims",
        fill=GREY,
        size=9,
    )
    arrow(ax, (0.28, 0.37), (0.83, 0.55), color="#495057", width=1.1, curve=-0.25)
    ax.text(
        0.015,
        0.04,
        "a wrong answer costs a user; a refusal costs a turn.",
        fontsize=9,
        color="#868e96",
    )
    save(fig, "sk_posttrain.png")


def figure_levers() -> None:
    fig, ax = new_canvas(6.6, 3.0)
    ax.text(
        0.01, 0.93, "what the step actually buys (measured, 8k window)", fontsize=15, weight="bold"
    )
    bars = [
        ("eager, fused KDA", 18805, GREY),
        ("+ CUDA graph", 21948, GREEN),
        ("loop2 + graph\n(flagship run)", 19096, BLUE),
        ("MoD arm", 38860, YELLOW),
    ]
    base, height = 0.30, 0.45
    span = 40000
    for index, (label, value, fill) in enumerate(bars):
        x = 0.06 + index * 0.23
        h = height * value / span
        box(ax, x, base, 0.17, h, "", fill=fill)
        ax.text(
            x + 0.085,
            base + h + 0.045,
            f"{value // 1000}k",
            ha="center",
            fontsize=13,
            weight="bold",
        )
        ax.text(x + 0.085, base - 0.175, label, ha="center", fontsize=10)
    ax.text(
        0.02,
        0.02,
        "tok/s, whole step including AdamW; MoD is a 20-step parity bench",
        fontsize=9,
        color="#868e96",
    )
    save(fig, "sk_levers.png")


def figure_mechanisms() -> None:
    fig, ax = new_canvas(7.2, 3.6)
    ax.text(
        0.01, 0.94, "mechanism ledger: what is measured, what is not", fontsize=15, weight="bold"
    )
    columns = [
        (
            "measured + kept",
            GREEN,
            ["KDA 14 + GQA 4", "loop2 + graph", "TSCT rank 256", "FLA fused delta rule"],
        ),
        (
            "implemented, unmeasured",
            YELLOW,
            ["sleep carry", "Parallax", "ES / EGGROLL", "grounding + verifier"],
        ),
        (
            "measured + rejected",
            RED,
            ["Muon (+0.016 BPB)", "FP8 (no step gain)", "LoopCD (worse)", "MoD at capacity 1.0"],
        ),
    ]
    for index, (title, fill, items) in enumerate(columns):
        x = 0.02 + index * 0.33
        box(ax, x, 0.74, 0.30, 0.11, title, fill=fill, size=12, weight="bold")
        for row, item in enumerate(items):
            ax.text(x + 0.02, 0.62 - row * 0.13, f"• {item}", fontsize=11)
    ax.text(
        0.02,
        0.02,
        "nothing moves left without a paired A/B on the production path",
        fontsize=9,
        color="#868e96",
    )
    save(fig, "sk_mechanisms.png")


if __name__ == "__main__":
    figure_architecture()
    figure_sleep()
    figure_posttrain()
    figure_levers()
    figure_mechanisms()

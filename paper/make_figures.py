"""Generate the three paper figures as PNGs in paper/figures/.

Numbers come from main.tex: the eight-arm table (tab:arms) and the stated
14 KDA + 4 GQA / loop over layers 5--14 architecture.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 7,
        "axes.linewidth": 0.6,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)

KDA = "#bcd2f0"
GQA = "#f6cfa8"
IO = "#e6e6e6"
OP = "#ffffff"
ACCENT = "#2b6cb0"


def rbox(ax, x, y, w, h, text, fc, fs=6.5, ec="black", lw=0.6, ls="solid"):
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0,rounding_size=0.7",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=2,
    )
    ax.add_patch(p)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        zorder=3,
        linespacing=1.15,
    )


def arrow(ax, xy, xytext, rad=0.0, lw=0.7, color="0.2", ls="-"):
    ax.annotate(
        "",
        xy=xy,
        xytext=xytext,
        arrowprops=dict(
            arrowstyle="-|>",
            lw=lw,
            color=color,
            linestyle=ls,
            shrinkA=0,
            shrinkB=0,
            connectionstyle=f"arc3,rad={rad}",
        ),
        zorder=2,
    )


def tick_line(ax, x0, x1, y, label, fs=6.8):
    ax.plot([x0, x0, x1, x1], [y + 1.2, y, y, y + 1.2], color="0.35", lw=0.6, zorder=2)
    ax.text((x0 + x1) / 2, y - 2.6, label, ha="center", va="top", fontsize=fs)


def fig_arch():
    fig, ax = plt.subplots(figsize=(6.5, 3.35))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # ---- panel (a): 18-layer stack -------------------------------------
    ax.text(1.5, 97, "(a) 18-layer stack", fontsize=7.5, fontweight="bold", ha="left", va="top")

    pitch, bw, bh, y0 = 4.6, 3.8, 15.0, 70.0
    x0 = 8.0
    rbox(ax, 0.5, y0, 6.6, bh, "embed", IO, fs=6.2)
    arrow(ax, (x0 - 0.2, y0 + bh / 2), (7.2, y0 + bh / 2))
    for i in range(1, 19):
        x = x0 + (i - 1) * pitch
        fc = KDA if i <= 14 else GQA
        rbox(ax, x, y0, bw, bh, str(i), fc, fs=6)
    x_end = x0 + 17 * pitch + bw
    arrow(ax, (x_end + 1.6, y0 + bh / 2), (x_end + 0.3, y0 + bh / 2))
    ax.text(
        x_end + 2.0,
        y0 + bh / 2,
        "norm +\ntied head",
        ha="left",
        va="center",
        fontsize=6.8,
        linespacing=1.1,
    )

    k14 = x0 + 13 * pitch
    tick_line(ax, x0 - 0.2, k14 + bw + 0.2, 64.5, r"14 $\times$ KDA")
    tick_line(ax, x0 + 14 * pitch - 0.2, x_end + 0.2, 64.5, r"4 $\times$ GQA")

    loop_y = y0 - 1.5
    arrow(
        ax,
        (x0 + 4 * pitch + bw / 2, loop_y),
        (k14 + bw / 2, loop_y),
        rad=-0.35,
        lw=0.9,
        color="#2f7d6d",
    )
    ax.text(
        (x0 + 4 * pitch + k14) / 2 + bw / 2,
        47.5,
        r"second pass with gate $\beta$ (layers 5--14)",
        ha="center",
        va="center",
        fontsize=6.6,
        color="#1f5c50",
    )

    # ---- panel (b): one block ------------------------------------------
    ax.text(1.5, 39, "(b) one block", fontsize=7.5, fontweight="bold", ha="left", va="top")

    by, bh2 = 13.0, 15.0
    yc = by + bh2 / 2
    rbox(ax, 4.5, by, 12.0, bh2, "RMSNorm", OP)
    rbox(ax, 19.5, by, 12.0, bh2, "KDA / GQA", KDA)
    ax.text(36.5, yc, "+", fontsize=11, ha="center", va="center", zorder=3)
    rbox(ax, 41.5, by, 12.0, bh2, "RMSNorm", OP)
    rbox(ax, 56.5, by, 20.0, bh2, "TSCT\nSwiGLU", OP)
    ax.text(81.5, yc, "+", fontsize=11, ha="center", va="center", zorder=3)
    ax.text(86.0, yc, "$y$", fontsize=8, ha="center", va="center")

    ax.text(1.2, yc, "$x$", fontsize=8, ha="center", va="center")
    for xa, xb in [
        (2.6, 4.5),
        (16.5, 19.5),
        (31.5, 34.6),
        (38.4, 41.5),
        (53.5, 56.5),
        (76.5, 79.6),
        (83.4, 84.9),
    ]:
        arrow(ax, (xb, yc), (xa, yc))

    # residual arcs, lifted above the block row
    arc_y = by + bh2 + 2.5
    arrow(ax, (36.5, arc_y), (4.5, arc_y), rad=-0.28, color="0.45", lw=0.6)
    arrow(ax, (81.5, arc_y), (40.0, arc_y), rad=-0.20, color="0.45", lw=0.6)

    # MoD dashed box around the second RMSNorm and the FFN
    ax.add_patch(
        FancyBboxPatch(
            (40.5, by - 2.0),
            37.0,
            bh2 + 4.0,
            boxstyle="round,pad=0,rounding_size=0.8",
            facecolor="none",
            edgecolor="#b03a2e",
            linewidth=0.7,
            linestyle=(0, (3, 2)),
            zorder=2,
        )
    )
    ax.text(
        59.0,
        by - 4.5,
        "MoD: top-50% tokens, every 2nd block",
        ha="center",
        va="top",
        fontsize=6.2,
        color="#8c2d23",
    )

    fig.savefig(OUT / "fig_arch.png")
    plt.close(fig)


def fig_throughput():
    arms = [  # name, tok/s, color key
        ("mod", 38860),
        ("fused", 31652),
        ("plain", 29905),
        ("mod_loop", 28620),
        ("kda_gqa", 24868),
        ("loop2", 23240),
        ("mor", 21019),
        ("kda_loop", 18443),
    ]
    names = [a for a, _ in arms]
    vals = [v for _, v in arms]
    colors = ["#e08a2e" if n == "mod" else ACCENT for n in names]

    fig, ax = plt.subplots(figsize=(6.5, 2.7))
    y = range(len(names))
    ax.barh(y, vals, color=colors, height=0.62, zorder=2)
    ax.set_yticks(list(y))
    ax.set_yticklabels([n.replace("_", r"\_") for n in names], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("tokens per second, whole training step (batch 1, seq 8192)", fontsize=6.8)
    ax.set_xlim(0, 44000)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v / 1000)}k"))
    ax.tick_params(axis="x", labelsize=6.5, length=2)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="0.85", linewidth=0.5, zorder=0)
    for yi, v in zip(y, vals, strict=False):
        ax.text(v + 500, yi, f"{v:,}", va="center", fontsize=6.3)
    ax.axvline(29905, color="0.45", linewidth=0.6, linestyle="--", zorder=1)
    ax.text(
        29905,
        1.01,
        "plain",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=6,
        color="0.35",
    )
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    fig.savefig(OUT / "fig_throughput.png")
    plt.close(fig)


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(6.5, 2.1))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # row 1: pretrain (measured)
    ax.text(
        1.0,
        97,
        "Pretrain (measured in this report)",
        fontsize=7,
        fontweight="bold",
        ha="left",
        va="top",
    )
    rbox(ax, 1.0, 69.0, 17.0, 16.0, "Data\n2B tok, 8k ctx", IO, fs=6.2)
    rbox(ax, 22.0, 69.0, 40.0, 16.0, "Dormouse 127M\n14 KDA + 4 GQA + loop2", "#dce8f7", fs=6.2)
    rbox(ax, 66.0, 69.0, 16.0, 16.0, "Base\ncheckpoint", IO, fs=6.2)
    for xa, xb in [(18.0, 22.0), (62.0, 66.0)]:
        arrow(ax, (xb, 77.0), (xa, 77.0), lw=0.8)

    # divider
    ax.plot([1.0, 99.0], [60.0, 60.0], color="0.7", lw=0.5, linestyle=(0, (4, 3)))

    # row 2: post-train (not measured)
    ax.text(
        1.0,
        56.0,
        "Post-train (not measured; intended pipeline)",
        fontsize=7,
        fontweight="bold",
        ha="left",
        va="top",
    )
    by, bh = 17.0, 16.0
    boxes = [
        (1.0, 12.0, "SFT"),
        (16.5, 15.0, "Factuality\nDPO"),
        (35.0, 13.5, "RLVR"),
        (52.0, 29.0, "Verifier /\nretrieval check"),
    ]
    for x, w, label in boxes:
        rbox(ax, x, by, w, bh, label, "none", fs=6.4, ls=(0, (3, 2)))
    for xa, xb in [(13.0, 16.5), (31.5, 35.0), (48.5, 52.0)]:
        arrow(ax, (xb, by + bh / 2), (xa, by + bh / 2), lw=0.8, ls=(0, (3, 2)))

    # base checkpoint initializes post-training (elbow into SFT)
    ax.plot([74.0, 74.0], [69.0, 42.0], color="0.3", lw=0.7, linestyle=(0, (3, 2)))
    ax.plot([74.0, 7.0], [42.0, 42.0], color="0.3", lw=0.7, linestyle=(0, (3, 2)))
    arrow(ax, (7.0, by + bh), (7.0, 43.0), lw=0.7, ls=(0, (3, 2)))
    ax.text(75.3, 55.0, "init", fontsize=6.0, ha="left", va="center", color="0.35")

    # verifier feedback loop back into RLVR
    arrow(ax, (50.0, by), (60.0, by), rad=-0.45, lw=0.7, color="#8c2d23", ls=(0, (3, 2)))
    ax.text(55.0, 5.5, "reject / re-rank", fontsize=6.0, color="#8c2d23", ha="center", va="center")

    fig.savefig(OUT / "fig_pipeline.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_arch()
    fig_throughput()
    fig_pipeline()
    for name in ("fig_arch.png", "fig_throughput.png", "fig_pipeline.png"):
        p = OUT / name
        print(f"{p.name}: {p.stat().st_size} bytes")

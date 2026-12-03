"""Plot the memory argument for the hybrid: KV cache grows, KDA state does not.

Arithmetic only, from the shipped geometry: 14 KDA layers with a 64-wide latent and
9 heads of width 64 (state `[heads, head_dim, d_kv]` per layer), plus 4 GQA layers
with 3 KV heads of width 64, bf16. Labelled as an estimate in the caption.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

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

LAYERS_KDA = 14
HEADS = 9
HEAD_DIM = 64
D_KV = 64
LAYERS_GQA = 4
KV_HEADS = 3
BYTES = 2  # bf16

#: One KDA layer keeps `heads * head_dim * d_kv` values, independent of the window.
KDA_STATE_MB = LAYERS_KDA * HEADS * HEAD_DIM * D_KV * BYTES / 2**20
#: Four GQA layers keep two tensors of `kv_heads * head_dim` per token.
KV_BYTES_PER_TOKEN = LAYERS_GQA * 2 * KV_HEADS * HEAD_DIM * BYTES


def main() -> None:
    lengths = [1024, 8192, 32768, 131072, 262144, 1048576]
    kv_mb = [KV_BYTES_PER_TOKEN * n / 2**20 for n in lengths]

    fig, ax = plt.subplots(figsize=(3.3, 1.9))
    ax.loglog(
        lengths,
        kv_mb,
        "o-",
        color="#b02418",
        linewidth=1.0,
        markersize=3,
        label="4 GQA layers: KV cache",
    )
    ax.axhline(
        KDA_STATE_MB,
        color="#1f4e79",
        linewidth=1.0,
        linestyle="--",
        label=f"14 KDA layers: state = {KDA_STATE_MB:.2f} MB",
    )
    ax.set_xlabel("context length (tokens)")
    ax.set_ylabel("MB per sequence")
    ax.set_xticks(lengths)
    ax.set_xticklabels(["1k", "8k", "32k", "128k", "256k", "1M"])
    ax.grid(alpha=0.25, linewidth=0.3, which="both")
    ax.legend(frameon=False, fontsize=6, loc="lower right")
    ax.annotate(
        f"{kv_mb[-1]:.0f} MB at 1M",
        (lengths[-1], kv_mb[-1]),
        textcoords="offset points",
        xytext=(-52, -10),
        fontsize=6,
        color="#b02418",
    )
    fig.savefig(OUT / "fig_memory.png")
    print(
        f"KDA state {KDA_STATE_MB:.2f} MB; KV {KV_BYTES_PER_TOKEN} B/token; "
        f"256k {KV_BYTES_PER_TOKEN * 262144 / 2**20:.0f} MB; 1M {kv_mb[-1]:.0f} MB"
    )


if __name__ == "__main__":
    main()

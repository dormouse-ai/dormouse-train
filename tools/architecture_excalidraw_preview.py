"""Render ``docs/architecture.excalidraw`` to a PNG preview in xkcd style."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.xkcd(scale=1.1, length=120, randomness=2)

scene = json.loads(Path("docs/architecture.excalidraw").read_text())
fig, ax = plt.subplots(figsize=(18, 13))
ax.set_xlim(0, 1460)
ax.set_ylim(980, 0)
ax.axis("off")

for element in scene["elements"]:
    kind = element["type"]
    if kind == "rectangle":
        ax.add_patch(
            FancyBboxPatch(
                (element["x"], element["y"]),
                element["width"],
                element["height"],
                boxstyle="round,pad=1.5,rounding_size=8",
                facecolor=(
                    "none"
                    if element["backgroundColor"] in ("", "transparent")
                    else element["backgroundColor"]
                ),
                edgecolor=element["strokeColor"],
                linewidth=1.6,
                linestyle="--" if element["strokeStyle"] == "dashed" else "-",
            )
        )
    elif kind == "text":
        container = element.get("containerId")
        x = element["x"] + element["width"] / 2 if container else element["x"]
        y = element["y"] + element["height"] / 2 if container else element["y"]
        ax.text(
            x,
            y,
            element["text"],
            fontsize=element["fontSize"] * 0.82,
            ha="center" if container else "left",
            va="center" if container else "top",
            color=element["strokeColor"],
        )
    elif kind == "arrow":
        points = element["points"]
        ax.add_patch(
            FancyArrowPatch(
                (element["x"] + points[0][0], element["y"] + points[0][1]),
                (element["x"] + points[-1][0], element["y"] + points[-1][1]),
                arrowstyle="-|>",
                mutation_scale=12,
                color=element["strokeColor"],
                linewidth=1.6,
            )
        )

fig.savefig("docs/architecture_excalidraw.png", dpi=170, bbox_inches="tight", facecolor="white")
print("wrote docs/architecture_excalidraw.png")

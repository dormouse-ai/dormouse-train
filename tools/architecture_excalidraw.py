# ruff: noqa: E501
"""Generate an Excalidraw scene of the Dormouse 100M hybrid.

Writes ``docs/architecture.excalidraw``, which opens in excalidraw.com and
stays fully editable. The preview PNG is rendered separately by
``tools/architecture_excalidraw_preview.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

INK = "#1e1e1e"
KDA, GQA, MOD, FFN, LOOP, HEAD, DATA = (
    "#a5d8ff",
    "#ffc9c9",
    "#ffec99",
    "#b2f2bb",
    "#d0bfff",
    "#ffc9c9",
    "#dee2e6",
)
GREY = "#f1f3f5"

elements: list[dict] = []
seed = 1000


def _id(prefix: str) -> str:
    global seed
    seed += 1
    return f"{prefix}{seed}"


def rect(
    x: float,
    y: float,
    w: float,
    h: float,
    fill: str,
    value: str = "",
    *,
    fs: int = 16,
    dashed: bool = False,
) -> None:
    rid = _id("r")
    elements.append(
        {
            "id": rid,
            "type": "rectangle",
            "x": x,
            "y": y,
            "width": w,
            "height": h,
            "angle": 0,
            "strokeColor": INK,
            "backgroundColor": fill,
            "fillStyle": "solid",
            "strokeWidth": 2,
            "strokeStyle": "dashed" if dashed else "solid",
            "roughness": 1,
            "opacity": 100,
            "groupIds": [],
            "frameId": None,
            "roundness": {"type": 3},
            "seed": seed,
            "version": 1,
            "versionNonce": seed,
            "isDeleted": False,
            "boundElements": None,
            "updated": 1,
            "link": None,
            "locked": False,
        }
    )
    if value:
        tid = _id("t")
        elements.append(
            {
                "id": tid,
                "type": "text",
                "x": x + 6,
                "y": y + h / 2 - fs * 0.62,
                "width": w - 12,
                "height": fs * 1.25,
                "angle": 0,
                "strokeColor": INK,
                "backgroundColor": "transparent",
                "fillStyle": "solid",
                "strokeWidth": 1,
                "strokeStyle": "solid",
                "roughness": 1,
                "opacity": 100,
                "groupIds": [],
                "frameId": None,
                "roundness": None,
                "seed": seed,
                "version": 1,
                "versionNonce": seed,
                "isDeleted": False,
                "boundElements": None,
                "updated": 1,
                "link": None,
                "locked": False,
                "text": value,
                "fontSize": fs,
                "fontFamily": 1,
                "textAlign": "center",
                "verticalAlign": "middle",
                "containerId": rid,
                "originalText": value,
                "lineHeight": 1.25,
            }
        )


def label(x: float, y: float, w: float, h: float, value: str, *, fs: int = 18) -> None:
    elements.append(
        {
            "id": _id("t"),
            "type": "text",
            "x": x,
            "y": y,
            "width": w,
            "height": h,
            "angle": 0,
            "strokeColor": INK,
            "backgroundColor": "transparent",
            "fillStyle": "solid",
            "strokeWidth": 1,
            "strokeStyle": "solid",
            "roughness": 1,
            "opacity": 100,
            "groupIds": [],
            "frameId": None,
            "roundness": None,
            "seed": seed,
            "version": 1,
            "versionNonce": seed,
            "isDeleted": False,
            "boundElements": None,
            "updated": 1,
            "link": None,
            "locked": False,
            "text": value,
            "fontSize": fs,
            "fontFamily": 1,
            "textAlign": "left",
            "verticalAlign": "top",
            "containerId": None,
            "originalText": value,
            "lineHeight": 1.25,
        }
    )


def arrow(x1: float, y1: float, x2: float, y2: float) -> None:
    elements.append(
        {
            "id": _id("a"),
            "type": "arrow",
            "x": x1,
            "y": y1,
            "width": x2 - x1,
            "height": y2 - y1,
            "angle": 0,
            "strokeColor": INK,
            "backgroundColor": "transparent",
            "fillStyle": "solid",
            "strokeWidth": 2,
            "strokeStyle": "solid",
            "roughness": 1,
            "opacity": 100,
            "groupIds": [],
            "frameId": None,
            "roundness": {"type": 2},
            "seed": seed,
            "version": 1,
            "versionNonce": seed,
            "isDeleted": False,
            "boundElements": None,
            "updated": 1,
            "link": None,
            "locked": False,
            "points": [[0, 0], [x2 - x1, y2 - y1]],
            "lastCommittedPoint": None,
            "startBinding": None,
            "endBinding": None,
            "startArrowhead": None,
            "endArrowhead": "arrow",
        }
    )


# ---- A. The stack (left column) -------------------------------------------
label(60, 24, 600, 40, "Dormouse 100M · hybrid loop transformer", fs=26)
label(60, 62, 600, 24, "127M params · 18 layers × 640 · 2B tokens · 8k context", fs=14)
label(60, 108, 300, 28, "A. The stack", fs=20)

chips = [
    ("SYNTH 60%", KDA),
    ("web 20%", GQA),
    ("rus 10%", MOD),
    ("code 7%", LOOP),
    ("math 3%", "#e6fcf5"),
]
for i, (name, color) in enumerate(chips):
    rect(60 + i * 132, 150, 120, 40, color, name, fs=13)

rect(150, 220, 500, 46, DATA, "BPE tokenizer · 32k vocab", fs=15)
rect(150, 290, 500, 46, DATA, "embedding 32k × 640", fs=15)

for i in range(18):
    kind = "GQA" if i in (4, 9, 13, 17) else "KDA"
    color = GQA if kind == "GQA" else KDA
    rect(60 + i * 38, 368, 34, 34, color, str(i + 1), fs=11)

rect(60 + 3 * 38, 352, 11 * 38 + 6, 66, "transparent", "", dashed=True)
label(60 + 7 * 38, 424, 420, 24, "loop2 · repeat layers 4–13 · adaptive exit", fs=12)

rect(150, 470, 500, 46, DATA, "tied head 640 × 32k · chunked CE", fs=14)
rect(150, 540, 500, 46, HEAD, "loss → 2B tokens · WSD schedule", fs=14)

arrow(400, 260, 400, 290)
arrow(400, 336, 400, 368)
arrow(400, 402, 400, 470)
arrow(400, 516, 400, 540)

# ---- B. Inside a block ----------------------------------------------------
label(60, 630, 400, 28, "B. Inside a block", fs=20)

y = 690
rect(60, y, 50, 42, GREY, "h", fs=13)
rect(130, y, 80, 42, GREY, "RMSNorm", fs=11)
rect(230, y, 140, 42, KDA, "KDA / GQA", fs=12)
rect(390, y, 40, 42, GREY, "+", fs=17)
rect(450, y, 80, 42, GREY, "RMSNorm", fs=11)
rect(550, y, 90, 42, FFN, "SwiGLU", fs=11)
rect(660, y, 40, 42, GREY, "+", fs=17)
rect(720, y, 50, 42, GREY, "h'", fs=13)

for x1, x2 in [(110, 130), (210, 230), (370, 390), (430, 450), (530, 550), (640, 660), (700, 720)]:
    arrow(x1, y + 21, x2, y + 21)

rect(230, y + 80, 140, 36, MOD, "MoD top-k", fs=11)
arrow(300, y + 80, 300, y + 42)
label(400, y + 82, 380, 24, "skipped tokens keep residual", fs=11)

rect(550, y + 80, 90, 36, FFN, "TSCT r256", fs=11)
arrow(595, y + 80, 595, y + 42)

# ---- C. Technologies ------------------------------------------------------
label(840, 24, 500, 28, "C. Technologies", fs=20)

cards = [
    ("KDA · 14 layers", "O(1) state\nFLA: 24.9k tok/s", KDA),
    ("GQA · 4 layers", "10 q / 2 kv heads\nKV 4 KB/token", GQA),
    ("CSA / HCA", "sparse long context\n2 + 2 in product form", GQA),
    ("loop2 · adaptive", "layers 4–13\nβ gate, exit 1–8", LOOP),
    ("MoD", "top-k blocks\n38.9k tok/s (+30%)", MOD),
    ("MoR", "routed recursions\n21.0k tok/s", MOD),
    ("TSCT", "ternary + low-rank\n0.5–1 bit/weight", FFN),
    ("data", "SYNTH 60 / web 20 / rus 10\n2B tokens, WSD", DATA),
    ("optimizer", "AdamW (Muon refused)\n8-bit for 1B", DATA),
    ("step time", "graph 21.9k tok/s\neager 18.8k", HEAD),
    ("context", "8k now → 128k\n256k on 32 GB", HEAD),
    ("eval", "BPB + 7 probes\nMMLU / GSM8K / ARC", HEAD),
]
for i, (title, body, color) in enumerate(cards):
    col, row = i % 3, i // 3
    x, y0 = 840 + col * 200, 70 + row * 150
    rect(x, y0, 190, 44, color, title, fs=13)
    label(x + 6, y0 + 50, 180, 60, body, fs=11)

scene = {
    "type": "excalidraw",
    "version": 2,
    "source": "https://excalidraw.com",
    "elements": elements,
    "appState": {"gridSize": 20, "viewBackgroundColor": "#ffffff"},
    "files": {},
}

out = Path("docs/architecture.excalidraw")
out.write_text(json.dumps(scene, indent=2))
print(f"wrote {out} with {len(elements)} elements")

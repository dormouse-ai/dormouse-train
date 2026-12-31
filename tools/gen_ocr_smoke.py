"""Rendered-code OCR pairs for the native multimodal smoke (research/NATIVE-MULTIMODAL.md §7).

Runs under the system python3 (PIL lives there; train/.venv has none). Output is a
greyscale uint8 array per split plus a JSONL manifest: `train_images.npy` /
`val_images.npy` ([N, 512, 512]) aligned row-for-row with `train.jsonl` / `val.jsonl`
fields {text, source_file, highlight_line, font, theme}. The training loader
(tools/vision_smoke.py, venv python) tokenizes `text` and replicates grey to RGB;
SFTBin is unsuitable here because it reads a flat token stream with no image binding.

Split is by FILE: a seeded shuffle of the repo .py files, held-out files fill the val
split and never appear in train. Each image is 21 consecutive usable lines of one file,
font 16, line height 24, one line highlighted with a band; the target is that line.
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SIZE = 512
LINES = 21
LINE_H = 24
FONT_PX = 16
MAX_CHARS = 50
THEMES = ((24, 220, 72), (235, 30, 90))  # (background, foreground, highlight band); dark primary


def find_fonts() -> list[str]:
    """Monospace TTFs on this system, DejaVu/Liberation/Noto first."""
    wanted = [
        "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
        "/usr/share/fonts/liberation/LiberationMono-Regular.ttf",
        "/usr/share/fonts/noto/NotoSansMono-Regular.ttf",
    ]
    found = [path for path in wanted if Path(path).exists()]
    extra = sorted(
        path
        for path in glob.glob("/usr/share/fonts/**/*Mono*.ttf", recursive=True)
        if path not in found
    )
    return found + extra


def usable(line: str) -> str | None:
    """The rendered/target text for a source line, or None when it cannot be a target."""
    text = line.expandtabs(4).rstrip()
    if not 8 <= len(text) <= MAX_CHARS:
        return None
    if not all(32 <= ord(char) < 127 for char in text):
        return None
    return text


def collect(root: Path) -> dict[str, list[str]]:
    """Map each repo .py file to its raw lines."""
    files: dict[str, list[str]] = {}
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts or ".venv" in path.parts:
            continue
        lines = path.read_text(errors="ignore").splitlines()
        if sum(usable(line) is not None for line in lines) >= LINES:
            files[str(path.relative_to(root))] = lines
    return files


def make_block(lines: list[str], rng: random.Random) -> tuple[list[str], int] | None:
    """21 consecutive usable lines and the index of a highlightable one."""
    starts = [i for i in range(len(lines) - LINES) if usable(lines[i]) is not None]
    if not starts:
        return None
    start = rng.choice(starts)
    block: list[str] = []
    for line in lines[start : start + LINES * 2]:
        text = usable(line) or line.expandtabs(4).rstrip()[:MAX_CHARS]
        block.append(text)
        if len(block) == LINES:
            break
    if len(block) < LINES:
        return None
    targets = [i for i, text in enumerate(block) if 8 <= len(text) <= MAX_CHARS]
    if not targets:
        return None
    return block, rng.choice(targets)


def render(
    block: list[str], highlight: int, font_path: str, theme: int, rng: random.Random
) -> Image.Image:
    """One 512x512 greyscale terminal image with the highlighted line banded."""
    bg, fg, band = THEMES[theme]
    image = Image.new("L", (SIZE, SIZE), bg)
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(font_path, FONT_PX)
    jitter = rng.choice((0, 0, 4))  # occasional 4px vertical offset, per the doc's variants
    for row, text in enumerate(block):
        y = 4 + jitter + row * LINE_H
        if row == highlight:
            draw.rectangle([0, y - 2, SIZE, y + LINE_H - 4], fill=band)
        draw.text((8, y), text, font=font, fill=fg)
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data-ocr-smoke")
    parser.add_argument("--train", type=int, default=6000)
    parser.add_argument("--val", type=int, default=500)
    parser.add_argument("--seed", type=int, default=11)
    root = Path(__file__).resolve().parents[1]
    args = parser.parse_args()

    fonts = find_fonts()
    if not fonts:
        raise SystemExit("no monospace TTF found under /usr/share/fonts")
    font_path = fonts[0]
    print(f"fonts available ({len(fonts)}): " + ", ".join(str(Path(f).name) for f in fonts))
    print(f"render font: {font_path} at {FONT_PX}px")

    import numpy as np

    files = collect(root / "src") | collect(root / "tools")
    names = sorted(files)
    rng = random.Random(args.seed)
    shuffled = names[:]
    rng.shuffle(shuffled)
    val_files: list[str] = []
    val_capacity = 0
    for name in shuffled:
        if val_capacity >= args.val * 2:
            break
        val_files.append(name)
        val_capacity += len(files[name]) // LINES
    train_files = [name for name in shuffled if name not in set(val_files)]
    print(f"files: {len(names)} total, {len(val_files)} held out, {len(train_files)} train")

    out = root / args.out
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "font": font_path,
        "font_px": FONT_PX,
        "seed": args.seed,
        "val_files": sorted(val_files),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))

    started = time.time()
    for split, pool, count in (("train", train_files, args.train), ("val", val_files, args.val)):
        images = np.empty((count, SIZE, SIZE), dtype=np.uint8)
        rows = []
        made = 0
        while made < count:
            source = rng.choice(pool)
            made_block = make_block(files[source], rng)
            if made_block is None:
                continue
            block, highlight = made_block
            theme = 0 if rng.random() < 0.7 else 1
            image = render(block, highlight, font_path, theme, rng)
            images[made] = np.asarray(image)
            rows.append(
                {
                    "idx": made,
                    "text": block[highlight],
                    "source_file": source,
                    "highlight_line": highlight,
                    "font": Path(font_path).name,
                    "theme": theme,
                }
            )
            made += 1
            if made <= 2:
                image.save(out / f"{split}_preview_{made - 1}.png")
        np.save(out / f"{split}_images.npy", images)
        with (out / f"{split}.jsonl").open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
        elapsed = time.time() - started
        print(f"{split}: {count} pairs, cumulative {count / elapsed:.1f} img/s ({elapsed:.1f}s)")

    print(f"done in {time.time() - started:.1f}s -> {out}")


if __name__ == "__main__":
    main()

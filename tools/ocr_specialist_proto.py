"""Native OCR specialist prototype: can a small transformer learn to read rendered
text lines to high exact-match, and what does it take?

Isolated from the main vision smoke (research/VISION-SMOKE2.md): single rendered
LINE per image (height-cropped by construction, no detector, no external OCR).
Image -> strip tokens (strip_w x H columns, or patch16 grid) -> ONE shared causal
transformer stack over [image tokens; BOS text...] (prefix style of our protos,
no cross-attention) -> autoregressive char decoder on the text positions.

Two runs because the interpreters are split on this box:
  * render phase needs PIL  -> system python3 (/usr/bin/python3 has PIL+numpy)
  * train phase needs torch -> train/.venv/bin/python (has torch+numpy, no PIL)
`--render-only` does the render phase. A normal train invocation auto-spawns the
render phase under /usr/bin/python3 if the data dir is empty/missing and the
current interpreter has no PIL.

Arms (matched steps/init/batch/LR, only the sampling pool differs):
  shuffled    all difficulty stages from step 0
  curriculum  stage1 (large, clean) -> +stage2 (medium) -> all stages
Plus: tesseract baseline on the same held-out images (baseline ONLY, never used
by the model path), held-out FONT FAMILIES vs held-out STRINGS eval splits,
exact-line % and CER per split.

Data lives under runs/ocr_specialist/data (<=1GB budget, asserted at render).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

H, W = 64, 512
MAX_TEXT = 64
PAD, BOS, EOS = 0, 1, 2
VOCAB = 3 + 95  # printable ASCII 32..126

ROOT = Path(__file__).resolve().parents[1]
OUT_DEFAULT = ROOT / "runs" / "ocr_specialist"

# (family, path) -- train families are disjoint from unseen families at FAMILY level.
TRAIN_FONTS: list[tuple[str, str]] = [
    ("DejaVuSansMono", "/usr/share/fonts/TTF/DejaVuSansMono.ttf"),
    ("DejaVuSans", "/usr/share/fonts/TTF/DejaVuSans.ttf"),
    ("DejaVuSerif", "/usr/share/fonts/TTF/DejaVuSerif.ttf"),
    ("LiberationMono", "/usr/share/fonts/liberation/LiberationMono-Regular.ttf"),
    ("LiberationSans", "/usr/share/fonts/liberation/LiberationSans-Regular.ttf"),
    ("LiberationSerif", "/usr/share/fonts/liberation/LiberationSerif-Regular.ttf"),
    ("NotoSansMono", "/usr/share/fonts/noto/NotoSansMono-Regular.ttf"),
    ("NotoSans", "/usr/share/fonts/noto/NotoSans-Regular.ttf"),
    ("NotoSerif", "/usr/share/fonts/noto/NotoSerif-Regular.ttf"),
    ("NimbusMonoPS", "/usr/share/fonts/gsfonts/NimbusMonoPS-Regular.otf"),
    ("NimbusSans", "/usr/share/fonts/gsfonts/NimbusSans-Regular.otf"),
    ("NimbusRoman", "/usr/share/fonts/gsfonts/NimbusRoman-Regular.otf"),
    ("Carlito", "/usr/share/fonts/carlito/Carlito-Regular.ttf"),
    ("Cantarell", "/usr/share/fonts/cantarell/Cantarell-VF.otf"),
    ("AdwaitaSans", "/usr/share/fonts/Adwaita/AdwaitaSans-Regular.ttf"),
    ("AdwaitaMono", "/usr/share/fonts/Adwaita/AdwaitaMono-Regular.ttf"),
    ("JetBrainsMono", "/home/sehaxe/.local/share/fonts/openkuma/JetBrainsMono.ttf"),
    ("RobotoMono", "/home/sehaxe/.local/share/fonts/RobotoMono-Regular.ttf"),
    ("SpaceGrotesk", "/home/sehaxe/.local/share/fonts/openkuma/SpaceGrotesk.ttf"),
    ("Geist", "/home/sehaxe/.local/share/fonts/Geist-400.ttf"),
    ("URWBookman", "/usr/share/fonts/gsfonts/URWBookman-DemiItalic.otf"),  # path fixed post-render; rendered pool used 25 families
    ("C059", "/usr/share/fonts/gsfonts/C059-Roman.otf"),
    ("URWGothic", "/usr/share/fonts/gsfonts/URWGothic-Book.otf"),
    ("NewCM10", "/home/sehaxe/.local/share/fonts/newcm/NewCM10-Regular.ttf"),
    ("NewCMMono10", "/home/sehaxe/.local/share/fonts/newcm/NewCMMono10-Regular.ttf"),
    ("P052", "/usr/share/fonts/gsfonts/P052-Roman.otf"),
]
UNSEEN_FONTS: list[tuple[str, str]] = [
    ("PTSerif", "/home/sehaxe/.local/share/fonts/PTSerif-Regular.ttf"),
    ("Nunito", "/home/sehaxe/.local/share/fonts/pptx/nunito-v32-cyrillic_latin-regular.ttf"),
    ("PressStart2P", "/home/sehaxe/.local/share/fonts/PressStart2P-Regular.ttf"),
    ("Caveat", "/home/sehaxe/.local/share/fonts/Caveat.ttf"),
    ("Bungee", "/home/sehaxe/.local/share/fonts/Bungee-Regular.ttf"),
    ("PlayfairDisplay", "/home/sehaxe/.local/share/fonts/PlayfairDisplay-400.ttf"),
    ("InstrumentSerif", "/home/sehaxe/.local/share/fonts/InstrumentSerif-Regular.ttf"),
    ("Prata", "/home/sehaxe/.local/share/fonts/Prata-Regular.ttf"),
    ("Podkova", "/home/sehaxe/.local/share/fonts/Podkova.ttf"),
]

WORDS = (
    "the quick brown fox jumps over lazy dog and runs through forest "
    "time is money data flows down river bright morning light fills room "
    "system loads config from disk then writes result to file safely "
    "user opens page clicks button waits for server response today "
    "she sells sea shells beside shore while wind moves clouds slowly "
    "build the model train on text check loss curve every hundred steps "
    "alpha beta gamma delta epsilon zeta theta lambda sigma omega prime "
    "kernel buffer socket thread process memory cache vector matrix token "
    "reading rendered lines requires fine attention to every small stroke "
    "when the price rises demand falls but supply stays steady here "
    "please remember to save your work before the winter storm arrives "
    "library bookshelves hold stories written long before electric light "
    "garden paths wind between rose beds toward an old stone gate "
    "north south east west compass points guide the lost traveller home"
).split()

CODE_NAMES = [
    "total", "price", "count", "index", "buffer", "result", "value", "offset",
    "name", "path", "user", "data", "node", "item", "key", "size", "width",
    "height", "token", "cache", "state", "mode", "limit", "score", "weight",
]
CODE_TEMPLATES = [
    "{v} = {v2} + {n}",
    "if {v} == {n}: return {v2}",
    "{v} += {v2} * {n}",
    "for {v} in range({n}):",
    "return {v}[{i}]",
    "{v} = load({s!r})",
    "assert {v} < {n}",
    "print({v}, {v2})",
    "{v} = {v2}({i})",
    "x[{i}] = {v}.get({s!r})",
    "while {v} > {n}: {v} //= 2",
    "def {v}({v2}, {v3}=0):",
    "import {v} as {v2}",
    "{v} = [{i}, {n}, {v2}]",
    "if not {v}: raise KeyError({s!r})",
]


def font_coverage(path: str) -> set[str]:
    """Printable-ASCII chars the font actually has glyphs for (fontTools cmap)."""
    from fontTools.ttLib import TTFont

    cmap = TTFont(path, fontNumber=0, lazy=True).getBestCmap()
    return {chr(c) for c in cmap if 32 <= c < 127}


# ---------------------------------------------------------------- render phase

def gen_text(rng: random.Random, allowed: set[str]) -> tuple[str, str]:
    # random share raised 0.2->0.4 after pilot2: predictable templates let the decoder ignore the image (LM shortcut)
    kind = rng.choices(["prose", "code", "random"], weights=[0.3, 0.3, 0.4])[0]
    if kind == "prose":
        n = rng.randint(3, 6)
        text = " ".join(rng.choice(WORDS) for _ in range(n))
        if rng.random() < 0.4:
            text = text[0].upper() + text[1:]
        if rng.random() < 0.5:
            text += rng.choice(".!?,")
                    # keep trailing char simple
    elif kind == "code":
        text = rng.choice(CODE_TEMPLATES).format(
            v=rng.choice(CODE_NAMES), v2=rng.choice(CODE_NAMES),
            v3=rng.choice(CODE_NAMES), n=rng.randint(0, 999),
            i=rng.randint(0, 99), s=rng.choice(CODE_NAMES),
        )
    else:
        pool = [c for c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
                if c in allowed]
        toks = ["".join(rng.choice(pool) for _ in range(rng.randint(3, 8)))
                for _ in range(rng.randint(2, 4))]
        text = " ".join(toks)
    text = "".join(c for c in text if c in allowed)
    return text, kind


def stage_attrs(rng: random.Random, stage: str) -> dict:
    if stage == "easy":
        return dict(size=rng.randint(22, 32), bg=rng.choice(["white", "dark"]),
                    rot=0.0, noise=0.0)
    if stage == "medium":
        return dict(size=rng.randint(16, 26), bg=rng.choice(["white", "dark", "gray"]),
                    rot=rng.choice([0.0, 0.0, rng.uniform(-1, 1)]),
                    noise=rng.choice([0.0, 0.0, 10.0]))
    return dict(size=rng.randint(10, 20), bg=rng.choice(["white", "dark", "gray"]),
                rot=rng.uniform(-3, 3), noise=rng.choice([0.0, 15.0, 25.0]))


BG_FG = {"white": (255, 15), "dark": (18, 240), "gray": (165, 25)}


def render_one(text, font_path, attrs, font_cache):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    bg, fg = BG_FG[attrs["bg"]]
    key = (font_path, attrs["size"])
    if key not in font_cache:
        font_cache[key] = ImageFont.truetype(font_path, attrs["size"])
    font = font_cache[key]
    # fit width <= 480px by dropping words/chars from the end
    while len(text) > 8 and font.getlength(text) > 480:
        if " " in text:
            cut = text.rsplit(" ", 1)[0]
            text = cut if len(cut) >= 8 else text[:-1]
        else:
            text = text[:-1]
    img = Image.new("L", (W, H), bg)
    ascent, descent = font.getmetrics()
    y = max(1, (H - (ascent + descent)) // 2)
    ImageDraw.Draw(img).text((8, y), text, font=font, fill=fg)
    # renderer ground-truth char spans (pre-rotation x-intervals via prefix advances; no RNG draws)
    spans = []
    x_prev = 8.0
    for i in range(len(text)):
        x_next = 8.0 + font.getlength(text[:i + 1])
        spans.append([round(float(x_prev), 1), round(float(x_next), 1)])
        x_prev = x_next
    if attrs["rot"]:
        img = img.rotate(attrs["rot"], resample=Image.BICUBIC, fillcolor=bg)
    arr = np.asarray(img).astype(np.float32)
    if attrs["noise"]:
        arr = arr + np.random.default_rng(rng_seedless()).normal(0, attrs["noise"], arr.shape)
    return np.clip(arr, 0, 255).astype(np.uint8), text, spans, y, y + ascent + descent


def strip_labels_for(text, spans, rot_deg, y_top, y_bot, strip_w=8):
    """Per-strip primary-char vocab ids (PAD=0 blank) from renderer char spans.
    Label rule: the (non-space) char with max pixel overlap with the strip wins;
    strips overlapping no non-space char -> blank class 0. Rotation is about the
    image centre (PIL rotate, CCW positive, y-down coords): x' = cx + cos*dx + sin*dy."""
    import math

    th = math.radians(rot_deg)
    cos_t, sin_t = math.cos(th), math.sin(th)
    cx, cy = W / 2, H / 2
    ranges = []
    for (x0, x1) in spans:
        xs = [cx + cos_t * (px - cx) + sin_t * (py - cy)
              for (px, py) in ((x0, y_top), (x1, y_top), (x0, y_bot), (x1, y_bot))]
        ranges.append((min(xs), max(xs)))
    labels = []
    for s in range(W // strip_w):
        a, b = s * strip_w, (s + 1) * strip_w
        best, bestov = -1, 0.0
        for ci, (rx0, rx1) in enumerate(ranges):
            if text[ci] == " ":
                continue
            ov = min(b, rx1) - max(a, rx0)
            if ov > bestov:
                best, bestov = ci, ov
        labels.append(0 if best < 0 else 3 + (ord(text[best]) - 32))
    return labels


_rng_state = random.Random(99991)
def rng_seedless() -> int:
    return _rng_state.randrange(2**31)


def render_split(np, out_dir, name, count, fonts, seen_texts, seed, png_dir=None, png_n=0):
    from PIL import Image

    rng = random.Random(seed)
    font_cache: dict = {}
    paths = np.lib.format.open_memmap(out_dir / f"{name}_images.npy", mode="w+",
                                      dtype=np.uint8, shape=(count, H, W))
    rows = []
    strip_labels_all = []
    made = 0
    t0 = time.time()
    while made < count:
        family, path = rng.choice(fonts)
        allowed = fonts_allowed[(family, path)]
        stage = rng.choices(["easy", "medium", "hard"], weights=[0.34, 0.33, 0.33])[0]
        attrs = stage_attrs(rng, stage)
        text, kind = gen_text(rng, allowed)
        if len(text) < 8 or text in seen_texts:
            continue
        arr, text, spans, y_top, y_bot = render_one(text, path, attrs, font_cache)
        if len(text) < 8 or text in seen_texts:
            continue
        seen_texts.add(text)
        paths[made] = arr
        strip_labels_all.append(strip_labels_for(text, spans, attrs["rot"], y_top, y_bot))
        row = dict(idx=made, text=text, font_family=family, font_file=Path(path).name,
                   stage=stage, kind=kind, spans=spans,
                   **{k: (round(v, 2) if isinstance(v, float) else v)
                      for k, v in attrs.items()})
        rows.append(row)
        if png_dir is not None and made < png_n:
            Image.fromarray(arr).save(png_dir / f"{name}_{made:04d}.png")
        made += 1
    paths.flush()
    np.save(out_dir / f"{name}_strip_labels.npy",
            np.array(strip_labels_all, dtype=np.int16).reshape(len(rows), W // 8))
    with (out_dir / f"{name}.jsonl").open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    el = time.time() - t0
    print(f"render {name}: {count} in {el:.1f}s ({count/el:.1f}/s)", flush=True)
    return rows


fonts_allowed: dict[tuple[str, str], set[str]] = {}


def do_render(args) -> None:
    import numpy as np  # noqa: F401  (system python3)

    out = Path(args.out_dir) / args.data_dirname
    out.mkdir(parents=True, exist_ok=True)
    tess_seen = out / "tess_seen"; tess_unseen = out / "tess_unseen"
    tess_seen.mkdir(parents=True, exist_ok=True); tess_unseen.mkdir(parents=True, exist_ok=True)

    global fonts_allowed
    fonts_allowed = {}
    train_fonts, unseen_fonts = [], []
    for fam, path in TRAIN_FONTS:
        if Path(path).exists():
            try:
                fonts_allowed[(fam, path)] = font_coverage(path)
                train_fonts.append((fam, path))
            except Exception as e:  # noqa: BLE001
                print(f"DROP train font {fam}: {e}", flush=True)
    for fam, path in UNSEEN_FONTS:
        if Path(path).exists():
            try:
                fonts_allowed[(fam, path)] = font_coverage(path)
                unseen_fonts.append((fam, path))
            except Exception as e:  # noqa: BLE001
                print(f"DROP unseen font {fam}: {e}", flush=True)
    print(f"train fonts ({len(train_fonts)}): " + ", ".join(f for f, _ in train_fonts), flush=True)
    print(f"unseen fonts ({len(unseen_fonts)}): " + ", ".join(f for f, _ in unseen_fonts), flush=True)
    for (fam, _), cov in sorted(fonts_allowed.items()):
        print(f"  coverage {fam}: {len(cov)}/95 printable", flush=True)

    total_bytes = (args.train_n + 2 * args.eval_n) * H * W
    assert total_bytes <= 1_000_000_000, f"data budget exceeded: {total_bytes} bytes"

    seen_texts: set[str] = set()
    t0 = time.time()
    render_split(np, out, "train", args.train_n, train_fonts, seen_texts, args.seed)
    render_split(np, out, "eval_seen", args.eval_n, train_fonts, seen_texts,
                 args.seed + 101, png_dir=tess_seen, png_n=256)
    render_split(np, out, "eval_unseen", args.eval_n, unseen_fonts, seen_texts,
                 args.seed + 202, png_dir=tess_unseen, png_n=256)
    meta = dict(train_n=args.train_n, eval_n=args.eval_n, H=H, W=W,
                train_families=[f for f, _ in train_fonts],
                unseen_families=[f for f, _ in unseen_fonts],
                render_s=round(time.time() - t0, 1), spans_saved=True,
                data_bytes_images=int(total_bytes), seed=args.seed)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"render done in {time.time()-t0:.1f}s -> {out}", flush=True)


# ------------------------------------------------------------------ v4 render
HELDOUT_FAMILIES = {"pt serif", "nunito", "press start 2p", "caveat", "bungee",
                    "playfair display", "instrument serif", "prata", "podkova"}


def build_font_pool_v4() -> list[tuple[str, str]]:
    """All locally available text families with >=90/95 printable-ASCII coverage,
    one representative file per family (non-italic, weight closest to 400 first),
    minus the v1 held-out families. No downloads; local files only."""
    import glob as _glob

    from fontTools.ttLib import TTFont

    bad_sub = ("emoji", "color", "symbols", "math", "cjk", "music", "dingbat",
               "signlanguage", "adlam", "anatolian", "avestan", "balinese", "bamum",
               "bassa", "batak", "bhaiksuki", "bopomofo", "brahmi", "buginese", "buhid",
               "canadian", "carian", "chakma", "cham", "chorasmian", "cherokee", "coptic",
               "cuneiform", "cypriot", "deseret", "devanagari", "duployan", "egyptian",
               "elbasan", "elymaic", "ethiopic", "georgian", "glagolitic", "grantha",
               "gujarati", "gunjala", "gurmukhi", "hanifi", "hanunoo", "hatran", "hebrew",
               "imperial", "inscriptional", "javanese", "kaithi", "kannada", "kayah",
               "kharoshthi", "khitan", "khmer", "khojki", "khudawadi", "lao", "lepcha",
               "limbu", "linear", "lisu", "lycian", "lydian", "mahajani", "malayalam",
               "mandaic", "manichaean", "marchen", "masaram", "mayan", "medefaidrin",
               "meetei", "mende", "meroitic", "miao", "modi", "mongolian", "mro",
               "multani", "myanmar", "nabataean", "nandinagari", "newa", "nko", "ogham",
               "olthan", "oldhungarian", "olditalic", "oldpermic", "oldturkic", "oriya",
               "osage", "osmanya", "pahawh", "palmyrene", "paucin", "phagspa", "phoenician",
               "psalter", "rejang", "runic", "samaritan", "saurashtra", "sharada", "shavian",
               "sinhala", "sogdian", "sorasompeng", "soyombo", "sundanese", "sylotinagri",
               "syriac", "tagalog", "tagbanwa", "taile", "taitham", "taiviet", "takri",
               "tamil", "tangsa", "telugu", "thaana", "thai", "tifinagh", "tirhuta",
               "ugaritic", "vai", "vithkuqi", "wancho", "warangciti", "zanabazar", "znamenny")
    exclude_exact = {"d050000l", "standard symbols ps", "standard symbols"}
    files = []
    for pat in ("/usr/share/fonts/**/*.ttf", "/usr/share/fonts/**/*.otf",
                "/home/sehaxe/.local/share/fonts/**/*.ttf", "/home/sehaxe/.local/share/fonts/**/*.otf",
                "/home/sehaxe/.fonts/**/*.ttf", "/home/sehaxe/.fonts/**/*.otf"):
        files += _glob.glob(pat, recursive=True)
    kept: dict[str, tuple] = {}
    for p in sorted(set(files)):
        try:
            f = TTFont(p, fontNumber=0, lazy=True)
            cov = sum(1 for c in f.getBestCmap() if 32 <= c < 127)
            nm = f["name"]
            fam = (nm.getDebugName(16) or nm.getDebugName(1) or "").strip()
            os2 = f.get("OS/2")
            italic = 1 if (os2 and (os2.fsSelection & 0x01)) else 0
            weight = os2.usWeightClass if os2 else 400
            f.close()
        except Exception:  # noqa: BLE001
            continue
        if cov < 90:
            continue
        low = fam.lower()
        if low in HELDOUT_FAMILIES or any(low.startswith(h) for h in HELDOUT_FAMILIES):
            continue
        if low in exclude_exact or any(b in low.replace(" ", "") for b in bad_sub):
            continue
        score = italic * 10 + abs(weight - 400) / 100.0
        if low not in kept or score < kept[low][0]:
            kept[low] = (score, fam, p)
    pool = [(fam, p) for _, fam, p in sorted(kept.values(), key=lambda t: t[1].lower())]
    # coverage-verify held-out exclusion by family name AND file
    held_files = {Path(p).name for _, p in UNSEEN_FONTS}
    assert all(fam.lower() not in HELDOUT_FAMILIES
               and not any(fam.lower().startswith(h) for h in HELDOUT_FAMILIES) for fam, _ in pool)
    assert all(Path(p).name not in held_files for _, p in pool)
    return pool


def do_render_v4(args) -> None:
    """data_v4: SAME texts/attrs/splits as data_v3 per row; train fonts resampled
    from the expanded local pool + span-policy transforms. Eval splits copied
    byte-identical from data_v3 (comparability). Images sha differ on train."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

    src = Path(args.out_dir) / "data_v3"
    out = Path(args.out_dir) / args.data_dirname
    out.mkdir(parents=True, exist_ok=True)
    pool = build_font_pool_v4()
    print(f"v4 font pool: {len(pool)} families (held-out 9 excluded, verified)", flush=True)
    (out / "font_pool.json").write_text(json.dumps(
        [{"family": f, "path": p} for f, p in pool], indent=1))
    rows_v3 = [json.loads(l) for l in (src / "train.jsonl").open()]
    rng = random.Random(args.seed + 555)
    font_cache: dict = {}

    def get_font(path, size):
        if len(font_cache) > 300:
            font_cache.clear()
        key = (path, size)
        if key not in font_cache:
            font_cache[key] = ImageFont.truetype(path, size)
        return font_cache[key]

    paths = np.lib.format.open_memmap(out / "train_images.npy", mode="w+", dtype=np.uint8,
                                      shape=(len(rows_v3), H, W))
    labels_all = []
    rows = []
    text_changed = 0
    t0 = time.time()
    Fisher = ImageFilter
    for row in rows_v3:
        family, path = rng.choice(pool)
        font = get_font(path, row["size"])
        text = row["text"]
        while len(text) > 8 and font.getlength(text) > 480:
            if " " in text:
                cut = text.rsplit(" ", 1)[0]
                text = cut if len(cut) >= 8 else text[:-1]
            else:
                text = text[:-1]
        if text != row["text"]:
            text_changed += 1
        bg, fg = BG_FG[row["bg"]]
        ascent, descent = font.getmetrics()
        y = max(1, (H - (ascent + descent)) // 2)
        img = Image.new("L", (W, H), bg)
        ImageDraw.Draw(img).text((8, y), text, font=font, fill=fg)
        spans = []
        x_prev = 8.0
        for i in range(len(text)):
            x_next = 8.0 + font.getlength(text[:i + 1])
            spans.append([round(float(x_prev), 1), round(float(x_next), 1)])
            x_prev = x_next
        y_top, y_bot = y, y + ascent + descent
        # --- transforms with span policies (see research doc) ---
        shear = rng.uniform(-0.12, 0.12) if rng.random() < 0.30 else 0.0
        if shear:
            # content: (x,y)->(x+shear*(y-H/2), y); PIL AFFINE maps out->in (inverse)
            img = img.transform((W, H), Image.AFFINE, (1, -shear, shear * H / 2, 0, 1, 0),
                                resample=Image.BICUBIC, fillcolor=bg)
            spans = [[round(min(x + shear * (yy - H / 2) for x in (x0, x1) for yy in (y_top, y_bot)), 1),
                      round(max(x + shear * (yy - H / 2) for x in (x0, x1) for yy in (y_top, y_bot)), 1)]
                     for (x0, x1) in spans]  # exact over char box
        if row["rot"]:
            img = img.rotate(row["rot"], resample=Image.BICUBIC, fillcolor=bg)
        dark_text = bg >= 128
        r = rng.random()
        filt = "dilate" if r < 0.20 else ("erode" if r < 0.40 else "none")
        if filt == "dilate":  # spans unchanged; ink edge shift <=1px (approx)
            img = img.filter(Fisher.MinFilter(3) if dark_text else Fisher.MaxFilter(3))
        elif filt == "erode":
            img = img.filter(Fisher.MaxFilter(3) if dark_text else Fisher.MinFilter(3))
        blur = rng.uniform(0.4, 1.2) if rng.random() < 0.20 else 0.0
        if blur:  # spans unchanged; ink spread <= blur px (approx)
            img = img.filter(Fisher.GaussianBlur(blur))
        contrast = rng.uniform(0.6, 1.5) if rng.random() < 0.30 else 1.0
        if contrast != 1.0:  # spans unchanged exact (pointwise)
            img = ImageEnhance.Contrast(img).enhance(contrast)
        arr = np.asarray(img).astype(np.float32)
        if row["noise"]:
            arr = arr + np.random.default_rng(rng.randrange(2**31)).normal(0, row["noise"], arr.shape)
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        paths[row["idx"]] = arr
        labels_all.append(strip_labels_for(text, spans, row["rot"], y_top, y_bot))
        new_row = dict(row)
        new_row.update(text=text, font_family=family, font_file=Path(path).name, spans=spans,
                       transforms=dict(shear=round(shear, 3), filter=filt,
                                       blur=round(blur, 2), contrast=round(contrast, 2)))
        rows.append(new_row)
    paths.flush()
    np.save(out / "train_strip_labels.npy",
            np.array(labels_all, dtype=np.int16).reshape(len(rows), W // 8))
    with (out / "train.jsonl").open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    for split in ("eval_seen", "eval_unseen"):
        for suf in ("_images.npy", ".jsonl", "_strip_labels.npy"):
            shutil.copyfile(src / f"{split}{suf}", out / f"{split}{suf}")
    meta = dict(source="data_v3", pool_families=len(pool),
                pool_list=[f for f, _ in pool], heldout_excluded=sorted(HELDOUT_FAMILIES),
                train_n=len(rows), eval_n=512, texts_changed_by_fit=text_changed,
                eval_byte_identical_to_v3=True, seed=args.seed,
                transforms=dict(shear="30% U(-0.12,0.12), spans exact recomputed",
                                stroke="20% dilate + 20% erode Min/MaxFilter3, spans unchanged (<=1px)",
                                blur="20% U(0.4,1.2), spans unchanged", contrast="30% U(0.6,1.5), spans unchanged exact"))
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"render_v4 train: {len(rows)} in {time.time()-t0:.0f}s, texts changed by fit: {text_changed}, "
          f"-> {out}", flush=True)


# ------------------------------------------------------------------ CER helper

def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def score(preds: list[str], refs: list[str]) -> dict:
    exact = sum(p == r for p, r in zip(preds, refs))
    cer = sum(edit_distance(p, r) for p, r in zip(preds, refs)) / max(1, sum(len(r) for r in refs))
    return dict(n=len(refs), exact=exact, exact_pct=round(100 * exact / len(refs), 2),
                cer=round(cer, 4))


# ----------------------------------------------------------------- tesseract arm

def do_tesseract(args) -> None:
    """Baseline ONLY (never used by the model). Same held-out line images, psm 7."""
    out = Path(args.out_dir)
    tess = shutil.which("tesseract")
    results = {}
    if not tess:
        results["available"] = False
        (out / "tesseract.json").write_text(json.dumps(results, indent=1))
        print("tesseract: NOT AVAILABLE on this system (binary not found)", flush=True)
        return
    ver = subprocess.run([tess, "--version"], capture_output=True, text=True).stdout.splitlines()[0]
    for split, sub in (("eval_seen", "tess_seen"), ("eval_unseen", "tess_unseen")):
        rows = [json.loads(l) for l in (out / "data" / f"{split}.jsonl").open()]
        rows = rows[:256]

        def run_one(row):
            png = out / "data" / sub / f"{split}_{row['idx']:04d}.png"
            r = subprocess.run([tess, str(png), "stdout", "--psm", "7", "-l", "eng"],
                               capture_output=True, text=True)
            return r.stdout.strip()

        with ThreadPoolExecutor(max_workers=4) as ex:
            preds = list(ex.map(run_one, rows))
        results[split] = {**score(preds, [r["text"] for r in rows]),
                          "examples": [{"ref": r["text"], "pred": p}
                                       for r, p in list(zip(rows, preds))[:10]]}
        print(f"tesseract {split}: {results[split]}", flush=True)
    results["available"] = True
    results["version"] = ver
    results["config"] = "tesseract <png> stdout --psm 7 -l eng (single line), first 256 per split"
    (out / "tesseract.json").write_text(json.dumps(results, indent=1))


# ------------------------------------------------------------------- model side

def build_model(torch, nn, mode, strip_w, d, layers, heads, ff):
    F = torch.nn.functional

    class Block(nn.Module):
        """Pre-norm block, manual SDPA (nn.TransformerEncoder fastpath is off with
        norm_first+mask, and was ~3x slower under CPU contention)."""
        def __init__(self):
            super().__init__()
            self.h = heads
            self.dh = d // heads
            self.n1 = nn.LayerNorm(d)
            self.qkv = nn.Linear(d, 3 * d)
            self.proj = nn.Linear(d, d)
            self.n2 = nn.LayerNorm(d)
            self.m1 = nn.Linear(d, ff)
            self.m2 = nn.Linear(ff, d)

        def _qkv(self, x):
            b, l, _ = x.shape
            qkv = self.qkv(x).view(b, l, 3, self.h, self.dh)
            return (qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2),
                    qkv[:, :, 2].transpose(1, 2))

        def _mlp(self, x):
            return x + self.m2(F.gelu(self.m1(self.n2(x))))

        def full(self, x, pad_mask=None):
            b, l, _ = x.shape
            q, k, v = self._qkv(self.n1(x))
            if pad_mask is None:
                a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                # causal AND not-pad keys (attn_mask alone would let tokens peek ahead)
                causal = torch.ones(l, l, dtype=torch.bool, device=x.device).tril()
                allowed = causal[None, None] & (~pad_mask[:, None, None, :])
                a = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
            x = x + self.proj(a.transpose(1, 2).reshape(b, l, -1))
            return self._mlp(x)

        def prefill(self, x):
            b, l, _ = x.shape
            q, k, v = self._qkv(self.n1(x))
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.proj(a.transpose(1, 2).reshape(b, l, -1))
            return self._mlp(x), (k, v)

        def step(self, x, cache):
            kc, vc = cache
            q, k, v = self._qkv(self.n1(x))
            k = torch.cat([kc, k], dim=2)
            v = torch.cat([vc, v], dim=2)
            a = F.scaled_dot_product_attention(q, k, v)
            x = x + self.proj(a.transpose(1, 2).reshape(x.shape[0], 1, -1))
            return self._mlp(x), (k, v)

    class Reader(nn.Module):
        def __init__(self):
            super().__init__()
            self.mode = mode
            self.d = d
            if mode == "strip":
                self.n_img = W // strip_w
                self.in_proj = nn.Linear(H * strip_w, d)
            else:  # patch16 grid
                self.n_img = (H // 16) * (W // 16)
                self.in_proj = nn.Linear(16 * 16, d)
            self.pos = nn.Embedding(self.n_img + MAX_TEXT + 2, d)
            self.tok = nn.Embedding(VOCAB, d)
            self.blocks = nn.ModuleList(Block() for _ in range(layers))
            self.norm = nn.LayerNorm(d)
            self.head = nn.Linear(d, VOCAB)
            self.ctc_head = nn.Linear(d, VOCAB)  # aux CTC head on image positions (blank=PAD)

        def image_tokens(self, x):  # x: (B,1,H,W) float in [-1,1]
            b = x.shape[0]
            if self.mode == "strip":
                s = W // self.n_img
                t = x[:, 0].view(b, H, self.n_img, s).permute(0, 2, 1, 3)
                t = t.reshape(b, self.n_img, H * s)
            else:
                t = x[:, 0].view(b, H // 16, 16, W // 16, 16).permute(0, 1, 3, 2, 4)
                t = t.reshape(b, self.n_img, 256)
            return self.in_proj(t)

        def hidden(self, img, ids, pad_mask=None):
            seq = torch.cat([self.image_tokens(img), self.tok(ids)], dim=1)
            pos = torch.arange(seq.shape[1], device=seq.device).unsqueeze(0)
            seq = seq + self.pos(pos)
            for bl in self.blocks:
                seq = bl.full(seq, pad_mask)
            return self.norm(seq)

        def forward(self, img, ids, pad_mask=None):
            return self.head(self.hidden(img, ids, pad_mask))

        def forward_with_ctc(self, img, ids, pad_mask=None):
            h = self.hidden(img, ids, pad_mask)
            return self.head(h), self.ctc_head(h[:, :self.n_img])

        def prefill(self, img, first_id):
            b = img.shape[0]
            ids = torch.full((b, 1), first_id, dtype=torch.long, device=img.device)
            seq = torch.cat([self.image_tokens(img), self.tok(ids)], dim=1)
            pos = torch.arange(seq.shape[1], device=seq.device).unsqueeze(0)
            seq = seq + self.pos(pos)
            caches = []
            for bl in self.blocks:
                seq, c = bl.prefill(seq)
                caches.append(c)
            return self.head(self.norm(seq[:, -1])), caches

        def step(self, caches, token_ids, pos_index):
            x = self.tok(token_ids).unsqueeze(1)
            x = x + self.pos(torch.tensor([[pos_index]], device=x.device))
            new_caches = []
            for bl, c in zip(self.blocks, caches):
                x, c = bl.step(x, c)
                new_caches.append(c)
            return self.head(self.norm(x))[:, 0], new_caches

    return Reader()


def encode_text(text: str) -> list[int]:
    return [3 + (ord(c) - 32) for c in text]


def decode_ids(ids: list[int]) -> str:
    return "".join(chr(i - 3 + 32) for i in ids if 3 <= i < VOCAB)


def load_split(data_dir: Path, name: str):
    import numpy as np

    rows = [json.loads(l) for l in (data_dir / f"{name}.jsonl").open()]
    imgs = np.load(data_dir / f"{name}_images.npy", mmap_mode="r")
    return rows, imgs


def greedy_decode(torch, model, imgs_np, idxs, max_len=48):
    """KV-cache greedy decode (prefill image+BOS once, then one token per step)."""
    preds = []
    with torch.no_grad():
        for s in range(0, len(idxs), 128):
            chunk = idxs[s:s + 128]
            x = torch.tensor(imgs_np[chunk], dtype=torch.float32).unsqueeze(1)
            x = x / 127.5 - 1.0
            logits, caches = model.prefill(x, BOS)
            pos_index = model.n_img + 1
            done = [False] * len(chunk)
            out = [[] for _ in chunk]
            for _ in range(max_len):
                nxt = logits.argmax(-1).tolist()
                feed = []
                for j, t in enumerate(nxt):
                    if done[j]:
                        feed.append(EOS)
                    elif t == EOS:
                        done[j] = True
                        feed.append(EOS)
                    else:
                        out[j].append(t)
                        feed.append(t)
                if all(done):
                    break
                logits, caches = model.step(caches, torch.tensor(feed, dtype=torch.long), pos_index)
                pos_index += 1
            preds.extend(decode_ids(o) for o in out)
    return preds


def eval_split(torch, model, rows, imgs, idxs, tag):
    preds = greedy_decode(torch, model, imgs, idxs)
    refs = [rows[i]["text"] for i in idxs]
    r = score(preds, refs)
    per_fam: dict[str, list] = {}
    for i, p in zip(idxs, preds):
        per_fam.setdefault(rows[i]["font_family"], []).append(p == rows[i]["text"])
    r["per_family_exact_pct"] = {k: round(100 * sum(v) / len(v), 1) for k, v in sorted(per_fam.items())}
    print(f"  eval {tag}: exact {r['exact']}/{r['n']} ({r['exact_pct']}%) CER {r['cer']} "
          f"ex={[(refs[i][:24], preds[i][:24]) for i in range(min(2, len(preds)))]}", flush=True)
    return r, preds[:5]


# ----------------------------------------------------------------- xattn reader (v2)
# Cross-attention / CTC-primary reader (OCR v2). Encoder: NON-causal (bidirectional)
# self-attention over the 64 strip tokens. Decoder: causal self-attention over chars
# only + cross-attention to ALL encoder outputs at every layer. CTC loss is PRIMARY
# (weight --ctc-weight, default 1.0) on encoder outputs over the strip-time axis:
# alignment assumption = monotonic left-to-right, each char occupies a contiguous
# span of strips, blanks/repeats allowed (standard CTC collapse recovers the text;
# same strip->char mapping as the v1 CTC aux). AR decoder CE is SECONDARY
# (--ce-weight, default 0.5). Headline decode = CTC greedy collapse; AR greedy
# reported alongside.

def build_model_xattn(torch, nn, strip_w, d, enc_layers, dec_layers, heads, ff, span_aux=False):
    F = torch.nn.functional
    n_img = W // strip_w

    class EncBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.h = heads; self.dh = d // heads
            self.n1 = nn.LayerNorm(d); self.qkv = nn.Linear(d, 3 * d); self.proj = nn.Linear(d, d)
            self.n2 = nn.LayerNorm(d); self.m1 = nn.Linear(d, ff); self.m2 = nn.Linear(ff, d)

        def forward(self, x):
            b, l, _ = x.shape
            qkv = self.qkv(self.n1(x)).view(b, l, 3, self.h, self.dh)
            q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v)  # no causal mask: bidirectional over strips
            x = x + self.proj(a.transpose(1, 2).reshape(b, l, -1))
            return x + self.m2(F.gelu(self.m1(self.n2(x))))

    class DecBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.h = heads; self.dh = d // heads
            self.n1 = nn.LayerNorm(d); self.qkv = nn.Linear(d, 3 * d); self.proj = nn.Linear(d, d)
            self.n2 = nn.LayerNorm(d)
            self.qp = nn.Linear(d, d); self.kp = nn.Linear(d, d); self.vp = nn.Linear(d, d); self.op = nn.Linear(d, d)
            self.n3 = nn.LayerNorm(d); self.m1 = nn.Linear(d, ff); self.m2 = nn.Linear(ff, d)

        def _split(self, t, b, l):
            return t.view(b, l, self.h, self.dh).transpose(1, 2)

        def forward(self, x, enc, pad_mask=None):
            b, l, _ = x.shape
            qkv = self.qkv(self.n1(x)).view(b, l, 3, self.h, self.dh)
            q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
            if pad_mask is None:
                a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                causal = torch.ones(l, l, dtype=torch.bool, device=x.device).tril()
                allowed = causal[None, None] & (~pad_mask[:, None, None, :])
                a = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
            x = x + self.proj(a.transpose(1, 2).reshape(b, l, -1))
            h = self.n2(x)
            qc = self._split(self.qp(h), b, l)
            kc = self._split(self.kp(enc), b, enc.shape[1])
            vc = self._split(self.vp(enc), b, enc.shape[1])
            a = F.scaled_dot_product_attention(qc, kc, vc)  # cross-attn: all strips, every layer
            x = x + self.op(a.transpose(1, 2).reshape(b, l, -1))
            return x + self.m2(F.gelu(self.m1(self.n3(x))))

    class ReaderX(nn.Module):
        def __init__(self):
            super().__init__()
            self.n_img = n_img; self.d = d
            self.in_proj = nn.Linear(H * strip_w, d)
            self.enc_pos = nn.Embedding(n_img + 2, d)
            self.enc = nn.ModuleList(EncBlock() for _ in range(enc_layers))
            self.enc_norm = nn.LayerNorm(d)
            self.ctc_head = nn.Linear(d, VOCAB)
            self.strip_head = nn.Linear(d, VOCAB) if span_aux else None  # v3 char-span aux head
            self.tok = nn.Embedding(VOCAB, d)
            self.dec_pos = nn.Embedding(MAX_TEXT + 2, d)
            self.dec = nn.ModuleList(DecBlock() for _ in range(dec_layers))
            self.dec_norm = nn.LayerNorm(d)
            self.head = nn.Linear(d, VOCAB)

        def image_tokens(self, x):
            b = x.shape[0]
            t = x[:, 0].view(b, H, self.n_img, strip_w).permute(0, 2, 1, 3)
            return self.in_proj(t.reshape(b, self.n_img, H * strip_w))

        def encode(self, img):
            seq = self.image_tokens(img) + self.enc_pos(
                torch.arange(self.n_img, device=img.device).unsqueeze(0))
            for bl in self.enc:
                seq = bl(seq)
            return self.enc_norm(seq)

        def decode(self, enc, ids, pad_mask=None):
            seq = self.tok(ids) + self.dec_pos(
                torch.arange(ids.shape[1], device=ids.device).unsqueeze(0))
            for bl in self.dec:
                seq = bl(seq, enc, pad_mask)
            return self.head(self.dec_norm(seq))

    return ReaderX()


def ctc_collapse(raw_ids: list[int]) -> list[int]:
    out, prev = [], None
    for i in raw_ids:
        if i != prev and i >= 3:
            out.append(i)
        prev = i
    return out


def ctc_greedy_decode(torch, model, imgs_np, idxs, device):
    preds = []
    with torch.no_grad():
        for s in range(0, len(idxs), 128):
            chunk = idxs[s:s + 128]
            x = torch.tensor(imgs_np[chunk], dtype=torch.float32).unsqueeze(1).to(device) / 127.5 - 1.0
            am = model.ctc_head(model.encode(x)).argmax(-1).tolist()
            preds.extend(decode_ids(ctc_collapse(r)) for r in am)
    return preds


def ar_greedy_decode_x(torch, model, imgs_np, idxs, device, max_len=48):
    preds = []
    with torch.no_grad():
        for s in range(0, len(idxs), 128):
            chunk = idxs[s:s + 128]
            x = torch.tensor(imgs_np[chunk], dtype=torch.float32).unsqueeze(1).to(device) / 127.5 - 1.0
            enc = model.encode(x)
            cur = [[BOS] for _ in chunk]
            done = [False] * len(chunk)
            out = [[] for _ in chunk]
            for _ in range(max_len):
                ids = torch.tensor(cur, dtype=torch.long, device=device)
                nxt = model.decode(enc, ids)[:, -1, :].argmax(-1).tolist()
                for j, t in enumerate(nxt):
                    if done[j]:
                        cur[j].append(EOS)
                    elif t == EOS:
                        done[j] = True; cur[j].append(EOS)
                    else:
                        out[j].append(t); cur[j].append(t)
                if all(done):
                    break
            preds.extend(decode_ids(o) for o in out)
    return preds


def eval_split_xattn(torch, model, rows, imgs, idxs, tag, device, strip_labels=None):
    refs = [rows[i]["text"] for i in idxs]
    res = {}
    if strip_labels is not None and getattr(model, "strip_head", None) is not None:
        import numpy as _np
        correct = total = 0
        with torch.no_grad():
            for s in range(0, len(idxs), 128):
                chunk = idxs[s:s + 128]
                x = torch.tensor(imgs[chunk], dtype=torch.float32).unsqueeze(1).to(device) / 127.5 - 1.0
                pred = model.strip_head(model.encode(x)).argmax(-1).cpu().numpy()
                lab = _np.asarray(strip_labels[chunk])
                correct += int((pred == lab).sum()); total += lab.size
        acc = round(100 * correct / max(1, total), 2)
        res["strip"] = dict(acc_pct=acc, n_strips=total)
        print(f"  eval {tag}/stripCE: acc {acc}% ({correct}/{total} strips)", flush=True)
    for name, fn in (("ctc", ctc_greedy_decode), ("ar", ar_greedy_decode_x)):
        preds = fn(torch, model, imgs, idxs, device) if name == "ar" else fn(torch, model, imgs, idxs, device)
        r = score(preds, refs)
        per_fam: dict[str, list] = {}
        for i, p in zip(idxs, preds):
            per_fam.setdefault(rows[i]["font_family"], []).append(p == rows[i]["text"])
        r["per_family_exact_pct"] = {k: round(100 * sum(v) / len(v), 1) for k, v in sorted(per_fam.items())}
        res[name] = r
        print(f"  eval {tag}/{name}: exact {r['exact']}/{r['n']} ({r['exact_pct']}%) CER {r['cer']} "
              f"ex={[(refs[i][:24], preds[i][:24]) for i in range(min(2, len(preds)))]}", flush=True)
    return res


def do_train_xattn(args) -> None:
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_index)  # pinned at launch; re-verify free first
    import numpy as np
    import torch
    import torch.nn as nn

    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    data_dir = Path(args.out_dir) / args.data_dirname
    if not (data_dir / "train_images.npy").exists():
        try:
            import PIL  # noqa: F401
        except ImportError:
            print("data missing + no PIL here; spawning render under /usr/bin/python3", flush=True)
            subprocess.run(["/usr/bin/python3", str(Path(__file__).resolve()), "--render-only",
                            "--out-dir", args.out_dir, "--data-dirname", args.data_dirname,
                            "--train-n", str(args.train_n),
                            "--eval-n", str(args.eval_n), "--seed", str(args.seed)], check=True)
    train_rows, train_imgs = load_split(data_dir, "train")
    seen_rows, seen_imgs = load_split(data_dir, "eval_seen")
    unseen_rows, unseen_imgs = load_split(data_dir, "eval_unseen")
    span_labels = None
    if args.span_weight > 0:
        span_labels = {n: np.load(data_dir / f"{n}_strip_labels.npy")
                       for n in ("train", "eval_seen", "eval_unseen")}
        print(f"span aux: strip labels loaded {span_labels['train'].shape}", flush=True)
    meta = json.loads((data_dir / "meta.json").read_text())
    print(f"data: train {len(train_rows)} seen-eval {len(seen_rows)} unseen-eval {len(unseen_rows)} "
          f"device={device}", flush=True)
    model = build_model_xattn(torch, nn, args.strip_width, args.d_model, args.enc_layers,
                              args.dec_layers, args.heads, args.ff,
                              span_aux=args.span_weight > 0).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model xattn: strip={args.strip_width} d={args.d_model} enc_layers={args.enc_layers} "
          f"dec_layers={args.dec_layers} heads={args.heads} ff={args.ff} params={n_params:,} "
          f"ctc_w={args.ctc_weight} ce_w={args.ce_weight} span_w={args.span_weight} "
          f"align=monotonic CTC over 64 strips", flush=True)
    if args.init_from:
        ck = torch.load(args.init_from, weights_only=True)
        model.load_state_dict(ck["model"])
        print(f"init from {args.init_from} (step {ck.get('step')})", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / max(1, args.warmup)
        t = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, t))))

    pools = {st: np.array([r["idx"] for r in train_rows if r["stage"] == st], dtype=np.int64)
             for st in ("easy", "medium", "hard")}
    pools["easy_medium"] = np.concatenate([pools["easy"], pools["medium"]])
    pools["all"] = np.arange(len(train_rows), dtype=np.int64)
    print("pools: " + ", ".join(f"{k}={len(v)}" for k, v in pools.items()), flush=True)
    rng = np.random.default_rng(args.seed + 7)
    curve = []
    run_loss, run_n = 0.0, 0
    t0 = time.time()
    model.train()
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        if args.arm == "curriculum":
            f = step / max(1, args.steps)
            pool = pools["easy"] if f < 1 / 3 else (pools["easy_medium"] if f < 2 / 3 else pools["all"])
        else:
            pool = pools["all"]
        idxs = rng.choice(pool, size=args.batch, replace=False)
        texts = [train_rows[i]["text"] for i in idxs]
        maxlen = max(len(t) for t in texts) + 1
        ids = torch.full((args.batch, maxlen), PAD, dtype=torch.long)
        tgt = torch.full((args.batch, maxlen), -100, dtype=torch.long)
        for j, t in enumerate(texts):
            e = encode_text(t)
            ids[j, 0] = BOS
            ids[j, 1:1 + len(e)] = torch.tensor(e)
            tgt[j, :len(e)] = torch.tensor(e)
            tgt[j, len(e)] = EOS
        if args.input_corrupt > 0:  # same 15% input corruption as v1 (decoder inputs only; CTC targets clean)
            cmask = torch.rand_like(ids.float()) < args.input_corrupt
            cmask[:, 0] = False
            ids = torch.where(cmask & (ids != PAD), PAD, ids)
        pad_dec = ids == PAD
        img = torch.tensor(np.asarray(train_imgs[idxs]), dtype=torch.float32).unsqueeze(1) / 127.5 - 1.0
        img, ids_d, tgt_d, pad_d = img.to(device), ids.to(device), tgt.to(device), pad_dec.to(device)
        enc = model.encode(img)
        ctc_logits = model.ctc_head(enc)
        dec_logits = model.decode(enc, ids_d, pad_d)
        loss_ar = nn.functional.cross_entropy(dec_logits.reshape(-1, VOCAB), tgt_d.reshape(-1), ignore_index=-100)
        enc_t = [encode_text(t) for t in texts]
        ctgt = torch.zeros((args.batch, max(len(e) for e in enc_t)), dtype=torch.long)
        for j, e in enumerate(enc_t):
            ctgt[j, :len(e)] = torch.tensor(e)
        loss_ctc = nn.functional.ctc_loss(
            ctc_logits.log_softmax(-1).transpose(0, 1), ctgt.to(device),
            torch.full((args.batch,), model.n_img, dtype=torch.long, device=device),
            torch.tensor([len(e) for e in enc_t], dtype=torch.long, device=device),
            blank=PAD, zero_infinity=True)
        loss = args.ctc_weight * loss_ctc + args.ce_weight * loss_ar
        loss_span = torch.zeros((), device=device)
        if args.span_weight > 0:
            slab = torch.tensor(span_labels["train"][idxs], dtype=torch.long, device=device)
            loss_span = nn.functional.cross_entropy(
                model.strip_head(enc).reshape(-1, VOCAB), slab.reshape(-1))
            loss = loss + args.span_weight * loss_span
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run_loss += loss.item(); run_n += 1
        if (step + 1) % 50 == 0:
            el = time.time() - t0
            print(f"step {step+1}/{args.steps} loss {run_loss/max(1,run_n):.3f} "
                  f"(ctc {loss_ctc.item():.2f} ar {loss_ar.item():.2f} span {loss_span.item():.2f}) lr {lr_at(step):.2e} "
                  f"elapsed {el:.0f}s ({(step+1)/el:.2f} st/s)", flush=True)
            run_loss, run_n = 0.0, 0
        if args.eval_every and (step + 1) % args.eval_every == 0 and step + 1 < args.steps:
            model.eval()
            rs = eval_split_xattn(torch, model, seen_rows, seen_imgs, list(range(128)), "seen128", device,
                                  span_labels["eval_seen"] if span_labels else None)
            ru = eval_split_xattn(torch, model, unseen_rows, unseen_imgs, list(range(128)), "unseen128", device,
                                  span_labels["eval_unseen"] if span_labels else None)
            curve.append(dict(step=step + 1, seen128=rs, unseen128=ru))
            _tag = f"xattn-{args.arm}" + (f"_{args.variant}" if args.variant else ("_v3" if args.span_weight > 0 else "")) + ("-cont" if args.init_from else "")
            torch.save(dict(model=model.state_dict(), step=step + 1, arch="xattn",
                            strip_width=args.strip_width, d=args.d_model,
                            enc_layers=args.enc_layers, dec_layers=args.dec_layers,
                            heads=args.heads, ff=args.ff, params=n_params),
                       Path(args.out_dir) / f"ckpt-{_tag}-latest.pt")
            print(f"  saved ckpt-{_tag}-latest.pt at step {step+1}", flush=True)
            model.train()
    wall = time.time() - t0
    model.eval()
    rs = eval_split_xattn(torch, model, seen_rows, seen_imgs, list(range(len(seen_rows))), "seenALL", device,
                          span_labels["eval_seen"] if span_labels else None)
    ru = eval_split_xattn(torch, model, unseen_rows, unseen_imgs, list(range(len(unseen_rows))), "unseenALL", device,
                          span_labels["eval_unseen"] if span_labels else None)
    tag = f"xattn-{args.arm}" + (f"_{args.variant}" if args.variant else ("_v3" if args.span_weight > 0 else "")) + ("-cont" if args.init_from else "")
    out_dir = Path(args.out_dir)
    torch.save(dict(model=model.state_dict(), step=args.steps, arch="xattn",
                    strip_width=args.strip_width, d=args.d_model, enc_layers=args.enc_layers,
                    dec_layers=args.dec_layers, heads=args.heads, ff=args.ff, params=n_params),
               out_dir / f"ckpt-{tag}.pt")
    dev_name = (torch.cuda.get_device_name(0) if device.type == "cuda" else f"cpu threads={args.threads}")
    result = dict(arch="xattn", arm=args.arm, strip_width=args.strip_width, d_model=args.d_model,
                  enc_layers=args.enc_layers, dec_layers=args.dec_layers, heads=args.heads, ff=args.ff,
                  params=n_params, steps=args.steps, batch=args.batch, lr=args.lr,
                  ctc_weight=args.ctc_weight, ce_weight=args.ce_weight, span_weight=args.span_weight, variant=args.variant,
                  strip_label_rule="per-strip primary (non-space) char by max pixel overlap from renderer spans; no overlap -> blank(PAD)",
                  alignment="monotonic CTC over strip-time axis (64 strips); chars = contiguous spans, blanks/repeats collapsed",
                  encoder_causality="bidirectional (non-causal) over strips",
                  decoder="causal over chars + cross-attention to all encoder outputs every layer",
                  init_from=args.init_from, input_corrupt=args.input_corrupt,
                  device=f"{device} ({dev_name})", train_lines=len(train_rows),
                  train_families=meta.get("train_families", meta.get("pool_list", [])),
                  unseen_families=meta.get("unseen_families", meta.get("heldout_excluded", [])),
                  pools={k: len(v) for k, v in pools.items()}, wall_s=round(wall, 1), curve=curve,
                  headline_decode="ctc_greedy", final_seen=rs, final_unseen=ru)
    (out_dir / f"result-{tag}.json").write_text(json.dumps(result, indent=1))
    print(f"DONE {tag}: CTC seen {rs['ctc']['exact_pct']}% CER {rs['ctc']['cer']} "
          f"unseen {ru['ctc']['exact_pct']}% CER {ru['ctc']['cer']} | "
          f"AR seen {rs['ar']['exact_pct']}% CER {rs['ar']['cer']} unseen {ru['ar']['exact_pct']}% CER {ru['ar']['cer']} "
          f"| wall {wall:.0f}s", flush=True)


def do_train(args) -> None:
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""  # avoid cuda-accelerator OOM in optimizer health check
    import numpy as np
    import torch
    import torch.nn as nn

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    data_dir = Path(args.out_dir) / "data"
    if not (data_dir / "train_images.npy").exists():
        if "PIL" not in sys.modules:
            try:
                import PIL  # noqa: F401
            except ImportError:
                print("data missing + no PIL here; spawning render under /usr/bin/python3", flush=True)
                cmd = ["/usr/bin/python3", str(Path(__file__).resolve()), "--render-only",
                       "--out-dir", args.out_dir, "--train-n", str(args.train_n),
                       "--eval-n", str(args.eval_n), "--seed", str(args.seed)]
                subprocess.run(cmd, check=True)
    train_rows, train_imgs = load_split(data_dir, "train")
    seen_rows, seen_imgs = load_split(data_dir, "eval_seen")
    unseen_rows, unseen_imgs = load_split(data_dir, "eval_unseen")
    meta = json.loads((data_dir / "meta.json").read_text())
    print(f"data: train {len(train_rows)} seen-eval {len(seen_rows)} unseen-eval {len(unseen_rows)}", flush=True)

    model = build_model(torch, nn, args.mode, args.strip_width, args.d_model,
                        args.layers, args.heads, args.ff)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: mode={args.mode} strip={args.strip_width} d={args.d_model} "
          f"layers={args.layers} heads={args.heads} ff={args.ff} params={n_params:,}", flush=True)
    if args.init_from:
        ck = torch.load(args.init_from, weights_only=True)
        model.load_state_dict(ck["model"])
        print(f"init from {args.init_from} (step {ck.get('step')})", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / max(1, args.warmup)
        t = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, t))))

    pools = {st: np.array([r["idx"] for r in train_rows if r["stage"] == st], dtype=np.int64)
             for st in ("easy", "medium", "hard")}
    pools["easy_medium"] = np.concatenate([pools["easy"], pools["medium"]])
    pools["all"] = np.arange(len(train_rows), dtype=np.int64)
    print("pools: " + ", ".join(f"{k}={len(v)}" for k, v in pools.items()), flush=True)

    rng = np.random.default_rng(args.seed + 7)
    probe_n = 128
    seen_probe = list(range(probe_n)); unseen_probe = list(range(probe_n))
    curve = []
    run_loss, run_n = 0.0, 0
    t0 = time.time()
    model.train()
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        if args.arm == "curriculum":
            f = step / max(1, args.steps)
            pool = pools["easy"] if f < 1/3 else (pools["easy_medium"] if f < 2/3 else pools["all"])
        else:
            pool = pools["all"]
        idxs = rng.choice(pool, size=args.batch, replace=False)
        texts = [train_rows[i]["text"] for i in idxs]
        maxlen = max(len(t) for t in texts) + 1
        ids = torch.full((args.batch, maxlen), PAD, dtype=torch.long)
        tgt = torch.full((args.batch, maxlen), -100, dtype=torch.long)
        for j, t in enumerate(texts):
            e = encode_text(t)
            ids[j, 0] = BOS
            ids[j, 1:1 + len(e)] = torch.tensor(e)
            tgt[j, :len(e)] = torch.tensor(e)
            tgt[j, len(e)] = EOS
        if args.input_corrupt > 0:
            # corrupt INPUT chars (targets intact): prefix LM cannot be trusted, forces image use
            cmask = torch.rand_like(ids.float()) < args.input_corrupt
            cmask[:, 0] = False
            ids = torch.where(cmask & (ids != PAD), PAD, ids)
        pad_mask = torch.zeros((args.batch, model.n_img + maxlen), dtype=torch.bool)
        pad_mask[:, model.n_img:] = ids == PAD
        img = torch.tensor(np.asarray(train_imgs[idxs]), dtype=torch.float32).unsqueeze(1) / 127.5 - 1.0
        if args.ctc_aux > 0:
            logits, ctc_logits = model.forward_with_ctc(img, ids, pad_mask)
        else:
            logits = model(img, ids, pad_mask)
        loss = nn.functional.cross_entropy(
            logits[:, model.n_img:, :].reshape(-1, VOCAB), tgt.reshape(-1), ignore_index=-100)
        if args.ctc_aux > 0:
            enc = [encode_text(t) for t in texts]
            ctgt = torch.zeros((args.batch, max(len(e) for e in enc)), dtype=torch.long)
            for j, e in enumerate(enc):
                ctgt[j, :len(e)] = torch.tensor(e)
            loss_ctc = nn.functional.ctc_loss(
                ctc_logits.log_softmax(-1).transpose(0, 1), ctgt,
                torch.full((args.batch,), model.n_img, dtype=torch.long),
                torch.tensor([len(e) for e in enc], dtype=torch.long),
                blank=PAD, zero_infinity=True)
            loss = loss + args.ctc_aux * loss_ctc
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run_loss += loss.item(); run_n += 1
        if (step + 1) % 50 == 0:
            el = time.time() - t0
            print(f"step {step+1}/{args.steps} loss {run_loss/max(1,run_n):.3f} "
                  f"lr {lr_at(step):.2e} elapsed {el:.0f}s ({(step+1)/el:.2f} st/s)", flush=True)
            run_loss, run_n = 0.0, 0
        if args.eval_every and (step + 1) % args.eval_every == 0 and step + 1 < args.steps:
            model.eval()
            rs, _ = eval_split(torch, model, seen_rows, seen_imgs, seen_probe, "seen128")
            ru, _ = eval_split(torch, model, unseen_rows, unseen_imgs, unseen_probe, "unseen128")
            curve.append(dict(step=step + 1, seen128=rs, unseen128=ru))
            _tag = args.arm if args.mode == "strip" else f"{args.arm}-{args.mode}{args.strip_width}"
            torch.save(dict(model=model.state_dict(), step=step + 1, mode=args.mode,
                            strip_width=args.strip_width, d=args.d_model, layers=args.layers,
                            heads=args.heads, ff=args.ff, params=n_params),
                       Path(args.out_dir) / f"ckpt-{_tag}-latest.pt")
            print(f"  saved ckpt-{_tag}-latest.pt at step {step+1}", flush=True)
            model.train()

    wall = time.time() - t0
    model.eval()
    all_seen = list(range(len(seen_rows))); all_unseen = list(range(len(unseen_rows)))
    rs, ex_s = eval_split(torch, model, seen_rows, seen_imgs, all_seen, "seenALL")
    ru, ex_u = eval_split(torch, model, unseen_rows, unseen_imgs, all_unseen, "unseenALL")
    tag = args.arm if args.mode == "strip" else f"{args.arm}-{args.mode}{args.strip_width}"
    if args.init_from:
        tag += "-cont"
    out_dir = Path(args.out_dir)
    ckpt = dict(model=model.state_dict(), step=args.steps, mode=args.mode,
                strip_width=args.strip_width, d=args.d_model, layers=args.layers,
                heads=args.heads, ff=args.ff, params=n_params)
    torch.save(ckpt, out_dir / f"ckpt-{tag}.pt")
    result = dict(arm=args.arm, mode=args.mode, strip_width=args.strip_width,
                  d_model=args.d_model, layers=args.layers, heads=args.heads, ff=args.ff,
                  params=n_params, steps=args.steps, batch=args.batch, lr=args.lr,
                  init_from=args.init_from, input_corrupt=args.input_corrupt, ctc_aux=args.ctc_aux,
                  device=f"cpu threads={args.threads}",
                  train_lines=len(train_rows), train_families=meta["train_families"],
                  unseen_families=meta["unseen_families"], pools={k: len(v) for k, v in pools.items()},
                  wall_s=round(wall, 1), curve=curve,
                  final_seen=rs, final_unseen=ru,
                  examples_seen=ex_s, examples_unseen=ex_u)
    (out_dir / f"result-{tag}.json").write_text(json.dumps(result, indent=1))
    print(f"DONE {tag}: seen exact {rs['exact_pct']}% CER {rs['cer']} | "
          f"unseen exact {ru['exact_pct']}% CER {ru['cer']} | wall {wall:.0f}s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--render-only", action="store_true")
    p.add_argument("--tesseract", action="store_true", help="run tesseract baseline only")
    p.add_argument("--arm", choices=["shuffled", "curriculum"], default="shuffled")
    p.add_argument("--mode", choices=["strip", "patch"], default="strip")
    p.add_argument("--strip-width", type=int, default=8)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--ff", type=int, default=768)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--train-n", type=int, default=16000)
    p.add_argument("--eval-n", type=int, default=512)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--input-corrupt", type=float, default=0.15)
    p.add_argument("--ctc-aux", type=float, default=0.0, help="weight of CTC aux loss on image-token positions")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--arch", choices=["prefix", "xattn"], default="prefix")
    p.add_argument("--enc-layers", type=int, default=2)
    p.add_argument("--dec-layers", type=int, default=2)
    p.add_argument("--ctc-weight", type=float, default=1.0)
    p.add_argument("--ce-weight", type=float, default=0.5)
    p.add_argument("--gpu-index", type=int, default=1, help="physical GPU to pin via CUDA_VISIBLE_DEVICES (verify free <2GiB first)")
    p.add_argument("--data-dirname", default="data")
    p.add_argument("--span-weight", type=float, default=0.0, help="char-span stripCE aux weight (v3); 0=off")
    p.add_argument("--render-v4", action="store_true", help="render data_v4 (expanded fonts + transforms) from data_v3")
    p.add_argument("--variant", default="", help="tag suffix variant, e.g. v4_3200")
    p.add_argument("--init-from", default="")
    p.add_argument("--out-dir", default=str(OUT_DEFAULT))
    args = p.parse_args()
    if args.render_v4:
        do_render_v4(args)
    elif args.render_only:
        do_render(args)
    elif args.tesseract:
        do_tesseract(args)
    elif args.arch == "xattn":
        do_train_xattn(args)
    else:
        do_train(args)


if __name__ == "__main__":
    main()

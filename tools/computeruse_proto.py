"""PROTOTYPE (throwaway): computer-use grounding — screenshot -> click target.

Question: can a tiny native vision encoder ground a referring instruction to a
pixel (hit = predicted point inside GT bbox), and does vision beat a perfect-OCR
text dump that has element labels/colors/3x3-zones but no exact coordinates?

Two environments (same split as tools/gen_ocr_smoke.py: system python3 has PIL,
train/.venv has torch but no PIL):
  /usr/bin/python3 tools/computeruse_proto.py gen    # render -> runs/computeruse_proto/
  .venv/bin/python  tools/computeruse_proto.py train # arms: vision / text-only / center prior

Render is 512x512; blobs store the scene downscaled to 256x256 RGB (zlib) so the
dataset fits <=1GB and the venv can decode with stdlib zlib + numpy (no PIL there).
Vision arm imports the real VisionEncoder/patchify from src/dormouse_train/model/
vision_encoder.py (verified importable), at image 256 patch 16 (256 tokens) instead
of the 512/16 1024-token design point: CPU-bound; patch8 at 256 would also be 1024
tokens. Coordinate head: instruction embedding queries patch tokens -> heatmap ->
row/col marginals -> two classification heads over 32 bins (bin = 16px at 512).
"""

from __future__ import annotations

import argparse
import json
import random
import time
import zlib
from pathlib import Path

SIZE = 512
STORE = 256  # stored/train input size (render is SIZE)
GRID = STORE // 16  # 16 patch tokens per side at train input
BINS = 32  # coordinate bins over the 512px image (16px each)
COLORS = {
    "red": (205, 48, 42), "blue": (42, 88, 205), "green": (38, 158, 68),
    "orange": (232, 128, 28), "purple": (132, 68, 182), "teal": (18, 158, 158),
}
BUTTON_LABELS = ["Save", "Open", "Close", "Delete", "Edit", "New", "Print",
                 "Help", "Cancel", "Apply", "Export", "Undo"]
FIELD_LABELS = ["Email", "Name", "Password", "Search", "City", "Phone"]
SHAPES = ["circle", "square", "triangle", "diamond", "star", "cross"]
ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth"]
CATEGORIES = ["color", "label", "relational"]
SPLIT_SEED0 = {"train": 100_000, "val": 300_000, "test": 500_000}
FONT_PATHS = [
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/noto/NotoSans-Regular.ttf", "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
]

# ---------------------------------------------------------------- generation

def _fonts(draw_mod) -> list[str]:
    from PIL import ImageFont

    return [p for p in FONT_PATHS if Path(p).exists()]


def _font(paths, size, bold, cache):
    from PIL import ImageFont

    want_bold = any("Bold" in p for p in paths) and bold
    pool = [p for p in paths if ("Bold" in p) == want_bold] or paths
    key = (pool[0], size)
    if key not in cache:
        cache[key] = ImageFont.truetype(pool[0], size)
    return cache[key]


def _shade(rgb, f):
    return tuple(max(0, min(255, int(c * f))) for c in rgb)


def _shape(draw, shape, cx, cy, r, fill):
    if shape == "circle":
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill)
    elif shape == "square":
        draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=fill)
    elif shape == "triangle":
        draw.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=fill)
    elif shape == "diamond":
        draw.polygon([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], fill=fill)
    elif shape == "star":
        import math

        pts = []
        for k in range(10):
            rad = r if k % 2 == 0 else r * 0.45
            a = -math.pi / 2 + k * math.pi / 5
            pts.append((cx + rad * math.cos(a), cy + rad * math.sin(a)))
        draw.polygon(pts, fill=fill)
    else:  # cross
        t = r * 0.38
        draw.rectangle([cx - t, cy - r, cx + t, cy + r], fill=fill)
        draw.rectangle([cx - r, cy - t, cx + r, cy + t], fill=fill)


def _centered(draw, box, text, font, fill):
    x0, y0, x1, y1 = box
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    draw.text(((x0 + x1 - tw) / 2 - bb[0], (y0 + y1 - th) / 2 - bb[1]), text, font=font, fill=fill)


def gen_scene(seed: int, category: str):
    """One deterministic 512x512 scene + record. Ponytail: slots guarantee no overlap."""
    from PIL import Image, ImageDraw

    rng = random.Random(seed)
    paths = _fonts(ImageDraw)
    cache: dict = {}
    img = Image.new("RGB", (SIZE, SIZE), rng.choice(
        [(38, 44, 62), (52, 58, 74), (44, 52, 48), (60, 52, 58), (36, 50, 66)]))
    draw = ImageDraw.Draw(img)
    wx0, wy0 = rng.randint(20, 56), rng.randint(30, 64)
    wx1, wy1 = SIZE - rng.randint(20, 56), SIZE - rng.randint(20, 56)
    draw.rounded_rectangle([wx0, wy0, wx1, wy1], radius=8, fill=(238, 240, 244), outline=(150, 155, 165))
    draw.rounded_rectangle([wx0, wy0, wx1, wy0 + 28], radius=8, fill=(214, 219, 228))
    draw.rectangle([wx0, wy0 + 20, wx1, wy0 + 28], fill=(214, 219, 228))
    for i, c in enumerate([(220, 80, 70), (235, 185, 60), (70, 190, 90)]):
        draw.ellipse([wx0 + 10 + i * 18, wy0 + 9, wx0 + 20 + i * 18, wy0 + 19], fill=c)
    title = rng.choice(["Untitled Docs", "Settings", "Files", "Editor", "Browser", "Mail"])
    draw.text((wx0 + 66, wy0 + 7), title, font=_font(paths, 15, False, cache), fill=(60, 64, 74))

    # toolbar icons (relational targets live here)
    ty0, ty1 = wy0 + 38, wy0 + 84
    draw.rectangle([wx0 + 8, ty0, wx1 - 8, ty1], fill=(226, 230, 236))
    n_icons = rng.randint(4, 6)
    inner_w = (wx1 - 8) - (wx0 + 8)
    icons = []
    for k in range(n_icons):
        cx = wx0 + 8 + inner_w * (k + 0.5) / n_icons + rng.randint(-6, 6)
        cy = (ty0 + ty1) // 2
        shape = rng.choice(SHAPES)
        cname = rng.choice(list(COLORS))
        _shape(draw, shape, cx, cy, 15, COLORS[cname])
        icons.append({"kind": "icon", "label": shape, "color": cname,
                      "bbox": [cx - 17, cy - 17, cx + 17, cy + 17]})

    # content slots: 3 cols x 3 rows in the area below the toolbar
    cx0, cy0, cx1, cy1 = wx0 + 14, ty1 + 14, wx1 - 14, wy1 - 14
    slots = [(cx0 + inner_w * 0 + (cx1 - cx0) * c / 3, cy0 + (cy1 - cy0) * r / 3,
              cx0 + (cx1 - cx0) * (c + 1) / 3, cy0 + (cy1 - cy0) * (r + 1) / 3)
             for r in range(3) for c in range(3)]
    rng.shuffle(slots)
    slot_iter = iter(slots)
    elements = list(icons)

    def place(w, h):
        x0, y0, x1, y1 = next(slot_iter)
        w = min(w, int(x1 - x0) - 8)
        cx = (x0 + x1) / 2 + rng.uniform(-1, 1) * max(0, (x1 - x0 - w) / 2)
        cy = (y0 + y1) / 2 + rng.uniform(-1, 1) * max(0, (y1 - y0 - h) / 2)
        return [int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)]

    def button(color, label):
        box = place(rng.randint(104, 128), rng.randint(40, 48))
        draw.rounded_rectangle(box, radius=8, fill=COLORS[color], outline=_shade(COLORS[color], 0.7))
        size = 21
        while size > 12:
            f = _font(paths, size, True, cache)
            if draw.textbbox((0, 0), label, font=f)[2] <= box[2] - box[0] - 18:
                break
            size -= 2
        _centered(draw, box, label, _font(paths, size, True, cache), (255, 255, 255))
        el = {"kind": "button", "label": label, "color": color, "bbox": box}
        elements.append(el)
        return el

    def field(label):
        box = place(rng.randint(138, 168), 36)
        draw.rectangle(box, fill=(255, 255, 255), outline=(140, 146, 158), width=2)
        draw.text((box[0] + 10, box[1] + 9), label, font=_font(paths, 17, False, cache), fill=(40, 44, 52))
        el = {"kind": "field", "label": label, "color": "white", "bbox": box}
        elements.append(el)
        return el

    target, subkind, instruction = None, "", ""
    if category == "color":
        cols = rng.sample(list(COLORS), 4)
        btns = [button(c, rng.choice(BUTTON_LABELS)) for c in cols]
        target = rng.choice(btns)
        for _ in range(rng.randint(1, 2)):
            field(rng.choice(FIELD_LABELS))
        instruction = rng.choice(
            [f"click the {target['color']} button", f"press the {target['color']} button",
             f"click on the {target['color']} button"])
    elif category == "label":
        if rng.random() < 0.6:  # button: same-color and same-label distractors both present
            subkind = "button"
            tc, tl = rng.choice(list(COLORS)), rng.choice(BUTTON_LABELS)
            other_c = rng.choice([c for c in COLORS if c != tc])
            other_l = rng.choice([l for l in BUTTON_LABELS if l != tl])
            target = button(tc, tl)
            button(tc, other_l)   # same color, different label
            button(other_c, tl)   # same label, different color
            button(rng.choice(list(COLORS)), rng.choice(BUTTON_LABELS))
            instruction = rng.choice(
                [f"click the {tc} {tl} button", f"press the {tc} {tl} button"])
        else:
            subkind = "field"
            labs = rng.sample(FIELD_LABELS, 3)
            flds = [field(l) for l in labs]
            target = rng.choice(flds)
            instruction = rng.choice(
                [f"click the field labelled {target['label']}",
                 f"click the {target['label']} field"])
    else:  # relational
        for _ in range(2):
            button(rng.choice(list(COLORS)), rng.choice(BUTTON_LABELS))
        field(rng.choice(FIELD_LABELS))
        k = rng.randrange(n_icons)
        target = icons[k]
        instruction = rng.choice(
            [f"click the {ORDINALS[k]} icon from the left in the toolbar",
             f"click the {ORDINALS[k]} icon in the toolbar"])

    def zone(el):
        cx = (el["bbox"][0] + el["bbox"][2]) / 2
        cy = (el["bbox"][1] + el["bbox"][3]) / 2
        return f"{min(2, int(cy / SIZE * 3))}{min(2, int(cx / SIZE * 3))}"

    ordered = sorted(elements, key=lambda e: ((e["bbox"][1] + e["bbox"][3]) / 2,
                                                (e["bbox"][0] + e["bbox"][2]) / 2))
    ocr_tokens = [f"{e['kind']}:{e['label'].lower()}:{e['color']}:{zone(e)}" for e in ordered]
    bx = target["bbox"]
    rec = {"category": category, "subkind": subkind, "instruction": instruction,
           "instruction_tokens": instruction.split(),
           "bbox": bx, "center": [(bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2],
           "elements": elements, "ocr_tokens": ocr_tokens}
    return img, rec


def cmd_gen(args):
    from PIL import Image as _Im

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    counts = {"train": args.train, "val": args.val, "test": args.test}
    stats, t0 = {}, time.time()
    n_done = 0
    with open(out / "images.bin", "wb") as blob:
        for split, n in counts.items():
            rows = []
            s0 = time.time()
            for i in range(n):
                seed = SPLIT_SEED0[split] + i
                img, rec = gen_scene(seed, CATEGORIES[i % 3])
                small = img.resize((STORE, STORE), _Im.BOX)
                data = zlib.compress(small.tobytes(), 6)
                off = blob.tell()
                blob.write(data)
                rec.update({"i": i, "split": split, "seed": seed, "off": off, "len": len(data)})
                rows.append(rec)
                if i == 0 and split == "train":
                    img.save(out / "sample_train0.png")
                if i == 1 and split == "test":
                    img.save(out / "sample_test1.png")
            with open(out / f"{split}.jsonl", "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            dt = time.time() - s0
            stats[split] = {"n": n, "sec": round(dt, 1), "img_s": round(n / max(dt, 1e-9), 1),
                            "cat_counts": {c: sum(r["category"] == c for r in rows) for c in CATEGORIES}}
            n_done += n
            print(f"[gen] {split}: {n} imgs {dt:.1f}s {n / dt:.0f} img/s", flush=True)
    total_bytes = (out / "images.bin").stat().st_size
    stats["total"] = {"n": n_done, "sec": round(time.time() - t0, 1),
                      "blob_mb": round(total_bytes / 1e6, 1),
                      "fonts": [p for p in FONT_PATHS if Path(p).exists()]}
    (out / "gen_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


# ------------------------------------------------------------------- training

def _load_rows(out: Path, split: str):
    return [json.loads(l) for l in (out / f"{split}.jsonl").read_text().splitlines() if l]


class BlobStore:
    def __init__(self, out: Path):
        self.f = open(out / "images.bin", "rb")

    def get(self, rec):
        import numpy as np

        self.f.seek(rec["off"])
        raw = zlib.decompress(self.f.read(rec["len"]))
        return np.frombuffer(raw, dtype=np.uint8).reshape(STORE, STORE, 3)


def _vocab(rows):
    vocab = {"<pad>": 0}
    for r in rows:
        for tok in r["instruction_tokens"] + r["ocr_tokens"]:
            if tok not in vocab:
                vocab[tok] = len(vocab)
    return vocab


def _encode(rows, vocab):
    return [[vocab.get(t, 0) for t in r["instruction_tokens"] + r["ocr_tokens"]] for r in rows]


def _bin(center_xy):
    return (min(31, max(0, int(center_xy[0] // 16))), min(31, max(0, int(center_xy[1] // 16))))


def train_arm(kind, out, store, train_rows, vocab, steps, batch, eval_every, threads, device="cpu"):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.set_num_threads(threads)
    torch.manual_seed(0)
    dev = torch.device(device)
    D = 256
    val_rows = _load_rows(out, "val")[:512]
    test_rows = _load_rows(out, "test")

    if kind == "vision":
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from dormouse_train.model.vision_encoder import VisionEncoder, patchify

        class VisionArm(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = VisionEncoder(d_model=D, image_size=STORE, patch=16,
                                             encoder_dim=D, layers=2, heads=4, ff=1024)
                self.instr_emb = nn.Embedding(len(vocab), D, padding_idx=0)
                self.q_proj = nn.Linear(D, D)
                self.x_head = nn.Linear(GRID, BINS)
                self.y_head = nn.Linear(GRID, BINS)

            def forward(self, imgs, instr_ids, instr_mask):
                h = self.encoder(patchify(imgs, 16))  # [B, GRID*GRID, D]
                q = self.q_proj((self.instr_emb(instr_ids) * instr_mask.unsqueeze(-1)).sum(1)
                                / instr_mask.sum(1, keepdim=True).clamp(min=1))
                heat = torch.einsum("bnd,bd->bn", h, q) / D ** 0.5
                hm = heat.view(-1, GRID, GRID)
                x_logits = self.x_head(torch.logsumexp(hm, dim=1))
                y_logits = self.y_head(torch.logsumexp(hm, dim=2))
                return x_logits, y_logits, heat

        model = VisionArm().to(dev)
    else:

        class TextArm(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(len(vocab), D, padding_idx=0)
                self.pos = nn.Embedding(128, D)
                layer = nn.TransformerEncoderLayer(d_model=D, nhead=4, dim_feedforward=1024,
                                                   batch_first=True, activation="gelu", dropout=0.0)
                self.encoder = nn.TransformerEncoder(layer, num_layers=2)
                self.head = nn.Sequential(nn.Linear(D, 512), nn.GELU(), nn.Linear(512, 2 * BINS))

            def forward(self, ids):
                pos = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
                h = self.encoder(self.emb(ids) + self.pos(pos), src_key_padding_mask=ids.eq(0))
                pooled = (h * ids.ne(0).unsqueeze(-1)).sum(1) / ids.ne(0).sum(1, keepdim=True).clamp(min=1)
                out = self.head(pooled)
                return out[:, :BINS], out[:, BINS:], None

        model = TextArm().to(dev)

    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    instr_all = _encode(train_rows, vocab)

    def batch_tensors(idxs, rows):
        import numpy as np

        if kind == "vision":
            imgs = torch.stack([torch.from_numpy(store.get(rows[i]).copy()) for i in idxs])
            imgs = imgs.permute(0, 3, 1, 2).contiguous()
            seqs = [[vocab.get(t, 0) for t in rows[i]["instruction_tokens"]] for i in idxs]
        else:
            seqs = [_encode([rows[i]], vocab)[0] for i in idxs]
        maxlen = max(len(s) for s in seqs)
        ids = torch.zeros(len(idxs), maxlen, dtype=torch.long)
        for j, s in enumerate(seqs):
            ids[j, :len(s)] = torch.tensor(s)
        if kind == "vision":
            return imgs.to(dev), ids.to(dev)
        return None, ids.to(dev)

    def run_eval(rows):
        model.eval()
        preds = []
        with torch.no_grad():
            for s in range(0, len(rows), 64):
                idxs = list(range(s, min(s + 64, len(rows))))
                imgs, ids = batch_tensors(idxs, rows)
                if kind == "vision":
                    mask = ids.ne(0).float()
                    xl, yl, _ = model(imgs, ids, mask)
                else:
                    xl, yl, _ = model(ids)
                px = (xl.argmax(1).cpu().numpy() + 0.5) * 16
                py = (yl.argmax(1).cpu().numpy() + 0.5) * 16
                preds.extend(zip(px.tolist(), py.tolist()))
        model.train()
        return preds

    def metrics(rows, preds):
        import numpy as np

        hit = np.array([r["bbox"][0] <= p[0] <= r["bbox"][2] and r["bbox"][1] <= p[1] <= r["bbox"][3]
                        for r, p in zip(rows, preds)])
        dist = np.array([((p[0] - r["center"][0]) ** 2 + (p[1] - r["center"][1]) ** 2) ** 0.5
                         for r, p in zip(rows, preds)])
        per = {}
        for c in CATEGORIES:
            m = np.array([r["category"] == c for r in rows])
            per[c] = {"hit": round(float(hit[m].mean()), 4) if m.any() else None,
                      "dist": round(float(dist[m].mean()), 1) if m.any() else None, "n": int(m.sum())}
        return {"hit": round(float(hit.mean()), 4), "dist": round(float(dist.mean()), 1),
                "per_category": per}

    rng = random.Random(7)
    order = list(range(len(train_rows)))
    rng.shuffle(order)
    ptr = 0
    best_val, best_state, stale = -1.0, None, 0
    t0 = time.time()
    step = 0
    while step < steps:
        if ptr + batch > len(order):
            rng.shuffle(order)
            ptr = 0
        idxs = order[ptr:ptr + batch]
        ptr += batch
        step += 1
        # lr warmup+cosine
        warm = min(1.0, step / 30)
        cos = 0.1 + 0.9 * 0.5 * (1 + __import__("math").cos(3.14159265 * step / steps))
        for g in opt.param_groups:
            g["lr"] = 2e-3 * warm * cos
        imgs, ids = batch_tensors(idxs, train_rows)
        bxl = torch.tensor([_bin(train_rows[i]["center"])[0] for i in idxs], device=dev)
        byl = torch.tensor([_bin(train_rows[i]["center"])[1] for i in idxs], device=dev)
        if kind == "vision":
            mask = ids.ne(0).float()
            xl, yl, heat = model(imgs, ids, mask)
            cells = torch.tensor([( _bin(train_rows[i]["center"])[1] // 2) * GRID
                                    + (_bin(train_rows[i]["center"])[0] // 2) for i in idxs], device=dev)
            loss = F.cross_entropy(xl, bxl) + F.cross_entropy(yl, byl) + F.cross_entropy(heat, cells)
        else:
            xl, yl, _ = model(ids)
            loss = F.cross_entropy(xl, bxl) + F.cross_entropy(yl, byl)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % eval_every == 0 or step == steps:
            preds = run_eval(val_rows)
            m = metrics(val_rows, preds)
            print(f"[{kind}] step {step} loss {float(loss):.3f} val_hit {m['hit']} "
                  f"per { {c: v['hit'] for c, v in m['per_category'].items()} } "
                  f"wall {time.time() - t0:.0f}s", flush=True)
            if m["hit"] > best_val + 0.002:
                best_val = m["hit"]
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= 3 and step >= 600:
                    print(f"[{kind}] plateau: stop at step {step}", flush=True)
                    break
    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    test_preds = run_eval(test_rows)
    val_preds = run_eval(_load_rows(out, "val")) if len(_load_rows(out, "val")) > 512 else run_eval(val_rows)
    # centered prior on the same test rows
    prior = [(256.0, 256.0)] * len(test_rows)
    return {"arm": kind, "params": n_params, "steps_done": step, "wall_sec": round(time.time() - t0, 1),
            "best_val_hit512": best_val, "test": metrics(test_rows, test_preds),
            "val": metrics(_load_rows(out, "val"), val_preds),
            "center_prior_test": metrics(test_rows, prior)}


def cmd_train(args):
    import torch

    out = Path(args.out)
    store = BlobStore(out)
    train_rows = _load_rows(out, "train")
    vocab = _vocab(train_rows)
    results = {"device": args.device, "threads": args.threads, "torch_threads": torch.get_num_threads(),
               "batch": args.batch, "max_steps": args.steps, "vocab": len(vocab),
               "torch": torch.__version__, "arms": {}}
    for kind in args.arms.split(","):
        results["arms"][kind] = train_arm(kind.strip(), out, store, train_rows, vocab,
                                          args.steps, args.batch, args.eval_every, args.threads,
                                          device=args.device)
        print(f"[done] {kind}: {results['arms'][kind]['test']}", flush=True)
    (out / "results.json").write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1))


def cmd_probe(args):
    """Diagnosis (numpy only, system python): can glyph identity survive the 256 downscale?

    Ridge-classify button label (12-way) and color (6-way, sanity) from button crops:
    native 512 crop vs crop taken after BOX-downscale to 256 (what the vision arm sees).
    Fresh seeds (900000+) disjoint from train/val/test splits.
    """
    import numpy as np
    from PIL import Image as _Im

    def feats(img, bbox, path256):
        if path256:
            img = img.resize((STORE, STORE), _Im.BOX)
            bbox = [v // 2 for v in bbox]
        x0, y0, x1, y1 = bbox
        mx, my = (x1 - x0) // 8, (y1 - y0) // 8
        crop = img.crop((x0 + mx, y0 + my, x1 - mx, y1 - my)).resize((24, 24), _Im.BOX)
        return (np.asarray(crop, dtype=np.float32).ravel() / 255.0 - 0.5)

    rows = {False: [], True: []}
    labs, cols, grp = [], [], []
    for i in range(args.n):
        img, rec = gen_scene(900_000 + i, "label")
        for el in rec["elements"]:
            if el["kind"] != "button":
                continue
            for p in (False, True):
                rows[p].append(feats(img, el["bbox"], p))
            labs.append(el["label"])
            cols.append(el["color"])
            grp.append(i % 5 == 0)  # every 5th scene -> test
    out = {}
    for p in (False, True):
        X = np.stack(rows[p])
        te = np.array(grp)
        res = {}
        for name, ys in (("label", labs), ("color", cols)):
            classes = sorted(set(ys))
            yi = np.array([classes.index(y) for y in ys])
            Y = np.eye(len(classes), dtype=np.float32)[yi]
            Xtr, Ytr = X[~te], Y[~te]
            mu = Xtr.mean(0)
            A = (Xtr - mu).T @ (Xtr - mu) + 10.0 * np.eye(X.shape[1], dtype=np.float32)
            W = np.linalg.solve(A, (Xtr - mu).T @ (Ytr - Ytr.mean(0)))
            pred = ((X[te] - mu) @ W + Ytr.mean(0)).argmax(1)
            res[name] = round(float((pred == yi[te]).mean()), 4)
        out["via256" if p else "native512"] = {**res, "n_test": int(te.sum())}
    out["n_scenes"] = args.n
    print(json.dumps({"probe": out}, indent=1))
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "probe.json").write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--out", default="runs/computeruse_proto")
    g.add_argument("--train", type=int, default=20000)
    g.add_argument("--val", type=int, default=2000)
    g.add_argument("--test", type=int, default=2000)
    t = sub.add_parser("train")
    t.add_argument("--out", default="runs/computeruse_proto")
    t.add_argument("--arms", default="vision,text")
    t.add_argument("--steps", type=int, default=2000)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--eval-every", type=int, default=250)
    t.add_argument("--threads", type=int, default=8)
    t.add_argument("--device", default="cpu")
    pr = sub.add_parser("probe")
    pr.add_argument("--out", default="runs/computeruse_proto")
    pr.add_argument("--n", type=int, default=600)
    args = ap.parse_args()
    if args.cmd == "gen":
        cmd_gen(args)
    elif args.cmd == "probe":
        cmd_probe(args)
    else:
        cmd_train(args)


if __name__ == "__main__":
    main()

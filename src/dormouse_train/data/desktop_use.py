"""Desktop-use corpus for native image tokens: schema, splits, images and metrics.

`desktop_use.jsonl` rows carry `image` (absolute path), `instruction`, `target_bbox`
`[x0, y0, x1, y1]` in 0..1, `click_point`, `action_type`, `source`, `split`. Every
`ocr` and `grounding` row has a bbox and no separate target text: `ocr` instructions
are `locate the text "..."` and the supervised target is the bbox rendered as text
`"0.94,0.14,0.99,0.21"` (2 decimals); `grounding` is the same format. `click` rows
have no bbox and are not used for coordinate-text supervision.

Split policy (`split_desktop_use`): grounding eval is the provided `split == "eval"`
(ScreenSpot v2, 1271 rows, disjoint images). OCR has no eval split, so images are
held out deterministically by image hash (~12.5%) from both OCR and grounding train;
OCR eval rows are capped per image on the held-out images, grounding train rows on
held-out images are dropped. OCR train rows are capped per image to avoid 887-row
images dominating the mix. Real-image loading imports PIL lazily (present in the
dev venv, not a hard runtime dependency of the package).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = [
    "EOS",
    "DesktopUseExample",
    "DesktopUseSplit",
    "bbox_iou",
    "center_hit",
    "char_accuracy",
    "format_bbox",
    "load_desktop_use",
    "load_image",
    "ocr_target_text",
    "parse_bbox",
    "split_desktop_use",
    "split_ocr_rows",
]

__concepts__ = ("DesktopUseExample", "DesktopUseSplit")

#: `</s>` in tokenizer32k.json.
EOS = 2

_FLOAT = re.compile(r"-?\d+(?:\.\d+)?")
_QUOTED = re.compile(r'"([^"]+)"')


@dataclass(frozen=True)
class DesktopUseExample:
    """One supervised row: image + instruction -> bbox coordinates as text."""

    image: str
    instruction: str
    target_bbox: tuple[float, float, float, float] | None
    click_point: tuple[float, float] | None
    action_type: str
    source: str
    split: str
    dedup_hash: str = ""

    def target_text(self) -> str:
        """The coordinate string target, e.g. `"0.94,0.14,0.99,0.21"`."""
        if self.target_bbox is None:
            raise ValueError(f"{self.action_type} row has no target_bbox")
        return format_bbox(self.target_bbox)


@dataclass(frozen=True)
class DesktopUseSplit:
    """Deterministic train / grounding-eval / OCR-eval row sets."""

    train: tuple[DesktopUseExample, ...]
    grounding_eval: tuple[DesktopUseExample, ...]
    ocr_eval: tuple[DesktopUseExample, ...]


def ocr_target_text(instruction: str) -> str | None:
    """The quoted text an OCR instruction asks to locate, e.g. `Like.`; None if absent."""
    match = _QUOTED.search(instruction)
    if match is None:
        return None
    text = match.group(1).strip()
    return text or None


def format_bbox(bbox: tuple[float, float, float, float] | list[float]) -> str:
    """Clamp to 0..1 and render four coordinates with two decimals."""
    if len(bbox) != 4:
        raise ValueError(f"bbox needs 4 coordinates, got {len(bbox)}")
    values = [min(1.0, max(0.0, float(v))) for v in bbox]
    return ",".join(f"{value:.2f}" for value in values)


def parse_bbox(text: str) -> tuple[float, float, float, float] | None:
    """First four numbers of generated text as a clamped, ordered bbox; None if short."""
    raw = [float(match) for match in _FLOAT.findall(text)[:4]]
    if len(raw) < 4 or not all(math.isfinite(value) for value in raw):
        return None
    x0, y0, x1, y1 = (min(1.0, max(0.0, value)) for value in raw)
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return (x0, y0, x1, y1)


def bbox_iou(
    pred: tuple[float, float, float, float],
    target: tuple[float, float, float, float],
) -> float:
    """Intersection over union of two boxes; 0 when both are degenerate."""
    ix0, iy0 = max(pred[0], target[0]), max(pred[1], target[1])
    ix1, iy1 = min(pred[2], target[2]), min(pred[3], target[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_p = max(0.0, pred[2] - pred[0]) * max(0.0, pred[3] - pred[1])
    area_t = max(0.0, target[2] - target[0]) * max(0.0, target[3] - target[1])
    union = area_p + area_t - inter
    return inter / union if union > 0.0 else 0.0


def center_hit(
    pred: tuple[float, float, float, float],
    target: tuple[float, float, float, float],
) -> bool:
    """Whether the predicted box's centre falls inside the target box."""
    cx = 0.5 * (pred[0] + pred[2])
    cy = 0.5 * (pred[1] + pred[3])
    return target[0] <= cx <= target[2] and target[1] <= cy <= target[3]


def char_accuracy(pred: str, target: str) -> float:
    """Positional character match over max length (missing/extra chars count wrong)."""
    width = max(len(pred), len(target))
    if width == 0:
        return 1.0
    matched = sum(1 for a, b in zip(pred, target, strict=False) if a == b)
    return matched / width


def _parse_bbox_field(raw: object) -> tuple[float, float, float, float] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        raise ValueError(f"target_bbox must be 4 numbers or null, got {raw!r}")
    return (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))


def _parse_point_field(raw: object) -> tuple[float, float] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError(f"click_point must be 2 numbers or null, got {raw!r}")
    return (float(raw[0]), float(raw[1]))


def load_desktop_use(path: str | Path) -> list[DesktopUseExample]:
    """Read the JSONL corpus into validated rows."""
    rows: list[DesktopUseExample] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            raw = json.loads(line)
            rows.append(
                DesktopUseExample(
                    image=str(raw["image"]),
                    instruction=str(raw["instruction"]),
                    target_bbox=_parse_bbox_field(raw.get("target_bbox")),
                    click_point=_parse_point_field(raw.get("click_point")),
                    action_type=str(raw["action_type"]),
                    source=str(raw.get("source", "")),
                    split=str(raw.get("split", "train")),
                    dedup_hash=str(raw.get("dedup_hash", "")),
                )
            )
    return rows


def load_image(path: str | Path, image_size: int = 224) -> np.ndarray:
    """Decode a JPEG with PIL, convert to RGB and squash-resize to `image_size` square.

    Squash resizing preserves normalised bbox coordinates: the `[0, 1]` frame maps
    linearly onto the square patch grid. Returns `[R, R, 3]` uint8 (pixels 0..255).
    """
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("load_image needs pillow (`PIL`) installed") from exc
    with Image.open(path) as image:
        resized = image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
        return np.ascontiguousarray(np.asarray(resized, dtype=np.uint8))


def _image_bucket(image: str, buckets: int = 256) -> int:
    """Deterministic 0..buckets-1 bucket of an image path."""
    digest = hashlib.sha256(image.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % buckets


def _cap_per_image(rows: list[DesktopUseExample], per_image: int) -> list[DesktopUseExample]:
    """Deterministically keep at most `per_image` rows per image."""
    if per_image < 1:
        raise ValueError("per_image must be at least 1")
    grouped: dict[str, list[DesktopUseExample]] = defaultdict(list)
    for row in rows:
        grouped[row.image].append(row)
    kept: list[DesktopUseExample] = []
    for image in sorted(grouped):
        ordered = sorted(grouped[image], key=lambda row: (row.dedup_hash, row.instruction))
        kept.extend(ordered[:per_image])
    return kept


def split_desktop_use(
    rows: list[DesktopUseExample],
    *,
    eval_image_fraction: float = 0.125,
    max_ocr_per_image_train: int = 4,
    max_ocr_per_image_eval: int = 4,
) -> DesktopUseSplit:
    """Split rows into train, grounding eval and image-disjoint OCR eval."""
    if not 0.0 <= eval_image_fraction < 1.0:
        raise ValueError("eval_image_fraction must be in [0, 1)")
    cutoff = round(256 * eval_image_fraction)
    grounding_train: list[DesktopUseExample] = []
    grounding_eval: list[DesktopUseExample] = []
    ocr_train: list[DesktopUseExample] = []
    ocr_eval: list[DesktopUseExample] = []
    for row in rows:
        if row.target_bbox is None or row.action_type == "click":
            continue
        held_out = _image_bucket(row.image) < cutoff
        if row.action_type == "grounding":
            if row.split == "eval":
                grounding_eval.append(row)
            elif not held_out:
                grounding_train.append(row)
        elif row.action_type == "ocr":
            (ocr_eval if held_out else ocr_train).append(row)
    train = grounding_train + _cap_per_image(ocr_train, max_ocr_per_image_train)
    train.sort(key=lambda row: (row.image, row.dedup_hash, row.instruction))
    grounding_eval.sort(key=lambda row: (row.image, row.dedup_hash, row.instruction))
    sampled_ocr_eval = _cap_per_image(ocr_eval, max_ocr_per_image_eval)
    sampled_ocr_eval.sort(key=lambda row: (row.image, row.dedup_hash, row.instruction))
    return DesktopUseSplit(tuple(train), tuple(grounding_eval), tuple(sampled_ocr_eval))


def split_ocr_rows(
    rows: list[DesktopUseExample],
    *,
    eval_image_fraction: float = 0.125,
    max_train_per_image: int = 12,
    max_eval_per_image: int = 8,
) -> tuple[list[DesktopUseExample], list[DesktopUseExample]]:
    """Image-disjoint OCR train/eval rows with a quoted target label, capped per image."""
    if not 0.0 <= eval_image_fraction < 1.0:
        raise ValueError("eval_image_fraction must be in [0, 1)")
    cutoff = round(256 * eval_image_fraction)
    train: list[DesktopUseExample] = []
    eval_: list[DesktopUseExample] = []
    for row in rows:
        if row.action_type != "ocr" or row.target_bbox is None:
            continue
        if ocr_target_text(row.instruction) is None:
            continue
        held = _image_bucket(row.image) < cutoff
        (eval_ if held else train).append(row)
    return (
        _cap_per_image(train, max_train_per_image),
        _cap_per_image(eval_, max_eval_per_image),
    )

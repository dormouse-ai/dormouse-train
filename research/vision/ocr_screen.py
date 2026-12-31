#!/usr/bin/env python
"""OCR screen: cropped text region -> patch tokens -> quoted OCR label as characters.

The desktop-use OCR rows carry no recognition field, but each instruction is
`locate the text "Like."`; the quoted string is the dataset's annotation of what
text sits inside `target_bbox`. This screen crops the bbox (with a small margin),
resizes it to R x R, feeds the patch tokens followed by a fixed prompt into
`VisionLanguageModel`, and scores the label tokens only (OCR char accuracy / exact
match vs majority-string baselines on an image-disjoint eval split).

Run:
    flock /tmp/opencode/gpu_opt.lock .venv/bin/python research/vision/ocr_screen.py
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dormouse_train.data.desktop_use import (
    DesktopUseExample,
    char_accuracy,
    load_desktop_use,
    ocr_target_text,
    split_ocr_rows,
)
from dormouse_train.model.vision import VisionConfig, VisionLanguageModel

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = Path("/home/sehaxe/dormouse2/train/data-desktop-use/desktop_use.jsonl")
PROMPT = "ocr:"
PAD, EOS_ID, UNK = 0, 1, 2
MAX_LABEL_CHARS = 24


def _crop_group(
    task: tuple[str, list[tuple[int, tuple[float, float, float, float]]], int, float],
) -> tuple[list[int], np.ndarray]:
    """Decode one screenshot once and crop/resize every requested bbox in it."""
    path, requests, size, margin = task
    from PIL import Image

    with Image.open(path) as image:
        rgb = image.convert("RGB")
        width, height = rgb.size
        rows: list[int] = []
        crops: list[np.ndarray] = []
        for row_index, bbox in requests:
            x0, y0, x1, y1 = bbox
            pad_x = margin * max(x1 - x0, 1e-4)
            pad_y = margin * max(y1 - y0, 1e-4)
            left = int(max(0, math.floor((x0 - pad_x) * width)))
            top = int(max(0, math.floor((y0 - pad_y) * height)))
            right = int(min(width, math.ceil((x1 + pad_x) * width)))
            bottom = int(min(height, math.ceil((y1 + pad_y) * height)))
            left = min(left, width - 1)
            top = min(top, height - 1)
            right = max(right, left + 1)
            bottom = max(bottom, top + 1)
            crop = rgb.crop((left, top, right, bottom)).resize(
                (size, size), Image.Resampling.BILINEAR
            )
            rows.append(row_index)
            crops.append(np.asarray(crop, dtype=np.uint8))
    return rows, np.stack(crops)


def preprocess_crops(
    rows: list[DesktopUseExample],
    size: int,
    margin: float,
    workers: int,
) -> np.ndarray:
    """Return `[N, R, R, 3]` uint8 crops aligned with `rows`."""
    grouped: dict[str, list[tuple[int, tuple[float, float, float, float]]]] = {}
    for index, row in enumerate(rows):
        assert row.target_bbox is not None
        grouped.setdefault(row.image, []).append((index, row.target_bbox))
    tasks = [(path, requests, size, margin) for path, requests in grouped.items()]
    started = time.time()
    out = np.zeros((len(rows), size, size, 3), dtype=np.uint8)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for indices, crops in pool.map(_crop_group, tasks, chunksize=4):
                out[indices] = crops
    else:
        for task in tasks:
            indices, crops = _crop_group(task)
            out[indices] = crops
    print(
        f"[crops] {len(rows)} rows from {len(grouped)} images -> {out.shape} uint8 "
        f"({out.nbytes / 1e6:.0f} MB) in {time.time() - started:.1f}s",
        flush=True,
    )
    return out


def build_char_vocab(train_labels: list[str]) -> tuple[dict[str, int], list[str]]:
    """Small char table: pad/eos/unk + every character seen in train labels and prompt."""
    chars = sorted(set("".join(train_labels)) | set(PROMPT))
    id_to_char = ["<pad>", "<eos>", "<unk>", *chars]
    char_to_id = {char: PAD + 3 + index for index, char in enumerate(chars)}
    return char_to_id, id_to_char


def encode_chars(text: str, char_to_id: dict[str, int]) -> list[int]:
    return [*[char_to_id.get(char, UNK) for char in text], EOS_ID]


def build_set(
    rows: list[DesktopUseExample],
    images: np.ndarray,
    char_to_id: dict[str, int],
    prompt_ids: list[int],
    max_text_len: int,
) -> dict[str, Any]:
    targets: list[list[int]] = []
    labels: list[str] = []
    prompt_len = len(prompt_ids)
    for row in rows:
        label = ocr_target_text(row.instruction)
        if label is None:
            raise ValueError(f"OCR row has no quoted label: {row.instruction!r}")
        target = encode_chars(label, char_to_id)
        if prompt_len + len(target) > max_text_len:
            raise ValueError(
                f"label {label!r} needs {len(target)} characters, over max_text_len={max_text_len}"
            )
        targets.append(target)
        labels.append(label)
    return {"rows": rows, "targets": targets, "labels": labels, "images": images}


def collate(
    ds: dict[str, Any],
    indices: np.ndarray,
    prompt_ids: list[int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch = len(indices)
    prompt_len = len(prompt_ids)
    width = prompt_len + max(len(ds["targets"][int(i)]) for i in indices)
    text_ids = np.zeros((batch, width), dtype=np.int64)
    loss_mask = np.zeros((batch, width), dtype=bool)
    valid = np.zeros((batch, width), dtype=bool)
    for row, raw in enumerate(indices):
        target = ds["targets"][int(raw)]
        text_ids[row, :prompt_len] = prompt_ids
        text_ids[row, prompt_len : prompt_len + len(target)] = target
        valid[row, : prompt_len + len(target)] = True
        loss_mask[row, prompt_len : prompt_len + len(target)] = True
    picks = [int(i) for i in indices]
    crops = ds["images"][picks]
    pixel = torch.from_numpy(np.ascontiguousarray(crops)).permute(0, 3, 1, 2).float()
    pixel = ((pixel / 127.5) - 1.0).to(device)
    return (
        pixel,
        torch.from_numpy(text_ids).to(device),
        torch.from_numpy(loss_mask).to(device),
        torch.from_numpy(valid).to(device),
    )


def lr_at(step: int, total: int, base: float, warmup: int) -> float:
    if step <= warmup:
        return base * step / max(1, warmup)
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return base * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


@torch.no_grad()
def eval_loss_acc(
    model: VisionLanguageModel,
    ds: dict[str, Any],
    prompt_ids: list[int],
    device: torch.device,
    batch_size: int,
) -> tuple[float, float]:
    model.eval()
    total_ce = 0.0
    total_correct = 0.0
    total_weight = 0.0
    for start in range(0, len(ds["rows"]), batch_size):
        indices = np.arange(start, min(start + batch_size, len(ds["rows"])))
        pixel, text_ids, loss_mask, valid = collate(ds, indices, prompt_ids, device)
        logits = model(pixel, text_ids, text_valid=valid)
        assert model.vision is not None
        n_vis = model.vision.n_tokens
        n_text = text_ids.shape[1]
        scored = logits[:, n_vis - 1 : n_vis - 1 + n_text, :].float()
        weights = (loss_mask & valid).reshape(-1).float()
        targets = text_ids.reshape(-1)
        ce = torch.nn.functional.cross_entropy(
            scored.reshape(-1, scored.shape[-1]), targets, reduction="none"
        )
        correct = (scored.argmax(dim=-1).reshape(-1) == targets).float()
        total_ce += float((ce * weights).sum().item())
        total_correct += float((correct * weights).sum().item())
        total_weight += float(weights.sum().item())
    model.train()
    weight = max(1.0, total_weight)
    return total_ce / weight, total_correct / weight


@torch.no_grad()
def eval_generation(
    model: VisionLanguageModel,
    ds: dict[str, Any],
    prompt_ids: list[int],
    id_to_char: list[str],
    device: torch.device,
    *,
    batch_size: int,
    max_new: int,
) -> dict[str, Any]:
    model.eval()
    labels = ds["labels"]
    prompt = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    prompt_valid = torch.ones_like(prompt, dtype=torch.bool)
    exact = 0
    char_scores: list[float] = []
    samples: list[dict[str, str]] = []
    for start in range(0, len(labels), batch_size):
        end = min(start + batch_size, len(labels))
        indices = np.arange(start, end)
        batch = end - start
        pixel = ds["images"][indices]
        pixel_t = torch.from_numpy(np.ascontiguousarray(pixel)).permute(0, 3, 1, 2).float()
        pixel_t = ((pixel_t / 127.5) - 1.0).to(device)
        ids = prompt.expand(batch, -1)
        generated = model.generate(
            pixel_t,
            ids,
            max_new_tokens=max_new,
            eos_id=EOS_ID,
            prompt_valid=prompt_valid.expand(batch, -1),
        )
        for offset, seq in enumerate(generated):
            chars = []
            for token in seq:
                token = int(token)
                if token == EOS_ID:
                    break
                if token >= 3:
                    chars.append(id_to_char[token])
            text = "".join(chars)
            label = labels[int(indices[offset])]
            exact += int(text == label)
            char_scores.append(char_accuracy(text, label))
            if len(samples) < 8:
                samples.append({"target": label, "predicted": text[:40]})
    count = max(1, len(labels))
    return {
        "n": len(labels),
        "exact_match": round(exact / count, 4),
        "char_accuracy": round(float(np.mean(char_scores)) if char_scores else 0.0, 4),
        "samples": samples,
    }


def label_baselines(train_labels: list[str], eval_labels: list[str]) -> dict[str, Any]:
    from collections import Counter

    mode = Counter(train_labels).most_common(1)[0][0]
    max_len = max(map(len, train_labels))
    positional: list[str] = []
    for index in range(max_len):
        chars = Counter(label[index] for label in train_labels if len(label) > index)
        positional.append(chars.most_common(1)[0][0] if chars else "")

    def pos_predict(label: str) -> str:
        return "".join(positional[: len(label)])

    def score(predictions: list[str]) -> dict[str, Any]:
        return {
            "exact_match": round(
                float(np.mean([p == t for p, t in zip(predictions, eval_labels, strict=True)])), 4
            ),
            "char_accuracy": round(
                float(
                    np.mean(
                        [char_accuracy(p, t) for p, t in zip(predictions, eval_labels, strict=True)]
                    )
                ),
                4,
            ),
        }

    return {
        "n": len(eval_labels),
        "mode": {"label": mode, **score([mode] * len(eval_labels))},
        "positional_majority": {
            "label": "".join(positional[:12]),
            **score([pos_predict(label) for label in eval_labels]),
        },
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    rows = load_desktop_use(args.data)
    train_rows, eval_rows = split_ocr_rows(
        rows,
        eval_image_fraction=args.eval_image_fraction,
        max_train_per_image=args.max_train_per_image,
        max_eval_per_image=args.max_eval_per_image,
    )

    def usable(rows: list[DesktopUseExample]) -> list[DesktopUseExample]:
        kept: list[DesktopUseExample] = []
        for row in rows:
            label = ocr_target_text(row.instruction)
            if label is not None and 0 < len(label) <= MAX_LABEL_CHARS:
                kept.append(row)
        return kept

    dropped_train = len(train_rows) - len(usable(train_rows))
    dropped_eval = len(eval_rows) - len(usable(eval_rows))
    train_rows = usable(train_rows)
    eval_rows = usable(eval_rows)
    if args.limit_train:
        train_rows = train_rows[: args.limit_train]
    if args.limit_eval:
        stride = max(1, math.ceil(len(eval_rows) / args.limit_eval))
        eval_rows = eval_rows[::stride][: args.limit_eval]
    train_labels = [ocr_target_text(row.instruction) or "" for row in train_rows]
    char_to_id, id_to_char = build_char_vocab(train_labels)
    prompt_ids = encode_chars(PROMPT, char_to_id)[:-1]
    print(
        f"[split] train={len(train_rows)} eval={len(eval_rows)} "
        f"images={len({row.image for row in train_rows + eval_rows})} "
        f"vocab={len(id_to_char)} dropped_long={dropped_train}/{dropped_eval}",
        flush=True,
    )
    train_images = preprocess_crops(train_rows, args.image_size, args.margin, args.workers)
    eval_images = preprocess_crops(eval_rows, args.image_size, args.margin, args.workers)
    train_ds = build_set(train_rows, train_images, char_to_id, prompt_ids, args.max_text_len)
    eval_ds = build_set(eval_rows, eval_images, char_to_id, prompt_ids, args.max_text_len)
    baselines = label_baselines(train_ds["labels"], eval_ds["labels"])
    print(f"[baselines] {json.dumps(baselines)}", flush=True)
    config = VisionConfig(
        image_size=args.image_size,
        patch_size=args.patch_size,
        d_model=args.d_model,
        n_heads=args.heads,
        layers=args.layers,
        d_ffn=args.d_ffn,
        vocab=len(id_to_char),
        max_text_len=args.max_text_len,
    )
    torch.manual_seed(args.seed)
    model = VisionLanguageModel(config).to(device)
    params = sum(param.numel() for param in model.parameters())
    print(
        f"[model] params={params / 1e6:.2f}M visual_tokens="
        f"{model.vision.n_tokens if model.vision else 0} device={device}",
        flush=True,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay
    )
    checkpoint_path = Path(args.checkpoint)
    out_path = Path(args.out)
    start_step = 0
    history: list[dict[str, Any]] = []
    if args.resume and checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint["step"])
        if out_path.exists():
            prior = json.loads(out_path.read_text(encoding="utf-8"))
            history = [item for item in prior.get("history", []) if item["step"] <= start_step]
        print(f"[resume] step={start_step}", flush=True)
    result: dict[str, Any] = {
        "args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "prompt": PROMPT,
        "params": params,
        "config": config.__dict__,
        "counts": {
            "train": len(train_rows),
            "eval": len(eval_rows),
            "unique_images": len({row.image for row in train_rows + eval_rows}),
        },
        "baselines": baselines,
    }
    rng = np.random.default_rng(args.seed)
    losses: list[float] = []
    train_started = time.time()
    model.train()
    for step in range(start_step + 1, args.steps + 1):
        optimizer.param_groups[0]["lr"] = lr_at(step, args.steps, args.lr, args.warmup)
        indices = rng.integers(0, len(train_rows), size=args.batch)
        pixel, text_ids, loss_mask, valid = collate(train_ds, indices, prompt_ids, device)
        optimizer.zero_grad(set_to_none=True)
        loss = model.loss(pixel, text_ids, loss_mask=loss_mask, text_valid=valid)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach().item()))
        if step % args.log_every == 0 or step == 1:
            print(
                f"[train] step={step}/{args.steps} "
                f"loss={np.mean(losses[-args.log_every :]):.4f} "
                f"lr={optimizer.param_groups[0]['lr']:.2e} "
                f"elapsed={time.time() - train_started:.1f}s",
                flush=True,
            )
        if args.eval_every and step % args.eval_every == 0:
            eval_loss, token_acc = eval_loss_acc(
                model, eval_ds, prompt_ids, device, args.eval_batch
            )
            entry = {
                "step": step,
                "train_loss": round(float(np.mean(losses[-args.eval_every :])), 4),
                "eval_loss": round(eval_loss, 4),
                "eval_token_acc": round(token_acc, 4),
            }
            history.append(entry)
            print(f"[eval] {json.dumps(entry)}", flush=True)
            result["history"] = history
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
            if args.checkpoint:
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "step": step,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                    },
                    checkpoint_path,
                )
            model.train()
    result["train_seconds"] = round(time.time() - train_started, 1)
    eval_loss, token_acc = eval_loss_acc(model, eval_ds, prompt_ids, device, args.eval_batch)
    result["history"] = history
    result["final"] = {
        "train_loss_tail": round(float(np.mean(losses[-min(100, len(losses)) :])), 4),
        "eval_loss": round(eval_loss, 4),
        "eval_token_acc": round(token_acc, 4),
    }
    print(f"[final] {json.dumps(result['final'])}", flush=True)
    if args.gen_eval:
        generation = eval_generation(
            model,
            eval_ds,
            prompt_ids,
            id_to_char,
            device,
            batch_size=args.eval_batch,
            max_new=args.max_new,
        )
        result["generation"] = generation
        print(f"[generation] {json.dumps(generation)}", flush=True)
    result["total_seconds"] = round(time.time() - started, 1)
    result["history"] = history
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[saved] {out_path}", flush=True)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=ROOT / "research/vision/ocr_result.json")
    parser.add_argument(
        "--checkpoint", type=Path, default=ROOT / "research/vision/ocr_checkpoint.pt"
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--eval-batch", type=int, default=64)
    parser.add_argument("--gen-eval", action="store_true")
    parser.add_argument("--max-new", type=int, default=16)
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-eval", type=int, default=400)
    parser.add_argument("--eval-image-fraction", type=float, default=0.125)
    parser.add_argument("--max-train-per-image", type=int, default=12)
    parser.add_argument("--max-eval-per-image", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--margin", type=float, default=0.1)
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--d-ffn", type=int, default=2176)
    parser.add_argument("--max-text-len", type=int, default=64)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())

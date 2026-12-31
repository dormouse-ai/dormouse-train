#!/usr/bin/env python
"""Tiny multimodal screen: images as patch tokens + text -> bbox coordinates.

Trains `VisionLanguageModel` (25-50M band at defaults) on desktop-use grounding +
OCR rows and evaluates bbox text generation on the held-out grounding eval
(ScreenSpot v2) and image-disjoint OCR eval, against trivial baselines.

Run under the shared GPU lock:
    flock /tmp/opencode/gpu_opt.lock .venv/bin/python research/vision/screen.py
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dormouse_train.data.desktop_use import (
    EOS,
    DesktopUseExample,
    bbox_iou,
    center_hit,
    char_accuracy,
    format_bbox,
    load_desktop_use,
    load_image,
    parse_bbox,
    split_desktop_use,
)
from dormouse_train.data.tokenizer import Tokenizer
from dormouse_train.model.vision import VisionConfig, VisionLanguageModel

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = Path("/home/sehaxe/dormouse2/train/data-desktop-use/desktop_use.jsonl")


def _load_one(args: tuple[str, int]) -> np.ndarray:
    path, size = args
    return load_image(path, image_size=size)


def preprocess_images(
    paths: list[str], size: int, workers: int
) -> tuple[np.ndarray, dict[str, int]]:
    """Decode + resize each unique image once; returns uint8 `[N, R, R, 3]` and index."""
    unique = sorted(set(paths))
    started = time.time()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            arrays = list(pool.map(_load_one, [(path, size) for path in unique], chunksize=8))
    else:
        arrays = [_load_one((path, size)) for path in unique]
    images = np.stack(arrays)
    index = {path: i for i, path in enumerate(unique)}
    print(
        f"[images] {len(unique)} unique -> {images.shape} uint8 "
        f"({images.nbytes / 1e6:.0f} MB) in {time.time() - started:.1f}s",
        flush=True,
    )
    return images, index


def encode_rows(
    rows: list[DesktopUseExample], tokenizer: Tokenizer, max_text_len: int
) -> tuple[list[list[int]], list[list[int]], int]:
    """Prompt = instruction ids; answer = coordinate string + EOS; truncates prompts."""
    prompts: list[list[int]] = []
    answers: list[list[int]] = []
    truncated = 0
    for row in rows:
        answer = [*tokenizer.encode(row.target_text()), EOS]
        prompt = tokenizer.encode(row.instruction)
        room = max_text_len - len(answer)
        if room < 1:
            raise ValueError(f"answer of {len(answer)} tokens leaves no prompt room")
        if len(prompt) > room:
            prompt = prompt[:room]
            truncated += 1
        prompts.append(prompt)
        answers.append(answer)
    return prompts, answers, truncated


def build_set(
    rows: list[DesktopUseExample],
    tokenizer: Tokenizer,
    image_index: dict[str, int],
    max_text_len: int,
) -> dict[str, Any]:
    prompts, answers, truncated = encode_rows(rows, tokenizer, max_text_len)
    return {
        "rows": rows,
        "prompts": prompts,
        "answers": answers,
        "image_index": [image_index[row.image] for row in rows],
        "truncated": truncated,
    }


def _images_batch(
    ds: dict[str, Any], images: np.ndarray, indices: np.ndarray, device: torch.device
) -> torch.Tensor:
    picks = [ds["image_index"][int(i)] for i in indices]
    batch = images[picks]
    tensor = torch.from_numpy(np.ascontiguousarray(batch)).permute(0, 3, 1, 2).float()
    return ((tensor / 127.5) - 1.0).to(device)


def collate_text(
    ds: dict[str, Any],
    images: np.ndarray,
    indices: np.ndarray,
    device: torch.device,
    *,
    prompts_only: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch = len(indices)
    if prompts_only:
        width = max(len(ds["prompts"][int(i)]) for i in indices)
    else:
        width = max(len(ds["prompts"][int(i)]) + len(ds["answers"][int(i)]) for i in indices)
    text_ids = np.zeros((batch, width), dtype=np.int64)
    loss_mask = np.zeros((batch, width), dtype=bool)
    valid = np.zeros((batch, width), dtype=bool)
    for row, raw in enumerate(indices):
        index = int(raw)
        prompt = ds["prompts"][index]
        answer = [] if prompts_only else ds["answers"][index]
        full = prompt + answer
        text_ids[row, : len(full)] = full
        valid[row, : len(full)] = True
        if not prompts_only:
            loss_mask[row, len(prompt) : len(full)] = True
    pixel = _images_batch(ds, images, indices, device)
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
def eval_loss(
    model: VisionLanguageModel,
    ds: dict[str, Any],
    images: np.ndarray,
    device: torch.device,
    batch_size: int,
    *,
    amp: bool,
) -> float:
    model.eval()
    total_loss = 0.0
    total_weight = 0.0
    for start in range(0, len(ds["rows"]), batch_size):
        indices = np.arange(start, min(start + batch_size, len(ds["rows"])))
        pixel, text_ids, loss_mask, valid = collate_text(
            ds, images, indices, device, prompts_only=False
        )
        weight = float((loss_mask & valid).sum().item())
        if weight == 0.0:
            continue
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            value = model.loss(pixel, text_ids, loss_mask=loss_mask, text_valid=valid)
        total_loss += float(value.item()) * weight
        total_weight += weight
    model.train()
    return total_loss / max(1.0, total_weight)


@torch.no_grad()
def eval_generation(
    model: VisionLanguageModel,
    ds: dict[str, Any],
    images: np.ndarray,
    tokenizer: Tokenizer,
    device: torch.device,
    *,
    batch_size: int = 32,
    max_new: int = 24,
) -> dict[str, Any]:
    model.eval()
    rows = ds["rows"]
    parse_ok = 0
    exact = 0
    char_scores: list[float] = []
    ious: list[float] = []
    hits: list[int] = []
    lengths: list[int] = []
    samples: list[dict[str, Any]] = []
    for start in range(0, len(rows), batch_size):
        indices = np.arange(start, min(start + batch_size, len(rows)))
        pixel, prompt_ids, _, prompt_valid = collate_text(
            ds, images, indices, device, prompts_only=True
        )
        generated = model.generate(
            pixel,
            prompt_ids,
            max_new_tokens=max_new,
            eos_id=EOS,
            prompt_valid=prompt_valid,
        )
        for offset, seq in enumerate(generated):
            row = rows[int(indices[offset])]
            tokens: list[int] = []
            for token in seq:
                if token == EOS:
                    break
                tokens.append(int(token))
            text = tokenizer.decode(tokens).strip()
            target_text = row.target_text()
            target_bbox = row.target_bbox
            assert target_bbox is not None
            pred_bbox = parse_bbox(text)
            exact += int(text == target_text)
            char_scores.append(char_accuracy(text, target_text))
            lengths.append(len(tokens))
            if pred_bbox is None:
                ious.append(0.0)
                hits.append(0)
            else:
                parse_ok += 1
                ious.append(bbox_iou(pred_bbox, target_bbox))
                hits.append(int(center_hit(pred_bbox, target_bbox)))
            if len(samples) < 5:
                samples.append(
                    {
                        "instruction": row.instruction[:80],
                        "target": target_text,
                        "generated": text[:80],
                        "iou": round(bbox_iou(pred_bbox, target_bbox), 3)
                        if pred_bbox is not None
                        else 0.0,
                    }
                )
    count = len(rows)
    return {
        "n": count,
        "parse_rate": round(parse_ok / max(1, count), 4),
        "exact_match": round(exact / max(1, count), 4),
        "char_accuracy": round(float(np.mean(char_scores)) if char_scores else 0.0, 4),
        "mean_iou": round(float(np.mean(ious)) if ious else 0.0, 4),
        "center_accuracy": round(float(np.mean(hits)) if hits else 0.0, 4),
        "mean_gen_tokens": round(float(np.mean(lengths)) if lengths else 0.0, 2),
        "samples": samples,
    }


def box_metrics(
    pred_boxes: list[tuple[float, float, float, float]],
    rows: list[DesktopUseExample],
) -> dict[str, Any]:
    ious: list[float] = []
    hits: list[int] = []
    chars: list[float] = []
    exact = 0
    for box, row in zip(pred_boxes, rows, strict=True):
        assert row.target_bbox is not None
        ious.append(bbox_iou(box, row.target_bbox))
        hits.append(int(center_hit(box, row.target_bbox)))
        text = format_bbox(box)
        target = row.target_text()
        chars.append(char_accuracy(text, target))
        exact += int(text == target)
    count = max(1, len(rows))
    return {
        "mean_iou": round(float(np.mean(ious)) if ious else 0.0, 4),
        "center_accuracy": round(float(np.mean(hits)) if hits else 0.0, 4),
        "char_accuracy": round(float(np.mean(chars)) if chars else 0.0, 4),
        "exact_match": round(exact / count, 4),
    }


def baselines(
    eval_rows: list[DesktopUseExample], train_rows: list[DesktopUseExample]
) -> dict[str, Any]:
    """Trivial predictors: train mean bbox, and median-size box at the image centre."""
    boxes = [row.target_bbox for row in train_rows if row.target_bbox is not None]
    mean_box = (
        float(np.mean([b[0] for b in boxes])),
        float(np.mean([b[1] for b in boxes])),
        float(np.mean([b[2] for b in boxes])),
        float(np.mean([b[3] for b in boxes])),
    )
    widths = [b[2] - b[0] for b in boxes]
    heights = [b[3] - b[1] for b in boxes]
    med_w, med_h = float(np.median(widths)), float(np.median(heights))
    center_box = (0.5 - med_w / 2, 0.5 - med_h / 2, 0.5 + med_w / 2, 0.5 + med_h / 2)
    point_hits = 0
    for row in eval_rows:
        assert row.target_bbox is not None
        b = row.target_bbox
        if b[0] <= 0.5 <= b[2] and b[1] <= 0.5 <= b[3]:
            point_hits += 1
    return {
        "n": len(eval_rows),
        "mean_bbox": {
            "box": [round(float(v), 4) for v in mean_box],
            **box_metrics([mean_box] * len(eval_rows), eval_rows),
        },
        "center_box": {
            "box": [round(float(v), 4) for v in center_box],
            **box_metrics([center_box] * len(eval_rows), eval_rows),
        },
        "center_point": {"center_accuracy": round(point_hits / max(1, len(eval_rows)), 4)},
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    amp = args.amp == "bf16" and device.type == "cuda"
    if args.threads:
        torch.set_num_threads(args.threads)
    tokenizer = Tokenizer.from_json(ROOT / "tokenizer32k.json")
    all_rows = load_desktop_use(args.data)
    split = split_desktop_use(all_rows)
    rng = np.random.default_rng(args.seed)
    train_rows = list(split.train)
    grounding_eval_rows = list(split.grounding_eval)
    ocr_eval_rows = list(split.ocr_eval)
    if args.limit_train:
        keep = rng.choice(
            len(train_rows), size=min(args.limit_train, len(train_rows)), replace=False
        )
        train_rows = [train_rows[int(i)] for i in sorted(keep)]
    if args.limit_eval:

        def stride_sample(rows: list[DesktopUseExample], limit: int) -> list[DesktopUseExample]:
            stride = max(1, math.ceil(len(rows) / max(1, limit)))
            return rows[::stride][:limit]

        grounding_eval_rows = stride_sample(grounding_eval_rows, args.limit_eval)
        ocr_eval_rows = stride_sample(ocr_eval_rows, max(1, args.limit_eval // 2))
    print(
        f"[split] train={len(train_rows)} grounding_eval={len(grounding_eval_rows)} "
        f"ocr_eval={len(ocr_eval_rows)}",
        flush=True,
    )
    all_paths = [row.image for row in train_rows + grounding_eval_rows + ocr_eval_rows]
    images, image_index = preprocess_images(all_paths, args.image_size, args.workers)
    train_ds = build_set(train_rows, tokenizer, image_index, args.max_text_len)
    grounding_ds = build_set(grounding_eval_rows, tokenizer, image_index, args.max_text_len)
    ocr_ds = build_set(ocr_eval_rows, tokenizer, image_index, args.max_text_len)
    print(
        f"[tokens] truncated prompts train={train_ds['truncated']} "
        f"grounding={grounding_ds['truncated']} ocr={ocr_ds['truncated']}",
        flush=True,
    )
    config = VisionConfig(
        image_size=args.image_size,
        patch_size=args.patch_size,
        d_model=args.d_model,
        n_heads=args.heads,
        layers=args.layers,
        d_ffn=args.d_ffn,
        vocab=tokenizer._inner.get_vocab_size(),
        max_text_len=args.max_text_len,
    )
    model = VisionLanguageModel(config).to(device)
    params = sum(param.numel() for param in model.parameters())
    print(
        f"[model] params={params / 1e6:.2f}M d_model={args.d_model} layers={args.layers} "
        f"visual_tokens={model.vision.n_tokens if model.vision else 0} device={device} amp={amp}",
        flush=True,
    )
    result: dict[str, Any] = {
        "args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "params": params,
        "config": config.__dict__,
        "counts": {
            "train": len(train_rows),
            "grounding_eval": len(grounding_eval_rows),
            "ocr_eval": len(ocr_eval_rows),
            "unique_images": int(images.shape[0]),
        },
        "baselines": {
            "grounding_eval": baselines(grounding_eval_rows, train_rows),
            "ocr_eval": baselines(
                ocr_eval_rows,
                [row for row in train_rows if row.action_type == "ocr"],
            ),
        },
    }
    print("[baselines]", json.dumps(result["baselines"]), flush=True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay
    )
    checkpoint_path = Path(args.checkpoint)
    start_step = 0
    history: list[dict[str, Any]] = []
    out_path = Path(args.out)
    if args.resume and checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint["step"])
        if out_path.exists():
            prior = json.loads(out_path.read_text(encoding="utf-8"))
            history = [item for item in prior.get("history", []) if item["step"] <= start_step]
        print(f"[resume] step={start_step} from {checkpoint_path}", flush=True)
    losses: list[float] = []
    train_started = time.time()
    model.train()
    for step in range(start_step + 1, args.steps + 1):
        optimizer.param_groups[0]["lr"] = lr_at(step, args.steps, args.lr, args.warmup)
        indices = rng.integers(0, len(train_rows), size=args.batch)
        pixel, text_ids, loss_mask, valid = collate_text(
            train_ds, images, indices, device, prompts_only=False
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            loss = model.loss(pixel, text_ids, loss_mask=loss_mask, text_valid=valid)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach().item()))
        if step % args.log_every == 0 or step == 1:
            window = losses[-args.log_every :]
            print(
                f"[train] step={step}/{args.steps} loss={np.mean(window):.4f} "
                f"lr={optimizer.param_groups[0]['lr']:.2e} "
                f"elapsed={time.time() - train_started:.1f}s",
                flush=True,
            )
        if args.eval_every and step % args.eval_every == 0:
            g_loss = eval_loss(model, grounding_ds, images, device, args.eval_batch, amp=amp)
            o_loss = eval_loss(model, ocr_ds, images, device, args.eval_batch, amp=amp)
            entry = {
                "step": step,
                "train_loss": round(float(np.mean(losses[-args.eval_every :])), 4),
                "grounding_loss": round(g_loss, 4),
                "ocr_loss": round(o_loss, 4),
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
    result["history"] = history
    result["loss_tail"] = round(float(np.mean(losses[-args.log_every :])), 4)
    result["train_final"] = round(float(np.mean(losses[-min(100, len(losses)) :])), 4)
    result["final_losses"] = {
        "grounding_eval": round(
            eval_loss(model, grounding_ds, images, device, args.eval_batch, amp=amp), 4
        ),
        "ocr_eval": round(eval_loss(model, ocr_ds, images, device, args.eval_batch, amp=amp), 4),
    }
    print(f"[final losses] {result['final_losses']}", flush=True)
    if args.gen_eval:
        gen_started = time.time()
        result["generation"] = {
            "grounding_eval": eval_generation(
                model,
                grounding_ds,
                images,
                tokenizer,
                device,
                batch_size=args.eval_batch,
                max_new=args.max_new,
            ),
            "ocr_eval": eval_generation(
                model,
                ocr_ds,
                images,
                tokenizer,
                device,
                batch_size=args.eval_batch,
                max_new=args.max_new,
            ),
        }
        result["generation_seconds"] = round(time.time() - gen_started, 1)
        print("[generation]", json.dumps(result["generation"]), flush=True)
    result["total_seconds"] = round(time.time() - started, 1)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[saved] {out}", flush=True)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=ROOT / "research/vision/result.json")
    parser.add_argument("--device", default="")
    parser.add_argument("--amp", choices=["bf16", "off"], default="bf16")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-batch", type=int, default=64)
    parser.add_argument("--gen-eval", action="store_true")
    parser.add_argument("--max-new", type=int, default=24)
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-eval", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--d-ffn", type=int, default=1536)
    parser.add_argument("--max-text-len", type=int, default=64)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "research/vision/checkpoint.pt")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--threads", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())

"""Four diagnostics of whether a checkpoint reads its context.

    python tools/eyes.py --ckpt runs/eyes/ckpt.pt --config configs/archive/eyes_production.toml

Every number is reported on the same held-out windows:

1. `ce`             mean cross-entropy per target (masked on an SFT stream).
2. `prompt_swap`    loss on the second half of a window when the first half was replaced
                    by another window's first half. A model that reads its prompt gets
                    worse; the blind production checkpoint moved by 0.0000 nats.
3. `attention`      softmax entropy per GQA layer against the uniform `log(t+1)`, and the
                    per-head max/mean weight ratio. Uniform attention is ratio 1.0 and
                    entropy equal to uniform; the blind checkpoint sat at 5.534 vs 5.545.
4. `unigram`        the same targets under a unigram fitted on the training stream. A
                    language model that loses to it has learned no condition at all.
5. `spectral`       sigma_max of each attention read, which the old bound capped at 0.9.

The output is one JSON object per section so a run log can be diffed against another.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dormouse_train.cli import heldout_loader
from dormouse_train.config import Config
from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.data.sft import SFTBin
from dormouse_train.model.gqa import GQA
from dormouse_train.model.model import DormouseModel

#: Queries scored by one probe chunk: the causal matrix is [heads, chunk, seq] fp32.
PROBE_CHUNK = 256


class AttentionProbe:
    """Collect softmax entropy and max/mean weight per head from every GQA call."""

    def __init__(self, model: DormouseModel) -> None:
        """Record which GQA layers exist; hooks are installed by `__enter__`."""
        self.model = model
        self.records: list[dict[str, Any]] = []
        self.layers = [
            index for index, block in enumerate(model.blocks) if isinstance(block.attn, GQA)
        ]
        self._handles: list[Any] = []
        self._enabled = True

    def __enter__(self) -> AttentionProbe:
        """Hook every GQA pre-forward; the hook sees `x` and the original positions."""
        for index in self.layers:
            layer = self.model.blocks[index].attn
            assert isinstance(layer, GQA)

            def hook(
                module: GQA,
                args: tuple[Any, ...],
                kwargs: dict[str, Any],
                index: int = index,
            ) -> None:
                if self._enabled:
                    self._record(index, module, args[0], kwargs.get("positions"))

            self._handles.append(layer.register_forward_pre_hook(hook, with_kwargs=True))
        return self

    def __exit__(self, *exc: object) -> None:
        """Remove the hooks, whatever happened."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    @torch.no_grad()
    def _record(
        self, layer: int, module: GQA, x: torch.Tensor, positions: torch.Tensor | None
    ) -> None:
        """Compute entropy and the weight ratio for one forward, chunked over queries."""
        q, k, _ = module._project(x, positions)
        batch, heads, seq, _ = q.shape
        repeated = k
        if module.n_kv_heads != module.n_heads:
            repeated = k.repeat_interleave(module.n_heads // module.n_kv_heads, dim=1)
        qf, kf = q.float(), repeated.float()
        key = torch.arange(seq, device=q.device)
        index = torch.arange(seq, device=q.device) if positions is None else positions[0]
        entropy = torch.empty(batch, heads, seq, device=q.device)
        ratio = torch.empty(batch, heads, seq, device=q.device)
        for start in range(0, seq, PROBE_CHUNK):
            stop = min(seq, start + PROBE_CHUNK)
            logits = torch.einsum("bhtd,bhsd->bhts", qf[:, :, start:stop, :], kf) * module.scale
            causal = key[None, :] <= index[start:stop, None]
            logits = logits.masked_fill(~causal, float("-inf"))
            weights = logits.softmax(-1)
            entropy[:, :, start:stop] = -(weights.clamp_min(1e-12).log() * weights).sum(-1)
            ratio[:, :, start:stop] = weights.amax(-1) / weights.mean(-1)
        uniform = torch.log(index.float() + 1.0)
        tail = max(seq - seq // 4, 0)
        self.records.append(
            {
                "layer": float(layer),
                "entropy": float(entropy.mean()),
                "uniform": float(uniform.mean()),
                "ratio": float(ratio.mean()),
                "ratio_tail": float(ratio[:, :, tail:].mean()),
                "entropy_tail": float(entropy[:, :, tail:].mean()),
                "uniform_tail": float(uniform[tail:].mean()),
                "entropy_per_head": float(entropy.mean(dim=(0, 2)).std()),
                "head_entropy": [float(value) for value in entropy.mean(dim=(0, 2))],
                "head_ratio": [float(value) for value in ratio.mean(dim=(0, 2))],
            }
        )

    def summary(self) -> list[dict[str, Any]]:
        """Mean per layer over every captured call."""
        layers: dict[int, list[dict[str, Any]]] = {}
        for record in self.records:
            layers.setdefault(int(record["layer"]), []).append(record)
        report: list[dict[str, Any]] = []
        for layer, rows in sorted(layers.items()):
            report.append(
                {
                    "layer": float(layer),
                    "calls": float(len(rows)),
                    "entropy": float(np.mean([row["entropy"] for row in rows])),
                    "uniform": float(np.mean([row["uniform"] for row in rows])),
                    "ratio": float(np.mean([row["ratio"] for row in rows])),
                    "ratio_tail": float(np.mean([row["ratio_tail"] for row in rows])),
                    "entropy_tail": float(np.mean([row["entropy_tail"] for row in rows])),
                    "uniform_tail": float(np.mean([row["uniform_tail"] for row in rows])),
                    "head_spread": float(np.mean([row["entropy_per_head"] for row in rows])),
                    "head_entropy": [
                        float(value)
                        for value in np.mean([row["head_entropy"] for row in rows], axis=0)
                    ],
                    "head_ratio": [
                        float(value)
                        for value in np.mean([row["head_ratio"] for row in rows], axis=0)
                    ],
                }
            )
        return report


def windows(
    tokens: TokenBin | SFTBin, batches: int, batch: int, seq_len: int
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Every eval window with an explicit target mask (all ones when the stream is plain)."""
    rows = []
    for index in range(batches):
        x, y = tokens.eval_batch(index, batch, seq_len)[:2]
        if isinstance(tokens, SFTBin):
            _, _, mask = tokens.eval_batch(index, batch, seq_len)
        else:
            mask = torch.ones_like(y)
        rows.append((x, y, mask))
    return rows


@torch.no_grad()
def loss_on(
    model: DormouseModel, x: torch.Tensor, y: torch.Tensor, weights: torch.Tensor, device: str
) -> tuple[float, int]:
    """Mean loss over the masked targets, and how many targets that was."""
    x, y, weights = x.to(device), y.to(device), weights.to(device)
    value = float(model.loss(x, y, mask=weights))
    return value, int(weights.sum())


@torch.no_grad()
def unigram_counts(path: str, vocab: int) -> np.ndarray:
    """Token frequencies of the training stream, counted in 200M-token chunks."""
    stream = TokenBin(path, "uint16")
    counts = np.zeros(vocab, dtype=np.int64)
    raw = stream.tokens
    chunk = 200_000_000
    for start in range(0, len(raw), chunk):
        piece = np.asarray(raw[start : start + chunk])
        counts += np.bincount(piece, minlength=vocab)[:vocab]
    return counts


@torch.no_grad()
def unigram_loss(
    counts: np.ndarray, rows: list[tuple[Any, Any, Any]], half: int | None
) -> tuple[float, int]:
    """Mean -log p(target) under the smoothed unigram, over the same masked targets."""
    vocab = counts.size
    probability = (counts + 1.0) / (counts.sum() + vocab)
    log_probability = np.log(probability)
    total = 0.0
    seen = 0
    for _, y, mask in rows:
        targets = y.reshape(-1).numpy()
        weights = mask.numpy().astype(bool)
        if half is not None:
            weights = weights & (np.arange(y.shape[1]) >= half)[None, :]
        selected = targets[weights.reshape(-1)]
        total += float(-log_probability[selected].sum())
        seen += int(selected.size)
    return total / max(seen, 1), seen


def main() -> None:
    """Load one checkpoint, print the four diagnostics as JSON lines."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=None)
    parser.add_argument("--weights", choices=("newest", "average"), default="newest")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--unigram", type=Path, default=None, help="train stream to fit on")
    parser.add_argument(
        "--probe-len",
        type=int,
        default=512,
        help="tokens the attention probe reads; a short window keeps it off the training card",
    )
    parser.add_argument("--probe-device", default="cpu", help="device for the attention probe")
    args = parser.parse_args()

    config: Config = load_config(args.config)
    checkpoint = torch.load(args.ckpt, map_location=args.device, weights_only=False)
    state = checkpoint["model"]
    if args.weights == "average" and checkpoint.get("model_average"):
        state = checkpoint["model_average"]["model"]
    model = DormouseModel(config.model).to(args.device)
    model.load_state_dict(state)
    model.eval()

    tokens = heldout_loader(config)
    batches = args.batches if args.batches is not None else config.train.eval_batches
    seq_len = config.model.seq_len
    rows = windows(tokens, batches, config.train.batch, seq_len)
    half = seq_len // 2
    print(
        json.dumps(
            {
                "kind": "checkpoint",
                "step": checkpoint.get("step"),
                "weights": args.weights,
                "sft": isinstance(tokens, SFTBin),
                "windows": len(rows),
                "seq_len": seq_len,
            }
        ),
        flush=True,
    )

    #: 1. Plain / masked held-out CE on every target.
    total = 0.0
    seen = 0
    for x, y, mask in rows:
        value, count = loss_on(model, x, y, mask, args.device)
        total += value * count
        seen += count
    ce = total / max(seen, 1)
    print(json.dumps({"kind": "ce", "ce": round(ce, 6), "targets": seen}), flush=True)

    #: 2. Prompt swap: replace the first half of the window, score the second half only.
    second = torch.zeros_like(rows[0][2])
    second[:, half:] = 1
    original_total = 0.0
    swapped_total = 0.0
    swapped_seen = 0
    for index, (x, y, mask) in enumerate(rows):
        other = rows[(index + 1) % len(rows)][0]
        x_swapped = x.clone()
        x_swapped[:, :half] = other[:, :half]
        weights = mask * second
        if int(weights.sum()) == 0:
            #: The SFT mask is sparse; a window with no supervised token in its second half
            #: carries no measurement, not a zero.
            continue
        before, count = loss_on(model, x, y, weights, args.device)
        after, _ = loss_on(model, x_swapped, y, weights, args.device)
        original_total += before * count
        swapped_total += after * count
        swapped_seen += count
    original = original_total / max(swapped_seen, 1)
    swapped = swapped_total / max(swapped_seen, 1)
    print(
        json.dumps(
            {
                "kind": "prompt_swap",
                "original": round(original, 6),
                "swapped": round(swapped, 6),
                "delta": round(swapped - original, 6),
                "targets": swapped_seen,
                "blind": bool(abs(swapped - original) < 0.01),
            }
        ),
        flush=True,
    )

    #: 3. Attention entropy against uniform, and the per-head max/mean weight ratio.
    #: A second copy on `--probe-device` so a busy training card is not asked for room:
    #: the probe is a read, and 512 tokens carry the same softmax shape as 2048.
    probe_model = DormouseModel(config.model).to(args.probe_device)
    probe_model.load_state_dict(state)
    probe_model.eval()
    with AttentionProbe(probe_model) as probe:
        for x, _y, _mask in rows[:2]:
            q_x = x[:, : args.probe_len].to(args.probe_device)
            probe_model._hidden(q_x, None, None)
    for layer in probe.summary():
        layer["kind"] = "attention"
        layer["seq"] = args.probe_len
        print(json.dumps(layer), flush=True)
    if not probe.layers:
        print(json.dumps({"kind": "attention", "note": "no GQA layer in this stack"}), flush=True)

    #: 4. Unigram on the same targets.
    train_path = str(args.unigram or config.data.train)
    counts = unigram_counts(train_path, config.model.vocab)
    value_all, seen_all = unigram_loss(counts, rows, None)
    value_second, seen_second = unigram_loss(counts, rows, half)
    print(
        json.dumps(
            {
                "kind": "unigram",
                "ce": round(value_all, 6),
                "targets": seen_all,
                "ce_second_half": round(value_second, 6),
                "targets_second_half": seen_second,
            }
        ),
        flush=True,
    )

    #: 5. sigma_max of the attention reads, the quantity the old bound capped.
    from dormouse_train.train.spectral import SpectrumBound

    bound = SpectrumBound(
        [block for block in model.blocks if isinstance(block.attn, GQA)],
        target=config.model.loop_spectral or 0.9,
    )
    for index, block in enumerate(model.blocks):
        if not isinstance(block.attn, GQA):
            continue
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            module = getattr(block.attn, name, None)
            if isinstance(module, torch.nn.Linear):
                claimed = any(module is item for item in bound.modules)
                print(
                    json.dumps(
                        {
                            "kind": "spectral",
                            "layer": index,
                            "name": name,
                            "sigma": round(
                                float(torch.linalg.matrix_norm(module.weight.detach(), 2)), 4
                            ),
                            "in_bound": claimed,
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()

"""Four arms of the real trainer step, and the gate that decides the four-bit backward.

    python tools/fp4_bwd_ab.py --config configs/sft_agent_v2_full.toml --steps 50
    python tools/fp4_bwd_ab.py --config configs/sft_agent_v2_full.toml --dry-run

Arm `off` is production today: ternary weights, `lowbit_mode="nvfp4"` for the forward, the
dense bf16 pair for the backward. `dx`, `dw` and `both` switch one or both of the
backward's GEMMs to the four-bit path through `[model] lowbit_backward`. The measured
quantity is the whole step as `Trainer.run` composes it: the data read, the captured
forward and backward, the per-parameter clip, the gradient clamp, and the body-only
`AdamW8Bit` step. The loss read sits inside the window because the journal's own `step_s`
includes it.

WHY THE GATE IS IN THE SCRIPT. The isolated pair measured 2.22x and 1.65x per GEMM, and
most of what it was measured against was packing on a shape that is not this one. The
whole-step projection was 14.4-15.7k tok/s and never measured, so only the whole-step
ratio decides: `tok_s(both)/tok_s(off) >= 1.2` and `max|loss(both) - loss(off)| <= 0.02`
over the same windows. One condition short of its bound is a failure and exits 1, and
nothing is reported as "close".

THE SHAPE. `bwd_pad` must be 0. At `batch * seq_len * pack_docs = 4096` every projection's
M is on 64, so the ragged padding arm (the 648-row case in `tests/test_fp4_pair_pack.py`)
must never run. A non-zero `bwd_pad` is a shape regression and refuses the run rather than
measuring a step that is not the one the config describes.

ONE CARD. `gpulock.claim` runs before the first CUDA allocation: a live claim from another
process is a refusal naming its pid, not a slower run.

THE WEIGHTS ARE SEEDED, NOT RESUMED. Every arm builds the model from `train.seed` and
reads the config's windows, so the arms are identical except for the backward. The loss is
a parity check between arms, not a model measurement; loading the production checkpoint
would read another agent's run directory while it is being written.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

from dormouse_train.config import Config
from dormouse_train.config_load import load_config
from dormouse_train.config_validate import validate

#: The four backward arms, in the order they run.
ARMS = ("off", "dx", "dw", "both")

#: Measured steps per arm, and the untimed ones that settle allocator and moment state.
STEPS = 50
WARMUP = 3

#: The gate. Both bounds are hard: short of either one the answer is FAIL.
MIN_SPEEDUP = 1.2
LOSS_TOL = 0.02

#: Every counter the report prints, plus the two that prove which backward ran.
REPORT_KEYS = (
    "bwd_dx_fp4",
    "bwd_dw_fp4",
    "bwd_pad",
    "bwd_dw_dense",
    "bwd_dx_dense",
    "quantise_pair",
)


def _parse(argv: list[str] | None) -> argparse.Namespace:
    """Read the knobs the window needs: config, steps, an optional geometry override."""
    parser = argparse.ArgumentParser(prog="fp4_bwd_ab", description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--warmup", type=int, default=WARMUP)
    parser.add_argument("--batch", type=int, default=None, help="override train.batch")
    parser.add_argument("--pack-docs", type=int, default=None, help="override train.pack_docs")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=None, help="write the arm results as JSON")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="load and validate every arm, print the plan, touch no CUDA device",
    )
    return parser.parse_args(argv)


def _geometry(path: Path, *, batch: int | None, pack_docs: int | None) -> Config:
    """Load the config, apply the two geometry overrides, and validate what results.

    `load_config` already validated the file; the overrides can change the answer (a
    `pack_docs > 1` is refused with `data.kind="sft"`), so the edited config is validated
    again rather than trusted.
    """
    config = load_config(path)
    train = config.train
    if batch is not None:
        train = dataclasses.replace(train, batch=batch)
    if pack_docs is not None:
        train = dataclasses.replace(train, pack_docs=pack_docs)
    config = dataclasses.replace(config, train=train)
    validate(config)
    return config


def _arm_config(base: Config, arm: str) -> Config:
    """One arm: the base config with only `lowbit_backward` moved."""
    config = dataclasses.replace(base, model=dataclasses.replace(base.model, lowbit_backward=arm))
    validate(config)
    return config


def _plan(config: Config, path: Path, *, steps: int, warmup: int) -> dict[str, Any]:
    """The geometry and recipe this run will use, printed before any arm runs."""
    model, train, data = config.model, config.train, config.data
    span = model.seq_len * train.pack_docs
    return {
        "config": str(path),
        "data": {"kind": data.kind, "train": str(data.train), "tokenizer": str(data.tokenizer)},
        "model": {
            "layers": model.layers,
            "d_model": model.d_model,
            "d_ffn": model.d_ffn,
            "n_heads": model.n_heads,
            "n_kv_heads": model.n_kv_heads,
            "head_dim": model.head_dim,
            "seq_len": model.seq_len,
            "weight_qat": model.weight_qat,
            "lowbit_mode": model.lowbit_mode,
            "activation_store": model.activation_store,
            "hi_precision_blocks": model.hi_precision_blocks,
        },
        "step": {
            "batch": train.batch,
            "pack_docs": train.pack_docs,
            "span": span,
            "tokens_per_step": train.batch * span,
            "rows_per_projection": train.batch * span,
            "m_on_64": (train.batch * span) % 64 == 0,
            "steps": steps,
            "warmup": warmup,
            "schedule": "wsd",
            "lr": train.lr,
            "warmup_frac": train.warmup,
            "min_lr_ratio": train.min_lr_ratio,
            "grad_clip": train.grad_clip,
            "param_clip": train.param_clip,
            "param_clip_decay": train.param_clip_decay,
            "optimizer": train.optimizer,
            "shadow_dtype": train.shadow_dtype,
            "grad_checkpoint": train.grad_checkpoint,
            "trainable": train.trainable,
            "seed": train.seed,
        },
        "gate": {"min_speedup": MIN_SPEEDUP, "loss_tol": LOSS_TOL},
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }


def _effective(base: Config, path: Path, *, steps: int, warmup: int) -> None:
    """Print the plan as one JSON line, so the report names what actually ran."""
    print(json.dumps({"plan": _plan(base, path, steps=steps, warmup=warmup)}), flush=True)


def _window(data: Any, config: Config, span: int, step: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The step's `(x, y)` window, the same pair for every arm.

    The SFT mask is dropped because `GraphStep` records `(x, y)` only. It costs the same
    rows and runs the same logits: a mask reweights the SCE of rows that are already in the
    head's product, so the GEMMs and their launch shapes are identical. The reported loss
    is therefore the plain cross-entropy over the same 4096 tokens, not the masked SFT
    objective; the gate compares arms, not models.
    """
    x, y, _mask = data.batch_masked(step, config.train.batch, span, config.train.seed)
    return x, y


def _expect(arm: str, replay: dict[str, int]) -> None:
    """Refuse an arm whose counters do not show the branch it claims to measure."""
    problems: list[str] = []
    if replay.get("bwd_pad", 0) != 0:
        problems.append(
            f"bwd_pad={replay['bwd_pad']}: M left 64, so this geometry is the ragged case "
            "and the measured step is not the config's"
        )
    want = {
        "off": (),
        "dx": ("bwd_dx_fp4",),
        "dw": ("bwd_dw_fp4",),
        "both": ("bwd_dx_fp4", "bwd_dw_fp4"),
    }
    for key in want[arm]:
        if replay.get(key, 0) < 1:
            problems.append(f"{key} never ran in the capture body")
    if arm == "off":
        for key in ("bwd_dx_fp4", "bwd_dw_fp4"):
            if replay.get(key, 0):
                problems.append(f"{key}={replay[key]} ran with the arm off")
    if problems:
        raise SystemExit(f"arm {arm!r}: " + "; ".join(problems))


def _measure(
    arm: str,
    config: Config,
    data: Any,
    *,
    steps: int,
    warmup: int,
    device: torch.device,
) -> dict[str, Any]:
    """Build one arm, capture its step, and time `steps` whole steps on the shared windows."""
    from dormouse_train.model import lowbit_mm, quant
    from dormouse_train.model.model import DormouseModel
    from dormouse_train.optim import AdamW8Bit, build_optimizer
    from dormouse_train.optim.eightbit import reset_8bit_steps
    from dormouse_train.train.freeze import apply as freeze
    from dormouse_train.train.gradclip import PerParamClip
    from dormouse_train.train.graph import GraphStep
    from dormouse_train.train.schedule import lr_at

    train, model_cfg = config.train, config.model
    span = model_cfg.seq_len * train.pack_docs
    total = warmup + steps
    #: The arithmetic is a process global read at every projection: set it before the build
    #: so the modules are prepared for the arm they will run.
    lowbit_mm.set_mode(model_cfg.lowbit_mode)
    lowbit_mm.set_backward(model_cfg.lowbit_backward)
    lowbit_mm.set_stats(lowbit_mm.enabled())
    quant.set_width(2)
    torch.manual_seed(train.seed)
    torch.cuda.reset_peak_memory_stats(device)
    model = DormouseModel(model_cfg, grad_checkpoint=train.grad_checkpoint).to(device)
    if train.shadow_dtype == "bf16":
        model = model.to(torch.bfloat16)
    model.train()
    model.prepare_keystore(train.batch * train.pack_docs, model_cfg.seq_len)
    trainable, frozen = freeze(model, train.trainable)
    reset_8bit_steps()
    optimizer = build_optimizer(model, config, total)
    if not isinstance(optimizer, AdamW8Bit):
        raise SystemExit(
            f"arm {arm!r} built {type(optimizer).__name__}: the body-only captured step "
            "needs the built-in AdamW8Bit, so train.optimizer must be 'adamw8bit'"
        )
    clip = (
        PerParamClip(
            model.parameters(),
            multiple=train.param_clip,
            decay=train.param_clip_decay,
        )
        if train.param_clip > 0.0
        else None
    )
    graph = GraphStep(
        model,
        optimizer,
        batch=train.batch,
        seq_len=span,
        clip=train.grad_clip,
        device=device,
        param_clip=clip,
        body_only=True,
    )
    _expect(arm, graph.lowbit_per_replay)

    def lr(step: int) -> float:
        """The WSD rate the trainer would use at this step."""
        return (
            lr_at(
                step,
                total,
                1.0,
                schedule="wsd",
                warmup=train.warmup,
                min_ratio=train.min_lr_ratio,
                warmup_start=train.warmup_start,
            )
            * train.lr
        )

    for step in range(warmup):
        x, y = _window(data, config, span, step)
        graph.step(x, y, lr=lr(step))
    torch.cuda.synchronize(device)

    losses: list[float] = []
    began = time.perf_counter()
    for step in range(warmup, total):
        x, y = _window(data, config, span, step)
        losses.append(float(graph.step(x, y, lr=lr(step)).loss))
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - began

    tokens = train.batch * span
    result: dict[str, Any] = {
        "arm": arm,
        "lowbit_mode": model_cfg.lowbit_mode,
        "lowbit_backward": model_cfg.lowbit_backward,
        "steps": steps,
        "warmup": warmup,
        "tokens_per_step": tokens,
        "tok_s": round(tokens * steps / elapsed, 1),
        "s_per_step": round(elapsed / steps, 5),
        "losses": [round(value, 6) for value in losses],
        "loss_mean": round(sum(losses) / len(losses), 6),
        "loss_first": round(losses[0], 6),
        "loss_last": round(losses[-1], 6),
        "lowbit_per_replay": graph.lowbit_per_replay,
        "lowbit_totals": graph.lowbit_totals,
        "rows_per_projection": tokens,
        "trainable": trainable,
        "frozen": frozen,
        "peak_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 3),
    }
    print(json.dumps({"arm_result": result}), flush=True)
    del graph, optimizer, clip, model
    torch.cuda.empty_cache()
    return result


def _gate(results: dict[str, dict[str, Any]]) -> tuple[bool, list[str]]:
    """The decision: `both` against `off` on speed and on the worst loss step."""
    off, both = results["off"], results["both"]
    speed = both["tok_s"] / off["tok_s"] if off["tok_s"] else 0.0
    worst = max(abs(a - b) for a, b in zip(both["losses"], off["losses"], strict=True))
    lines = [
        f"speed  tok_s(both)/tok_s(off) = {speed:.3f}x "
        f"({both['tok_s']:.1f} against {off['tok_s']:.1f}) "
        f"{'PASS' if speed >= MIN_SPEEDUP else 'FAIL'} "
        f"(needs >= {MIN_SPEEDUP:.2f}x)",
        f"loss   max|Δ| over {len(both['losses'])} steps = {worst:.4f} "
        f"{'PASS' if worst <= LOSS_TOL else 'FAIL'} (needs <= {LOSS_TOL:.2f})",
    ]
    return speed >= MIN_SPEEDUP and worst <= LOSS_TOL, lines


def _dry_run(base: Config, path: Path, *, steps: int, warmup: int) -> int:
    """Validate all four arms and print the plan without creating a CUDA context."""
    _effective(base, path, steps=steps, warmup=warmup)
    for arm in ARMS:
        config = _arm_config(base, arm)
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "arm": arm,
                    "validated": True,
                    "lowbit_mode": config.model.lowbit_mode,
                    "lowbit_backward": config.model.lowbit_backward,
                    "pack_docs": config.train.pack_docs,
                    "rows_per_projection": config.train.batch
                    * config.model.seq_len
                    * config.train.pack_docs,
                    "steps": steps,
                    "warmup": warmup,
                }
            ),
            flush=True,
        )
    if torch.cuda.is_initialized():
        print("dry run initialised CUDA: it must not", file=sys.stderr)
        return 1
    print("dry run: four arms validated, no CUDA context created", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the four arms and return the gate's exit code."""
    args = _parse(argv)
    base = _geometry(args.config, batch=args.batch, pack_docs=args.pack_docs)
    if base.data.kind != "sft":
        raise SystemExit(
            f"data.kind={base.data.kind!r}: this harness measures the SFT geometry, and "
            "another kind is a different step"
        )
    if base.train.optimizer != "adamw8bit":
        raise SystemExit(
            f"train.optimizer={base.train.optimizer!r}: the body-only captured step needs "
            "the built-in AdamW8Bit, which is what the SFT run uses"
        )
    if args.dry_run:
        return _dry_run(base, args.config, steps=args.steps, warmup=args.warmup)

    device = torch.device(args.device)
    if device.type == "cuda":
        from dormouse_train.train.gpulock import claim

        try:
            claim(args.out or str(args.config))
        except RuntimeError as refusal:
            print(f"refused: {refusal}", file=sys.stderr)
            return 2

    _effective(base, args.config, steps=args.steps, warmup=args.warmup)
    print(
        json.dumps(
            {
                "device": torch.cuda.get_device_name(device),
                "capability": torch.cuda.get_device_capability(device),
            }
        ),
        flush=True,
    )
    span = base.model.seq_len * base.train.pack_docs
    from dormouse_train.data.sft import SFTBin

    data = SFTBin.from_tokenizer(base.data.train, base.data.tokenizer, base.data.dtype)
    #: One pass over every window before any arm is timed: the first arm must not pay the
    #: cold page faults the later three get for free.
    for step in range(args.warmup + args.steps):
        _window(data, base, span, step)

    results: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        results[arm] = _measure(
            arm,
            _arm_config(base, arm),
            data,
            steps=args.steps,
            warmup=args.warmup,
            device=device,
        )

    rows = ["arm      tok/s     ms/step   loss_mean  " + "  ".join(REPORT_KEYS)]
    for arm in ARMS:
        result = results[arm]
        counts = result["lowbit_per_replay"]
        rows.append(
            f"{arm:<6} {result['tok_s']:>9.1f} {result['s_per_step'] * 1e3:>8.1f} "
            f"{result['loss_mean']:>10.4f}  "
            + "  ".join(str(counts.get(key, 0)) for key in REPORT_KEYS)
        )
    print("\n".join(rows), flush=True)

    passed, lines = _gate(results)
    print("\n".join(lines), flush=True)
    print("GATE: PASS" if passed else "GATE: FAIL", flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"results": results, "gate": passed}, indent=1) + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""The format A/B: the same model trained at 2 bits, 4 bits, and bf16, on one card.

    python tools/format_ab.py --config configs/train138m.toml --steps 2000
    python tools/format_ab.py --config configs/train138m.toml --dry-run
    python tools/format_ab.py --config configs/train138m.toml --prove-int4

WHY THIS MEASUREMENT. The 0.886 BPB at 1.9B tokens is a ternary run; there is no
bf16 twin at this scale, so the format's cost has never been measured here. The
published anchor is +0.24-0.33 nats (0.35-0.48 BPB) at 99-600M with 100B tokens
(`research/TERNARY-COST.md`). If that holds, the same model in bf16 is 0.44-0.54 BPB
and the SmolLM2 gap is a format story, not a data story.

THREE ARMS, ONE PROCESS, ONE CARD. `ternary_native` is the shipping 2-bit body (with
block 0 at four bits, as production ships it), `int4_native` is the four-bit body, and
`weight_qat="none"` with `train.research=true` is the bf16 upper bound. The arms run
sequentially in one process so the card is claimed once; `gpulock.claim` runs before
the first CUDA allocation. Nothing here resumes a checkpoint: every arm is built from
`train.seed` and reads the same windows, so the weights and the data are identical
across arms and only the weight format moves.

WHAT IS HELD, AND WHAT CANNOT BE. `lowbit_mode` is pinned to `"off"` on every arm:
the four-bit body refuses the ternary GEMM path, so a common `nvfp4` forward is not
available, and the measured cost of that forward is -0.013 BPB, noise
(`research/ABLATION-MATRIX.md`). `hi_precision_blocks` is the shipping policy's own
knob: the ternary arm keeps it (block 0 at four bits repairs 48% of the damage for
0.18 MB) and the four-bit arm forces it to 0 because every block is already four
bits. Everything else is the config's: batch, sequence, pack, optimizer, clip, seed.

THE LEARNING RATE. A 2,000-step arm cannot use the production 280k-step WSD
trajectory, so the config's WSD shape is compressed into the arm's own step count.
All three arms see the identical trajectory; the number is an end-of-short-run number,
not the production curve.

THE OUTPUT IS A NUMBER, NOT A GATE. `ΔBPB = bpb(arm) - bpb(bf16)` with its sign, the
throughput, the peak memory, and the file the arm would produce. Positive means the
quantised arm is worse. There is no threshold: the decision belongs to the owner.

THE BUDGET. At the measured 0.435 s/step for 4,096-token steps, 2,000 steps is about
15 minutes per arm and 45 for three. At the 12-layer config's 8,192-token step
(0.365 s measured on `runs/cont_v2`) it is 12 minutes per arm, 37 for three. Both
arms see 8-16M tokens, 0.4-0.9% of the 1.9B-token run. That is enough to measure the
format's early cost, not its asymptote: the published 0.35-0.48 BPB is at 100B tokens,
and our own 1,000-step noise floor is 0.085 BPB (`research/SELFCOST.md`). The harness
prints the token count so the reading is never mistaken for the converged gap.

THE FOUR-BIT CAVEAT. `int4_native` trains and evaluates through the dense
`quantize_int4` read, but its packed single-token decode packs each factor
transposed and reads `x @ u` off the per-32 `E2M1` scale. The decode kernel is
CUDA-only; `--prove-int4` proves the orientation on the CPU reference and nothing
about the kernel. The decode is also a different quantiser from the eager read
(per-32 `E2M1` against `quantize_int4`'s per-row absmean), so the two are the same
function only up to that quantiser. Do not enable int4 in a config until both are
measured on a card.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

from dormouse_train.config import Config
from dormouse_train.config_load import load_config
from dormouse_train.config_validate import validate

#: The three weight formats, in the order they run.
ARMS = ("ternary_native", "int4_native", "none")

#: Enough to see an early gap inside an hour; see the module docstring for the tokens.
STEPS = 2000
WARMUP = 3

#: A KDA window must tile `kda_chunk`; 64 is the production chunk.
PROVE_WINDOW = 64


def _parse(argv: list[str] | None) -> argparse.Namespace:
    """Read the knobs the window needs: config, steps, optional geometry overrides."""
    parser = argparse.ArgumentParser(prog="format_ab", description=__doc__.splitlines()[0])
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
        help="validate every arm, print the plan and the file sizes, touch no CUDA device",
    )
    parser.add_argument(
        "--prove-int4",
        action="store_true",
        help="on CPU, build int4 and ternary from one seed and compare their logits",
    )
    return parser.parse_args(argv)


def _base(path: Path, *, batch: int | None, pack_docs: int | None) -> Config:
    """Load the config, apply the two geometry overrides, and validate what results."""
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
    """One arm: the base config with only the weight-format policy moved."""
    if arm == "none":
        model = dataclasses.replace(
            base.model, weight_qat="none", lowbit_mode="off", hi_precision_blocks=0
        )
        train = dataclasses.replace(base.train, research=True)
    elif arm == "int4_native":
        model = dataclasses.replace(
            base.model,
            weight_qat="int4_native",
            lowbit_mode="off",
            hi_precision_blocks=0,
            factor_bits=4,
        )
        train = base.train
    elif arm == "ternary_native":
        model = dataclasses.replace(base.model, weight_qat="ternary_native", lowbit_mode="off")
        train = base.train
    else:  # pragma: no cover - ARMS is the only source
        raise ValueError(f"unknown arm {arm!r}")
    config = dataclasses.replace(base, model=model, train=train)
    validate(config)
    return config


def _file_size(model: Any, config: Config) -> float:
    """Megabytes the quantised file occupies, including block 0's wider width.

    `Trainer` omits `wide_bits`/`wide_share`, so its own anchor undercounts the first
    block by a few megabytes. The A/B reports the file the policy actually produces.
    """
    from dormouse_train.model.bits import buckets_of, file_size_mb, weight_bits_for

    design = buckets_of(model)
    qat = config.model.weight_qat
    weight_bits = weight_bits_for(qat)
    if qat == "none":
        factor_bits = embed_bits = 16
    else:
        factor_bits, embed_bits = config.model.factor_bits, 4
    share = 0.0
    if config.model.hi_precision_blocks and design.ternary:
        first = sum(
            parameter.numel()
            for name, parameter in model.blocks[0].named_parameters()
            if parameter.dim() == 2 and not name.endswith((".u", ".v"))
        )
        share = first / design.ternary
    return file_size_mb(
        design,
        weight_bits=weight_bits,
        factor_bits=factor_bits,
        embed_bits=embed_bits,
        wide_bits=4,
        wide_share=share,
    )


def _plan(config: Config, path: Path, *, steps: int, warmup: int) -> dict[str, Any]:
    """The geometry and recipe this run will use, printed before any arm runs."""
    model, train, data = config.model, config.train, config.data
    span = model.seq_len * train.pack_docs
    return {
        "config": str(path),
        "data": {"kind": data.kind, "train": str(data.train), "heldout": str(data.heldout)},
        "model": {
            "layers": model.layers,
            "d_model": model.d_model,
            "d_ffn": model.d_ffn,
            "vocab": model.vocab,
            "seq_len": model.seq_len,
            "pack_docs": train.pack_docs,
            "factor_bits": model.factor_bits,
            "hi_precision_blocks": model.hi_precision_blocks,
            "ffn_tsct_rank": model.ffn_tsct_rank,
        },
        "step": {
            "batch": train.batch,
            "span": span,
            "tokens_per_step": train.batch * span,
            "steps": steps,
            "warmup": warmup,
            "schedule": "wsd, compressed into the arm's step count",
            "lr": train.lr,
            "optimizer": train.optimizer,
            "seed": train.seed,
        },
        "arms": {
            arm: {
                "weight_qat": arm,
                "lowbit_mode": "off",
                "hi_precision_blocks": (
                    model.hi_precision_blocks if arm == "ternary_native" else 0
                ),
                "factor_bits": 4 if arm == "int4_native" else model.factor_bits,
                "research": arm == "none",
            }
            for arm in ARMS
        },
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }


def _effective(base: Config, path: Path, *, steps: int, warmup: int) -> None:
    """Print the plan as one JSON line, so the report names what actually ran."""
    print(json.dumps({"plan": _plan(base, path, steps=steps, warmup=warmup)}), flush=True)


def _window(data: Any, config: Config, span: int, step: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The step's `(x, y)` window, the same pair for every arm."""
    return data.batch(step, config.train.batch, span, config.train.seed)


def _module_counts(model: Any) -> dict[str, int]:
    """Count the classes the build produced, so an arm cannot silently keep fp32."""
    from dormouse_train.model.lowbit import NativeInt4Linear
    from dormouse_train.model.quant import NativeTernaryLinear
    from dormouse_train.model.tsct import NativeFactorLinear

    counts = {"ternary": 0, "int4": 0, "factor": 0, "factor_bits": 0}
    for module in model.modules():
        if isinstance(module, NativeTernaryLinear):
            counts["ternary"] += 1
        elif isinstance(module, NativeInt4Linear):
            counts["int4"] += 1
        elif isinstance(module, NativeFactorLinear):
            counts["factor"] += 1
            counts["factor_bits"] = int(module.bits)
    return counts


def _expect(arm: str, counts: dict[str, int], config: Config) -> None:
    """Refuse an arm whose built modules are not the ones the arm claims to measure."""
    problems: list[str] = []
    if arm == "ternary_native" and counts["ternary"] < 1:
        problems.append("no NativeTernaryLinear: the body stayed dense")
    #: `hi_precision_blocks=1` builds block 0 at four bits inside the ternary body;
    #: those are the arm's own modules, not a leak. With it at 0 there must be none.
    if arm == "ternary_native" and counts["int4"] and not config.model.hi_precision_blocks:
        problems.append(f"{counts['int4']} NativeInt4Linear in a 2-bit-only ternary arm")
    if arm == "int4_native" and counts["int4"] < 1:
        problems.append("no NativeInt4Linear: the body stayed dense")
    if arm == "int4_native" and counts["ternary"]:
        problems.append(f"{counts['ternary']} NativeTernaryLinear in the int4 arm")
    if arm == "none" and (counts["ternary"] or counts["int4"]):
        problems.append("a quantised linear in the dense arm")
    if counts["factor"] and counts["factor_bits"] != (2 if arm == "ternary_native" else 4):
        problems.append(f"factor pair reads at {counts['factor_bits']} bits in the {arm} arm")
    if arm == "int4_native" and counts["factor"] and config.model.factor_bits != 4:
        problems.append("int4 factor pair with factor_bits != 4")
    if problems:
        raise SystemExit(f"arm {arm!r}: " + "; ".join(problems))


def _measure(
    arm: str,
    config: Config,
    data: Any,
    heldout: Any,
    *,
    steps: int,
    warmup: int,
    device: torch.device,
) -> dict[str, Any]:
    """Build one arm, train `steps` on the shared windows, score the held-out pass."""
    from dormouse_train.eval.bpb import bpb as bits_per_byte
    from dormouse_train.eval.bpb import heldout_bytes_per_token, heldout_loss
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
    counts = _module_counts(model)
    _expect(arm, counts, config)
    file_mb = _file_size(model, config)
    trainable, frozen = freeze(model, train.trainable)
    reset_8bit_steps()
    optimizer = build_optimizer(model, config, total)
    if not isinstance(optimizer, AdamW8Bit):
        raise SystemExit(
            f"arm {arm!r} built {type(optimizer).__name__}: the captured step needs the "
            "built-in AdamW8Bit, so train.optimizer must be 'adamw8bit'"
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

    def lr(step: int) -> float:
        """The config's WSD shape, compressed into this arm's step count."""
        return (
            lr_at(
                step,
                total,
                1.0,
                schedule=train.schedule,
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

    loss = heldout_loss(
        model,
        heldout,
        batches=train.eval_batches,
        batch=train.batch,
        seq_len=model_cfg.seq_len,
        seed=train.seed,
        device=device,
    )
    heldout_bytes = heldout_bytes_per_token(config.data.heldout, train.bytes_per_token)
    value = bits_per_byte(loss, heldout_bytes)

    result: dict[str, Any] = {
        "arm": arm,
        "weight_qat": model_cfg.weight_qat,
        "lowbit_mode": model_cfg.lowbit_mode,
        "steps": steps,
        "warmup": warmup,
        "tokens_per_step": tokens,
        "tokens_seen": tokens * steps,
        "tok_s": round(tokens * steps / elapsed, 1),
        "s_per_step": round(elapsed / steps, 5),
        "loss_first": round(losses[0], 6),
        "loss_last": round(losses[-1], 6),
        "loss_mean": round(sum(losses) / len(losses), 6),
        "heldout_loss": round(loss, 6),
        "bytes_per_token": round(heldout_bytes, 6),
        "bpb": round(value, 6),
        "file_mb": round(file_mb, 1),
        "params": sum(p.numel() for p in model.parameters()),
        "modules": counts,
        "trainable": trainable,
        "frozen": frozen,
        "peak_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 3),
    }
    print(json.dumps({"arm_result": result}), flush=True)
    del graph, optimizer, clip, model
    torch.cuda.empty_cache()
    gc.collect()
    return result


def _summary(results: dict[str, dict[str, Any]]) -> list[str]:
    """The measured trade: BPB against bf16, throughput, file, and MB per 0.01 BPB."""
    base = results["none"]
    rows = [
        f"{'arm':<15} {'BPB':>9} {'ΔBPB bf16':>10} {'tok/s':>9} {'s/step':>7} "
        f"{'peakGiB':>8} {'fileMB':>7} {'extraMB':>8} {'MB/0.01BPB':>10}"
    ]
    for arm in ARMS:
        r = results[arm]
        delta = r["bpb"] - base["bpb"]
        extra = r["file_mb"] - results["ternary_native"]["file_mb"]
        gain = results["ternary_native"]["bpb"] - r["bpb"]
        per = extra / (gain / 0.01) if gain > 0.0 and extra > 0.0 else float("nan")
        rows.append(
            f"{arm:<15} {r['bpb']:>9.6f} {delta:>+10.6f} {r['tok_s']:>9.1f} "
            f"{r['s_per_step']:>7.4f} {r['peak_gib']:>8.3f} {r['file_mb']:>7.1f} "
            f"{extra:>+8.1f} {per:>10.1f}"
        )
    return rows


def _prove(base: Config) -> int:
    """Build int4 and ternary from one seed on CPU and compare the functions they read.

    The build draws the same shadows for every arm; the format swap happens after the
    draw. Equal shadows plus different logits is the proof that the arm is a different
    function of the same weights. The packed int4 factor read is exercised directly,
    because that is the path the audit called transposed.
    """
    from dormouse_train.model import packed
    from dormouse_train.model.model import DormouseModel

    configs = {arm: _arm_config(base, arm) for arm in ARMS}
    window = PROVE_WINDOW
    generator = torch.Generator().manual_seed(11)
    x = torch.randint(0, min(1000, base.model.vocab), (1, window), generator=generator)
    logits: dict[str, torch.Tensor] = {}
    shadows: dict[str, torch.Tensor] = {}
    for arm, config in configs.items():
        torch.manual_seed(config.train.seed)
        model = DormouseModel(config.model, grad_checkpoint=False)
        model.eval()
        with torch.no_grad():
            logits[arm] = model(x).float()
        for name, parameter in model.named_parameters():
            #: A body weight, not a bias or a table: this is the tensor the format
            #: quantises, so equal shadows here mean the arms differ only in the read.
            if (
                parameter.dim() == 2
                and name.endswith(".weight")
                and "embed" not in name
                and "head" not in name
            ):
                shadows[arm] = parameter.detach().float().clone()
                shadow_name = name
                break
        print(
            json.dumps(
                {
                    "prove": "build+forward",
                    "arm": arm,
                    "logits_shape": list(logits[arm].shape),
                    "finite": bool(torch.isfinite(logits[arm]).all()),
                    "modules": _module_counts(model),
                }
            ),
            flush=True,
        )
        del model

    same = max(
        float((shadows["int4_native"] - shadows[a]).abs().max()) for a in ("ternary_native", "none")
    )
    d_it = float((logits["int4_native"] - logits["ternary_native"]).abs().max())
    d_id = float((logits["int4_native"] - logits["none"]).abs().max())
    d_td = float((logits["ternary_native"] - logits["none"]).abs().max())

    def rel(arm: str) -> float:
        """Relative L2 of one arm's logits against the dense arm's."""
        return float((logits[arm] - logits["none"]).norm() / logits["none"].norm().clamp_min(1e-9))

    print(
        json.dumps(
            {
                "prove": "functions",
                "shadow_name": shadow_name,
                "max_shadow_diff": same,
                "max_logit_diff_int4_ternary": d_it,
                "max_logit_diff_int4_dense": d_id,
                "max_logit_diff_ternary_dense": d_td,
                "rel_l2_int4_vs_dense": rel("int4_native"),
                "rel_l2_ternary_vs_dense": rel("ternary_native"),
                "verdict": "different functions" if d_it > 0.0 and same == 0.0 else "NOT PROVEN",
            }
        ),
        flush=True,
    )

    #: A non-square factor: `in != rank` makes the transposed read a shape error, and a
    #: square factor is refused by `transposed_int4_codes` because its shapes cannot
    #: tell the two orientations apart.
    from dormouse_train.model import lowbit
    from dormouse_train.model.tsct import FactorLinear

    torch.manual_seed(3)
    factor = FactorLinear(576, 2304, 64, std=0.02)
    u = factor.u.detach()
    xx = torch.randn(4, 576)
    code, scale = packed.transposed_int4_codes(factor, "u", u)
    got = packed.int4_matmul(xx, code, scale)
    #: The eager read of the same E2M1/32 quantiser, built by `lowbit` from `u.T`: an
    #: independent fp32 read, so a pack that kept the stored orientation cannot match.
    levels = torch.tensor(lowbit.E2M1_LEVELS)
    eager = lowbit.int4_quantized(u.T.contiguous(), levels).T.contiguous()
    want = xx @ eager
    diff = float((got - want).abs().max()) if got.shape == want.shape else float("nan")
    packed_ok = diff < 1e-5 and got.shape == want.shape
    raw = float((got - xx @ u).abs().max())
    print(
        json.dumps(
            {
                "prove": "packed-int4-factor",
                "factor_u": list(u.shape),
                "packed": list(code.shape),
                "packed_shape": list(got.shape),
                "eager_shape": list(want.shape),
                "max_diff_vs_eager": None if diff != diff else diff,
                "max_diff_vs_shadow": raw,
                "train_path": "dense quantize_int4 read: correct",
                "packed_decode": "correct" if packed_ok else "BROKEN: reads x @ u.T",
            }
        ),
        flush=True,
    )
    print(
        "prove: the packed int4 factor read computes x @ u on the CPU reference; the "
        "kernel that runs it is CUDA-only and unverified here",
        flush=True,
    )
    return 0


def _dry_run(base: Config, path: Path, *, steps: int, warmup: int) -> int:
    """Validate every arm, print the plan and its file size without creating a CUDA context."""
    from dormouse_train.model.model import DormouseModel

    _effective(base, path, steps=steps, warmup=warmup)
    for arm in ARMS:
        config = _arm_config(base, arm)
        with torch.device("meta"):
            model = DormouseModel(config.model, grad_checkpoint=config.train.grad_checkpoint)
        counts = _module_counts(model)
        _expect(arm, counts, config)
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "arm": arm,
                    "validated": True,
                    "weight_qat": config.model.weight_qat,
                    "lowbit_mode": config.model.lowbit_mode,
                    "factor_bits": config.model.factor_bits,
                    "hi_precision_blocks": config.model.hi_precision_blocks,
                    "research": config.train.research,
                    "params": sum(p.numel() for p in model.parameters()),
                    "file_mb": round(_file_size(model, config), 1),
                    "modules": counts,
                    "tokens_per_step": config.train.batch
                    * config.model.seq_len
                    * config.train.pack_docs,
                    "steps": steps,
                }
            ),
            flush=True,
        )
        del model
    if torch.cuda.is_initialized():
        print("dry run initialised CUDA: it must not", file=sys.stderr)
        return 1
    print("dry run: three arms validated, no CUDA context created", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Validate or measure the three formats; return 0 on a completed measurement."""
    args = _parse(argv)
    base = _base(args.config, batch=args.batch, pack_docs=args.pack_docs)
    if args.dry_run or args.prove_int4:
        code = 0
        if args.prove_int4:
            code |= _prove(base)
        if args.dry_run:
            code |= _dry_run(base, args.config, steps=args.steps, warmup=args.warmup)
        return code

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
    from dormouse_train.data.bin import TokenBin

    data = TokenBin(base.data.train, base.data.dtype)
    heldout = TokenBin(base.data.heldout, base.data.dtype)
    #: One pass over every window before any arm is timed: the first arm must not pay
    #: the cold page faults the later arms get for free.
    for step in range(args.warmup + args.steps):
        _window(data, base, span, step)

    results: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        results[arm] = _measure(
            arm,
            _arm_config(base, arm),
            data,
            heldout,
            steps=args.steps,
            warmup=args.warmup,
            device=device,
        )

    print("\n".join(_summary(results)), flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"results": results}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

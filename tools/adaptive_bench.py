"""Twenty steps per arm: wall-clock, tokens/s, and training BPB from one tree.

The arms are the adaptive mechanisms the stack now carries, each a `ModelConfig`
over the same base geometry:

    plain    dense GQA, torch pointwise path
    loop2    two passes over the middle window
    kda_gqa  the hybrid attention pattern
    mod      top-k blocks
    mor      routed recursions over the middle window
    fused    dense GQA, Triton pointwise path forced on
    mod_loop top-k blocks inside the loop window
    kda_loop the hybrid pattern with the loop

`plain` and `fused` are the pointwise kernel's own A/B: the first forces the
torch chain, the second the Triton one. The other arms run `auto`, so `plain` is
not their baseline for the kernel question. `--fla` sets `DORMOUSE_KDA_FLA=1`
and the `kda_fla` counter must grow, or the arm is not a measurement of FLA.

The batch and the step seeds are identical across arms, so the BPB column compares
the same tokens and not two draws. A step includes forward, backward and the
optimizer; `step_s` drops the first step, which pays kernel build and cache warmup.

    PYTHONPATH=src:../core/src:../dormouse-kernels/src python tools/adaptive_bench.py --fla
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, field

import torch
from dormouse_core.counters import Counters

from dormouse_train.config import ModelConfig
from dormouse_train.eval.bpb import bpb
from dormouse_train.model import DormouseModel, fused
from dormouse_train.model.kda import fla_requested
from dormouse_train.train.step import train_step

#: From the 100M data manifest; the BPB denominator, not a tokenizer average.
BYTES_PER_TOKEN = 4.529084
VOCAB = 32_768

#: The shipped 100M geometry: 18 layers, 640 wide, 10 query / 2 KV heads.
BASE = dict(
    layers=18,
    d_model=640,
    n_heads=10,
    n_kv_heads=2,
    head_dim=64,
    d_ffn=2560,
    vocab=VOCAB,
)


@dataclass(frozen=True)
class Result:
    """One arm's measurements."""

    arm: str
    params: int
    step_s: float
    tok_s: float
    bpb: float
    loss: float
    steps: int
    counters: dict[str, int] = field(default_factory=dict)
    note: str = ""


def configs(seq_len: int) -> dict[str, ModelConfig]:
    """The eight arms over one base geometry."""
    base = {**BASE, "seq_len": seq_len}

    def model(**overrides: object) -> ModelConfig:
        return ModelConfig(**{**base, **overrides})  # type: ignore[arg-type]

    return {
        "plain": model(),
        "loop2": model(loop_passes=2),
        #: The shipped 18L layout: 14 KDA, 4 dense GQA. One period would be 2 left over.
        "kda_gqa": model(attn_pattern=("kda",) * 14 + ("gqa",) * 4, c_lat=64, kda_chunk=64),
        "mod": model(mod=True, mod_capacity=0.5, mod_every=2),
        "mor": model(mor=True, loop_passes=2),
        "fused": model(),
        "mod_loop": model(mod=True, mod_capacity=0.5, mod_every=2, loop_passes=2),
        "kda_loop": model(
            attn_pattern=("kda",) * 14 + ("gqa",) * 4,
            c_lat=64,
            kda_chunk=64,
            loop_passes=2,
        ),
    }


def pick_device(requested: str) -> torch.device:
    """`auto` takes CUDA only when the card has room; a busy card stays for its run."""
    if requested == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        if requested == "cuda":
            raise SystemExit("adaptive_bench: --device cuda but no CUDA device")
        return torch.device("cpu")
    free, _ = torch.cuda.mem_get_info()
    if requested == "auto" and free < 1_500_000_000:
        print(f"# cuda free={free / 1e9:.2f} GB, busy; running on cpu")
        return torch.device("cpu")
    return torch.device("cuda")


def run_arm(
    name: str,
    config: ModelConfig,
    *,
    steps: int,
    batch: int,
    device: torch.device,
    fused_mode: bool | None = None,
) -> Result:
    """Train `steps` deterministic steps and return the mean step time and BPB."""
    torch.manual_seed(0)
    model = DormouseModel(config, grad_checkpoint=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-4)
    times: list[float] = []
    losses: list[float] = []
    counters = Counters()
    fused.set_fused(fused_mode)
    mode = fused.mode()
    try:
        for step in range(steps):
            torch.manual_seed(10_000 + step)
            x = torch.randint(0, VOCAB, (batch, config.seq_len), device=device)
            y = torch.randint(0, VOCAB, (batch, config.seq_len), device=device)
            began = time.perf_counter()
            result = train_step(model, optimizer, x, y, clip=1.0, counters=counters)
            times.append(time.perf_counter() - began)
            losses.append(result.loss)
    finally:
        fused.set_fused(None)
    counts = counters.snapshot()
    if fla_requested() and "kda" in config.attn_pattern and counts.get("kda_fla", 0) == 0:
        raise SystemExit(
            f"adaptive_bench: {name} asked for FLA but kda_fla never fired "
            f"(mode={mode}, counts={counts})"
        )
    if fused_mode is True:
        kernels = [k for k in counts if k.startswith("fused_") and k != fused.EAGER_COUNTER]
        if counts.get(fused.EAGER_COUNTER, 0) or not kernels:
            raise SystemExit(
                f"adaptive_bench: {name} mode=on did not run the kernels "
                f"(eager={counts.get(fused.EAGER_COUNTER, 0)}, counts={counts})"
            )
    steady = times[1:] if len(times) > 1 else times
    step_s = sum(steady) / len(steady)
    tokens = batch * config.seq_len
    tail = losses[-min(5, len(losses)) :]
    mean_loss = sum(tail) / len(tail)
    return Result(
        arm=name,
        params=sum(param.numel() for param in model.parameters()),
        step_s=step_s,
        tok_s=tokens / step_s,
        bpb=bpb(mean_loss, BYTES_PER_TOKEN),
        loss=mean_loss,
        steps=len(times),
        counters=counts,
        note=counter_note(mode, counts, len(times)),
    )


def counter_note(mode: str, counts: dict[str, int], steps: int) -> str:
    """The per-step counts that prove which path ran, compact enough for a row."""
    picked = ("kda_fla", "fused_norm_fwd", "fused_glu_fwd", fused.EAGER_COUNTER)
    parts = [f"mode={mode}"]
    parts.extend(f"{key}={counts[key] // steps}/step" for key in picked if counts.get(key))
    return " ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seq", type=int, default=128)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--json", action="store_true", help="print one JSON object per arm")
    parser.add_argument("--fla", action="store_true", help="set DORMOUSE_KDA_FLA=1")
    args = parser.parse_args()
    if args.fla:
        os.environ["DORMOUSE_KDA_FLA"] = "1"
    if args.seq % 64:
        raise SystemExit("adaptive_bench: --seq must tile the KDA chunk (64)")
    if args.steps < 2:
        raise SystemExit("adaptive_bench: --steps >= 2 so the first step is dropped")

    device = pick_device(args.device)
    print(
        f"# device={device} batch={args.batch} seq={args.seq} steps={args.steps} "
        f"fused_available={fused.available()} fla={fla_requested()}"
    )
    results: list[Result] = []
    rows: list[str] = []
    for name, config in configs(args.seq).items():
        if name == "fused" and not fused.available():
            rows.append(f"{name:8s} {'-':>10s} {'-':>9s} {'-':>10s} {'-':>8s}  no CUDA/Triton")
            continue
        result = run_arm(
            name,
            config,
            steps=args.steps,
            batch=args.batch,
            device=device,
            fused_mode=False if name == "plain" else (True if name == "fused" else None),
        )
        results.append(result)
        rows.append(
            f"{result.arm:8s} {result.params:>10,d} {result.step_s:9.4f} "
            f"{result.tok_s:10.1f} {result.bpb:8.4f}  {result.note}"
        )

    header = f"{'arm':8s} {'params':>10s} {'step_s':>9s} {'tok/s':>10s} {'BPB':>8s}  note"
    print(header)
    print("-" * len(header))
    for row in rows:
        print(row)
    if args.json:
        for result in results:
            print(json.dumps(result.__dict__))


if __name__ == "__main__":
    main()

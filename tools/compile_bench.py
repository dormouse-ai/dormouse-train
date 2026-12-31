"""Compile-vs-graph bench pilot: can compile + CUDA graph be the single step path?

    python tools/compile_bench.py --preset tiny --device cuda --steps 200
    python tools/compile_bench.py --preset tiny --device cpu --steps 20 --probe
    CUDA_VISIBLE_DEVICES=1 python tools/compile_bench.py --preset small \\
        --device cuda --steps 200 --probe

Arms (fresh same-seed model per arm, fixed synthetic batch, capturable AdamW):
  eager              train_step, no compile, no graph (verify-harness reference)
  graph              GraphStep capture only (current production shape)
  compile-default    torch.compile(model.loss, dynamic=False), train_step
  compile-reduce     torch.compile(model.loss, mode="reduce-overhead",
                     dynamic=False), train_step
  compile+graph      reduce-overhead compile inside an outer GraphStep capture

Per arm: step-0 loss (parity vs eager arm), timed tok/s after warmup, compile
wall time (warmup phase), peak VRAM (CUDA), dynamo counter deltas (frames /
graph breaks). With --probe, loss-level compile is attempted on five configs
(hybrid KDA+GQA, MoE capacity, MoE token-choice, ternary+fp4dw, ternary+fp4dx)
and the graph-break reasons are printed per config.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import time

import torch

from dormouse_train.config import ModelConfig
from dormouse_train.model.model import DormouseModel
from dormouse_train.optim import ADAMW_BETAS
from dormouse_train.train.graph import GraphStep
from dormouse_train.train.step import StepResult, train_step

LR = 1e-3
CLIP = 1.0


def presets(name: str) -> tuple[ModelConfig, int, int]:
    """(config, batch, timed-step default) per preset."""
    if name == "prod":
        cfg = ModelConfig(
            embed_rank=128, layers=3, d_model=768, n_heads=8, n_kv_heads=2,
            head_dim=64, d_ffn=3072, vocab=32768, seq_len=2048,
            attn_pattern=("kda", "kda", "gqa"), c_lat=64, kda_chunk=64,
            weight_qat="ternary_native", activation_store="fp4",
            ffn_tsct_rank=256, hi_precision_blocks=1, delta_experts=32, delta_rank=32,
        )
        return cfg, 1, 20
    if name == "small":
        cfg = ModelConfig(
            layers=4, d_model=256, n_heads=8, n_kv_heads=2, head_dim=32,
            d_ffn=1024, vocab=4096, seq_len=256,
            attn_pattern=("kda", "gqa", "kda", "gqa"), c_lat=64, kda_chunk=64,
        )
        return cfg, 4, 50
    cfg = ModelConfig(
        layers=2, d_model=64, n_heads=4, n_kv_heads=2, head_dim=16,
        d_ffn=256, vocab=512, seq_len=16,
        attn_pattern=("kda", "gqa"), c_lat=32, kda_chunk=16, loop_passes=2,
    )
    return cfg, 2, 200


def probe_configs() -> dict[str, ModelConfig]:
    base = presets("tiny")[0]
    return {
        "hybrid-kda-gqa": base,
        "moe-capacity": dataclasses.replace(
            base, moe_experts=2, moe_topk=1, moe_shared=1, moe_dispatch="capacity"),
        "moe-eager": dataclasses.replace(
            base, moe_experts=2, moe_topk=1, moe_shared=1, moe_dispatch="eager"),
        "ternary-fp4dw": dataclasses.replace(
            base, weight_qat="ternary_native", lowbit_mode="nvfp4",
            lowbit_backward="dw"),
        "ternary-fp4dx": dataclasses.replace(
            base, weight_qat="ternary_native", lowbit_mode="nvfp4",
            lowbit_backward="dx"),
    }


def _batch(cfg: ModelConfig, batch: int, device: torch.device, seed: int = 1234):
    gen = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, cfg.vocab, (batch, cfg.seq_len), generator=gen)
    return ids.to(device), ((ids + 1) % cfg.vocab).to(device)


def _fresh(cfg: ModelConfig, device: torch.device):
    torch.manual_seed(7)
    model = DormouseModel(cfg, grad_checkpoint=True).to(device)
    if device.type == "cuda":
        lr: object = torch.tensor(LR, device=device)
        capturable = True
    else:  # capturable AdamW is CUDA/XPU-only; graph arms never run on CPU
        lr = LR
        capturable = False
    opt = torch.optim.AdamW(
        model.parameters(), lr=lr,
        betas=ADAMW_BETAS, weight_decay=0.1, capturable=capturable)
    return model, opt


def _dynamo_counts() -> dict[str, int]:
    try:
        from torch._dynamo.utils import counters

        out: dict[str, int] = {}
        for k, v in counters.items():
            if isinstance(v, (int, float)):
                out[str(k)] = int(v)
            elif hasattr(v, "values"):
                out[str(k)] = int(sum(v.values()))
        return out
    except Exception:  # noqa: BLE001 - introspection only, never fatal
        return {}


def run_arm(name: str, cfg: ModelConfig, batch: int, device: torch.device,
            steps: int, warmup: int) -> dict:
    """One arm end to end; returns its measurement row."""
    torch._dynamo.reset()
    model, opt = _fresh(cfg, device)
    x, y = _batch(cfg, batch, device)
    graph = None
    if name in ("compile-default", "compile-reduce", "compile+graph"):
        mode = "reduce-overhead" if name != "compile-default" else None
        kwargs = {} if mode is None else {"mode": mode}
        model.loss = torch.compile(model.loss, dynamic=False, **kwargs)  # type: ignore[method-assign]
    if name in ("graph", "compile+graph"):
        graph = GraphStep(model, opt, batch=batch, seq_len=cfg.seq_len,
                          clip=CLIP, device=device)

    def one(i: int) -> StepResult:
        if graph is not None:
            return graph.step(x, y, lr=LR)
        return train_step(model, opt, x, y, clip=CLIP)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    before = _dynamo_counts()
    t0 = time.perf_counter()
    first_loss = None
    for i in range(warmup):
        res = one(i)
        if first_loss is None:
            first_loss = res.loss
    t_warm = time.perf_counter() - t0
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    last_loss = first_loss
    for i in range(steps):
        last_loss = one(warmup + i).loss
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    after = _dynamo_counts()
    delta = {k: after.get(k, 0) - before.get(k, 0) for k in
             sorted(set(before) | set(after)) if after.get(k, 0) != before.get(k, 0)}
    tokens = batch * cfg.seq_len
    return {
        "arm": name, "first_loss": first_loss, "last_loss": last_loss,
        "tok_s": tokens * steps / elapsed, "step_ms": 1000.0 * elapsed / steps,
        "warmup_s": t_warm, "peak_gib": (
            torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0),
        "dynamo_delta": delta,
    }


class _BreakCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.reasons: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if "Graph break" in msg or "graph break" in msg:
            self.reasons.append(msg.strip().splitlines()[0][:300])


def probe(device: torch.device) -> None:
    """Loss-level compile per config: ok / exception / break reasons."""
    handler = _BreakCapture()
    logger = logging.getLogger("torch._dynamo")
    logger.addHandler(handler)
    old_level = logger.level
    logger.setLevel(logging.WARNING)
    try:
        for name, cfg in probe_configs().items():
            torch._dynamo.reset()
            handler.reasons.clear()
            model, _opt = _fresh(cfg, device)
            x, y = _batch(cfg, 2, device)
            try:
                compiled = torch.compile(model.loss, dynamic=False)
                loss = compiled(x, y)
                loss.backward()
                status = "OK"
            except Exception as exc:  # noqa: BLE001 - the probe reports, not raises
                status = f"FAIL {type(exc).__name__}: {str(exc)[:200]}"
            print(f"probe {name}: {status} breaks={len(handler.reasons)}")
            for reason in handler.reasons[:5]:
                print(f"  break: {reason}")
            del model
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)


def main() -> None:
    ap = argparse.ArgumentParser(prog="compile_bench")
    ap.add_argument("--preset", default="tiny", choices=("tiny", "small", "prod"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=None, help="timed steps per arm")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--probe", action="store_true", help="per-config graph-break probe")
    ap.add_argument("--probe-only", action="store_true", help="run only the probe")
    args = ap.parse_args()

    cfg, batch, default_steps = presets(args.preset)
    steps = args.steps or default_steps
    device = torch.device(args.device)
    arms = ["eager", "compile-default", "compile-reduce"]
    if device.type == "cuda":
        arms += ["graph", "compile+graph"]
    else:
        print("graph arms skipped: GraphStep capture needs CUDA")

    if args.probe_only:
        probe(device)
        return
    rows = []
    for arm in arms:
        row = run_arm(arm, cfg, batch, device, steps, args.warmup)
        rows.append(row)
        print(f"{arm}: first_loss={row['first_loss']:.6f} tok/s={row['tok_s']:,.0f} "
              f"step={row['step_ms']:.2f}ms warmup={row['warmup_s']:.2f}s "
              f"peak={row['peak_gib']:.2f}GiB dynamo={row['dynamo_delta']}")
    eager_loss = rows[0]["first_loss"]
    for row in rows[1:]:
        rel = abs(row["first_loss"] - eager_loss) / max(abs(eager_loss), 1e-12)
        print(f"parity {row['arm']} vs eager: rel={rel:.3e}")
    graph_row = next((r for r in rows if r["arm"] == "graph"), None)
    base = graph_row or rows[0]
    for row in rows:
        if row["arm"] != base["arm"]:
            print(f"speedup {row['arm']} vs {base['arm']}: {row['tok_s'] / base['tok_s']:.3f}x")
    if args.probe:
        probe(device)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""200-step TetraBack gate: nvfp4 activation-scale gradient vs baseline on 650M.

TetraBack restores dL/dx through the per-16 activation scale without changing the
forward: at the block argmax, dx += (dot(dx, q) / 6) * sign(x[argmax]).
Arms differ only by `lowbit_mm.set_tetraback(bool)`; model init, data, seed and
CUDA graph are identical. Monitors Pre-FFN norm2 weight RMS and the RMS of the
activation entering every block's MLP at fixed heldout inputs.

  flock /tmp/opencode/gpu_opt.lock bash -c \\
    'PYTHONPATH=src:../core/src:../dormouse-kernels/src .venv/bin/python \\
     research/tetraback_screen.py --mode baseline --seed 7 --steps 200'
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import shutil
import signal
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from dormouse_core.counters import Counters

from dormouse_train.config import Config
from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.eval.bpb import bpb, heldout_bytes_per_token, heldout_loss
from dormouse_train.model import lowbit_mm, quant
from dormouse_train.model.msa2 import MSA2Attention
from dormouse_train.train import trainer as trainer_module
from dormouse_train.train.graph import GraphStep
from dormouse_train.train.trainer import Trainer


def _skip_save(*args: Any, **kwargs: Any) -> None:
    return None


def _parse_journal(out_dir: Path) -> tuple[list[float], float, dict[str, Any], bool, bool]:
    steps: list[float] = []
    peak = 0.0
    last_counters: dict[str, Any] = {}
    stopped = ended = False
    path = out_dir / "run.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        kind = rec.get("kind")
        if kind == "stop":
            stopped = True
        elif kind == "end":
            ended = True
        elif kind == "eval":
            peak = max(peak, float(rec.get("peak_gib") or 0.0))
            last_counters = rec.get("counters") or {}
        elif kind == "step" and rec.get("step_s") is not None:
            steps.append(float(rec["step_s"]))
    return steps, peak, last_counters, stopped, ended


def _rms(value: torch.Tensor) -> float:
    return float(value.detach().float().square().mean().sqrt())


def _monitor(model: Any, x: torch.Tensor, y: torch.Tensor) -> dict[str, Any]:
    """Snapshot norm2/norm1 weight RMS and Pre-FFN activation RMS on one fixed batch."""
    buffers = {name: buf.clone() for name, buf in model.named_buffers()}
    squares = [0.0] * len(model.blocks)
    counts = [0] * len(model.blocks)
    peaks = [0.0] * len(model.blocks)
    hooks = []
    for index, block in enumerate(model.blocks):

        def hook(
            _mod: Any,
            inputs: tuple[torch.Tensor, ...],
            _out: Any,
            index: int = index,
        ) -> None:
            act = inputs[0].detach()
            squares[index] += float(act.float().square().sum())
            counts[index] += int(act.numel())
            peaks[index] = max(peaks[index], float(act.float().abs().max()))

        hooks.append(block.mlp.register_forward_hook(hook))
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _ = model.loss(x, y)
    finally:
        for handle in hooks:
            handle.remove()
        model.train(was_training)
        with torch.no_grad():
            for name, buf in model.named_buffers():
                if name in buffers:
                    buf.copy_(buffers[name])
    layer_rms = [
        math.sqrt(squares[i] / counts[i]) if counts[i] else 0.0 for i in range(len(model.blocks))
    ]
    total_sq = sum(squares)
    total_n = sum(counts)
    norm2 = [float(b.norm2.weight.detach().float().square().mean().sqrt()) for b in model.blocks]
    norm1 = [float(b.norm1.weight.detach().float().square().mean().sqrt()) for b in model.blocks]
    return {
        "norm2_weight_rms_mean": round(sum(norm2) / len(norm2), 6),
        "norm2_weight_rms_max": round(max(norm2), 6),
        "norm1_weight_rms_mean": round(sum(norm1) / len(norm1), 6),
        "pre_ffn_act_rms": round(math.sqrt(total_sq / total_n), 6),
        "pre_ffn_act_absmax": round(max(peaks), 6),
        "pre_ffn_act_layer_rms": [round(v, 6) for v in layer_rms],
    }


def selftest() -> None:
    """CPU formula check + GPU kernel parity + forward bitwise parity."""
    torch.manual_seed(0)
    x = (torch.randn(8, 64) * 2.0).float()
    dx = torch.randn(8, 64).float()
    cpu = lowbit_mm._tetraback_torch(x, dx)
    # One block below the 2^-9 scale floor: derivative must be zero there.
    x_low = x.clone()
    x_low[0, :16] *= 1e-4
    dx_low = dx.clone()
    out_low = lowbit_mm._tetraback_torch(x_low, dx_low)
    assert torch.equal(out_low[0, :16], dx_low[0, :16])
    assert not torch.allclose(cpu, dx), "TetraBack correction must be nonzero"
    if torch.cuda.is_available():
        xg = x.cuda()
        dxg = dx.cuda()
        lowbit_mm._tetraback_inplace(xg, dxg)
        diff = float((dxg.cpu() - cpu).abs().max())
        assert diff < 1e-4, f"CUDA kernel vs CPU twin max diff {diff}"
        xg2 = x_low.cuda()
        dxg2 = dx_low.cuda()
        lowbit_mm._tetraback_inplace(xg2, dxg2)
        assert float((dxg2[0, :16].cpu() - dx_low[0, :16]).abs().max()) == 0.0

        # Forward parity through a real lowbit ternary projection.
        layer = torch.nn.Linear(128, 128, bias=False, device="cuda", dtype=torch.bfloat16)
        quant.native_ternarize(layer)
        lowbit_mm.set_mode("fp4")
        lowbit_mm.set_backward("off")
        lowbit_mm.set_min_bwd_elems(0)
        lowbit_mm.set_stats(True)
        lowbit_mm.prepare(layer)
        xin = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
        lowbit_mm.set_tetraback(False)
        with torch.no_grad():
            y0 = layer(xin)
        lowbit_mm.set_tetraback(True)
        with torch.no_grad():
            y1 = layer(xin)
        assert torch.equal(y0, y1), "TetraBack changed the forward output"
        lowbit_mm.set_tetraback(False)
        lowbit_mm.set_mode("off")
    lowbit_mm.set_tetraback(False)
    print("tetraback selftest OK", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/650m_moe_latent_gqa.toml")
    ap.add_argument("--mode", choices=("baseline", "tetraback"), default="baseline")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--final-eval-batches", type=int, default=64)
    ap.add_argument("--monitor-every", type=int, default=25)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--json-dir", default="research")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return

    cfg = load_config(args.config)
    out_dir = Path(
        args.out_dir
        or f"/tmp/opencode/tetraback/runs/{Path(args.config).stem}_{args.mode}_s{args.seed}"
    )
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = dataclasses.replace(
        cfg,
        train=dataclasses.replace(
            cfg.train,
            out=out_dir,
            seed=args.seed,
            tokens=args.steps * 8192,
            eval_every=10**9,
            ckpt_every=10**9,
        ),
    )
    lowbit_mm.set_tetraback(args.mode == "tetraback")
    held = TokenBin(config.data.heldout, config.data.dtype)
    xm, ym = held.eval_batch(0, config.train.batch, config.model.seq_len)
    x_mon = xm.cuda()
    y_mon = ym.cuda()
    monitor_records: list[dict[str, Any]] = []
    step_state = {"n": 0}

    def record(step: int, model: Any) -> None:
        rec = {"step": step}
        rec.update(_monitor(model, x_mon, y_mon))
        monitor_records.append(rec)
        print("MONITOR " + json.dumps(rec), flush=True)

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, signal.SIG_IGN)
    from dormouse_train.train import stopflag as _stopflag

    _stopflag.armed = lambda flag: None  # type: ignore[assignment]
    orig_save = trainer_module.save
    orig_wire = trainer_module.wire
    orig_report = GraphStep._report_replay
    orig_init = GraphStep.__init__
    orig_step = GraphStep.step

    def wire_wrap(c: Config, model: Any, **kw: Any) -> Counters:
        counters = orig_wire(c, model, **kw)
        if any(isinstance(b.attn, MSA2Attention) for b in model.blocks):
            counters.enable(
                "msa2",
                counter="msa2_fwd",
                why="every MSA2 layer must report its per-forward application",
            )
        if lowbit_mm.tetraback():
            counters.enable(
                "tetraback",
                counter="lowbit_tetraback",
                why="TetraBack scale-gradient path must fire in every captured backward",
            )
        return counters

    def report_wrap(self: GraphStep, counters: Counters) -> None:
        orig_report(self, counters)
        n = sum(isinstance(b.attn, MSA2Attention) for b in self.model.blocks)
        if n:
            counters.count("msa2_fwd", n * self.tokens)

    def init_wrap(self: GraphStep, *a: Any, **kw: Any) -> None:
        orig_init(self, *a, **kw)
        record(0, self.model)

    def step_wrap(self: GraphStep, x: torch.Tensor, y: torch.Tensor, *, lr: float) -> Any:
        result = orig_step(self, x, y, lr=lr)
        step_state["n"] += 1
        step = step_state["n"]
        if step % args.monitor_every == 0 or step == args.steps:
            record(step, self.model)
        return result

    trainer_module.save = _skip_save  # type: ignore[assignment]
    trainer_module.wire = wire_wrap  # type: ignore[assignment]
    GraphStep._report_replay = report_wrap  # type: ignore[method-assign]
    GraphStep.__init__ = init_wrap  # type: ignore[method-assign]
    GraphStep.step = step_wrap  # type: ignore[method-assign]
    began = time.time()
    try:
        trainer = Trainer(config, device="cuda", steps=args.steps)
        trainer.run()
    finally:
        trainer_module.save = orig_save
        trainer_module.wire = orig_wire
        GraphStep._report_replay = orig_report
        GraphStep.__init__ = orig_init
        GraphStep.step = orig_step
        lowbit_mm.set_tetraback(False)
    wall_s = time.time() - began
    model = trainer.model
    assert model is not None
    bytes_per_token = heldout_bytes_per_token(config.data.heldout, config.train.bytes_per_token)
    max_batches = len(held) // (config.model.seq_len + 1)
    final_batches = min(args.final_eval_batches, max_batches)
    final_loss = heldout_loss(
        model,
        held,
        batches=final_batches,
        batch=1,
        seq_len=config.model.seq_len,
        seed=config.train.seed,
        device="cuda",
    )
    final_bpb = bpb(final_loss, bytes_per_token)
    step_times, peak, last_counters, stopped, ended = _parse_journal(out_dir)
    if stopped or not ended or len(step_times) < args.steps:
        raise RuntimeError(
            f"run stopped early: stop={stopped} end={ended} steps={len(step_times)}/{args.steps}"
        )
    tail = step_times[-200:] if len(step_times) >= 200 else step_times
    first, last = monitor_records[0], monitor_records[-1]
    result = {
        "config": args.config,
        "mode": args.mode,
        "tetraback": args.mode == "tetraback",
        "seed": args.seed,
        "steps": args.steps,
        "attn_pattern": list(config.model.attn_pattern),
        "params_total": sum(p.numel() for p in model.parameters()),
        "final_loss": round(float(final_loss), 6),
        "final_bpb": round(float(final_bpb), 6),
        "final_eval_batches": final_batches,
        "median_step_s_last200": round(statistics.median(tail), 4) if tail else None,
        "ms_per_step": round(statistics.median(tail) * 1000.0, 2) if tail else None,
        "wall_s": round(wall_s, 2),
        "peak_gib": peak,
        "monitor": monitor_records,
        "monitor_scalar": {
            "norm2_weight_rms_initial": first["norm2_weight_rms_mean"],
            "norm2_weight_rms_final": last["norm2_weight_rms_mean"],
            "pre_ffn_act_rms_initial": first["pre_ffn_act_rms"],
            "pre_ffn_act_rms_final": last["pre_ffn_act_rms"],
        },
        "counters_last_eval": {
            k: v
            for k, v in last_counters.items()
            if k
            in (
                "fwd",
                "bwd",
                "graph_replay",
                "ckpt_blocks",
                "msa2_fwd",
                "ternary_ste_bwd",
                "lowbit_tetraback",
                "lowbit_calls",
                "nan_check",
            )
        },
        "code": {
            "trainer_head": os.popen("git -C /home/sehaxe/dormouse2/wt-v3 rev-parse HEAD")
            .read()
            .strip(),
        },
    }
    suffix = args.tag or f"{args.mode}_s{args.seed}"
    out_json = Path(args.json_dir) / f"EXP-TETRABACK-{Path(args.config).stem}-{suffix}.json"
    out_json.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

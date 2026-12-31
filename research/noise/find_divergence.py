"""Run two identical trainers in lockstep and report the first step they diverge."""

from __future__ import annotations

import dataclasses
import hashlib
import sys
from pathlib import Path

import torch

from torch.nn.attention import SDPBackend

from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.model import gqa as gqa_mod
from dormouse_train.model import quant
from dormouse_train.optim.eightbit import reset_8bit_steps
from dormouse_train.train import trainer as trainer_module
from dormouse_train.train.graph import GraphStep
from dormouse_train.train.schedule import lr_at
from dormouse_train.train.trainer import Trainer

trainer_module.save = lambda *a, **k: None


def digest(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        h.update(name.encode())
        h.update(p.detach().to(torch.float32).cpu().numpy().tobytes())
    return h.hexdigest()


def main() -> None:
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    backend = sys.argv[2] if len(sys.argv) > 2 else "cudnn"
    flags = sys.argv[3] if len(sys.argv) > 3 else ""
    if "det" in flags:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
    if "algo" in flags:
        import os

        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    gqa_mod._SDPA_BACKENDS = (
        [SDPBackend.MATH]
        if backend == "math"
        else [SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH]
    )
    cfg0 = load_config("research/latentmoe/dense_e64_l192.toml")
    base = Path("/tmp/opencode/div/ledger")
    trainers = []
    for idx in (0, 1):
        cfg = dataclasses.replace(
            cfg0,
            train=dataclasses.replace(
                cfg0.train,
                out=base / f"t{idx}",
                eval_every=10**9,
                ckpt_every=10**9,
                eval_batches=1,
            ),
        )
        reset_8bit_steps()
        trainer = Trainer(cfg, device="cuda", steps=steps)
        model, optimizer, clip, _average, _engine = trainer.build(steps)
        graph = GraphStep(
            model,
            optimizer,
            batch=cfg.train.batch,
            seq_len=cfg.model.seq_len * cfg.train.pack_docs,
            clip=cfg.train.grad_clip,
            device=torch.device("cuda"),
            param_clip=clip,
            body_only=True,
        )
        trainers.append((cfg, model, optimizer, graph))

    (c0, m0, o0, g0), (c1, m1, o1, g1) = trainers
    print("init hashes", digest(m0)[:16], digest(m1)[:16], digest(m0) == digest(m1))
    tokens = TokenBin(c0.data.train, c0.data.dtype)
    span = c0.model.seq_len * c0.train.pack_docs
    for step in range(steps):
        x, y = tokens.batch(step, c0.train.batch, span, c0.train.seed)
        x, y = x.to("cuda"), y.to("cuda")
        frac = lr_at(
            step,
            steps,
            1.0,
            schedule=c0.train.schedule,
            warmup=c0.train.warmup,
            min_ratio=c0.train.min_lr_ratio,
        )
        lr = c0.train.lr * frac
        g0.step(x, y, lr=lr)
        g1.step(x, y, lr=lr)
        grad_diffs = []
        for (n0, p0), (n1, p1) in zip(
            m0.named_parameters(), m1.named_parameters(), strict=True
        ):
            if p0.grad is None or p1.grad is None or not n0.endswith(".attn.q_proj.weight"):
                continue
            if not torch.equal(p0.grad, p1.grad):
                grad_diffs.append(
                    (float((p0.grad.float() - p1.grad.float()).abs().max()), n0)
                )
        if grad_diffs:
            print("GRAD DIFF at step", step, len(grad_diffs), sorted(grad_diffs)[-5:])
        o0.step()
        o1.step()
        if step % 10 == 0 or step < 15:
            h0, h1 = digest(m0), digest(m1)
            if h0 != h1:
                diffs = []
                for name, p in m0.named_parameters():
                    q = dict(m1.named_parameters())[name]
                    d = float((p.float() - q.float()).abs().max())
                    if d > 0:
                        diffs.append((d, name))
                print("DIVERGED step", step, "params", len(diffs), "top", sorted(diffs)[-5:])
                return
            print("step", step, "equal", flush=True)
        elif step % 10 != 0:
            # cheap check on one tensor every step
            if not torch.equal(m0.blocks[0].mlp.gate.weight, m1.blocks[0].mlp.gate.weight):
                print("DIVERGED on gate at step", step)
                return
    print("ALL EQUAL up to", steps)


if __name__ == "__main__":
    main()

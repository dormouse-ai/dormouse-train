"""Diagnose whether the fused Triton norm/glu/residual paths run on this GPU.

Prints fused availability, the counters an eager tiny forward+backward records
(plain and AttnRes stacks), and the graph replay counter, which credits the
fused kernel counter once per replay by construction (`GraphStep._report_replay`),
so a pretrain log line of one `fused_norm_bwd` per step is a proof bit, not a
count of norm calls.

Run from wt-v3:  uv run --no-sync python research/speed/diag_fused.py
"""

from __future__ import annotations

import os
import traceback

import torch
from dormouse_core.counters import Counters

from dormouse_train.config import ModelConfig
from dormouse_train.model import fused
from dormouse_train.model.model import DormouseModel


def _small(**overrides: object) -> ModelConfig:
    fields: dict[str, object] = dict(
        layers=4,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ffn=128,
        vocab=512,
        seq_len=32,
        attn_pattern=("kda", "gqa"),
        c_lat=32,
        kda_chunk=16,
        embed_rank=16,
        weight_qat="ternary_native",
        lowbit_mode="off",
        activation_store="bf16",
        loop_passes=1,
    )
    fields.update(overrides)
    return ModelConfig(**fields)  # type: ignore[arg-type]


def _run_eager(tag: str, config: ModelConfig) -> None:
    device = torch.device("cuda")
    torch.manual_seed(0)
    model = DormouseModel(config).to(device).to(torch.bfloat16)
    x = torch.randint(0, config.vocab, (2, config.seq_len), device=device)
    y = torch.randint(0, config.vocab, (2, config.seq_len), device=device)
    counters = Counters()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        loss = model.loss(x, y, counters=counters)
        loss.backward()  # type: ignore[no-untyped-call]
    counts = counters.snapshot()
    keys = sorted(k for k in counts if k.startswith("fused_") or k in ("fwd", "bwd"))
    print(f"{tag}: loss={float(loss):.4f} " + " ".join(f"{k}={counts[k]}" for k in keys))
    norms = sum(1 for m in model.modules() if m.__class__.__name__ == "RMSNorm")
    print(f"{tag}: RMSNorm modules={norms} (sublayer norm calls are 2 per block per forward)")
    fused.set_fused(None)


def _run_graph() -> None:
    device = torch.device("cuda")
    config = _small(layers=2, attn_pattern=("gqa",), loop_passes=1)
    torch.manual_seed(1)
    model = DormouseModel(config).to(device).to(torch.bfloat16)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=torch.tensor(1e-3, device=device),
        betas=(0.9, 0.95),
        weight_decay=0.01,
        capturable=True,
    )
    counters = Counters()
    from dormouse_train.train.graph import GraphStep

    graph = GraphStep(
        model,
        optimizer,
        batch=2,
        seq_len=config.seq_len,
        clip=1.0,
        device=device,
        counters=counters,
    )
    x = torch.randint(0, config.vocab, (2, config.seq_len), device=device)
    y = torch.randint(0, config.vocab, (2, config.seq_len), device=device)
    graph.step(x, y, lr=1e-3)
    graph.step(x, y, lr=1e-3)
    counts = counters.snapshot()
    keys = sorted(
        k for k in counts if k.startswith("fused_") or k in ("fwd", "bwd", "graph_replay")
    )
    print("graph 2 replays: " + " ".join(f"{k}={counts[k]}" for k in keys))


def main() -> int:
    print(f"env {fused.MODE_ENV}={os.environ.get(fused.MODE_ENV, '<unset>')}")
    print(
        f"torch={torch.__version__} cuda={torch.cuda.is_available()} "
        f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else '<none>'}"
    )
    print(f"fused.mode={fused.mode()} fused.available={fused.available()}")
    lib = fused._lib()
    print(f"fused lib={getattr(lib, '__file__', None)}")
    if not torch.cuda.is_available():
        return 0
    if not (torch.cuda.get_device_capability(0)[0] >= 8):
        print("compute capability below sm80: Triton fused path unavailable on this card")
    _run_eager("plain", _small())
    _run_eager(
        "attnres",
        _small(
            attnres=True,
            loop_passes=2,
            loop_start_frac=0.0,
            loop_end_frac=1.0,
        ),
    )
    try:
        _run_graph()
    except Exception:
        traceback.print_exc()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

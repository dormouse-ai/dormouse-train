"""Per-token read bill: which tensors a decode touches, by module and storage width.

`decode_bench` reports the read the live parameter set implies; this splits it by arm and
prints what the packed layout actually reads, so the saving is arithmetic, not a guess.

    PYTHONPATH=src:../core/src:../dormouse-kernels/src ../app/.venv-cuda/bin/python \
        tools/readbill.py
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import torch

from dormouse_train.config_load import load_config
from dormouse_train.model import lowbit, quant, tsct
from dormouse_train.model.model import DormouseModel


def main() -> None:
    config = replace(load_config(Path("configs/chat_v3.toml")).model, loop_agree_stop=1.0)
    model = DormouseModel(config).to("cuda")
    state = torch.load("runs/chat_v3/ckpt.pt", map_location="cuda", weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    passes = int(config.loop_passes)

    rows: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    for module in model.modules():
        if isinstance(module, tsct.FactorLinear):
            for slot, t in (("u", module.u), ("v", module.v)):
                bits = module.bits if isinstance(module, tsct.NativeFactorLinear) else 32
                rows[f"{type(module).__name__}.{slot}:{bits}b"].append(
                    (t.numel(), t.numel() * t.element_size(), bits)
                )
        elif isinstance(module, (quant.NativeTernaryLinear, lowbit.NativeInt4Linear)):
            w = module.weight
            bits = 2 if isinstance(module, quant.NativeTernaryLinear) else 4
            rows[f"{type(module).__name__}.w:{bits}b"].append(
                (w.numel(), w.numel() * w.element_size(), bits)
            )
        elif type(module) is torch.nn.Linear:
            w = module.weight
            rows["Linear.w:32b"].append((w.numel(), w.numel() * w.element_size(), 32))

    live = sum(t.numel() * t.element_size() for _, t in model.named_parameters())
    dense = sum(r[1] for v in rows.values() for r in v) * passes
    packed = (
        sum(
            (r[0] * r[2] + 7) // 8 + r[0] // 32 * 4 if r[2] % 8 else r[1]
            for v in rows.values()
            for r in v
        )
        * passes
    )
    embed = sum(
        t.numel() * t.element_size() for n, t in model.named_parameters() if n.startswith("embed.")
    )

    print(f"live {live / 1e6:.1f} MB  embed+head read {embed / 1e6:.1f} MB/token")
    print(
        f"block read per pass: {dense / passes / 1e6:.2f} MB dense, "
        f"{packed / passes / 1e6:.2f} MB packed"
    )
    for tag in sorted(rows):
        d = sum(r[1] for r in rows[tag])
        p = sum((r[0] * r[2] + 7) // 8 + (r[0] // 32 * 4 if r[2] % 8 else 0) for r in rows[tag])
        print(
            f"  {tag:32s} {len(rows[tag]):2d} tensors  {d / 1e6:6.2f} MB/pass  "
            f"packed {p / 1e6:6.2f} MB/pass  {d / passes / 1e6:7.2f} -> "
            f"{p / passes / 1e6:5.2f} MB/token"
        )
    print(
        f"per token: dense {(dense + embed) / 1e6:.1f} MB  packed {(packed + embed) / 1e6:.1f} MB"
    )


if __name__ == "__main__":
    main()

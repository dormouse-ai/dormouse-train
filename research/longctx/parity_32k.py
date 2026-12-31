"""Gate (a): 32k state-passing (16x2048 chunks) vs full 32k forward, 650M model.

Uses the 32768 config with `moe_capacity=0` (auto slots, no drops), so full and
chunked MoE dispatch drop the same zero assignments. Full forward uses
`gqa_window=2048`, the same sliding-window semantics as the carry path.
Logits are compared in 512-token strips so the 32768 x 32773 head never exists.
"""

from __future__ import annotations

import dataclasses
import time

import torch
from torch.nn import functional as F

from dormouse_train.config_load import load_config
from dormouse_train.model.model import DormouseModel

CFG = "research/longctx/650m_moe_latent_seq32768.toml"


def strip_stats(
    model: DormouseModel, hidden: torch.Tensor, y: torch.Tensor, strip: int
) -> tuple[torch.Tensor, float, float]:
    """Loss sum, max |logit| and max |logit| over strips; returns (total CE sum, max, scale)."""
    seq = hidden.shape[1]
    total = hidden.new_zeros((), dtype=torch.float32)
    scale = 0.0
    for start in range(0, seq, strip):
        logits = model.head(hidden[:, start : start + strip]).float()
        total = total + F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            y[:, start : start + strip].reshape(-1),
            reduction="sum",
        )
        scale = max(scale, float(logits.abs().max()))
    return total, scale, 0.0


def main() -> None:
    config = load_config(CFG)
    model_cfg = dataclasses.replace(config.model, moe_capacity=0, sleep_detach=False)
    torch.manual_seed(7)
    device = torch.device("cuda")
    began = time.perf_counter()
    model = DormouseModel(model_cfg, grad_checkpoint=False).to(device)
    model.eval()
    print(f"model built {time.perf_counter() - began:.1f}s", flush=True)
    seq = model_cfg.seq_len
    chunk = seq // model_cfg.sleep_chunks
    x = torch.randint(0, model_cfg.vocab, (1, seq), device=device)
    y = torch.randint(0, model_cfg.vocab, (1, seq), device=device)
    strip = 512
    with torch.no_grad():
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        h_full = model._hidden(x)
        torch.cuda.synchronize()
        full_s = time.perf_counter() - t0
        full_peak = torch.cuda.max_memory_allocated() / 2**30
        loss_sum_full, scale, _ = strip_stats(model, h_full, y, strip)
        loss_full = (loss_sum_full / seq).item()

        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        states = None
        hidden_parts = []
        for start in range(0, seq, chunk):
            out = []
            pos = torch.arange(start, start + chunk, device=device).unsqueeze(0)
            hidden_parts.append(
                model._hidden(
                    x[:, start : start + chunk],
                    state=states,
                    state_out=out,
                    positions=pos,
                )
            )
            states = out
        h_chunk = torch.cat(hidden_parts, dim=1)
        torch.cuda.synchronize()
        chunk_s = time.perf_counter() - t0
        chunk_peak = torch.cuda.max_memory_allocated() / 2**30
        loss_sum_chunk, scale_chunk, _ = strip_stats(model, h_chunk, y, strip)
        loss_chunk = (loss_sum_chunk / seq).item()
        h_diff = (h_chunk.float() - h_full.float()).abs()
        # Logit max diff in strips (second pass over h only).
        max_diff = 0.0
        for start in range(0, seq, strip):
            lf = model.head(h_full[:, start : start + strip]).float()
            lc = model.head(h_chunk[:, start : start + strip]).float()
            max_diff = max(max_diff, float((lc - lf).abs().max()))
    print(
        f"seq={seq} chunk={chunk} chunks={seq // chunk} full_s={full_s:.2f} "
        f"chunk_s={chunk_s:.2f} full_peak={full_peak:.2f} chunk_peak={chunk_peak:.2f}"
    )
    print(
        f"loss_full={loss_full:.6f} loss_chunk={loss_chunk:.6f} "
        f"d_loss={abs(loss_full - loss_chunk):.3e} logits_max={max_diff:.3e} "
        f"hidden_max={h_diff.max().item():.3e} hidden_mean={h_diff.mean().item():.3e} "
        f"scale={scale:.3e}/{scale_chunk:.3e}"
    )


if __name__ == "__main__":
    main()

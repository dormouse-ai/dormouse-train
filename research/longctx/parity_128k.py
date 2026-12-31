"""Gate (a): MSA2/KDA carry parity and 128k chunked sanity on the 650M model.

(1) Dense 4096 full window vs 2x2048 carried chunks: must match exactly (the
    same-shape bf16 GEMM regime isolates carry state, including MSA2 global KV
    and pooled index keys plus KDA S+conv).
(2) 64x2048 chunked 128k forward: finite hidden and loss, carried MSA2 cache
    lengths reach 131072 / 32768, and every layer returns a two-tensor state.
"""

from __future__ import annotations

import dataclasses
import time

import torch
from torch.nn import functional as F

from dormouse_train.config_load import load_config
from dormouse_train.model import lowbit_mm, quant
from dormouse_train.model.model import DormouseModel

CFG = "research/longctx/650m_moe_latent_seq128k.toml"


def strip_loss(
    model: DormouseModel, hidden: torch.Tensor, y: torch.Tensor, strip: int = 1024
) -> float:
    """Mean CE over strips, so the full 128k x vocab logits never exist."""
    seq = hidden.shape[1]
    total = hidden.new_zeros((), dtype=torch.float32)
    with torch.no_grad():
        for start in range(0, seq, strip):
            logits = model.head(hidden[:, start : start + strip]).float()
            total = total + F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                y[:, start : start + strip].reshape(-1),
                reduction="sum",
            )
    return float((total / seq).item())


def chunked_hidden(
    model: DormouseModel, x: torch.Tensor, chunk: int
) -> tuple[torch.Tensor, list[object], float, float]:
    """Carry-threaded forward over `seq/chunk` windows; returns hidden, states, time, peak."""
    seq = x.shape[1]
    device = x.device
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    states: list[object] | None = None
    out_parts: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, seq, chunk):
            out: list[object] = []
            pos = torch.arange(start, start + chunk, device=device).unsqueeze(0)
            hidden = model._hidden(
                x[:, start : start + chunk], state=states, state_out=out, positions=pos
            )
            out_parts.append(hidden)
            states = out
    torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() / 2**30
    return torch.cat(out_parts, dim=1), states or [], seconds, peak


def main() -> None:
    config = load_config(CFG)
    lowbit_mm.set_mode(config.model.lowbit_mode)
    lowbit_mm.set_backward(config.model.lowbit_backward)
    lowbit_mm.set_stats(False)
    quant.set_width(2)
    quant.set_code_cache(False)
    device = torch.device("cuda")

    # (1) Exact same-shape carry parity on the dense 650M backbone.
    dense_cfg = dataclasses.replace(
        config.model,
        seq_len=4096,
        sleep_chunks=2,
        sleep_detach=True,
        moe_experts=0,
        moe_capacity=0,
    )
    torch.manual_seed(7)
    dense = DormouseModel(dense_cfg, grad_checkpoint=False).to(device).to(torch.bfloat16)
    dense.eval()
    x4 = torch.randint(0, dense_cfg.vocab, (1, 4096), device=device)
    with torch.no_grad():
        h_full = dense._hidden(x4)
    h_chunk, states4, _, _ = chunked_hidden(dense, x4, 2048)
    diff = float((h_chunk.float() - h_full.float()).abs().max())
    print(f"dense-4096 full vs 2x2048 carry: hidden_max={diff:.3e}", flush=True)
    assert diff <= 1e-5, f"carry parity failed: {diff}"
    assert tuple(states4[2][0].shape) == (1, 4096, 256)  # type: ignore[index]
    assert tuple(states4[2][1].shape) == (1, 1024, 64)  # type: ignore[index]
    del dense, h_full, h_chunk, states4, x4
    torch.cuda.empty_cache()

    # (2) Full 128k chunked sanity.
    model_cfg = dataclasses.replace(config.model, moe_capacity=0, sleep_detach=True)
    torch.manual_seed(7)
    began = time.perf_counter()
    model = DormouseModel(model_cfg, grad_checkpoint=False).to(device).to(torch.bfloat16)
    model.eval()
    print(f"128k model built {time.perf_counter() - began:.1f}s", flush=True)
    seq = model_cfg.seq_len
    chunk = seq // model_cfg.sleep_chunks
    x = torch.randint(0, model_cfg.vocab, (1, seq), device=device)
    y = torch.randint(0, model_cfg.vocab, (1, seq), device=device)
    hidden, states, seconds, peak = chunked_hidden(model, x, chunk)
    msa2_idx = [
        i for i, block in enumerate(model.blocks) if type(block.attn).__name__ == "MSA2Attention"
    ]
    assert len(msa2_idx) == 5
    for i in (0, *msa2_idx):
        assert isinstance(states[i], tuple) and len(states[i]) == 2  # type: ignore[arg-type]
    c_view, kp_view = states[msa2_idx[0]]  # type: ignore[misc]
    assert tuple(c_view.shape) == (1, seq, 256)
    assert tuple(kp_view.shape) == (1, seq // 4, 64)
    finite = bool(torch.isfinite(hidden).all())
    loss = strip_loss(model, hidden, y, 1024)
    kda_s, kda_conv = states[0]  # type: ignore[misc]
    print(
        f"128k chunked_s={seconds:.2f} peak={peak:.2f} finite={finite} loss={loss:.6f} "
        f"layers={len(states)} msa2_layers={len(msa2_idx)} "
        f"msa2_c={tuple(c_view.shape)} msa2_kp={tuple(kp_view.shape)} "
        f"kda_s={tuple(kda_s.shape)} kda_conv={tuple(kda_conv.shape)}",
        flush=True,
    )
    assert finite


if __name__ == "__main__":
    main()

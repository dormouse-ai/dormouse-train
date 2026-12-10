"""Parallax wiring gates: the `W_R=0` identity, the kernel parity, and the config switch.

The identity is the reason Parallax can be an A/B over one mechanism: at
`W_R = 0` the layer is *exactly* GQA, not approximately. `naive_parallax` is this
repository's float64 reference, so the Triton kernel is compared against equations
written from the paper, never against itself.

The kernel gate runs only where `fla` and CUDA exist (the GPU interpreter). `make
check` runs the CPU tests: the identity, the zero-init probe, the config switch and
the loud refusal of the CUDA-only path.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch
from dormouse_core.errors import LoudError
from torch.nn import functional as F

from dormouse_train.config import ModelConfig, expand_pattern, switch_deepest
from dormouse_train.config_load import load_config
from dormouse_train.model.gqa import GQA
from dormouse_train.model.parallax import naive_parallax, parallax_attention

_HAVE_FLA = importlib.util.find_spec("fla") is not None

#: The kernel gate's forward ceiling, as the task states it.
FORWARD_TOL = 1e-4

#: The backward ceiling measured in fp16 at init scale (max 4.9e-4 on grad_v).
GRAD_TOL = 1e-3


def _tiles(
    *, batch: int = 2, seq: int = 33, heads_q: int = 6, heads_kv: int = 2, width: int = 16
) -> tuple[torch.Tensor, ...]:
    """`q, r, k, v` in float64; `r` is zero so the identity is the subject."""
    generator = torch.Generator().manual_seed(0)
    q = torch.randn((batch, heads_q, seq, width), generator=generator, dtype=torch.float64)
    r = torch.zeros_like(q)
    k = torch.randn((batch, heads_kv, seq, width), generator=generator, dtype=torch.float64)
    v = torch.randn((batch, heads_kv, seq, width), generator=generator, dtype=torch.float64)
    return q, r, k, v


def test_zero_probe_is_exact_gqa_in_float64() -> None:
    """`W_R=0` must reproduce softmax-GQA to float64 noise, not merely close."""
    q, r, k, v = _tiles()
    scale = q.shape[-1] ** -0.5
    got = naive_parallax(q, r, k, v, scale=scale)
    want = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale, enable_gqa=True)
    assert (got - want).abs().max().item() <= 1e-6


def test_probe_is_live_and_trainable_from_zero() -> None:
    """A non-zero `r` changes the output, and `r=0` still has a non-zero gradient."""
    q, _, k, v = _tiles()
    r = torch.zeros_like(q, requires_grad=True)
    scale = q.shape[-1] ** -0.5
    zero = naive_parallax(q, r, k, v, scale=scale)
    with torch.no_grad():
        moved = naive_parallax(q, r + 0.1, k, v, scale=scale)
    assert (zero - moved).abs().max().item() > 1e-3
    zero.square().sum().backward()
    assert r.grad is not None
    assert r.grad.abs().max().item() > 0.0


def test_switch_deepest_only_touches_the_deepest_gqa_slots() -> None:
    """The 100M-v2 pattern keeps its 14 KDA layers; the last four GQA become Parallax."""
    kinds = expand_pattern(("kda",) * 14 + ("gqa",) * 4, 18)
    assert switch_deepest(kinds, 4) == ("kda",) * 14 + ("parallax",) * 4
    assert switch_deepest(("gqa", "kda", "gqa", "gqa"), 1) == (
        "gqa",
        "kda",
        "gqa",
        "parallax",
    )
    assert switch_deepest(kinds, 0) == kinds
    with pytest.raises(ValueError, match="needs 5 gqa"):
        switch_deepest(kinds, 5)


def test_config_loads_attn_parallax(tmp_path: Path) -> None:
    """The TOML knob reaches `ModelConfig` and the count is validated."""
    source = Path("configs/archive/train_100m_v2_kda_gqa.toml").read_text(encoding="utf-8")
    good = tmp_path / "good.toml"
    good.write_text(source.replace("kda_chunk = 64", "kda_chunk = 64\nattn_parallax = 4"))
    assert load_config(good).model.attn_parallax == 4

    bad = tmp_path / "bad.toml"
    bad.write_text(source.replace("kda_chunk = 64", "kda_chunk = 64\nattn_parallax = 5"))
    with pytest.raises(ValueError, match="attn_parallax=5 needs"):
        load_config(bad)


def test_parallax_layer_starts_as_gqa_and_refuses_cpu() -> None:
    """`r_proj` is zero at init, and the CUDA-only kernel refuses to run silently."""
    config = ModelConfig(
        layers=1,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ffn=128,
        vocab=512,
        seq_len=32,
        attn_pattern=("parallax",),
    )
    layer = GQA(
        config.d_model,
        config.n_heads,
        config.n_kv_heads,
        config.head_dim,
        max_seq=config.seq_len,
        parallax=True,
    )
    assert layer.parallax
    assert torch.count_nonzero(layer.r_proj.weight).item() == 0
    with pytest.raises(LoudError, match="CUDA"):
        layer(torch.randn(1, 8, config.d_model))


@pytest.mark.skipif(
    not (_HAVE_FLA and torch.cuda.is_available()),
    reason="Parallax kernel parity needs CUDA and flash-linear-attention",
)
def test_triton_matches_the_float_reference() -> None:
    """fp16 forward within 1e-4 of the independent reference; backward within 1e-3."""
    torch.manual_seed(1)
    batch, seq, heads_q, heads_kv, width = 1, 256, 9, 3, 64
    scale = width**-0.5
    shape_q = (batch, heads_q, seq, width)
    shape_kv = (batch, heads_kv, seq, width)
    base = [
        (torch.randn(shape, device="cuda", dtype=torch.float16) * 0.02)
        for shape in (shape_q, shape_q, shape_kv, shape_kv)
    ]

    def run(fn: object, tiles: list[torch.Tensor]) -> tuple[torch.Tensor, list[torch.Tensor]]:
        ins = [tile.detach().clone().requires_grad_(True) for tile in tiles]
        out = fn(*ins, scale=scale)  # type: ignore[operator]
        out.float().square().sum().backward()
        return out.detach(), [tile.grad for tile in ins]

    got, got_grads = run(parallax_attention, base)
    want, want_grads = run(naive_parallax, base)
    assert (got.float() - want.float()).abs().max().item() <= FORWARD_TOL
    for name, got_grad, want_grad in zip("qrkv", got_grads, want_grads, strict=True):
        assert got_grad is not None and want_grad is not None
        error = (got_grad.float() - want_grad.float()).abs().max().item()
        assert error <= GRAD_TOL, f"grad_{name} error {error:.2e}"


@pytest.mark.skipif(
    not (_HAVE_FLA and torch.cuda.is_available()),
    reason="Parallax kernel parity needs CUDA and flash-linear-attention",
)
def test_switched_model_reports_the_parallax_counter() -> None:
    """Every switched layer must run the kernel and increment `parallax_fwd`."""
    from dormouse_core.counters import Counters

    from dormouse_train.model.model import DormouseModel

    config = ModelConfig(
        layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ffn=128,
        vocab=512,
        seq_len=32,
        attn_pattern=("gqa", "gqa"),
        attn_parallax=2,
    )
    model = DormouseModel(config).cuda()
    counters = Counters()
    tokens = torch.randint(0, config.vocab, (1, 32), device="cuda")
    model(tokens, counters)
    assert counters.counts["parallax_fwd"] == 1 * 32 * 2
    counters.check()

"""V3 M4 stack scaffolding anchors: old-oracle pins, paper formulas, wiring.

* Old oracle (f9c22f5 behaviour, preserved): production-shape param count on
  meta, strict state-dict round-trip, tied/factored head sharing, block-0 int4
  linears built through the existing quant API (key set differs from ternary).
* Paper anchors (primary abs pages visited 2026-12-13): RMSNorm —
  Zhang & Sennrich 2019, arXiv:1910.07467 eq. 4; SwiGLU — Shazeer 2020,
  arXiv:2002.05202; GQA grouping — Ainslie et al. 2023, arXiv:2305.13245
  (grouping rule as recorded in `model/gqa.py`); factored embedding — the
  low-rank product `a @ b` semantics recorded in `model/embed.py`.
* Wiring: an independent float64 numpy block forward (norm -> identity-attn
  stub -> residual -> norm -> FFN -> residual) against `Block` with the stub.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from dormouse_train.config import ModelConfig, expand_pattern
from dormouse_train.config_load import load_config
from dormouse_train.model import DormouseModel
from dormouse_train.model.block import Block, RMSNorm, SwiGLU
from dormouse_train.model.embed import FactoredEmbedding
from dormouse_train.model.gqa import GQA
from dormouse_train.model.kda import KDA

torch.set_num_threads(2)

REPO_ROOT = Path(__file__).resolve().parents[1]
PROD_PARAMS = 191_351_292  # train138m.toml header measurement (f9c22f5 configs/)

TINY_A = ModelConfig(
    layers=2,
    d_model=64,
    n_heads=4,
    n_kv_heads=2,
    head_dim=16,
    d_ffn=128,
    vocab=256,
    seq_len=64,
    kda_chunk=16,
    attn_pattern=("kda", "gqa"),
)
TINY_B = ModelConfig(
    layers=3,
    d_model=64,
    n_heads=4,
    n_kv_heads=2,
    head_dim=16,
    d_ffn=128,
    vocab=256,
    seq_len=64,
    kda_chunk=16,
    attn_pattern=("kda", "kda", "gqa"),
    embed_rank=16,
    weight_qat="ternary_native",
    hi_precision_blocks=1,
    ffn_tsct_rank=8,
    factor_bits=2,
)


def _ids(cfg: ModelConfig) -> torch.Tensor:
    return torch.arange(2 * cfg.seq_len, dtype=torch.long).reshape(2, cfg.seq_len) % cfg.vocab


def _build(cfg: ModelConfig, seed: int) -> DormouseModel:
    torch.manual_seed(seed)
    model = DormouseModel(cfg)
    model.eval()
    return model


def _logits(model: DormouseModel, cfg: ModelConfig) -> torch.Tensor:
    with torch.no_grad():
        return model(_ids(cfg))


# --- old-oracle pins -------------------------------------------------------


@pytest.mark.parametrize("cfg", [TINY_A, TINY_B], ids=["dense", "factored-quant"])
def test_tiny_forward_finite(cfg: ModelConfig) -> None:
    out = _logits(_build(cfg, seed=1234), cfg)
    assert out.shape == (2, cfg.seq_len, cfg.vocab)
    assert torch.isfinite(out).all()


def test_production_param_count_meta(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_ROOT)  # load_config resolves the tokenizer from cwd
    full = load_config(REPO_ROOT / "configs" / "train138m.toml")
    model_cfg = full.model if hasattr(full, "model") else full
    with torch.device("meta"):
        torch.manual_seed(0)
        big = DormouseModel(model_cfg)
    assert sum(p.numel() for p in big.parameters()) == PROD_PARAMS


@pytest.mark.parametrize("cfg", [TINY_A, TINY_B], ids=["dense", "factored-quant"])
def test_state_dict_roundtrip_strict(cfg: ModelConfig) -> None:
    first = _build(cfg, seed=1)
    want = _logits(first, cfg)
    second = _build(cfg, seed=2)
    second.load_state_dict(first.state_dict(), strict=True)
    assert torch.equal(_logits(second, cfg), want)


def test_tied_and_factored_head_sharing() -> None:
    dense = _build(TINY_A, seed=0)
    assert dense.head.weight is dense.embed.weight  # one table, two reads
    factored = _build(TINY_B, seed=0)
    keys = set(factored.state_dict())
    assert "embed.a" in keys and "embed.b" in keys
    assert "head.weight" not in keys  # FactoredHead holds no parameters


def test_block0_int4_keys_differ_from_ternary_body() -> None:
    sd = _build(TINY_B, seed=0).state_dict()
    head0 = {k.split(".weight")[0] for k in sd if k.startswith("blocks.0.")}
    head1 = {k.split(".weight")[0] for k in sd if k.startswith("blocks.1.")}
    assert head0 != head1  # int4 block-0 linears vs ternary body modules


# --- paper anchors ---------------------------------------------------------


def _rmsnorm_np(x: np.ndarray, g: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return x * np.power(np.mean(x * x, axis=-1, keepdims=True) + eps, -0.5) * g


def test_rmsnorm_matches_zhang_sennrich_eq4() -> None:
    torch.manual_seed(0)
    norm = RMSNorm(64)
    x = torch.randn(2, 4, 64) * 3.0
    got = norm(x).detach().double().numpy()
    want = _rmsnorm_np(x.double().numpy(), norm.weight.detach().double().numpy())
    err = float(np.abs(got - want).max())
    assert err < 1e-5, f"RMSNorm max err {err:g}"


def _silu_np(z: np.ndarray) -> np.ndarray:
    return z / (1.0 + np.exp(-z))


def _swiglu_np(ffn: SwiGLU, x: np.ndarray) -> np.ndarray:
    gate = x @ ffn.gate.weight.detach().double().numpy().T  # type: ignore[union-attr]
    up = x @ ffn.up.weight.detach().double().numpy().T  # type: ignore[union-attr]
    down = ffn.down.weight.detach().double().numpy().T  # type: ignore[union-attr]
    return (_silu_np(gate) * up) @ down


def test_swiglu_matches_shazeer_glu() -> None:
    torch.manual_seed(0)
    ffn = SwiGLU(64, 128)
    x = torch.randn(2, 4, 64)
    got = ffn(x).detach().double().numpy()
    want = _swiglu_np(ffn, x.double().numpy())
    err = float(np.abs(got - want).max())
    assert err < 1e-5, f"SwiGLU max err {err:g}"


def test_factored_embedding_lowrank_product() -> None:
    torch.manual_seed(0)
    table = FactoredEmbedding(256, 16, 64).double()  # exact-arithmetic anchor
    ids = torch.arange(8).reshape(2, 4)
    a = table.a.detach().double().numpy()
    b = table.b.detach().double().numpy()
    got = table(ids).detach().double().numpy()
    want = a[ids.numpy()] @ b
    assert float(np.abs(got - want).max()) < 1e-5
    hidden = torch.randn(2, 4, 64).double().numpy()
    proj = table.project(torch.from_numpy(hidden)).detach().numpy()
    assert float(np.abs(proj - hidden @ (a @ b).T).max()) < 1e-9  # associativity


def test_gqa_grouping_at_stack_level() -> None:
    # Period tiling (stack wiring): pattern repeats whole over the depth.
    kinds = expand_pattern(("kda", "kda", "gqa"), 6)
    assert kinds == ("kda", "kda", "gqa", "kda", "kda", "gqa")
    cfg = ModelConfig(
        layers=6,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ffn=128,
        vocab=256,
        seq_len=64,
        kda_chunk=16,
        attn_pattern=("kda", "kda", "gqa"),
    )
    model = _build(cfg, seed=0)
    for block, kind in zip(model.blocks, kinds, strict=True):
        assert isinstance(block.attn, KDA if kind == "kda" else GQA)
        assert block.is_gqa == (kind != "kda")
    gqa = model.blocks[2].attn
    assert isinstance(gqa, GQA)
    assert gqa.n_heads == cfg.n_heads and gqa.n_kv_heads == cfg.n_kv_heads
    group = cfg.n_heads // cfg.n_kv_heads  # Ainslie 2023 grouping rule
    kv = np.arange(cfg.n_kv_heads * 8).reshape(1, cfg.n_kv_heads, 8)
    expanded = np.repeat(kv, group, axis=1)  # head h reads kv head h // group
    assert expanded.shape == (1, cfg.n_heads, 8)
    assert np.array_equal(expanded[0, 1], kv[0, 0]) and np.array_equal(expanded[0, 3], kv[0, 1])


# --- wiring: numpy block forward vs Block with identity attention ----------


class _IdentityAttn(nn.Module):
    """Attention stub: returns the normalised stream unchanged (branch = identity)."""

    def forward(
        self, x: torch.Tensor, counters: object = None, positions: object = None
    ) -> torch.Tensor:
        return x


def test_block_wiring_matches_numpy_identity_attn() -> None:
    torch.manual_seed(3)
    cfg = ModelConfig(
        layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ffn=128,
        vocab=256,
        seq_len=64,
    )
    block = Block(cfg, "gqa")
    block.attn = _IdentityAttn()  # type: ignore[assignment]
    block.eval()
    x = torch.randn(2, 8, 64)
    got = block(x).detach().double().numpy()

    xn = x.double().numpy()
    g1 = block.norm1.weight.detach().double().numpy()
    g2 = block.norm2.weight.detach().double().numpy()
    x1 = xn + _rmsnorm_np(xn, g1)  # residual after identity branch
    want = x1 + _swiglu_np(block.mlp, _rmsnorm_np(x1, g2))  # type: ignore[arg-type]
    err = float(np.abs(got - want).max())
    assert err < 1e-4, f"block wiring max err {err:g} (atol 1e-4)"


def test_pattern_period_is_config_not_flag() -> None:
    # One mechanism per slot at build time: kinds come from the config pattern.
    assert TINY_B.attn_pattern == ("kda", "kda", "gqa")
    assert expand_pattern(TINY_B.attn_pattern, TINY_B.layers) == TINY_B.attn_pattern
    assert math.isfinite(float(_logits(_build(TINY_B, seed=5), TINY_B).abs().max()))


def test_two_pass_loop_forward_finite() -> None:
    # Mechanism call sites preserved: loop-end dispatch runs the extra pass.
    cfg = ModelConfig(
        layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ffn=128,
        vocab=256,
        seq_len=64,
        kda_chunk=16,
        attn_pattern=("kda", "gqa"),
        loop_passes=2,
        loop_start_frac=0.0,
        loop_end_frac=1.0,
    )
    out = _logits(_build(cfg, seed=0), cfg)
    assert out.shape == (2, cfg.seq_len, cfg.vocab)
    assert torch.isfinite(out).all()


# --- wave1b M4 F1/F2/F3 pins ---------------------------------------------------


def test_block_kind_flags_follow_external_swap() -> None:
    """Live flag properties track `model.blocks` swaps (plain<->MoD)."""
    from dataclasses import replace

    mod_cfg = replace(TINY_A, mod=True, mod_every=2, mod_capacity=0.5)
    fresh = _build(mod_cfg, seed=7)  # native build: blocks = [MoDBlock, Block]
    swapped = _build(TINY_A, seed=7)  # plain build: blocks = [Block, Block]
    assert swapped._is_plain_block == [True, True]
    assert swapped._is_mod_block == [False, False]
    original0 = swapped.blocks[0]
    swapped.blocks[0] = fresh.blocks[0]
    swapped.load_state_dict(fresh.state_dict(), strict=True)
    assert swapped._is_plain_block == [False, True]
    assert swapped._is_mod_block == [True, False]
    got = _logits(swapped, TINY_A)
    want = _logits(fresh, mod_cfg)
    assert torch.isfinite(got).all()
    assert float((got - want).abs().max()) == 0.0
    swapped.blocks[0] = original0
    assert swapped._is_plain_block == [True, True]
    assert swapped._is_mod_block == [False, False]
    assert torch.isfinite(_logits(swapped, TINY_A)).all()


def test_loop_sentinel_follows_pass_mutation_and_live_config() -> None:
    """Sentinel reads live `loop_passes`; config reads engage at access."""
    from dataclasses import replace

    cfg = ModelConfig(
        layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ffn=128,
        vocab=256,
        seq_len=64,
        kda_chunk=16,
        attn_pattern=("kda", "gqa"),
        loop_passes=2,
        loop_start_frac=0.0,
        loop_end_frac=1.0,
    )
    model = _build(cfg, seed=0)
    assert model._loop_end_at == model.loop_end - 1
    model.loop_passes = 1
    assert model._loop_end_at == -1
    model.loop_passes = 2
    assert model._loop_end_at == model.loop_end - 1
    model.config = replace(model.config, loop_no_skip=True)
    assert model.config.loop_no_skip
    assert model._is_plain_block == [True, True]
    assert torch.isfinite(_logits(model, cfg)).all()


def test_upward_pass_mutation_raises_loud_before_pass_mix_index() -> None:
    """Gate `score` refuses pass_index>max before raw pass_mix/film indexing."""
    from dataclasses import replace

    from dormouse_core.errors import LoudError

    cfg = ModelConfig(
        layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ffn=128,
        vocab=256,
        seq_len=64,
        kda_chunk=16,
        attn_pattern=("kda", "gqa"),
        loop_passes=2,
        loop_start_frac=0.0,
        loop_end_frac=1.0,
        loop_pass_mix=True,
        loop_pass_film=True,
    )
    model = _build(replace(cfg), seed=0)
    model.loop_passes = 4
    with pytest.raises(LoudError, match="outside 1 gates"):
        _logits(model, cfg)


def test_pass_sweep_restores_loop_passes_on_success_and_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`pass_sweep.sweep` restores `loop_passes` in `finally` (bpb pattern)."""
    from types import SimpleNamespace

    import dormouse_train.tools.pass_sweep as pass_sweep

    class _FakeBin:
        def __init__(self, path: Path) -> None:
            pass

        def batch(
            self, window: int, n: int, seq: int, seed: int = 0
        ) -> tuple[torch.Tensor, torch.Tensor]:
            z = torch.zeros(1, seq, dtype=torch.long)
            return z, z

    class _FakeModel:
        def __init__(self) -> None:
            self.loop_passes = 2

        def to(self, device: object) -> _FakeModel:
            return self

        def eval(self) -> _FakeModel:
            return self

        def load_state_dict(self, sd: object) -> None:
            return None

        def loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            if self.loop_passes == 4:
                raise RuntimeError("boom at passes=4")
            return torch.tensor(1.5)

    fake = _FakeModel()
    held = tmp_path / "held.bin"
    held.write_bytes(b"x")
    cfg = SimpleNamespace(model=TINY_A, data=SimpleNamespace(heldout=str(held)))
    monkeypatch.setattr(pass_sweep, "load_config", lambda p: cfg)
    monkeypatch.setattr(pass_sweep, "DormouseModel", lambda c: fake)
    monkeypatch.setattr(pass_sweep, "load", lambda p: SimpleNamespace(model={}))
    monkeypatch.setattr(pass_sweep, "TokenBin", _FakeBin)
    assert pass_sweep.sweep("cfg", "ckpt", [1, 2], windows=2) == {1: 1.5, 2: 1.5}
    assert fake.loop_passes == 2
    with pytest.raises(RuntimeError, match="boom"):
        pass_sweep.sweep("cfg", "ckpt", [4], windows=1)
    assert fake.loop_passes == 2

"""N-gram PLE: causal hashed keys, gated read-out, model wiring, off is a no-op.

The math is checked against an independent numpy reference (the same contract as
`research/ngram_ple_screen.py --selftest`), not against the module's own output.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from dormouse_core.counters import Counters

from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig
from dormouse_train.config_validate import validate
from dormouse_train.model.model import DormouseModel
from dormouse_train.model.ngram_ple import HASH_BASE, NgramPLE, ngram_keys, selected_layers

SMALL = ModelConfig(
    layers=2,
    d_model=64,
    n_heads=4,
    n_kv_heads=2,
    head_dim=16,
    d_ffn=256,
    vocab=257,
    seq_len=32,
)


def _py_keys(seq: list[int], n: int, rows: int, pad_id: int) -> list[int]:
    out = []
    for t in range(len(seq)):
        h = 0
        for j in range(n):
            index = t - n + 1 + j
            token = seq[index] if index >= 0 else pad_id
            h = (h * HASH_BASE + token) % rows
        out.append(h)
    return out


def _small_ple(**extra: object) -> ModelConfig:
    values: dict[str, object] = {
        "layers": SMALL.layers,
        "d_model": SMALL.d_model,
        "n_heads": SMALL.n_heads,
        "n_kv_heads": SMALL.n_kv_heads,
        "head_dim": SMALL.head_dim,
        "d_ffn": SMALL.d_ffn,
        "vocab": SMALL.vocab,
        "seq_len": SMALL.seq_len,
        "activation_store": "bf16",
        "ngram_ple": True,
        "ngram_ple_rows": 64,
        "ngram_ple_dim": 16,
        "ngram_ple_n": 4,
        "ngram_ple_layers": "all",
    }
    values.update(extra)
    return ModelConfig(**values)  # type: ignore[arg-type]


@pytest.mark.parametrize("n", [1, 3, 4, 5])
@pytest.mark.parametrize("rows", [37, 65536])
def test_hashed_keys_match_the_python_reference(n: int, rows: int) -> None:
    tokens = torch.randint(0, 257, (2, 23), generator=torch.Generator().manual_seed(0))
    keys = ngram_keys(tokens, n, rows, pad_id=257)
    for row in range(2):
        assert keys[row].tolist() == _py_keys(tokens[row].tolist(), n, rows, 257)
    assert int(keys.min()) >= 0 and int(keys.max()) < rows


def test_key_at_t_reads_only_the_last_n_tokens_ending_at_t() -> None:
    tokens = torch.randint(0, 257, (1, 24), generator=torch.Generator().manual_seed(1))
    n, rows = 4, 97
    base = ngram_keys(tokens, n, rows, pad_id=257)
    moved = tokens.clone()
    moved[:, 10] = (moved[:, 10] + 1) % 257
    after = ngram_keys(moved, n, rows, pad_id=257)
    changed = (base != after).any(0).nonzero().flatten().tolist()
    assert changed and all(10 <= t <= 10 + n - 1 for t in changed)
    # A future token cannot touch an earlier key.
    assert torch.equal(base[:, :10], after[:, :10])


def test_selected_layers_parses_all_indices_and_refuses_out_of_range() -> None:
    assert selected_layers("all", 4) == (0, 1, 2, 3)
    assert selected_layers("none", 4) == ()
    assert selected_layers(" 2, 0,2 ", 4) == (2, 0)
    for bad in ("x", "4", "-1", "1,,2"):
        with pytest.raises(ValueError):
            selected_layers(bad, 4)


@pytest.mark.parametrize("dim", [16, 4])
def test_ple_forward_matches_the_numpy_reference(dim: int) -> None:
    torch.manual_seed(2)
    d_model, rows, n = 16, 32, 3
    ple = NgramPLE(d_model, dim, rows, init_std=0.5).eval()
    x = torch.randn(2, 5, d_model)
    keys = ngram_keys(torch.randint(0, 257, (2, 5)), n, rows, pad_id=257)
    with torch.no_grad():
        y = ple(x, keys).numpy()
    assert ple.embed is not None
    raw = ple.embed.weight.detach().numpy()[keys.numpy()]
    table = raw if ple.out is None else raw @ ple.out.weight.detach().numpy().T
    xn = x.numpy()
    mu = xn.mean(-1, keepdims=True)
    var = xn.var(-1, keepdims=True)
    ln = (xn - mu) / np.sqrt(var + 1e-5) * ple.norm.weight.detach().numpy() + (
        ple.norm.bias.detach().numpy()
    )
    logits = ln @ ple.gate.weight.detach().numpy().T
    gate = 1.0 / (1.0 + np.exp(-logits))
    want = xn + gate * table
    assert float(np.abs(y - want).max()) < 1e-4
    assert float(gate.min()) > 0.0 and float(gate.max()) < 1.0
    assert float(gate.std()) > 1e-3


def test_ple_readout_identity_at_table_width_and_projection_below_it() -> None:
    torch.manual_seed(0)
    same = NgramPLE(16, 16, 8)
    assert same.out is None
    narrow = NgramPLE(16, 4, 8)
    assert narrow.out is not None
    # table + gate(d^2) + LN(2d) (+ out when dim != d_model)
    assert sum(p.numel() for p in same.parameters()) == 8 * 16 + 16 * 16 + 2 * 16
    assert sum(p.numel() for p in narrow.parameters()) == 8 * 4 + 16 * 16 + 2 * 16 + 4 * 16


@pytest.mark.parametrize("frozen", [False, True])
def test_ple_trainable_table_gets_sparse_grads_and_frozen_is_a_buffer(frozen: bool) -> None:
    torch.manual_seed(3)
    ple = NgramPLE(16, 8, 16, init_std=0.5, trainable=not frozen)
    keys = ngram_keys(torch.randint(0, 257, (2, 12)), 4, 16, pad_id=257)
    h = torch.randn(2, 12, 16)
    ple(h, keys).pow(2).mean().backward()
    if frozen:
        assert ple.embed is None
        assert not any("table" in name for name, _ in ple.named_parameters())
        assert getattr(ple.table, "grad", None) is None
        assert torch.isfinite(ple.table).all()
    else:
        assert ple.embed is not None
        table = ple.embed.weight
        assert table.grad is not None
        rows = table.grad.abs().sum(1) > 0
        assert bool(rows.any()) and not bool(rows.all())
    assert ple.gate.weight.grad is not None


def test_model_ple_preserves_causality_and_document_boundaries() -> None:
    torch.manual_seed(4)
    cfg = _small_ple()
    model = DormouseModel(cfg).eval()
    tokens = torch.randint(0, cfg.vocab, (1, 32), generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        before = model(tokens)
        moved = tokens.clone()
        moved[:, 20:] = torch.randint(
            0, cfg.vocab, (1, 12), generator=torch.Generator().manual_seed(6)
        )
        after = model(moved)
        assert torch.equal(before[:, :20], after[:, :20])
        # Packed documents: changing document 2 cannot leak through the n-gram keys
        # into document 1's logits.
        packed = tokens.expand(2, 32).clone()
        packed[1, 20:] = (packed[1, 20:] + 1) % cfg.vocab
        flat = model(packed.reshape(1, 64))
        assert torch.allclose(flat[:, :20], before[:, :20])
        assert not torch.equal(flat[:, 32:], before[:, 32:])


def test_ple_off_is_the_plain_model_bitwise() -> None:
    torch.manual_seed(0)
    base = DormouseModel(SMALL)
    torch.manual_seed(0)
    explicit = DormouseModel(
        ModelConfig(
            layers=SMALL.layers,
            d_model=SMALL.d_model,
            n_heads=SMALL.n_heads,
            n_kv_heads=SMALL.n_kv_heads,
            head_dim=SMALL.head_dim,
            d_ffn=SMALL.d_ffn,
            vocab=SMALL.vocab,
            seq_len=SMALL.seq_len,
            ngram_ple=False,
            ngram_ple_rows=64,
            ngram_ple_dim=16,
            ngram_ple_n=4,
            ngram_ple_layers="0",
            ngram_ple_frozen=True,
        )
    )
    assert base.ngram_ple is None
    assert list(base.state_dict()) == list(explicit.state_dict())
    for key, value in base.state_dict().items():
        assert torch.equal(value, explicit.state_dict()[key])
    x = torch.randint(0, 257, (2, 16), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        assert torch.equal(base(x), explicit(x))


def test_model_ple_is_wired_attnres_and_counts_its_applications() -> None:
    torch.manual_seed(7)
    cfg = _small_ple(attnres=True, loop_start_frac=0.0, loop_end_frac=1.0)
    model = DormouseModel(cfg, grad_checkpoint=True)
    counters = Counters()
    x = torch.randint(0, cfg.vocab, (2, 16), generator=torch.Generator().manual_seed(8))
    logits = model(x, counters)
    assert logits.shape == (2, 16, cfg.vocab)
    assert counters.counts["ngram_ple_fwd"] == cfg.layers
    logits.pow(2).mean().backward()
    for name, param in model.named_parameters():
        if "ngram_ple" in name:
            assert param.grad is not None, name
            assert torch.isfinite(param.grad).all(), name


def test_model_ple_frozen_table_stays_out_of_parameters_and_unchanged() -> None:
    torch.manual_seed(9)
    cfg = _small_ple(ngram_ple_frozen=True)
    model = DormouseModel(cfg)
    assert not any("ngram_ple" in name and "table" in name for name, _ in model.named_parameters())
    assert not any("ngram_ple" in name and "embed" in name for name, _ in model.named_parameters())
    tables = [b for name, b in model.named_buffers() if "ngram_ple" in name]
    assert len(tables) == cfg.layers
    before = [t.clone() for t in tables]
    x = torch.randint(0, cfg.vocab, (2, 16), generator=torch.Generator().manual_seed(10))
    y = torch.randint(0, cfg.vocab, (2, 16), generator=torch.Generator().manual_seed(11))
    model.loss(x, y).backward()
    for table, saved in zip(tables, before, strict=True):
        assert torch.equal(table, saved)
    # Gate parameters are still trained in the frozen-table control.
    gate = next(p for n, p in model.named_parameters() if "ngram_ple.0.gate" in n)
    assert gate.grad is not None and bool(gate.grad.abs().sum() > 0)


def test_model_ple_matches_screen_formula_when_dim_equals_d_model() -> None:
    torch.manual_seed(12)
    cfg = _small_ple(ngram_ple_dim=0, ngram_ple_rows=64)
    model = DormouseModel(cfg)
    assert model.ngram_ple is not None
    ple = model.ngram_ple[0]
    assert isinstance(ple, NgramPLE)
    assert ple.dim == cfg.d_model and ple.out is None and ple.embed is not None


def test_ngram_ple_scale_accounting() -> None:
    # 650M: 15 layers x 65536 x 256 table = 251.7M params = 0.469 GiB bf16 static.
    table = 15 * 65536 * 256
    assert table == 251_658_240
    assert table * 2 / 2**30 == pytest.approx(0.4687, abs=1e-4)
    # 2B shares the same 15-layer d1280 shape; the table is independent of E.
    assert table * 2 / 1e9 == pytest.approx(0.5033, abs=1e-4)


def _config(tmp_path: Path, **model: object) -> Config:
    data = tmp_path / "data.bin"
    data.write_bytes(b"\0" * 16)
    tokenizer = tmp_path / "tok.json"
    tokenizer.write_text("{}")
    values = dict(_small_ple(**model).__dict__)
    if "weight_qat" not in model:
        values["weight_qat"] = "ternary_native"
    return Config(
        model=ModelConfig(**values),
        data=DataConfig(train=data, heldout=data, tokenizer=tokenizer, dtype="uint16"),
        train=TrainConfig(
            tokens=100,
            batch=1,
            lr=1e-3,
            warmup=0.1,
            schedule="wsd",
            seed=7,
            out=tmp_path / "run",
            eval_batches=1,
            eval_every=10,
            ckpt_every=10,
            grad_clip=1.0,
            bytes_per_token=4.0,
            grad_checkpoint=False,
        ),
    )


def test_config_validation_accepts_ple_and_refuses_unwired_paths(tmp_path: Path) -> None:
    validate(_config(tmp_path))
    with pytest.raises(ValueError, match="selects no layer"):
        validate(_config(tmp_path, ngram_ple_layers="none"))
    with pytest.raises(ValueError, match="loop_scan"):
        validate(_config(tmp_path, loop_scan=True, kda_chunk=8))
    with pytest.raises(ValueError, match="sleep_chunks"):
        validate(
            _config(
                tmp_path,
                sleep_chunks=2,
                attn_pattern=("kda", "kda"),
                kda_chunk=16,
            )
        )
    with pytest.raises(ValueError, match="run_loop"):
        validate(_config(tmp_path, loop_passes=2))
    with pytest.raises(ValueError, match="ngram_ple_rows"):
        validate(_config(tmp_path, ngram_ple_rows=0))
    with pytest.raises(ValueError, match="ngram_ple_n"):
        validate(_config(tmp_path, ngram_ple_n=0))


def test_model_init_std_is_relative_to_the_embedding_scale() -> None:
    torch.manual_seed(0)
    cfg = _small_ple(ngram_ple_dim=8, ngram_ple_rows=1024, ngram_ple_init_std=0.02)
    model = DormouseModel(cfg)
    ple = model.ngram_ple[0]
    assert ple.embed is not None
    std = float(ple.embed.weight.detach().std())
    assert std == pytest.approx(0.02 / math.sqrt(cfg.d_model), rel=0.15)


def test_ple_parameter_counts_scale_with_layers_and_dim() -> None:
    cfg = _small_ple(ngram_ple_layers="0,1", ngram_ple_dim=16)
    torch.manual_seed(0)
    model = DormouseModel(cfg)
    ple_params = sum(
        p.numel() for name, p in model.named_parameters() if name.startswith("ngram_ple.")
    )
    per_layer = 64 * 16 + 16 * 64 + 64 * 64 + 2 * 64
    assert ple_params == 2 * per_layer
    assert math.isfinite(float(next(model.parameters()).detach().sum()))

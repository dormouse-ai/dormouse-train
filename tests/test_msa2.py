"""MSA2-lite eager reference and fused fast-path parity gates."""

from __future__ import annotations

import dataclasses
import importlib.util
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from dormouse_core.errors import LoudError

from dormouse_train.config_load import load_config
from dormouse_train.model.model import DormouseModel
from dormouse_train.model.msa2 import MSA2Attention

_HAS_CUDA = torch.cuda.is_available()
_HAS_TRITON = importlib.util.find_spec("triton") is not None


def _make(
    *,
    d_model: int = 256,
    max_seq: int = 256,
    kl_coeff: float = 0.1,
    top_k: int = 2,
    fast_indexer: bool = True,
    use_sdpa: bool = True,
) -> MSA2Attention:
    return MSA2Attention(
        d_model,
        head_dim=256,
        d_rope=64,
        dv=192,
        n_index_heads=8,
        d_index=64,
        block_size=64,
        top_k=top_k,
        pool_window=4,
        max_seq=max_seq,
        kl_coeff=kl_coeff,
        layer_index=2,
        fast_indexer=fast_indexer,
        use_sdpa=use_sdpa,
    )


def _bf16_ulp(x: float) -> float:
    """Spacing of bfloat16 at magnitude >= |x|."""
    mag = abs(x)
    if mag == 0.0:
        return 2.0**-133
    return 2.0 ** (math.floor(math.log2(mag)) - 7)


def test_eager_forward_backward_kl_and_lookahead() -> None:
    torch.manual_seed(0)
    attn = _make()
    x = torch.randn(2, 192, 256)
    residuals: list[torch.Tensor | None] = [torch.randn(2, 192, 256), None, None]
    attn._set_residuals(residuals)
    attn.train()
    y = attn(x)
    assert y.shape == x.shape
    assert attn.last_aux is not None
    kl, coeff = attn.last_aux
    assert torch.isfinite(kl) and coeff > 0
    (y.square().mean() + coeff * kl).backward()
    for name in ("q_proj", "c_proj", "o_proj", "q_i_proj", "k_i_proj"):
        grad = getattr(attn, name).weight.grad
        assert grad is not None and grad.abs().sum() > 0, name
    assert attn.pool_w.grad is not None and attn.pool_w.grad.abs().sum() > 0
    with torch.no_grad():
        assert torch.equal(attn._index_input(x), residuals[0])
        before = attn.q_i_proj(attn._index_input(x))
        residuals[0] = residuals[0] + 0.25
        after = attn.q_i_proj(attn._index_input(x))
        assert float((before - after).abs().max()) > 0


def test_eager_causality_and_validation() -> None:
    torch.manual_seed(1)
    attn = _make(kl_coeff=0.0)
    attn.eval()
    x = torch.randn(1, 256, 256)
    with torch.no_grad():
        y1 = attn(x)
        x2 = x.clone()
        x2[:, 64:] += 0.5
        y2 = attn(x2)
    assert float((y1[:, :64] - y2[:, :64]).abs().max()) < 1e-6
    with torch.no_grad():
        y_pos = attn(x, positions=torch.arange(256)[None, :])
    assert torch.allclose(y1, y_pos)
    with pytest.raises(LoudError):
        _make(kl_coeff=0.0, top_k=5, max_seq=256)(x)
    with pytest.raises(LoudError):
        attn(torch.randn(1, 130, 256))


def test_eager_block_scores_reference() -> None:
    torch.manual_seed(2)
    attn = _make(kl_coeff=0.0, fast_indexer=False)
    x = torch.randn(2, 192, 256)
    q_i, k_pool = attn._pooled_index_keys(attn._index_input(x))
    scores = attn._block_scores(q_i, k_pool)
    assert scores.shape == (2, 3, 3)
    assert torch.isfinite(scores).all()


@pytest.mark.gpu
@pytest.mark.skipif(not (_HAS_CUDA and _HAS_TRITON), reason="needs CUDA and Triton")
def test_fast_bf16_parity_eval_and_train() -> None:
    torch.manual_seed(0)
    dev = torch.device("cuda")
    d, seq, max_seq = 768, 512, 1024
    ref = _make(d_model=d, max_seq=max_seq, kl_coeff=0.0, fast_indexer=False, use_sdpa=False)
    fast = _make(d_model=d, max_seq=max_seq, kl_coeff=0.0)
    ref = ref.to(dev, dtype=torch.bfloat16)
    fast = fast.to(dev, dtype=torch.bfloat16)
    fast.load_state_dict(ref.state_dict())
    x = torch.randn(1, seq, d, device=dev, dtype=torch.bfloat16)
    ref.eval()
    fast.eval()
    with torch.no_grad():
        yr = ref(x)
        yf = fast(x)
    assert fast._sdpa_ok  # was never flipped to the SDPA fallback
    assert float((yf - yr).abs().max()) <= _bf16_ulp(float(yr.abs().max()))

    xr = x.clone().requires_grad_(True)
    xf = x.clone().requires_grad_(True)
    ref.train()
    fast.train()
    yr = ref(xr)
    yf = fast(xf)
    assert float((yf - yr).detach().abs().max()) <= _bf16_ulp(float(yr.detach().abs().max()))
    (yr.float().pow(2).mean()).backward()
    (yf.float().pow(2).mean()).backward()
    assert float((xf.grad - xr.grad).abs().max()) <= 1e-6
    for name, pr in ref.named_parameters():
        pf = dict(fast.named_parameters())[name]
        if pr.grad is None:
            assert pf.grad is None, name
            continue
        assert pf.grad is not None, name
        assert float((pf.grad - pr.grad).abs().max()) <= 2e-6, name


@pytest.mark.gpu
@pytest.mark.skipif(not (_HAS_CUDA and _HAS_TRITON), reason="needs CUDA and Triton")
def test_fast_bf16_kl_train_parity() -> None:
    torch.manual_seed(1)
    dev = torch.device("cuda")
    d, seq, max_seq = 768, 512, 1024
    ref = _make(d_model=d, max_seq=max_seq, kl_coeff=0.1, fast_indexer=False, use_sdpa=False)
    fast = _make(d_model=d, max_seq=max_seq, kl_coeff=0.1)
    ref = ref.to(dev, dtype=torch.bfloat16)
    fast = fast.to(dev, dtype=torch.bfloat16)
    fast.load_state_dict(ref.state_dict())
    x = torch.randn(1, seq, d, device=dev, dtype=torch.bfloat16)
    xr = x.clone().requires_grad_(True)
    xf = x.clone().requires_grad_(True)
    ref.train()
    fast.train()
    yr = ref(xr)
    yf = fast(xf)
    assert ref.last_aux is not None and fast.last_aux is not None
    kr, _ = ref.last_aux
    kf, _ = fast.last_aux
    assert float((kf.detach() - kr.detach()).abs()) <= 1e-6
    (yr.float().pow(2).mean() + 0.1 * kr).backward()
    (yf.float().pow(2).mean() + 0.1 * kf).backward()
    assert float((xf.grad - xr.grad).abs().max()) <= 1e-6
    for name, pr in ref.named_parameters():
        pf = dict(fast.named_parameters())[name]
        assert pr.grad is not None and pf.grad is not None, name
        assert float((pf.grad - pr.grad).abs().max()) <= 2e-6, name


@pytest.mark.gpu
@pytest.mark.skipif(not (_HAS_CUDA and _HAS_TRITON), reason="needs CUDA and Triton")
def test_fast_non_plain_indexer_causal_select_at_first_block() -> None:
    """Non-plain index projections must sort causal picks first (qb=0, top_k>1)."""
    torch.manual_seed(3)
    dev = torch.device("cuda")
    d, seq, max_seq = 256, 192, 256
    ref = _make(
        d_model=d, max_seq=max_seq, kl_coeff=0.0, top_k=3, fast_indexer=False, use_sdpa=False
    )
    fast = _make(d_model=d, max_seq=max_seq, kl_coeff=0.0, top_k=3)
    ref.q_i_proj = torch.nn.Sequential(ref.q_i_proj)
    ref.k_i_proj = torch.nn.Sequential(ref.k_i_proj)
    fast.q_i_proj = torch.nn.Sequential(fast.q_i_proj)
    fast.k_i_proj = torch.nn.Sequential(fast.k_i_proj)
    ref = ref.to(dev, dtype=torch.bfloat16)
    fast = fast.to(dev, dtype=torch.bfloat16)
    fast.load_state_dict(ref.state_dict())
    x = torch.randn(1, seq, d, device=dev, dtype=torch.bfloat16)
    ref.eval()
    fast.eval()
    with torch.no_grad():
        yr = ref(x)
        yf = fast(x)
    assert fast._sdpa_ok
    assert bool(torch.isfinite(yf).all())
    assert float((yf - yr).abs().max()) <= _bf16_ulp(float(yr.abs().max()))


@pytest.mark.gpu
@pytest.mark.skipif(not (_HAS_CUDA and _HAS_TRITON), reason="needs CUDA and Triton")
def test_fast_path_does_not_call_sdpa() -> None:
    torch.manual_seed(2)
    dev = torch.device("cuda")
    attn = _make(d_model=768, max_seq=2048, kl_coeff=0.0, top_k=8).to(dev, dtype=torch.bfloat16)
    attn.train()
    x = torch.randn(1, 512, 768, device=dev, dtype=torch.bfloat16, requires_grad=True)
    orig = F.scaled_dot_product_attention

    def boom(*args: object, **kwargs: object) -> torch.Tensor:
        raise AssertionError("sdpa called on sparse fast path")

    F.scaled_dot_product_attention = boom  # type: ignore[assignment]
    try:
        y = attn(x)
        y.float().pow(2).mean().backward()
    finally:
        F.scaled_dot_product_attention = orig  # type: ignore[assignment]
    assert attn._sdpa_ok


def _write_msa2_config(tmp_path: Path, extra: str = "") -> Path:
    data = tmp_path / "d.bin"
    data.write_bytes(b"\0" * 64)
    tok = tmp_path / "t.json"
    tok.write_text("{}", encoding="utf-8")
    path = tmp_path / "cfg.toml"
    top = "" if "msa2_top_k" in extra else "msa2_top_k = 2\n"
    path.write_text(
        f"""[model]
layers = 3
d_model = 256
n_heads = 4
n_kv_heads = 2
head_dim = 64
d_ffn = 64
vocab = 257
seq_len = 128
attn_pattern = ["msa2"]
msa2_kl_coeff = 0.1
{top}{extra}
[data]
train = "{data}"
heldout = "{data}"
tokenizer = "{tok}"
dtype = "uint16"

[train]
tokens = 1000
batch = 1
lr = 1e-3
warmup = 0.01
schedule = "wsd"
seed = 0
out = "{tmp_path / "run"}"
eval_batches = 1
eval_every = 10
ckpt_every = 10
grad_clip = 1.0
bytes_per_token = 4.0
grad_checkpoint = false
""",
        encoding="utf-8",
    )
    return path


def test_model_msa2_pattern_lookahead_and_validation(tmp_path: Path) -> None:
    config = load_config(_write_msa2_config(tmp_path))
    assert config.model.attn_pattern == ("msa2",)
    torch.manual_seed(5)
    model = DormouseModel(config.model)
    x = torch.randint(0, config.model.vocab, (1, 128))
    y = torch.randint(0, config.model.vocab, (1, 128))
    loss = model.loss(x, y)
    assert torch.isfinite(loss)
    loss.backward()
    # KL aux from every MSA2 slot reached the indexer (q_i/k_i/pool_w gradients).
    auxes = [aux for aux in model._aux if aux[1] == config.model.msa2_kl_coeff]
    assert len(auxes) == 3 and all(torch.isfinite(aux[0]) for aux in auxes)
    for name in ("q_i_proj.weight", "k_i_proj.weight"):
        grad = dict(model.named_parameters())[f"blocks.2.attn.{name}"].grad
        assert grad is not None and grad.abs().sum() > 0, name
    assert dict(model.named_parameters())["blocks.2.attn.pool_w"].grad is not None
    # Lookahead reads the pre-MoE residual of layer n-2 recorded by the block tap.
    residual0 = model._msa2_residuals[0]
    assert residual0 is not None
    attn2 = model.blocks[2].attn
    assert isinstance(attn2, MSA2Attention)
    probe = torch.zeros_like(residual0)
    assert attn2._lookahead(probe).data_ptr() == residual0.data_ptr()
    attnres_cfg = load_config(_write_msa2_config(tmp_path, "attnres = true"))
    assert attnres_cfg.model.attnres and attnres_cfg.model.attn_pattern == ("msa2",)
    for extra, needle in (
        ("loop_passes = 2", "loop_passes=1"),
        ("gqa_window = 16", "sliding window"),
        ("sleep_chunks = 2", "needs a kda layer"),
        ("vision = true", "vision"),
        ("msa2_top_k = 99", "msa2_top_k"),
    ):
        with pytest.raises(ValueError, match=needle):
            load_config(_write_msa2_config(tmp_path, extra))
    bad = tmp_path / "bad.toml"
    bad.write_text(
        _write_msa2_config(tmp_path).read_text().replace("d_model = 256", "d_model = 192")
    )
    with pytest.raises(ValueError, match="divisible by head_dim=256"):
        load_config(bad)


def test_msa2_sleep_chunks_config_accepts_detached_carry(tmp_path: Path) -> None:
    """MSA2 sleep chunks are refused with detach off, accepted with it on."""
    body = _write_msa2_config(tmp_path)
    text = body.read_text()
    text = text.replace('attn_pattern = ["msa2"]', 'attn_pattern = ["kda", "msa2"]')
    text = text.replace("layers = 3", "layers = 2")
    text = text.replace(
        "msa2_kl_coeff = 0.1",
        "msa2_kl_coeff = 0.0\nsleep_chunks = 2\nsleep_detach = true",
    )
    text = text.replace("grad_checkpoint = false", "grad_checkpoint = true")
    body.write_text(text, encoding="utf-8")
    config = load_config(body)
    assert config.model.sleep_chunks == 2 and config.model.sleep_detach
    text = text.replace("sleep_detach = true", "sleep_detach = false")
    body.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="sleep_detach"):
        load_config(body)


def test_msa2_carried_state_matches_full_window_and_trains(tmp_path: Path) -> None:
    """MSA2 chunked carry reproduces the full window and backprops through KL."""
    config = load_config(_write_msa2_config(tmp_path))
    model_cfg = dataclasses.replace(
        config.model, seq_len=256, sleep_chunks=2, sleep_detach=True, msa2_kl_coeff=0.0
    )
    torch.manual_seed(6)
    model = DormouseModel(model_cfg)
    x = torch.randint(0, config.model.vocab, (1, 256))
    with torch.no_grad():
        full = model._hidden(x)
        states: list[object] | None = None
        parts = []
        for start in (0, 128):
            out: list[object] = []
            parts.append(model._hidden(x[:, start : start + 128], state=states, state_out=out))
            states = out
            assert isinstance(states[0], tuple)
        chunked = torch.cat(parts, dim=1)
    assert float((chunked - full).abs().max()) < 1e-5
    assert states is not None and states[0][0].shape[1] == 256  # type: ignore[index]
    # Training with KL and detach reaches every MSA2 projection.
    train_cfg = dataclasses.replace(
        config.model, seq_len=256, sleep_chunks=2, sleep_detach=True, msa2_kl_coeff=0.1
    )
    torch.manual_seed(7)
    train = DormouseModel(train_cfg)
    y = torch.randint(0, config.model.vocab, (1, 256))
    loss = train.loss(x, y)
    assert torch.isfinite(loss)
    loss.backward()
    params = dict(train.named_parameters())
    for name in (
        "blocks.0.attn.q_proj.weight",
        "blocks.0.attn.c_proj.weight",
        "blocks.0.attn.o_proj.weight",
        "blocks.0.attn.q_i_proj.weight",
        "blocks.0.attn.k_i_proj.weight",
        "blocks.0.attn.pool_w",
    ):
        grad = params[name].grad
        assert grad is not None and grad.abs().sum() > 0, name


@pytest.mark.gpu
@pytest.mark.skipif(not (_HAS_CUDA and _HAS_TRITON), reason="needs CUDA and Triton")
def test_fast_carry_kl_matches_eager_and_fallback() -> None:
    """Carried-chunk KL matches the eager reference and the unfused fallback."""
    torch.manual_seed(9)
    dev = torch.device("cuda")
    d, seq, max_seq = 512, 256, 256
    ref = _make(
        d_model=d, max_seq=max_seq, kl_coeff=0.1, top_k=2, fast_indexer=False, use_sdpa=False
    )
    fast = _make(d_model=d, max_seq=max_seq, kl_coeff=0.1, top_k=2)
    ref = ref.to(dev, dtype=torch.bfloat16)
    fast = fast.to(dev, dtype=torch.bfloat16)
    fast.load_state_dict(ref.state_dict())
    x = torch.randn(1, seq, d, device=dev, dtype=torch.bfloat16)
    ref.train()
    fast.train()
    xr = x.clone().requires_grad_(True)
    xf = x.clone().requires_grad_(True)
    ys: list[torch.Tensor] = []
    kls_ref: list[torch.Tensor] = []
    st_r: tuple[torch.Tensor, torch.Tensor] | None = None
    for start in (0, 128):
        y_r, st_r = ref.run(xr[:, start : start + 128], state0=st_r)
        assert ref.last_aux is not None
        ys.append(y_r)
        kls_ref.append(ref.last_aux[0])
    kl_r = kls_ref[0] + kls_ref[1]
    y_r_all = torch.cat(ys, dim=1)
    ys = []
    kls_fast: list[torch.Tensor] = []
    st_f: tuple[torch.Tensor, torch.Tensor] | None = None
    for start in (0, 128):
        y_f, st_f = fast.run(xf[:, start : start + 128], state0=st_f)
        assert fast.last_aux is not None
        ys.append(y_f)
        kls_fast.append(fast.last_aux[0])
    kl_f = kls_fast[0] + kls_fast[1]
    kl_f_value = kl_f.detach()
    y_f_all = torch.cat(ys, dim=1)
    assert float((y_f_all - y_r_all).abs().max()) <= _bf16_ulp(float(y_r_all.abs().max()))
    assert float((kl_f.detach() - kl_r.detach()).abs()) <= 2e-4
    (y_r_all.float().pow(2).mean() + kl_r).backward()
    (y_f_all.float().pow(2).mean() + kl_f).backward()
    assert float((xf.grad - xr.grad).abs().max()) <= 1e-4
    # Unfused KL fallback path still carries qb_off and past index keys.
    fast._kl_fast_ok = lambda *_a, **_kw: False  # type: ignore[method-assign]
    fast.zero_grad(set_to_none=True)
    _y_fb, st_fb = fast.run(x[:, :128], state0=None)
    assert fast.last_aux is not None
    kl_fb1 = fast.last_aux[0].detach()
    _y_fb2, _st = fast.run(x[:, 128:], state0=st_fb)
    assert fast.last_aux is not None
    kl_fb2 = fast.last_aux[0].detach()
    assert float((kl_fb1 + kl_fb2 - kl_f_value).abs()) <= 2e-5


@pytest.mark.gpu
@pytest.mark.skipif(not (_HAS_CUDA and _HAS_TRITON), reason="needs CUDA and Triton")
def test_fast_carry_matches_full_and_eager_chunks() -> None:
    """Fused Triton carry over past blocks matches the full and eager windows."""
    torch.manual_seed(8)
    dev = torch.device("cuda")
    d, seq, max_seq = 512, 512, 512
    ref = _make(
        d_model=d, max_seq=max_seq, kl_coeff=0.0, top_k=2, fast_indexer=False, use_sdpa=False
    )
    fast = _make(d_model=d, max_seq=max_seq, kl_coeff=0.0, top_k=2)
    ref = ref.to(dev, dtype=torch.bfloat16)
    fast = fast.to(dev, dtype=torch.bfloat16)
    fast.load_state_dict(ref.state_dict())
    x = torch.randn(1, seq, d, device=dev, dtype=torch.bfloat16)
    ref.eval()
    fast.eval()
    with torch.no_grad():
        y_ref = ref(x)
        y_fast = fast(x)
        state = None
        parts = []
        for start in (0, 256):
            y_c, state = fast.run(x[:, start : start + 256], state0=state)
            parts.append(y_c)
        y_carry = torch.cat(parts, dim=1)
    assert fast._sdpa_ok
    assert float((y_carry - y_ref).abs().max()) <= _bf16_ulp(float(y_ref.abs().max()))
    assert float((y_carry - y_fast).abs().max()) <= _bf16_ulp(float(y_fast.abs().max()))

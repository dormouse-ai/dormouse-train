"""Independent references for the kernels this project publishes.

Every reference below is written from the formula, not from the kernel: the delta-rule
loop, the E2M1 grid, a dense fp64 ternary product, an fp64 RMSNorm, the RoPE rotation,
a full attention rebuild, and an exhaustive top-1. A kernel that agrees with yesterday's
run of itself is not verified; one that agrees with the equation is.

GPU rows skip on a CPU-only host. The Triton rows are marked `gpu` because the packed
and FP4 kernels only launch on a card.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch

from dormouse_train.config import ModelConfig
from dormouse_train.model import GQA, KDA, DormouseModel, fused, packed
from dormouse_train.model.decode import DecodeSession
from dormouse_train.model.gqa import ROPE_BASE
from dormouse_train.model.lowbit import E2M1_LEVELS
from dormouse_train.model.lowbit_mm import quantise
from dormouse_train.model.pyramid import KeyPyramid

#: The row tolerances from the verification framework.
TIGHT = 1e-6
STANDARD = 1e-5
OPTIMIZER = 1e-4


def _rel(got: np.ndarray | torch.Tensor, want: np.ndarray | torch.Tensor) -> float:
    """Max absolute difference over the reference's max magnitude (scale-free)."""
    a = got.detach().cpu().double().numpy() if isinstance(got, torch.Tensor) else np.asarray(got)
    b = want.detach().cpu().double().numpy() if isinstance(want, torch.Tensor) else np.asarray(want)
    scale = max(float(np.max(np.abs(b))), 1e-12)
    return float(np.max(np.abs(a - b))) / scale


def _need_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("the kernel launches on CUDA only")


# ------------------------------------------------------------------ KDA chunk scan
KDA_HEADS, KDA_KV, KDA_DIM, KDA_CHUNK, KDA_SEQ = 2, 1, 8, 8, 16


def _kda_inputs(seed: int = 0) -> tuple[torch.Tensor, ...]:
    """`q, k, v, alpha [b, h, s, d]` and `beta [b, h, s]` in float64."""
    generator = torch.Generator().manual_seed(seed)
    shape = (2, KDA_HEADS, KDA_SEQ, KDA_DIM)
    q = torch.randn(shape, generator=generator, dtype=torch.float64)
    k = torch.randn(shape, generator=generator, dtype=torch.float64)
    v = torch.randn(shape, generator=generator, dtype=torch.float64)
    alpha = torch.exp(
        -torch.nn.functional.softplus(torch.randn(shape, generator=generator, dtype=torch.float64))
    )
    beta = torch.sigmoid(
        torch.randn((2, KDA_HEADS, KDA_SEQ), generator=generator, dtype=torch.float64)
    )
    return q, k, v, alpha, beta


def _kda_numpy(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor
) -> tuple[np.ndarray, np.ndarray]:
    """The delta rule as a plain loop over t, in numpy float64.

    S_t = (I - beta_t k_t k_t^T) diag(alpha_t) S_{t-1} + beta_t k_t v_t^T
    o_t = S_t^T q_t
    """
    tensors = [t.detach().cpu().numpy().astype(np.float64) for t in (q, k, v, alpha, beta)]
    q, k, v, alpha, beta = tensors
    batch, heads, seq, width = q.shape
    state = np.zeros((batch, heads, width, width), dtype=np.float64)
    out = np.empty_like(q)
    for t in range(seq):
        kt, vt = k[:, :, t], v[:, :, t]
        step = beta[:, :, t][..., None, None]
        state = state * alpha[:, :, t][..., None]
        state = state - step * kt[..., None] * (kt[..., None, :] @ state)
        state = state + step * kt[..., None] * vt[..., None, :]
        out[:, :, t] = np.einsum("bhdv,bhd->bhv", state, q[:, :, t])
    return out, state


def test_kda_chunk_scan_matches_the_delta_rule() -> None:
    """The chunked WY solve must reproduce the recurrence that defines it."""
    layer = KDA(
        16,
        KDA_HEADS,
        KDA_DIM,
        n_kv_heads=KDA_KV,
        c_lat=8,
        chunk=KDA_CHUNK,
        device=torch.device("cpu"),
    ).double()
    q, k, v, alpha, beta = _kda_inputs()

    def chunks(t: torch.Tensor) -> torch.Tensor:
        return t.reshape(2, KDA_HEADS, KDA_SEQ // KDA_CHUNK, KDA_CHUNK, KDA_DIM)

    got, got_state = layer._chunks(
        chunks(q),
        chunks(k),
        chunks(v),
        chunks(alpha),
        beta.reshape(2, KDA_HEADS, KDA_SEQ // KDA_CHUNK, KDA_CHUNK),
    )
    want, want_state = _kda_numpy(q, k, v, alpha, beta)
    assert _rel(got.reshape(2, KDA_HEADS, KDA_SEQ, KDA_DIM), want) <= STANDARD
    assert _rel(got_state, want_state) <= STANDARD


# --------------------------------------------------------------- ternary matmul
@pytest.mark.gpu
def test_ternary_matmul_matches_the_dense_fp64_product() -> None:
    """`out = x @ (scale * code).T`, with the code unpacked to {-1, 0, +1}."""
    _need_cuda()
    pytest.importorskip("triton")
    torch.manual_seed(0)
    device = torch.device("cuda")
    rows, width = 64, 256
    codes = torch.randint(-1, 2, (rows, width), device=device, dtype=torch.int8)
    scale = torch.tensor(0.02, device=device)
    x = torch.randn(1, width, device=device)
    packed.set_packed(True)
    try:
        got = packed.ternary_matmul(x, packed.pack_ternary(codes), scale)
    finally:
        packed.set_packed(False)
    want = (x.double() @ (codes.double() * scale.double()).T).float()
    assert _rel(got, want) <= STANDARD


# ------------------------------------------------------------ nvfp4 quantise
#: The E2M1 magnitudes and the midpoint boundaries between adjacent levels, both
#: derived from the grid: (0+0.5)/2, (0.5+1)/2, ..., (4+6)/2.
E2M1_CENTRES = tuple((a + b) / 2.0 for a, b in itertools.pairwise(E2M1_LEVELS))
E2M1_GRID = torch.tensor(E2M1_LEVELS)


def _e2m1_code(magnitude: torch.Tensor) -> torch.Tensor:
    """Nearest non-negative E2M1 level index, enumerated from the grid's midpoints."""
    code = torch.zeros_like(magnitude, dtype=torch.long)
    for centre in E2M1_CENTRES:
        code += (magnitude >= centre).long()
    return code


def _fp4_scale(row: torch.Tensor) -> float:
    """`max(amax/6, 1e-8)` rounded to e4m3, then floored at 2^-9, as the format does."""
    step = max(float(row.abs().max()) / 6.0, 1e-8)
    rounded = torch.tensor(step, dtype=torch.float32).to(torch.float8_e4m3fn)
    return max(float(rounded.to(torch.float32)), 0.001953125)


@pytest.mark.gpu
def test_nvfp4_matches_the_enumerated_e2m1_grid() -> None:
    """Every nibble is the nearest grid level; every value is level times the e4m3 scale."""
    _need_cuda()
    pytest.importorskip("triton")
    torch.manual_seed(0)
    device = torch.device("cuda")
    rows, width = 16, 256
    x = torch.randn(rows, width, device=device)
    codes, scales = quantise(x, "fp4")

    raw = codes.view(torch.uint8)
    lo, hi = raw & 0xF, (raw >> 4) & 0xF
    nibble = torch.stack((lo, hi), dim=-1).reshape(rows, width)
    level_index, sign = nibble & 7, ((nibble >> 3) & 1) == 1

    # The scale buffer is 128x4 tiled: `group` counts 16-value groups along the row.
    kb4 = width // 64
    scale_values = scales.to(torch.float32)
    groups = torch.empty(rows, width // 16, device=device)
    for row in range(rows):
        for group in range(width // 16):
            index = (
                (row // 128) * (kb4 * 512)
                + (row % 32) * 16
                + ((row % 128) // 32) * 4
                + (group // 4) * 512
                + (group % 4)
            )
            groups[row, group] = scale_values[index]

    want_index = torch.empty(rows, width, dtype=torch.long, device=device)
    want_sign = torch.empty(rows, width, dtype=torch.bool, device=device)
    want_value = torch.empty(rows, width, dtype=torch.float32, device=device)
    for row in range(rows):
        row_values = x[row]
        sf = _fp4_scale(row_values)
        normalised = row_values / sf
        want_index[row] = _e2m1_code(normalised.abs())
        want_sign[row] = normalised < 0
        want_value[row] = torch.sign(normalised) * E2M1_GRID.to(device)[want_index[row]] * sf

    assert torch.equal(level_index, want_index)
    assert torch.equal(sign, want_sign)
    levels = torch.index_select(E2M1_GRID.to(device), 0, level_index.long().reshape(-1))
    values = (1.0 - 2.0 * sign.float()) * levels.reshape(level_index.shape)
    values = values * groups.repeat_interleave(16, dim=1)
    assert _rel(values, want_value) <= STANDARD


# ------------------------------------------------------------------ fused Adam
@pytest.mark.gpu
def test_fused_adamw_matches_the_parameter_loop() -> None:
    """The multi-tensor AdamW is the single-tensor update up to reassociation (~4 ulp)."""
    _need_cuda()
    torch.manual_seed(0)
    device = torch.device("cuda")
    shapes = [(32, 16), (64,), (17,)]
    start = [torch.randn(shape, device=device) for shape in shapes]
    ours = [torch.nn.Parameter(t.clone()) for t in start]
    theirs = [torch.nn.Parameter(t.clone()) for t in start]
    fused_optimizer = torch.optim.AdamW(
        ours, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, fused=True
    )
    reference = torch.optim.AdamW(
        theirs, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, fused=False
    )
    for _ in range(4):
        for left, right in zip(ours, theirs, strict=True):
            gradient = torch.randn_like(left)
            left.grad = gradient.clone()
            right.grad = gradient.clone()
        fused_optimizer.step()
        reference.step()
    for left, right in zip(ours, theirs, strict=True):
        assert _rel(left, right) <= OPTIMIZER


# -------------------------------------------------------------------- RMSNorm
def test_rmsnorm_matches_the_fp64_formula() -> None:
    """`y = x / sqrt(mean(x^2) + eps) * g`, evaluated in fp64."""
    torch.manual_seed(0)
    fused.set_fused(False)
    try:
        x = torch.randn(4, 8, 16) * 3.0
        weight = torch.randn(16)
        got = fused.norm(x, weight, TIGHT)
    finally:
        fused.set_fused(None)
    xd, wd = x.double(), weight.double()
    want = xd / torch.sqrt(xd.square().mean(-1, keepdim=True) + TIGHT) * wd
    assert _rel(got, want) <= TIGHT


# ------------------------------------------------------------------------ RoPE
def test_rope_tables_and_rotation_match_the_fp64_formula() -> None:
    """The table is `cos/sin(pos * base^(-2i/d))`; a pair rotates by that angle."""
    torch.manual_seed(0)
    head_dim, max_seq = 8, 16
    gqa = GQA(16, 2, 1, head_dim, max_seq=max_seq)
    half = head_dim // 2
    frequency = ROPE_BASE ** (-2.0 * np.arange(half, dtype=np.float64) / head_dim)
    angle = np.outer(np.arange(max_seq, dtype=np.float64), frequency)
    assert _rel(gqa.cos, np.cos(angle)) <= TIGHT
    assert _rel(gqa.sin, np.sin(angle)) <= TIGHT

    x = torch.randn(1, 2, 5, head_dim, dtype=torch.float64)
    cos = torch.as_tensor(np.cos(angle))[:5].view(1, 1, 5, half)
    sin = torch.as_tensor(np.sin(angle))[:5].view(1, 1, 5, half)
    got = GQA._rotate(x, cos, sin)
    even, odd = x[..., 0::2], x[..., 1::2]
    want = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)
    assert _rel(got, want) <= TIGHT


# -------------------------------------------------------------------- KV cache
def _gqa_model() -> DormouseModel:
    torch.manual_seed(0)
    config = ModelConfig(
        layers=2,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ffn=64,
        vocab=128,
        seq_len=16,
        attn_pattern=("gqa", "gqa"),
    )
    return DormouseModel(config).eval()


def test_kv_cache_step_rebuilds_the_full_attention() -> None:
    """One cached token at position t must equal a forward over every token up to t."""
    model = _gqa_model()
    prompt = torch.randint(0, 128, (1, 5))
    with torch.no_grad():
        session = DecodeSession(model, max_seq=16)
        assert _rel(session.prefill(prompt), model(prompt)) <= STANDARD
        history = prompt
        for token in (7, 3, 11):
            session.token.copy_(torch.tensor([[token]]))
            got = session.step()
            history = torch.cat([history, torch.tensor([[token]])], dim=1)
            want = model(history)[:, -1]
            assert _rel(got[0, 0], want[0]) <= STANDARD


# ------------------------------------------------------------------ pyramid
def _manual_pyramid(keys: torch.Tensor, levels: int, fanout: int) -> KeyPyramid:
    """Build the levels with a brute-force max so the descent is tested, not `load`."""
    index = KeyPyramid(levels=levels, fanout=fanout)
    index._levels = [keys]
    index._spans = []
    span = 1
    for _ in range(levels):
        if span >= keys.shape[0]:
            break
        span *= max(2, fanout)
        blocks = -(-keys.shape[0] // span)
        padded = torch.zeros(blocks * span, keys.shape[1], dtype=keys.dtype)
        padded[: keys.shape[0]] = keys
        index._levels.append(padded.reshape(blocks, span, keys.shape[1]).amax(dim=1))
        index._spans.append(span)
    return index


def test_kv_cache_bf16_kda_step_keeps_the_model_dtype() -> None:
    """A bf16 checkpoint must decode a carried KDA state, not raise on the conv."""
    torch.manual_seed(0)
    config = ModelConfig(
        layers=1,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ffn=64,
        vocab=128,
        seq_len=64,
        attn_pattern=("kda",),
        weight_qat="ternary_native",
        lowbit_mode="nvfp4",
    )
    model = DormouseModel(config).to(torch.bfloat16).eval()
    prompt = torch.randint(0, 128, (1, 64))
    with torch.no_grad():
        session = DecodeSession(model, max_seq=64)
        logits = session.prefill(prompt)
        assert logits.dtype == torch.bfloat16
        session.token.copy_(torch.tensor([[7]]))
        step = session.step()
        assert step.dtype == torch.bfloat16
        assert torch.isfinite(step).all()


def test_pyramid_parent_map_matches_a_brute_force_construction() -> None:
    """Every coarse key is the coordinate-wise maximum of its own leaf span."""
    torch.manual_seed(0)
    keys = torch.rand(16, 4, dtype=torch.float64)
    index = KeyPyramid.load(keys, levels=3, fanout=2)
    assert index._spans == [2, 4, 8]
    for level, span in enumerate(index._spans, start=1):
        for block in range(index._levels[level].shape[0]):
            want = keys[block * span : (block + 1) * span].amax(dim=0)
            assert torch.equal(index._levels[level][block], want)


def test_pyramid_eight_leaf_descent_matches_exhaustive() -> None:
    """8 leaves, fanout 2: the true branch is the fourth-best parent, so a beam drops it."""
    keys = torch.zeros(8, 2, dtype=torch.float64)
    keys[0] = torch.tensor([1.0, 1.0])  # score 2.0: the global top leaf
    keys[2], keys[3] = torch.tensor([1.50, 0.0]), torch.tensor([0.0, 1.50])  # parent 3.0
    keys[4], keys[5] = torch.tensor([1.60, 0.0]), torch.tensor([0.0, 1.60])  # parent 3.2
    keys[6], keys[7] = torch.tensor([1.55, 0.0]), torch.tensor([0.0, 1.55])  # parent 3.1
    query = torch.ones(1, 2, dtype=torch.float64)
    index = _manual_pyramid(keys, levels=3, fanout=2)
    scores, positions = index.search(query, top_k=1)
    exact = query @ keys.T
    assert int(positions[0, 0]) == int(exact.argmax()) == 0
    assert _rel(scores[0, 0], exact.max()) <= STANDARD


def test_pyramid_sixteen_leaf_fanout_four_matches_exhaustive() -> None:
    """16 leaves, fanout 4: the leaf stage is exhaustive only if every parent is kept."""
    torch.manual_seed(0)
    keys = torch.rand(16, 4, dtype=torch.float64)
    query = torch.rand(1, 4, dtype=torch.float64)
    index = KeyPyramid.load(keys, levels=3, fanout=4)
    scores, positions = index.search(query, top_k=1)
    exact = query @ keys.T
    assert int(positions[0, 0]) == int(exact.argmax())
    assert _rel(scores[0, 0], exact.max()) <= STANDARD


def test_pyramid_dense_descent_matches_exhaustive_top1() -> None:
    """The headline: dense keys, 4096 leaves; every returned top-1 must be the scan's."""
    torch.manual_seed(0)
    keys = torch.randn(4096, 64, dtype=torch.float64).abs()
    query = torch.randn(8, 64, dtype=torch.float64).abs()
    index = KeyPyramid.load(keys, levels=3, fanout=4)
    scores, positions = index.search(query, top_k=1)
    exact_scores = query @ keys.T
    exact_positions = exact_scores.argmax(dim=-1)
    assert int((positions[:, 0] == exact_positions).sum()) == query.shape[0]
    assert _rel(scores[:, 0], exact_scores.max(dim=-1).values) <= STANDARD

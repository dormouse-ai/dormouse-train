"""The GPU and the eager CPU must score the same checkpoint with the same CE.

The 100M demo shipped a checkpoint whose 6000-step journal read 6.197 nats on the GPU
and 10.181 on the CPU, 3.98 apart. `DORMOUSE_KDA_FLA` was not the cause (on and off
agreed to 1.6e-5); the four-bit activation path was. `nvfp4` quantises every projection
input to E2M1 with one scale per row, 11.5% relative L2 per projection, so a model
trained under it is a different function from the dense ternary one the CPU and the
released artifact read. `lowbit_mode` now defaults to `off`; this test pins the default
and the arithmetic to 1e-4 on one tiny trained model.

Run on the GPU interpreter; `make check` skips it.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from dormouse_core.counters import Counters

from dormouse_train.config import ModelConfig
from dormouse_train.config_load import load_config
from dormouse_train.eval.bpb import heldout_loss
from dormouse_train.model import lowbit_mm
from dormouse_train.model.model import DormouseModel
from dormouse_train.model.quant import NativeTernaryLinear
from dormouse_train.train.step import train_step

ROOT = Path(__file__).resolve().parents[1]
PRODUCTION = ROOT / "configs" / "production.toml"

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the parity gate needs the GPU path"
)


@pytest.fixture(autouse=True)
def _dense_after() -> Iterator[None]:
    """The low-bit mode is a process global; never leave it armed for the next test."""
    yield
    lowbit_mm.set_mode("off")


#: A two-block KDA+GQA stack at the smallest FLA chunk, small enough for the CPU anchor.
CONFIG = ModelConfig(
    layers=2,
    d_model=128,
    n_heads=2,
    n_kv_heads=1,
    head_dim=64,
    d_ffn=256,
    vocab=512,
    seq_len=64,
    attn_pattern=("kda", "gqa"),
    c_lat=64,
    kda_chunk=64,
    embed_rank=32,
    ffn_tsct_rank=64,
    weight_qat="ternary_native",
    lowbit_mode="off",
    activation_store="bf16",
    loop_passes=1,
)


def _batch(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A deterministic bigram task, so the trained CE is far below uniform."""
    x = torch.randint(
        0, CONFIG.vocab, (2, CONFIG.seq_len), generator=torch.Generator().manual_seed(seed)
    )
    return x, (x + 1) % CONFIG.vocab


def _trained(
    monkeypatch: pytest.MonkeyPatch, steps: int = 40
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, float]:
    """Train the tiny model on CPU, then return its weights, one batch and its CE."""
    monkeypatch.setenv("DORMOUSE_KDA_FLA", "0")
    lowbit_mm.set_mode("off")
    torch.manual_seed(7)
    model = DormouseModel(CONFIG)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    for step in range(steps):
        x, y = _batch(step % 8)
        train_step(model, optimizer, x, y, clip=1.0)
    model.eval()
    x, y = _batch(99)
    with torch.no_grad():
        ce = float(model.loss(x, y))
    return model.state_dict(), x, y, ce


class _FixedWindows:
    """The one batch `heldout_loss` asks for, so the GPU half reads the same tokens."""

    def __init__(self, x: torch.Tensor, y: torch.Tensor) -> None:
        self.x = x
        self.y = y

    def eval_batch(self, index: int, batch: int, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        del index, batch, seq_len
        return self.x, self.y


@pytest.mark.gpu
def test_the_default_checkpoint_scores_the_same_on_gpu_and_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One checkpoint, one batch: the GPU half must reproduce the CPU CE to 1e-4."""
    default = next(
        field.default for field in dataclasses.fields(ModelConfig) if field.name == "lowbit_mode"
    )
    assert default == "off", "the default forward changed arithmetic"
    assert load_config(PRODUCTION).model.lowbit_mode == "off", (
        "the production recipe is not on the dense ternary read"
    )

    state, x, y, cpu_ce = _trained(monkeypatch)

    monkeypatch.setenv("DORMOUSE_KDA_FLA", "1")
    #: The armed low-bit mode is the defect's trigger: it must not reach the measurement.
    lowbit_mm.set_mode("nvfp4")
    lowbit_mm.set_stats(True)
    model = DormouseModel(CONFIG).to("cuda")
    model.load_state_dict(state)
    counters = Counters()
    windows = _FixedWindows(x, y)
    #: A training step's autocast is the ambient state the trainer used to leak into eval.
    with torch.autocast("cuda", dtype=torch.bfloat16):
        gpu_ce = heldout_loss(
            model,
            windows,  # type: ignore[arg-type]
            batches=1,
            batch=2,
            seq_len=CONFIG.seq_len,
            seed=0,
            device="cuda",
        )
    lowbit = lowbit_mm.take_stats()
    #: The same forward with counters, so the fused KDA is proven to have run, not assumed.
    with torch.no_grad():
        model.loss(x.cuda(), y.cuda(), counters=counters)

    assert counters.counts.get("kda_fla", 0) > 0, "the GPU half did not run the fused KDA"
    assert lowbit.get("calls", 0) == 0, "a low-bit GEMM fired under held-out scoring"
    assert abs(gpu_ce - cpu_ce) < 1e-4, (
        f"GPU CE {gpu_ce:.7f} against CPU {cpu_ce:.7f}, "
        f"{abs(gpu_ce - cpu_ce):.2e} nats: the two paths compute different functions"
    )


@pytest.mark.gpu
def test_a_narrow_fp4_projection_falls_back_instead_of_an_empty_scale() -> None:
    """K below the 64-column scale tile must take the dense read, not fail in the GEMM."""
    lowbit_mm.set_mode("fp4")
    lowbit_mm.set_stats(True)
    try:
        layer = NativeTernaryLinear(32, 128).cuda()
        x = torch.randn(4, 32, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = layer(x)
        assert out.shape == (4, 128)
        assert bool(torch.isfinite(out).all())
        assert lowbit_mm.take_stats().get("calls", 0) == 0
    finally:
        lowbit_mm.set_mode("off")

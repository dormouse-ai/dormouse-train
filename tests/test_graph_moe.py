"""A captured MoE forward must read the replay's routing, not the capture's.

`MoEFFN` used to dispatch each expert with `torch.nonzero` on a data-dependent
mask. A captured graph freezes one launch shape, so a replay would read the
capture's row counts and indices: a different function, and one that looks like
training. This pins the fixed-capacity path to the eager loss on two batches with
different routing, inside one graph.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import torch

from dormouse_train.config import ModelConfig
from dormouse_train.config_load import load_config
from dormouse_train.model.model import DormouseModel

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph capture needs CUDA"),
]

CONFIG = ModelConfig(
    layers=2,
    d_model=64,
    n_heads=4,
    n_kv_heads=2,
    head_dim=16,
    d_ffn=128,
    vocab=512,
    seq_len=16,
    attn_pattern=("kda", "gqa"),
    c_lat=32,
    kda_chunk=16,
    embed_rank=16,
    weight_qat="ternary_native",
    lowbit_mode="off",
    activation_store="bf16",
    loop_passes=1,
    moe_experts=2,
    moe_topk=1,
    moe_shared=1,
    moe_dispatch="capacity",
)


def _batch(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.randint(
        0, CONFIG.vocab, (2, CONFIG.seq_len), generator=torch.Generator().manual_seed(seed)
    )
    return x.cuda(), ((x + seed) % CONFIG.vocab).cuda()


STACKED = dataclasses.replace(CONFIG, moe_dispatch="stacked")


def test_stacked_dispatch_matches_capacity_eager_and_in_graph() -> None:
    """Stacked storage and batched GEMMs read the same function, under capture too."""
    torch.manual_seed(11)
    capacity = DormouseModel(CONFIG).cuda().to(torch.bfloat16)
    torch.manual_seed(11)
    stacked = DormouseModel(STACKED).cuda().to(torch.bfloat16)
    stacked.load_state_dict(capacity.state_dict(), strict=True)
    a, b = _batch(3), _batch(19)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16), torch.no_grad():
        cap_a = float(capacity.loss(*a))
        eager_a = float(stacked.loss(*a))
        eager_a2 = float(stacked.loss(*a))
    assert abs(cap_a - eager_a) < 5e-3, f"stacked {eager_a:.6f} vs capacity {cap_a:.6f}"
    assert eager_a == eager_a2

    xb = torch.zeros_like(a[0])
    yb = torch.zeros_like(a[1])
    xb.copy_(a[0])
    yb.copy_(a[1])
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with (
        torch.cuda.stream(stream),
        torch.autocast(device_type="cuda", dtype=torch.bfloat16),
        torch.no_grad(),
    ):
        for _ in range(3):
            stacked.loss(xb, yb)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with (
        torch.cuda.graph(graph),
        torch.autocast(device_type="cuda", dtype=torch.bfloat16),
        torch.no_grad(),
    ):
        loss = stacked.loss(xb, yb)

    def replay(batch: tuple[torch.Tensor, torch.Tensor]) -> float:
        xb.copy_(batch[0])
        yb.copy_(batch[1])
        graph.replay()
        return float(loss)

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16), torch.no_grad():
        eager_b = float(stacked.loss(*b))
    graph_a = replay(a)
    graph_b = replay(b)
    assert abs(graph_a - eager_a) < 1e-3
    assert abs(graph_b - eager_b) < 1e-3


def test_captured_capacity_dispatch_scores_the_replays_routing() -> None:
    """Two different batches, one graph: each replay matches its own eager loss."""
    torch.manual_seed(11)
    model = DormouseModel(CONFIG).cuda().eval()
    a, b = _batch(3), _batch(19)
    with torch.no_grad():
        eager_a = float(model.loss(*a))
        eager_b = float(model.loss(*b))
    #: The batches must actually route differently, or the replay check is empty.
    assert abs(eager_a - eager_b) > 1e-3

    xb = torch.zeros_like(a[0])
    yb = torch.zeros_like(a[1])
    xb.copy_(a[0])
    yb.copy_(a[1])
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.no_grad():
        for _ in range(3):
            model.loss(xb, yb)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), torch.no_grad():
        loss = model.loss(xb, yb)

    def replay(batch: tuple[torch.Tensor, torch.Tensor]) -> float:
        xb.copy_(batch[0])
        yb.copy_(batch[1])
        graph.replay()
        return float(loss)

    graph_a = replay(a)
    graph_b = replay(b)
    assert abs(graph_a - eager_a) < 1e-4, (
        f"replay A {graph_a:.7f} against eager {eager_a:.7f}: {abs(graph_a - eager_a):.2e}"
    )
    assert abs(graph_b - eager_b) < 1e-4, (
        f"replay B {graph_b:.7f} against eager {eager_b:.7f}: {abs(graph_b - eager_b):.2e}"
    )


def _load_train3b(tmp_path: Path) -> ModelConfig:
    """Load the archived train3b config with local dummy data files.

    The archive names the external /mnt corpus; this test only needs the model
    geometry, and a machine without that mount must still run the real shape.
    """
    source = Path(__file__).resolve().parents[1] / "configs" / "archive" / "train3b.toml"
    data = tmp_path / "data"
    data.mkdir()
    paths = {
        "train": data / "train.bin",
        "heldout": data / "heldout.bin",
        "tokenizer": data / "tokenizer.json",
    }
    for path in paths.values():
        path.write_bytes(b"")
    lines = source.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines):
        for key, path in paths.items():
            if line.startswith(f"{key} = "):
                lines[index] = f'{key} = "{path}"'
    target = tmp_path / "train3b.toml"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return load_config(target).model


def test_captured_capacity_dispatch_scores_the_replays_routing_at_the_real_shape(
    tmp_path: Path,
) -> None:
    """E=8, 24 layers, 8,192 tokens: the shipped window, not a miniature.

    The small config above proves the dispatch reads the replay's sort. This one
    proves the shipped shape fits the capture at all: eight experts' fixed slots are
    `mean + 6 sigma` rows each, and the replay's loss must match the eager loss for
    two batches with different routing.
    """
    from dormouse_train.model import quant

    config = _load_train3b(tmp_path)
    previous = quant._code_cache
    quant.set_code_cache(False)
    try:
        torch.manual_seed(11)
        model = DormouseModel(config).cuda().eval().to(torch.bfloat16)
        tokens = config.seq_len * 4
        generator = torch.Generator().manual_seed(23)
        a = torch.randint(0, config.vocab, (1, tokens), generator=generator)
        b = torch.randint(0, config.vocab, (1, tokens), generator=generator)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16), torch.no_grad():
            eager_a = float(model.loss(a.cuda(), ((a + 1) % config.vocab).cuda()))
            eager_b = float(model.loss(b.cuda(), ((b + 1) % config.vocab).cuda()))
        assert abs(eager_a - eager_b) > 1e-3

        xb = a.cuda()
        yb = ((a + 1) % config.vocab).cuda()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with (
            torch.cuda.stream(stream),
            torch.autocast(device_type="cuda", dtype=torch.bfloat16),
            torch.no_grad(),
        ):
            for _ in range(3):
                model.loss(xb, yb)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with (
            torch.cuda.graph(graph),
            torch.autocast(device_type="cuda", dtype=torch.bfloat16),
            torch.no_grad(),
        ):
            loss = model.loss(xb, yb)

        def replay(batch: torch.Tensor) -> float:
            xb.copy_(batch.cuda())
            yb.copy_(((batch + 1) % config.vocab).cuda())
            graph.replay()
            return float(loss)

        graph_a = replay(a)
        graph_b = replay(b)
        assert abs(graph_a - eager_a) < 1e-3, (
            f"replay A {graph_a:.6f} against eager {eager_a:.6f}: {abs(graph_a - eager_a):.2e}"
        )
        assert abs(graph_b - eager_b) < 1e-3, (
            f"replay B {graph_b:.6f} against eager {eager_b:.6f}: {abs(graph_b - eager_b):.2e}"
        )
    finally:
        quant.set_code_cache(previous)

"""Two captures in one process: the second must not drop memory the first reads.

A module that rebinds a buffer inside its captured forward leaves the exec reading
the *pre-capture* tensor. KDA does exactly that
(``_alpha_floor_seen = _alpha_floor_seen | hit``, kda.py), so after capture the
module points at the graph's own output and drops the tensor the kernel reads.
Its block returns to the allocator, and the ``empty_cache`` that follows capture
can unmap a fully free segment: replay then reads an unmapped address (measured
in a two-capture repro: compute-sanitizer flags an invalid read in the
``BitwiseOrFunctor<bool>`` kernel, 1.9 MB below the nearest live allocation, and
the buffer probe shows both KDA flag tensors freed by the second capture).
``GraphStep`` therefore pins one reference per buffer for the graph's lifetime.

The first test is the deterministic invariant: every buffer alive at capture entry
must still be alive after capture. The second replays a full soak in a child
process, because the fault itself kills the process and depends on allocator
layout.
"""

from __future__ import annotations

import dataclasses
import subprocess
import sys
import weakref
from pathlib import Path
from typing import Any

import pytest
import torch

from dormouse_train.config import ModelConfig
from dormouse_train.model.model import DormouseModel
from dormouse_train.optim import ADAMW_BETAS
from dormouse_train.train.graph import GraphStep

needs_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA graph capture needs CUDA"
)

BATCH = 2
LR = 1e-3

#: One KDA block (it rebinds the alpha flags inside the captured forward), one
#: GQA block, checkpointed: the smallest stack that showed the stale read.
CONFIG = dataclasses.replace(
    ModelConfig(
        layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ffn=256,
        vocab=512,
        seq_len=16,
    ),
    attn_pattern=("kda", "gqa"),
    c_lat=32,
    kda_chunk=16,
    loop_passes=1,
)


def _pair(seed: int) -> tuple[DormouseModel, torch.optim.Optimizer]:
    torch.manual_seed(seed)
    model = DormouseModel(CONFIG, grad_checkpoint=True).to(torch.device("cuda"))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=torch.tensor(LR, device="cuda"),
        betas=ADAMW_BETAS,
        weight_decay=0.1,
        capturable=True,
    )
    return model, optimizer


def _spy_capture_entry(monkeypatch: pytest.MonkeyPatch, model: DormouseModel) -> list[weakref.ref]:
    """Weakrefs to every buffer alive when each capture begins."""
    refs: list[weakref.ref] = []
    real = torch.cuda.graph

    class Spy:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._ctx = real(*args, **kwargs)

        def __enter__(self) -> None:
            refs.extend(weakref.ref(buffer) for buffer in model.buffers())
            return self._ctx.__enter__()

        def __exit__(self, *exc: object) -> None:
            return self._ctx.__exit__(*exc)

    monkeypatch.setattr(torch.cuda, "graph", Spy)
    return refs


@needs_cuda
@pytest.mark.gpu
def test_a_second_capture_keeps_every_buffer_the_graph_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Capture twice; no tensor alive at capture entry may be freed afterwards."""
    model, optimizer = _pair(7)
    refs = _spy_capture_entry(monkeypatch, model)
    graphs = [
        GraphStep(
            model,
            optimizer,
            batch=BATCH,
            seq_len=CONFIG.seq_len,
            clip=1.0,
            device=torch.device("cuda"),
        )
        for _ in range(2)
    ]
    for graph in graphs:
        graph.step(
            torch.randint(0, CONFIG.vocab, (BATCH, CONFIG.seq_len), device="cuda"),
            torch.randint(0, CONFIG.vocab, (BATCH, CONFIG.seq_len), device="cuda"),
            lr=LR,
        )
    torch.cuda.synchronize()
    assert refs, "the capture spy saw no buffers"
    gone = sum(1 for ref in refs if ref() is None)
    assert gone == 0, f"{gone} of {len(refs)} buffers read by a captured graph were freed"


@needs_cuda
@pytest.mark.gpu
def test_a_second_capture_does_not_unmap_the_first_graph() -> None:
    """g1, g2 captured in one process, then g1,g2,g1 replayed 20 times plus 200 steps."""
    child = Path(__file__).with_name("graph_lifetime_child.py")
    proc = subprocess.run(
        [sys.executable, str(child)],
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    tail = (proc.stdout[-2000:] + proc.stderr[-2000:]).strip()
    assert proc.returncode == 0, f"child died (exit {proc.returncode}):\n{tail}"
    assert "SURVIVED" in proc.stdout, tail


def test_the_capture_pins_the_buffers_live_at_capture_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CPU invariant for the pin: the real `_capture` runs, faking only CUDA plumbing.

    The stubbed body rebinds one buffer on every call, as KDA's alpha flags do in the
    captured forward. The buffer live after the warmups is the one the capture reads as
    an input; the capture body then drops it. It must still be alive (held by the
    `GraphStep`) once `_capture` returns, or a later `empty_cache` may unmap the segment
    the replay reads. No reference to a rebound buffer is kept here, only weakrefs, or
    this test would mask the bug it checks.
    """
    import contextlib

    from dormouse_train.model.quant import set_code_cache
    from dormouse_train.train.graph import WARMUP

    class _FakeStream:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def wait_stream(self, other: object) -> None:
            pass

    class _FakeCurrentStream:
        def wait_stream(self, other: object) -> None:
            pass

    class _FakeGraph:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *exc: object) -> bool:
            return False

    model = DormouseModel(
        ModelConfig(
            layers=1,
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            head_dim=8,
            d_ffn=64,
            vocab=256,
            seq_len=16,
            attn_pattern=("gqa",),
        )
    )
    model.register_buffer("_rebound_probe", torch.zeros(2))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    born: list[weakref.ref] = []

    def body() -> None:
        model._rebound_probe = torch.ones(2)  # type: ignore[attr-defined]
        born.append(weakref.ref(model._rebound_probe))  # type: ignore[attr-defined]

    step = object.__new__(GraphStep)
    step.model = model
    step.optimizer = optimizer
    step.param_clip = None
    step.body_only = False
    step.device = torch.device("cpu")
    step.graph = object()  # type: ignore[attr-defined]
    step._code_builds = 0
    step._nan_steps = torch.zeros((), dtype=torch.int64)
    step._bad = torch.zeros((), dtype=torch.int64)
    step._nan_reported = 0
    step._body = body  # type: ignore[method-assign]

    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: _FakeCurrentStream())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "graph", lambda graph: _FakeGraph())
    try:
        step._capture()
    finally:
        set_code_cache(False)
    assert len(born) == WARMUP + 1  # the warmups plus the one capture body
    entry = born[WARMUP - 1]  # live when capture began, dropped by the capture body
    assert entry() is not None, "a buffer the capture read was freed before the replay"

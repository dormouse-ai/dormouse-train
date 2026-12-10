"""Document packing: one document's tokens may not move the next one's answer.

`train.pack_docs = k` reads `k * seq_len` tokens per window and `_hidden` views them as
`k` documents, one per batch row. These tests pin the claims that makes the packing
safe, because a leak is invisible in the loss:

* changing document 0 leaves every later document's logits bit-identical;
* the packed window is the same function as the same documents run as a batch, which
  is what proves KDA's carry restarts and RoPE's position 0 is each document's start;
* the loss is the plain token mean over the same rows, measured against one
  `cross_entropy` over the packed logits;
* a window that is not a whole number of documents is refused, not silently tail-dropped.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from dormouse_core.errors import LoudError
from torch.nn import functional as F

from dormouse_train.config import ModelConfig
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.step import train_step

#: One KDA and one GQA layer: the carry reset and the block-diagonal mask are different
#: code paths, and a packing bug in either one is a leak.
MIXED = ModelConfig(
    layers=2,
    d_model=64,
    n_heads=4,
    n_kv_heads=2,
    head_dim=16,
    d_ffn=256,
    vocab=512,
    seq_len=32,
    kda_chunk=32,
    attn_pattern=("kda", "gqa"),
    weight_qat="none",
)

#: Three documents of 32 tokens: the packed window is 96 tokens wide.
DOCS = 3


def packed(seed: int = 0) -> tuple[DormouseModel, torch.Tensor]:
    """A mixed model and a `[1, DOCS * seq_len]` window drawn from one seed."""
    torch.manual_seed(seed)
    model = DormouseModel(MIXED)
    model.eval()
    x = torch.randint(0, MIXED.vocab, (1, DOCS * MIXED.seq_len))
    return model, x


def test_a_document_cannot_change_the_next_document() -> None:
    """The whole point: edit document 0, assert documents 1 and 2 do not move."""
    model, x = packed(0)
    before = model(x)
    moved = x.clone()
    moved[:, : MIXED.seq_len] = (moved[:, : MIXED.seq_len] + 1) % MIXED.vocab
    after = model(moved)
    width = MIXED.seq_len
    assert not torch.equal(before[:, :width], after[:, :width])
    #: Bitwise: the same kernels ran on the same shapes, so any movement at all is a leak.
    assert torch.equal(before[:, width:], after[:, width:])


def test_packed_is_the_same_function_as_the_documents_run_separately() -> None:
    """KDA starts at zero and RoPE at 0 per document, or these two differ."""
    model, x = packed(1)
    width = MIXED.seq_len
    together = model(x)
    separate = torch.cat(
        [model(x[:, index * width : (index + 1) * width]) for index in range(DOCS)], dim=1
    )
    torch.testing.assert_close(together, separate, rtol=0.0, atol=2e-6)


def test_the_loss_is_the_token_mean_over_the_packed_rows() -> None:
    """The objective reads the same rows the forward produced, boundaries included."""
    model, x = packed(2)
    y = torch.randint(0, MIXED.vocab, x.shape)
    with torch.no_grad():
        expect = F.cross_entropy(model(x).reshape(-1, MIXED.vocab), y.reshape(-1))
        got = model.loss(x, y)
    torch.testing.assert_close(got, expect, rtol=0.0, atol=1e-6)


def test_a_window_that_is_not_whole_documents_is_refused() -> None:
    model, _ = packed(3)
    ragged = torch.randint(0, MIXED.vocab, (1, MIXED.seq_len + MIXED.seq_len // 2))
    with pytest.raises(LoudError, match="whole number"):
        model(ragged)


def test_a_single_document_window_is_the_unpacked_path() -> None:
    """`docs <= 1` must not reshape: a 32-token window is one document, not zero."""
    model, x = packed(4)
    one = x[:, : MIXED.seq_len]
    assert model(one).shape == (1, MIXED.seq_len, MIXED.vocab)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the card")
@pytest.mark.gpu
def test_no_leak_through_the_fused_kda_kernel_on_cuda() -> None:
    """The bf16 CUDA path: FLA's carry and the fused conv are the layers that could leak."""
    from dormouse_train.model import kda_fla

    assert kda_fla.fla_requested(), "the CUDA gate must run the fused KDA backend"
    torch.manual_seed(0)
    model = DormouseModel(MIXED).cuda().eval()
    x = torch.randint(0, MIXED.vocab, (1, DOCS * MIXED.seq_len), device="cuda")
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        before = model(x)
        moved = x.clone()
        moved[:, : MIXED.seq_len] = (moved[:, : MIXED.seq_len] + 1) % MIXED.vocab
        after = model(moved)
    width = MIXED.seq_len
    assert not torch.equal(before[:, :width], after[:, :width])
    assert torch.equal(before[:, width:], after[:, width:])


def test_the_leak_test_can_fail() -> None:
    """Negative control: a 96-token window with seq_len=96 is one sequence and leaks.

    Without this, the leak assertion above would pass on a model whose documents are
    too weakly coupled to move, and would not prove the packing reset anything.
    """
    torch.manual_seed(0)
    model = DormouseModel(
        ModelConfig(
            layers=MIXED.layers,
            d_model=MIXED.d_model,
            n_heads=MIXED.n_heads,
            n_kv_heads=MIXED.n_kv_heads,
            head_dim=MIXED.head_dim,
            d_ffn=MIXED.d_ffn,
            vocab=MIXED.vocab,
            seq_len=DOCS * MIXED.seq_len,
            kda_chunk=MIXED.kda_chunk,
            attn_pattern=MIXED.attn_pattern,
        )
    )
    model.eval()
    x = torch.randint(0, MIXED.vocab, (1, DOCS * MIXED.seq_len))
    before = model(x)
    moved = x.clone()
    moved[:, : MIXED.seq_len] = (moved[:, : MIXED.seq_len] + 1) % MIXED.vocab
    after = model(moved)
    assert not torch.equal(before[:, MIXED.seq_len :], after[:, MIXED.seq_len :])


def test_a_packed_step_trains_every_packed_token() -> None:
    """One optimizer step on a `[1, k*seq]` window counts k*seq tokens, not seq."""
    torch.manual_seed(5)
    model = DormouseModel(MIXED)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    before = [parameter.detach().clone() for parameter in model.parameters()]
    x = torch.randint(0, MIXED.vocab, (1, DOCS * MIXED.seq_len))
    y = torch.randint(0, MIXED.vocab, x.shape)
    result = train_step(model, optimizer, x, y, clip=1.0)
    assert result.tokens == DOCS * MIXED.seq_len
    assert result.loss == result.loss and result.grad_norm == result.grad_norm
    assert any(
        not torch.equal(parameter, start)
        for parameter, start in zip(model.parameters(), before, strict=True)
    )


def test_the_trainer_reads_a_packed_window(tmp_path: Path) -> None:
    """The data path: a step reads `docs * seq_len` tokens per row and journals them."""
    import json

    import numpy as np

    from dormouse_train.config import Config, DataConfig, TrainConfig
    from dormouse_train.train.trainer import Trainer

    data = tmp_path / "data"
    data.mkdir()
    (np.arange(4096, dtype=np.uint16) % MIXED.vocab).tofile(data / "train.bin")
    (np.arange(1024, dtype=np.uint16) % MIXED.vocab).tofile(data / "heldout.bin")
    config = Config(
        model=MIXED,
        data=DataConfig(
            train=data / "train.bin",
            heldout=data / "heldout.bin",
            tokenizer=data / "tokenizer.json",
            dtype="uint16",
        ),
        train=TrainConfig(
            tokens=64 * MIXED.seq_len,
            batch=1,
            lr=1e-3,
            warmup=0.0,
            schedule="wsd",
            seed=7,
            out=tmp_path / "run",
            eval_batches=1,
            eval_every=1,
            ckpt_every=1,
            grad_clip=1.0,
            bytes_per_token=4.0,
            grad_checkpoint=False,
            cuda_graph=False,
            pack_docs=DOCS,
        ),
    )
    Trainer(config, steps=2, device="cpu").run()
    events = [
        json.loads(line) for line in (config.train.out / "run.jsonl").read_text().splitlines()
    ]
    steps = [event for event in events if event["kind"] == "step"]
    assert [event["tokens"] for event in steps] == [DOCS * MIXED.seq_len] * 2
    evals = [event for event in events if event["kind"] == "eval"]
    assert 0.0 < float(evals[-1]["bpb"]) < 16.0

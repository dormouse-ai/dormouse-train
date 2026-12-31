"""SFT sampling: assistant spans, think blocks, determinism, and the masked loss.

The mask is checked against a second implementation (a plain state machine over the
ids) rather than a golden array, so a change to the span rule has to be argued there.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from dormouse_core.errors import LoudError
from tokenizers import Tokenizer
from torch.nn import functional as F

from dormouse_train.config import ModelConfig
from dormouse_train.data.sft import (
    ASSISTANT as ASSISTANT_MARKER,
)
from dormouse_train.data.sft import (
    END as END_MARKER,
)
from dormouse_train.data.sft import (
    SFTBin,
    assistant_mask,
    render_chat,
)
from dormouse_train.model.model import DormouseModel

#: The ids the shipped tokenizer assigns: end 4, system 5, user 6, assistant 7,
#: think 8, /think 9.
END, SYSTEM, USER, ASSISTANT, THINK, UNTHINK = 4, 5, 6, 7, 8, 9

#: Two turns, one with a reasoning block, then a second document with one answer.
STREAM = [
    USER,
    30,
    31,
    ASSISTANT,
    40,
    41,
    END,
    SYSTEM,
    50,
    USER,
    51,
    ASSISTANT,
    THINK,
    60,
    UNTHINK,
    61,
    END,
    USER,
    70,
    ASSISTANT,
    80,
    END,
]

SMALL = ModelConfig(
    layers=2,
    d_model=32,
    n_heads=4,
    n_kv_heads=2,
    head_dim=8,
    d_ffn=64,
    vocab=256,
    seq_len=8,
)

#: The real 32k tokenizer: the one the corpus was built with, three added tokens only.
TOKENIZER = Path(__file__).resolve().parents[1] / "tokenizer32k.json"


def find_seq(ids: list[int], pattern: list[int], start: int = 0) -> int:
    """Return the first index of `pattern` in `ids`, raising when it is absent."""
    for index in range(start, len(ids) - len(pattern) + 1):
        if ids[index : index + len(pattern)] == pattern:
            return index
    raise AssertionError(f"{pattern} not found in the token stream from {start}")


def naive_literal_mask(ids: list[int], assistant_ids: list[int], end_ids: list[int]) -> list[bool]:
    """The span rule as a token state machine over the marker interiors."""
    # A single-token marker has no interior to match, so the state machine below cannot
    # describe it; the shipped tokenizer spells every marker as a multi-token sequence.
    assert len(assistant_ids) >= 3 and len(end_ids) >= 3, (
        "naive_literal_mask only models multi-token markers"
    )
    start = assistant_ids[1:]
    stop = end_ids[:-1]
    mask = [False] * len(ids)
    index = 0
    while index < len(ids):
        if index > 0 and ids[index : index + len(start)] == start:
            body = index + len(start)
            close = body
            while close + len(stop) < len(ids):
                if ids[close : close + len(stop)] == stop:
                    for at in range(body, close + len(stop) + 1):
                        mask[at] = True
                    index = close + len(stop) + 1
                    break
                close += 1
            else:
                index += len(start)
            continue
        index += 1
    return mask


def write_stream(tmp_path: Path, ids: list[int], name: str = "train.bin") -> Path:
    """Write `ids` as a `uint16` stream, the SFT bin's on-disk format."""
    path = tmp_path / name
    np.asarray(ids, dtype=np.uint16).tofile(path)
    return path


def naive_mask(ids: list[int]) -> list[bool]:
    """The span rule as a state machine: inside assistant until `<|end|>`."""
    inside = False
    mask: list[bool] = []
    for token in ids:
        if token == ASSISTANT:
            inside = True
            mask.append(False)
            continue
        mask.append(inside)
        if token == END:
            inside = False
    return mask


def test_assistant_mask_matches_the_state_machine() -> None:
    got = assistant_mask(
        np.asarray(STREAM, dtype=np.uint16), assistant_ids=[ASSISTANT], end_ids=[END]
    )
    assert got.tolist() == naive_mask(STREAM)


def test_the_think_block_is_supervised_as_answer_content() -> None:
    mask = assistant_mask(
        np.asarray(STREAM, dtype=np.uint16), assistant_ids=[ASSISTANT], end_ids=[END]
    )
    assert mask[STREAM.index(THINK)]
    assert mask[STREAM.index(UNTHINK)]
    assert mask[STREAM.index(61)]


def test_prompt_and_role_markers_are_not_supervised() -> None:
    mask = assistant_mask(
        np.asarray(STREAM, dtype=np.uint16), assistant_ids=[ASSISTANT], end_ids=[END]
    )
    for index, token in enumerate(STREAM):
        if token in (SYSTEM, USER, ASSISTANT):
            assert not mask[index], (index, token)


def test_an_assistant_turn_without_a_stop_is_left_unsupervised() -> None:
    ids = np.asarray([USER, 1, ASSISTANT, 2, 3], dtype=np.uint16)
    assert not assistant_mask(ids, assistant_ids=[ASSISTANT], end_ids=[END]).any()


def test_nested_turns_sharing_a_stop_do_not_leak_into_the_next_turn() -> None:
    """Two spans can end on the same token; the decrement must not be lost once."""
    ids = np.asarray([USER, 1, ASSISTANT, 10, ASSISTANT, 20, END, USER, 30, END], dtype=np.uint16)
    mask = assistant_mask(ids, assistant_ids=[ASSISTANT], end_ids=[END])
    assert mask.tolist() == [False, False, False, True, True, True, True, False, False, False]


def test_a_stream_with_no_assistant_turn_is_refused(tmp_path) -> None:
    path = write_stream(tmp_path, [USER, 1, 2, END] * 4)
    with pytest.raises(ValueError, match=r"no .* turn"):
        SFTBin(path, assistant_ids=[ASSISTANT], end_ids=[END])


def test_batch_masked_shape_shift_and_supervision(tmp_path) -> None:
    path = write_stream(tmp_path, STREAM * 20)
    stream = SFTBin(path, assistant_ids=[ASSISTANT], end_ids=[END])
    x, y, mask = stream.batch_masked(step=2, batch_size=4, seq_len=8, seed=7)
    assert x.shape == y.shape == mask.shape == (4, 8)
    assert x.dtype == y.dtype == mask.dtype == torch.int64
    assert torch.equal(x[:, 1:], y[:, :-1])
    assert set(mask.unique().tolist()) <= {0, 1}
    # Every row must carry at least one supervised target, or the mean is undefined.
    assert (mask.sum(dim=1) > 0).all()


def test_batch_masked_is_deterministic_by_seed_and_step(tmp_path) -> None:
    stream = SFTBin(write_stream(tmp_path, STREAM * 20), assistant_ids=[ASSISTANT], end_ids=[END])
    first = stream.batch_masked(step=3, batch_size=4, seq_len=8, seed=7)
    second = stream.batch_masked(step=3, batch_size=4, seq_len=8, seed=7)
    for left, right in zip(first, second, strict=True):
        assert torch.equal(left, right)
    other = stream.batch_masked(step=4, batch_size=4, seq_len=8, seed=7)
    assert not torch.equal(first[0], other[0])


def test_batch_masked_refuses_a_window_with_no_assistant_turn(tmp_path) -> None:
    # One short assistant turn at the start, then a long unsupervised tail.
    path = write_stream(tmp_path, [ASSISTANT, 80, END] + [USER, 1, 2, END] * 1000)
    stream = SFTBin(path, assistant_ids=[ASSISTANT], end_ids=[END])
    with pytest.raises(ValueError, match=r"no .* turn after 16 redraws"):
        stream.batch_masked(step=0, batch_size=8, seq_len=16, seed=1)


def test_batch_masked_validates_arguments(tmp_path) -> None:
    stream = SFTBin(write_stream(tmp_path, STREAM * 20), assistant_ids=[ASSISTANT], end_ids=[END])
    with pytest.raises(ValueError, match="step must be >= 0"):
        stream.batch_masked(step=-1, batch_size=1, seq_len=8, seed=7)
    with pytest.raises(ValueError, match="batch_size must be > 0"):
        stream.batch_masked(step=0, batch_size=0, seq_len=8, seed=7)
    with pytest.raises(ValueError, match="seq_len must be > 0"):
        stream.batch_masked(step=0, batch_size=1, seq_len=0, seed=7)
    with pytest.raises(ValueError, match="a window needs"):
        SFTBin(
            write_stream(tmp_path, STREAM), assistant_ids=[ASSISTANT], end_ids=[END]
        ).batch_masked(step=0, batch_size=1, seq_len=len(STREAM), seed=7)


def test_masked_loss_matches_the_manual_mean() -> None:
    torch.manual_seed(0)
    model = DormouseModel(SMALL)
    x = torch.randint(0, SMALL.vocab, (2, 8))
    y = torch.randint(0, SMALL.vocab, (2, 8))
    mask = torch.randint(0, 2, (2, 8))
    mask[0, 0] = 1
    per_token = F.cross_entropy(model(x).reshape(-1, SMALL.vocab), y.reshape(-1), reduction="none")
    want = (per_token * mask.reshape(-1)).sum() / mask.sum()
    assert torch.allclose(model.loss(x, y, mask=mask), want, atol=1e-5)


def test_masked_loss_is_the_same_across_chunks() -> None:
    torch.manual_seed(1)
    model = DormouseModel(SMALL)
    x = torch.randint(0, SMALL.vocab, (2, 8))
    y = torch.randint(0, SMALL.vocab, (2, 8))
    mask = torch.randint(0, 2, (2, 8))
    mask[0, 0] = 1
    assert torch.allclose(model.loss(x, y, mask=mask), model.loss(x, y, mask=mask, chunk=3))


def test_an_empty_mask_is_refused_not_divided_by_zero() -> None:
    torch.manual_seed(2)
    model = DormouseModel(SMALL)
    x = torch.randint(0, SMALL.vocab, (2, 8))
    y = torch.randint(0, SMALL.vocab, (2, 8))
    with pytest.raises(LoudError, match="assistant mask selects no targets"):
        model.loss(x, y, mask=torch.zeros(2, 8, dtype=torch.int64))


# --------------------------------------------------- deterministic held-out pass
#: Three tokens repeated: every 9-token window holds two supervised targets.
TILING = [ASSISTANT, 80, END] * 200


def test_eval_batch_is_deterministic_and_seed_free(tmp_path) -> None:
    stream = SFTBin(write_stream(tmp_path, STREAM * 20), assistant_ids=[ASSISTANT], end_ids=[END])
    first = stream.eval_batch(index=0, batch_size=4, seq_len=8)
    second = stream.eval_batch(index=0, batch_size=4, seq_len=8)
    for left, right in zip(first, second, strict=True):
        assert torch.equal(left, right)


def test_eval_batch_tiles_the_stream_without_overlap(tmp_path) -> None:
    stream = SFTBin(write_stream(tmp_path, TILING), assistant_ids=[ASSISTANT], end_ids=[END])
    batches, batch, seq_len = 4, 3, 8
    need = seq_len + 1

    rows = []
    for index in range(batches):
        x, y, mask = stream.eval_batch(index, batch, seq_len)
        assert (mask.sum(dim=1) > 0).all()
        rows.append(torch.cat([x, y[:, -1:]], dim=1))
    covered = torch.cat(rows).reshape(-1)

    assert covered.numel() == batches * batch * need <= len(stream)
    assert torch.equal(covered, torch.tensor(TILING[: covered.numel()]))


# --------------------------------------------------- literal markers, real tokenizer
@pytest.fixture(scope="module")
def tokenizer() -> Tokenizer:
    """The training tree's tokenizer: the base BPE plus three added sentinels.

    The application checkout gained five added tokens at ids above the embedding of every
    checkpoint, so the test must read the copy the models can actually index.
    """
    if not TOKENIZER.exists():
        pytest.skip(f"the real tokenizer is not checked out at {TOKENIZER}")
    return Tokenizer.from_file(str(TOKENIZER))


CONVERSATION = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "hello"},
    {"role": "assistant", "content": "Hi there"},
]


def test_rendered_conversation_mask_starts_after_marker_and_ends_at_stop(
    tokenizer: Tokenizer,
) -> None:
    ids = np.asarray(tokenizer.encode(render_chat(CONVERSATION)).ids, dtype=np.uint16)
    mask = assistant_mask(
        ids,
        assistant_ids=tokenizer.encode(ASSISTANT_MARKER).ids,
        end_ids=tokenizer.encode(END_MARKER).ids,
    )
    prompt = render_chat([*CONVERSATION[:-1], {"role": "assistant", "content": ""}])
    first = len(tokenizer.encode(prompt).ids)
    assert ids[:first].tolist() == tokenizer.encode(prompt).ids
    assert not mask[:first].any()
    assert mask[first]
    assert mask[-1]
    assert mask[first:].all()


def test_multi_turn_rendered_conversation_supervises_only_assistant_turns(
    tokenizer: Tokenizer,
) -> None:
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "Hi there"},
        {"role": "user", "content": "say more"},
        {"role": "assistant", "content": "A little more."},
    ]
    ids = np.asarray(tokenizer.encode(render_chat(messages)).ids, dtype=np.uint16)
    mask = assistant_mask(
        ids,
        assistant_ids=tokenizer.encode(ASSISTANT_MARKER).ids,
        end_ids=tokenizer.encode(END_MARKER).ids,
    )
    expected = naive_literal_mask(
        ids.tolist(),
        tokenizer.encode(ASSISTANT_MARKER).ids,
        tokenizer.encode(END_MARKER).ids,
    )
    assert mask.tolist() == expected
    runs = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    assert (runs == 1).sum() == 2  # exactly the two assistant turns


def test_a_window_with_a_marker_cut_in_half_marks_nothing(tokenizer: Tokenizer) -> None:
    ids = tokenizer.encode(render_chat(CONVERSATION)).ids
    assistant_ids = tokenizer.encode(ASSISTANT_MARKER).ids
    end_ids = tokenizer.encode(END_MARKER).ids
    # The opening `<` is fused into `><`; slicing at `|assistant|>` cuts it off.
    marker = find_seq(ids, assistant_ids[1:])
    left = np.asarray(ids[marker:], dtype=np.uint16)
    assert not assistant_mask(left, assistant_ids=assistant_ids, end_ids=end_ids).any()
    # Cutting the closing `>` off the stop marker leaves the turn unterminated.
    stop = find_seq(ids, end_ids[:-1], marker)
    right = np.asarray(ids[: stop + len(end_ids) - 1], dtype=np.uint16)
    assert not assistant_mask(right, assistant_ids=assistant_ids, end_ids=end_ids).any()


def test_chat_probes_sends_the_training_prefix() -> None:
    path = Path(__file__).resolve().parents[1] / "tools" / "chat_probes.py"
    spec = importlib.util.spec_from_file_location("chat_probes", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    for _, user in module.PROBES:
        assert module.prompt_for(user) == f"<|user|>{user}<|end|><|assistant|>"


def test_chat_encoder_splits_a_newline_after_the_marker(tokenizer: Tokenizer) -> None:
    """The sixth denominator: `>\\n` is one BPE token, so the turn was invisible."""
    from tools.sft_encode import encode_chat

    text = "<|user|>hello<|end|><|assistant|>\nThe answer.<|end|>"
    ids = encode_chat(tokenizer, text)
    assistant_ids = tokenizer.encode(ASSISTANT_MARKER, add_special_tokens=False).ids
    end_ids = tokenizer.encode(END_MARKER, add_special_tokens=False).ids
    assert find_seq(ids, assistant_ids) >= 0
    mask = assistant_mask(
        np.asarray(ids, dtype=np.uint16), assistant_ids=assistant_ids, end_ids=end_ids
    )
    assert mask.any()
    assert int(mask.sum()) > 0


def test_sft_loader_refuses_a_manifest_that_cannot_be_true(
    tmp_path: Path, tokenizer: Tokenizer
) -> None:
    from tools.sft_encode import encode_chat

    text = render_chat(
        [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
        ]
    )
    ids = encode_chat(tokenizer, text)
    path = write_stream(tmp_path, ids)
    path.with_suffix(".bin.json").write_text(
        json.dumps(
            {
                "tokens": len(ids),
                "supervised_tokens": len(ids) + 1,
                "supervised_fraction": 1.0,
            }
        )
    )
    with pytest.raises(ValueError, match="supervised_tokens"):
        SFTBin.from_tokenizer(path, TOKENIZER)

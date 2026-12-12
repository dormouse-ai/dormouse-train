"""M2 data anchors: numpy oracle, nanoGPT layout checklist, heldout denominator.

Oracle semantics come from committed f9c22f5, not from this implementation:
windows are `default_rng([seed, step])` draws, the bin is headerless
native-order uint16, and bytes/token divides supervised bytes by supervised
targets (BEST-DATA §5.6; TOKENIZER-64K-DECISION heldout counting, #1490).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from dormouse_core.errors import LoudError
from tokenizers import Tokenizer as HFTokenizer

from dormouse_train.data.bin import TokenBin
from dormouse_train.data.sft import SFTBin, assistant_mask, render_chat, token_bytes
from dormouse_train.data.tokenizer import Tokenizer
from tools.sft_encode import encode_chat

torch.set_num_threads(2)

TOKENIZER = Path(__file__).resolve().parents[1] / "tokenizer32k.json"
USER, ASSISTANT_ID, END_ID = 6, 7, 4
STREAM = [USER, 30, 31, ASSISTANT_ID, 40, 41, END_ID, USER, 50, ASSISTANT_ID, 60, END_ID]


def write_ids(tmp_path: Path, ids: list[int], name: str = "tokens.bin") -> Path:
    path = tmp_path / name
    np.asarray(ids, dtype=np.uint16).tofile(path)
    return path


def naive_mask(ids: list[int]) -> list[bool]:
    inside, out = False, []
    for token in ids:
        if token == ASSISTANT_ID:
            inside = True
            out.append(False)
            continue
        out.append(inside)
        if token == END_ID:
            inside = False
    return out


# --------------------------------------------------------------- bin vs numpy oracle
def test_batch_matches_independent_numpy_oracle(tmp_path: Path) -> None:
    ids = np.arange(1000, dtype=np.uint16)
    path = tmp_path / "tokens.bin"
    ids.tofile(path)
    x, y = TokenBin(path).batch(step=3, batch_size=4, seq_len=8, seed=7)
    rng = np.random.default_rng([7, 3])
    starts = rng.integers(0, len(ids) - 8, size=4)
    want = np.stack([ids[s : s + 9] for s in starts]).astype(np.int64)
    assert torch.equal(x, torch.from_numpy(want[:, :-1]))
    assert torch.equal(y, torch.from_numpy(want[:, 1:]))
    assert x.dtype == y.dtype == torch.int64  # API dtype; on-disk storage stays uint16


def test_bin_layout_is_headerless_native_uint16(tmp_path: Path) -> None:
    """nanoGPT prepare.py checklist: dtype uint16, flat order, `<split>.bin`, no header."""
    ids = [0, 1, 255, 256, 65535, 42]
    path = write_ids(tmp_path, ids, name="train.bin")
    raw = path.read_bytes()
    assert len(raw) == 2 * len(ids)
    assert np.frombuffer(raw, dtype=np.uint16).tolist() == ids
    assert np.frombuffer(raw, dtype="<u2").tolist() == ids  # native little-endian here
    assert TokenBin(path).dtype == np.dtype("uint16")
    assert TokenBin(path).tokens.tolist() == ids


def test_window_starts_hook_matches_batch_and_prefetch_is_identity(tmp_path: Path) -> None:
    path = write_ids(tmp_path, list(range(200)))
    tokens = TokenBin(path)
    tokens.prefetch(step=1, batch_size=2, seq_len=8, seed=5)
    want_starts = np.random.default_rng([5, 1]).integers(0, 200 - 8, size=2)
    assert np.array_equal(tokens.window_starts(1, 2, 8, 5), want_starts)
    x, _ = tokens.batch(step=1, batch_size=2, seq_len=8, seed=5)
    assert x[:, 0].tolist() == want_starts.tolist()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (dict(step=-1, batch_size=1, seq_len=8, seed=7), "step must be >= 0"),
        (dict(step=0, batch_size=0, seq_len=8, seed=7), "batch_size must be > 0"),
        (dict(step=0, batch_size=1, seq_len=0, seed=7), "seq_len must be > 0"),
    ],
)
def test_batch_edges_refuse_loudly(tmp_path: Path, kwargs: dict, match: str) -> None:
    tokens = TokenBin(write_ids(tmp_path, list(range(100))))
    with pytest.raises(LoudError, match=match):
        tokens.batch(**kwargs)
    with pytest.raises(ValueError, match=match):  # pre-v3 callers catch it as ValueError
        tokens.batch(**kwargs)


def test_short_file_and_past_end_eval_refuse(tmp_path: Path) -> None:
    short = TokenBin(write_ids(tmp_path, list(range(8)), name="short.bin"))
    with pytest.raises(LoudError, match="a window needs 9"):
        short.batch(step=0, batch_size=1, seq_len=8, seed=7)
    tokens = TokenBin(write_ids(tmp_path, list(range(20)), name="long.bin"))
    with pytest.raises(LoudError, match="cannot run past the stream"):
        tokens.eval_batch(index=3, batch_size=2, seq_len=8)
    with pytest.raises(LoudError, match="no token file"):
        TokenBin(tmp_path / "absent.bin")


# --------------------------------------------------------------- SFT mask side (oracle)
def test_assistant_mask_matches_naive_state_machine() -> None:
    ids = np.asarray(STREAM * 3, dtype=np.uint16)
    got = assistant_mask(ids, assistant_ids=[ASSISTANT_ID], end_ids=[END_ID])
    assert got.tolist() == naive_mask(STREAM * 3)


def test_batch_masked_every_row_supervised_and_deterministic(tmp_path: Path) -> None:
    stream = SFTBin(
        write_ids(tmp_path, STREAM * 20), assistant_ids=[ASSISTANT_ID], end_ids=[END_ID]
    )
    first = stream.batch_masked(step=2, batch_size=4, seq_len=8, seed=7)
    assert (first[2].sum(dim=1) > 0).all()
    for left, right in zip(first, stream.batch_masked(2, 4, 8, 7), strict=True):
        assert torch.equal(left, right)


def test_no_turn_after_redraws_refuses(tmp_path: Path) -> None:
    path = write_ids(tmp_path, [ASSISTANT_ID, 80, END_ID] + [USER, 1, 2, END_ID] * 1000)
    stream = SFTBin(path, assistant_ids=[ASSISTANT_ID], end_ids=[END_ID])
    with pytest.raises(LoudError, match=r"no .* turn after 16 redraws"):
        stream.batch_masked(step=0, batch_size=8, seq_len=16, seed=1)


# --------------------------------------------------------------- denominator semantics
def test_token_bytes_equals_utf8_len_including_split_characters() -> None:
    hf = HFTokenizer.from_file(str(TOKENIZER))
    for text in ["hello world", "日本語のテキスト", "café — naïve", "<|assistant|>答え<|end|>"]:
        ids = hf.encode(text, add_special_tokens=False).ids
        assert token_bytes(hf, ids) == len(text.encode()), text


def test_eval_bytes_per_token_denominator_is_supervised_only(tmp_path: Path) -> None:
    hf = HFTokenizer.from_file(str(TOKENIZER))
    text = render_chat(
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "hello " * 40},
            {"role": "assistant", "content": "日本語の答えです。"},
        ]
    )
    ids = np.asarray(encode_chat(hf, text), dtype=np.uint16)
    path = tmp_path / "heldout.bin"
    ids.tofile(path)
    stream = SFTBin.from_tokenizer(path, TOKENIZER)
    seq_len = len(ids) - 1
    _, targets, mask = stream.eval_batch(0, 1, seq_len)
    supervised = targets[mask.bool()].numpy()
    want = token_bytes(hf, supervised.tolist()) / int(mask.sum())  # independent recompute
    assert stream.eval_bytes_per_token(batches=1, batch=1, seq_len=seq_len) == pytest.approx(want)
    stream_wide = len(text.encode()) / len(ids)  # #1490 lesson: wrong denominator
    assert stream.eval_bytes_per_token(batches=1, batch=1, seq_len=seq_len) != pytest.approx(
        stream_wide, rel=0.1
    )


def test_wt_tokenizer_restores_id_to_token_and_token_bytes_uses_it() -> None:
    wrapper = Tokenizer.from_json(TOKENIZER)
    hf = HFTokenizer.from_file(str(TOKENIZER))
    assert wrapper.id_to_token(0) == hf.id_to_token(0)  # direct API, no AttributeError
    text = "日本語のテキスト"
    ids = wrapper.encode(text)
    assert token_bytes(wrapper, ids) == len(text.encode())
    with pytest.raises(LoudError, match="id_to_token"):
        token_bytes(object(), [1])  # type: ignore[arg-type]


def test_prefetch_on_short_file_refuses_loudly(tmp_path: Path) -> None:
    short = TokenBin(write_ids(tmp_path, list(range(8)), name="short.bin"))
    with pytest.raises(LoudError, match="a window needs 9"):
        short.prefetch(step=0, batch_size=1, seq_len=8, seed=7)


def test_empty_supervised_denominator_is_loud() -> None:
    class EmptyMask(SFTBin):
        def __init__(self) -> None:
            self._bin = type("B", (), {"path": Path("empty.bin")})()
            self._tokenizer = object()

        def eval_batch(self, index: int, batch_size: int, seq_len: int):
            zeros = torch.zeros(1, 2, dtype=torch.long)
            return zeros, zeros, zeros

    with pytest.raises(LoudError, match="supervised mask selected 0"):
        EmptyMask().eval_bytes_per_token(batches=1, batch=1, seq_len=2)

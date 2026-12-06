"""The sampler: the three anti-repetition controls and the stop rule."""

from __future__ import annotations

import torch

from dormouse_train.model.generate import generate


class _Prefers:
    """A model whose every position prefers `best`, then `second`."""

    config = type("C", (), {"seq_len": 8})()

    def __init__(self, best: int = 5, second: int = 6) -> None:
        self.best = best
        self.second = second

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.full((1, x.shape[1], 8), -100.0)
        logits[:, :, self.best] = 10.0
        logits[:, :, self.second] = 9.0
        return logits


class _Tok:
    def encode(self, text: str) -> object:
        return type("E", (), {"ids": [1]})()

    def decode(self, ids: list[int]) -> str:
        return ",".join(str(i) for i in ids)


def test_plain_greedy_repeats_the_same_token() -> None:
    """The behaviour the penalties exist to fix: nothing stops greedy decoding from looping."""
    plain = generate(_Prefers(), _Tok(), "x", tokens=3, device="cpu")
    assert plain == "5,5,5"


def test_the_repetition_penalty_pushes_a_repeated_token_down() -> None:
    """Dividing the logit of a token already produced must change which token wins."""
    text = generate(_Prefers(), _Tok(), "x", tokens=3, device="cpu", repetition_penalty=2.0)
    assert text.split(",")[0] == "5"
    assert text.split(",")[1] == "6", text


def test_the_ngram_block_forbids_the_token_that_would_repeat() -> None:
    """With `no_repeat_ngram=1` no token may appear twice."""
    text = generate(_Prefers(), _Tok(), "x", tokens=3, device="cpu", no_repeat_ngram=1)
    assert len(set(text.split(","))) == len(text.split(",")), text


def test_a_stop_sequence_ends_generation_and_is_not_returned() -> None:
    """A model trained on literal markers stops by producing the marker, not by running out."""

    class Alternates:
        config = type("C", (), {"seq_len": 8})()

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            return _Prefers(5, 7)(x)

    text = generate(Alternates(), _Tok(), "x", tokens=9, device="cpu", stop_sequence=(5, 5))
    assert text == "", text

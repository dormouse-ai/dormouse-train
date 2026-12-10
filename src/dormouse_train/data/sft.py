"""SFT sampling: the flat token stream plus an assistant-only loss mask.

The SFT bin is built by `build_sft_mix.py`; every document is `format_turn` output, so
each turn opens with `<|system|>`, `<|user|>` or `<|assistant|>` and closes with
`<|end|>`. The tokenizer that produced the corpus has only the three byte sentinels as
added tokens, so the role and stop spellings are ordinary text, not reserved ids. The
mask therefore finds their *token sequences*: `render_chat` encodes `ASSISTANT` and
`END`, the stream is scanned for the sequence, and a position is supervised when it lies
between the end of an assistant marker and the end of the following stop marker.

BPE can merge a marker's outer `<` or `>` with a neighbouring token (`<|end|><|user|>`
often becomes `><|user|>`), so the scan matches the marker's interior: the sequence
after the opening `<` for `ASSISTANT`, and the sequence before the closing `>` for
`END`. A match whose opening or closing token falls outside the array is not a marker;
that is the window-boundary rule.

THE MASK IS BUILT PER WINDOW. A window that starts in the middle of a turn has no
assistant marker in its own context, so it is not supervised: training it would ask the
model to write assistant text without the prompt. A window with no complete turn is
redrawn, never trained on a zero denominator. After `REDRAWS` attempts the loader raises
instead of quietly reading no assistant turn.

The span rule is checked against a second implementation in `tests/test_sft.py`, so a
change to it has to be argued there.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch

from .bin import TokenBin
from .manifest import check_sft_manifest
from .tokenizer import Tokenizer

__all__ = ["SFTBin", "assistant_mask", "render_chat", "token_bytes"]

#: The role and stop spellings the SFT stream was rendered with.
ASSISTANT = "<|assistant|>"
END = "<|end|>"
ROLES = ("system", "user", "assistant")

#: Redraws for a window that missed every assistant turn; 16 is far past chance.
REDRAWS = 16

#: Token starts scanned per vectorised chunk; keeps a full-file scan near 4 MB of bools.
_CHUNK = 1 << 22


def _byte_alphabet() -> dict[str, int]:
    """The GPT-2 byte-to-unicode alphabet inverted: a character back to its byte.

    A byte-level BPE stores each token as characters from this alphabet, so a token's
    byte length is the length of its character string mapped back. Decoding a token on
    its own is not the same thing: a token that holds part of a multi-byte character
    decodes to a replacement character, which encodes to three bytes. Measured on
    `日本語のテキスト`: 54 bytes per token against 24 real bytes, so BPB was deflated
    by 2.25x on any held-out document with a split character.
    """
    direct = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    chars = [chr(code) for code in direct]
    extra = 0
    for byte in range(256):
        if byte not in direct:
            direct.append(byte)
            chars.append(chr(256 + extra))
            extra += 1
    return {char: byte for byte, char in zip(direct, chars, strict=True)}


_BYTE_OF_CHAR = _byte_alphabet()


def token_bytes(tokenizer: Tokenizer, ids: Sequence[int]) -> int:
    """The exact byte length of `ids`, read from the token strings, not by decoding.

    `sum(token_bytes(tk, ids)) == len(text.encode())` for every document; a test pins
    that identity because a wrong denominator silently rewrites every BPB we report.
    """
    lookup = tokenizer.id_to_token
    total = 0
    for token in ids:
        piece = lookup(int(token))
        if piece is None:
            raise ValueError(f"token {token} is not in the vocabulary")
        # Every character is one raw byte; a character outside the alphabet means this
        # vocabulary does not store bytes, and silently skipping it would undercount.
        unknown = next((char for char in piece if char not in _BYTE_OF_CHAR), None)
        if unknown is not None:
            raise ValueError(
                f"token {piece!r} contains {unknown!r}, which is not in the byte-level "
                "alphabet; this tokenizer does not store its tokens as raw bytes"
            )
        total += len(piece)
    return total


def render_chat(messages: Sequence[Mapping[str, object]]) -> str:
    """Render a conversation in exactly the format the SFT stream was tokenised from.

    A completed turn is `<|role|>text<|end|>`. A final assistant message with empty
    content is the open prompt: only `<|assistant|>`, which is the byte prefix the model
    continues from, and is what `tools/chat_probes.py` sends. This is the one place the
    training format is spelled.
    """
    items = list(messages)
    parts: list[str] = []
    for index, message in enumerate(items):
        role = str(message.get("role", ""))
        if role not in ROLES:
            raise ValueError(f"no role {role!r} in the chat format")
        content = message.get("content", "")
        text = "" if content is None else str(content)
        open_turn = role == "assistant" and index == len(items) - 1 and not text
        parts.append(f"<|{role}|>{text}{'' if open_turn else END}")
    return "".join(parts)


def _find(ids: np.ndarray, pattern: np.ndarray) -> np.ndarray:
    """Return the starts where `pattern` occurs in `ids`, scanning in bounded chunks."""
    size = int(ids.size)
    width = int(pattern.size)
    if width == 0 or size < width:
        return np.empty(0, dtype=np.int64)
    found: list[np.ndarray] = []
    start = 0
    while start <= size - width:
        stop = min(size, start + _CHUNK + width - 1)
        window = ids[start:stop]
        count = int(window.size) - width + 1
        match = np.ones(count, dtype=bool)
        for offset in range(width):
            match &= window[offset : offset + count] == pattern[offset]
        found.append(np.flatnonzero(match).astype(np.int64) + start)
        start += _CHUNK
    return np.concatenate(found) if found else np.empty(0, dtype=np.int64)


def _turn_spans(
    ids: np.ndarray, assistant_ids: Sequence[int], end_ids: Sequence[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(marker_start, content_start, span_end)` for every complete turn.

    `marker_start` is the token carrying the marker's opening `<`, `content_start` is the
    first token after the assistant marker, and `span_end` is exclusive after the stop
    marker's closing `>`. A marker whose opening or closing token is outside `ids` is
    absent, which is what a window boundary looks like.
    """
    a = np.asarray(assistant_ids, dtype=ids.dtype)
    e = np.asarray(end_ids, dtype=ids.dtype)
    if a.size == 0 or e.size == 0:
        raise ValueError("the assistant and end marker sequences cannot be empty")
    a_pattern = a[1:] if a.size > 1 else a
    e_pattern = e[:-1] if e.size > 1 else e
    a_starts = _find(ids, a_pattern)
    if a.size > 1:
        # The opening `<` was dropped: it must exist in this array, not across an edge.
        a_starts = a_starts[a_starts > 0]
        marker_starts = a_starts - 1
    else:
        marker_starts = a_starts
    content_starts = a_starts + int(a_pattern.size)
    e_starts = _find(ids, e_pattern)
    if e.size > 1:
        # The closing `>` was dropped: the token carrying it must be inside the array.
        e_starts = e_starts[e_starts + int(e_pattern.size) < int(ids.size)]
    slot = np.searchsorted(e_starts, content_starts, side="left")
    matched = slot < e_starts.size
    extra = 1 if e.size > 1 else 0
    return (
        marker_starts[matched],
        content_starts[matched],
        e_starts[slot[matched]] + int(e_pattern.size) + extra,
    )


def assistant_mask(
    ids: np.ndarray, *, assistant_ids: Sequence[int], end_ids: Sequence[int]
) -> np.ndarray:
    """Return a boolean per id: true on assistant content, including its stop marker."""
    _, content_starts, span_ends = _turn_spans(ids, assistant_ids, end_ids)
    if content_starts.size == 0:
        return np.zeros(ids.size, dtype=bool)
    #: `add.at`, not fancy `+=`: nested turns can share one stop token, and a repeated
    #: index in `delta[ends] -= 1` loses one decrement, leaving the rest of the file
    #: supervised. Seen on the real SFT bin: 96.7 % instead of the true 36.2 %.
    delta = np.zeros(ids.size + 1, dtype=np.int16)
    np.add.at(delta, content_starts, 1)
    np.add.at(delta, span_ends, -1)
    return np.cumsum(delta[:-1], dtype=np.int16) > 0


class SFTBin:
    """A read-only SFT stream sampled into `(x, y, mask)` windows."""

    def __init__(
        self,
        path: str | Path,
        *,
        assistant_ids: Sequence[int],
        end_ids: Sequence[int],
        dtype: str = "uint16",
    ) -> None:
        self._bin = TokenBin(path, dtype)
        (
            self._marker_starts,
            self._content_starts,
            self._span_ends,
        ) = _turn_spans(self._bin.tokens, assistant_ids, end_ids)
        if self._marker_starts.size == 0:
            raise ValueError(f"no {ASSISTANT} turn in {self._bin.path}")
        mask = assistant_mask(self._bin.tokens, assistant_ids=assistant_ids, end_ids=end_ids)
        self._assert_terminators_supervised(mask, end_ids)
        check_sft_manifest(self._bin.path, tokens=len(self._bin), supervised=int(mask.sum()))
        self._tokenizer: Tokenizer | None = None

    def _assert_terminators_supervised(self, mask: np.ndarray, end_ids: Sequence[int]) -> None:
        """Every supervised turn's stop token must itself be in the mask.

        The span rule is only useful if the last token it names is the stop id: a mask
        that ends one token early teaches the answer but never the end, which is the
        measured failure (`teacher EOS reaches the student at ~1e-11`). Checking the
        builder here, not only the loader, ties the mask to the id the corpus wrote.
        """
        if self._span_ends.size == 0:
            return
        terminators = (self._span_ends - 1).astype(np.int64)
        stop = int(end_ids[-1])
        tokens = np.asarray(self._bin.tokens[terminators])
        wrong = tokens != stop
        if wrong.any():
            raise ValueError(
                f"{int(wrong.sum())} assistant turns end on a token other than the stop "
                f"id {stop}: the span rule and the stream disagree about the terminator"
            )
        unsupervised = ~mask[terminators].astype(bool)
        if unsupervised.any():
            raise ValueError(
                f"{int(unsupervised.sum())} of {terminators.size} assistant turns have "
                f"their stop id {stop} outside the supervised mask: the loss would never "
                "teach the end marker"
            )

    @classmethod
    def from_tokenizer(
        cls, path: str | Path, tokenizer_path: str | Path, dtype: str = "uint16"
    ) -> SFTBin:
        """Build the loader, encoding the two role spellings into token sequences."""
        tokenizer = Tokenizer.from_json(tokenizer_path)
        stream = cls(
            path,
            assistant_ids=tokenizer.encode(ASSISTANT),
            end_ids=tokenizer.encode(END),
            dtype=dtype,
        )
        stream._tokenizer = tokenizer
        return stream

    def eval_bytes_per_token(self, *, batches: int, batch: int, seq_len: int) -> float:
        """Bytes per supervised token over exactly the windows `eval_batch` scores.

        The loss is `sum(CE) / mask.sum()`, so dividing by the stream's bytes per token
        divides assistant nats by prompt bytes: a denominator from another stream. This
        measures the bytes of the target tokens the held-out pass actually reads.
        """
        if self._tokenizer is None:
            raise ValueError(
                f"{self._bin.path} was not built from a tokenizer; "
                "use SFTBin.from_tokenizer to measure its supervised bytes"
            )
        chunks: list[np.ndarray] = []
        for index in range(batches):
            _, targets, mask = self.eval_batch(index, batch, seq_len)
            chunks.append(targets[mask.bool()].numpy())
        tokens = np.concatenate(chunks)
        if tokens.size == 0:
            raise ValueError(
                f"{self._bin.path}: the supervised mask selected 0 tokens over {batches} "
                "held-out batch(es); bytes per token is undefined"
            )
        total = token_bytes(self._tokenizer, [int(token) for token in tokens])
        return total / tokens.size

    def __len__(self) -> int:
        """How many tokens the file holds."""
        return len(self._bin)

    def batch_masked(
        self, step: int, batch_size: int, seq_len: int, seed: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(x, y, mask)` of shape `[batch_size, seq_len]`, `int64`.

        Windows come from `numpy.random.default_rng([seed, step])`, exactly like
        `TokenBin`, so a resumed run reads the same tokens. `mask` labels the target
        tokens that belong to a complete assistant turn; a window with none is redrawn.
        """
        if step < 0:
            raise ValueError(f"step must be >= 0, got {step}")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        if seq_len <= 0:
            raise ValueError(f"seq_len must be > 0, got {seq_len}")
        need = seq_len + 1
        tokens = len(self)
        if tokens < need:
            raise ValueError(f"file holds {tokens} tokens, a window needs {need}")
        rng = np.random.default_rng([seed, step])
        high = tokens - need + 1
        starts = rng.integers(0, high, size=batch_size)
        masks = self._masked(starts, need)
        for _ in range(REDRAWS):
            empty = np.flatnonzero(masks.sum(axis=1) == 0)
            if empty.size == 0:
                break
            starts[empty] = rng.integers(0, high, size=empty.size)
            masks[empty] = self._masked(starts[empty], need)
        if (masks.sum(axis=1) == 0).any():
            raise ValueError(
                f"a {seq_len}-token window has no {ASSISTANT} turn after {REDRAWS} redraws"
            )
        windows = np.stack([np.asarray(self._bin.tokens[s : s + need]) for s in starts])
        window = torch.from_numpy(windows.astype(np.int64))
        return window[:, :-1], window[:, 1:], torch.from_numpy(masks.astype(np.int64))

    def _masked(self, starts: np.ndarray, need: int) -> np.ndarray:
        """Target mask for each window: complete turns inside `[start, start + need)`."""
        masks = np.zeros((starts.size, need), dtype=bool)
        for row, start in enumerate(starts):
            stop = int(start) + need
            first = int(np.searchsorted(self._marker_starts, start, side="left"))
            last = int(np.searchsorted(self._marker_starts, stop, side="left"))
            for index in range(first, last):
                end = int(self._span_ends[index])
                if end <= stop:
                    begin = int(self._content_starts[index]) - int(start)
                    masks[row, begin : end - int(start)] = True
        return masks[:, 1:]

    def eval_batch(
        self, index: int, batch_size: int, seq_len: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return batch `index` of the non-overlapping held-out pass.

        Windows tile the stream from its start with stride `seq_len + 1`, so no position
        is scored twice. A window with no complete assistant turn is skipped rather than
        redrawn: the pass stays deterministic and the denominator never becomes zero.
        """
        if index < 0:
            raise ValueError(f"index must be >= 0, got {index}")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        if seq_len <= 0:
            raise ValueError(f"seq_len must be > 0, got {seq_len}")
        need = seq_len + 1
        if len(self) < need:
            raise ValueError(f"file holds {len(self)} tokens, a window needs {need}")
        starts = self._supervised_starts(need)
        first = index * batch_size
        chosen = starts[first : first + batch_size]
        if chosen.size < batch_size:
            raise ValueError(
                f"only {starts.size} non-overlapping windows carry a {ASSISTANT} target, "
                f"batch {index} asks for windows {first}..{first + batch_size}"
            )
        windows = np.stack([np.asarray(self._bin.tokens[s : s + need]) for s in chosen])
        window = torch.from_numpy(windows.astype(np.int64))
        masks = self._masked(chosen, need)
        return window[:, :-1], window[:, 1:], torch.from_numpy(masks.astype(np.int64))

    def _supervised_starts(self, need: int) -> np.ndarray:
        """Starts of the non-overlapping windows with at least one complete turn."""
        starts: np.ndarray = np.arange(0, len(self) - need + 1, need)
        slot = np.searchsorted(self._marker_starts, starts, side="left")
        keep = np.zeros(starts.size, dtype=bool)
        inside = slot < self._marker_starts.size
        keep[inside] = self._span_ends[slot[inside]] <= starts[inside] + need
        return starts[keep]

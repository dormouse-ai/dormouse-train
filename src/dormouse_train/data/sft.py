"""SFT sampling: flat token stream plus an assistant-only loss mask.

Markers are ordinary BPE text, so the mask finds marker *token sequences* by their
interior (BPE can fuse the outer `<`/`>`); a match whose outer token is outside the
array is absent. Windows with no complete turn are redrawn.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch

from .bin import TokenBin, _Refusal, _shifted, _span
from .manifest import check_sft_manifest
from .tokenizer import Tokenizer

__all__ = ["SFTBin", "assistant_mask", "render_chat", "token_bytes"]

ASSISTANT = "<|assistant|>"
END = "<|end|>"
ROLES = ("system", "user", "assistant")
REDRAWS = 16
_CHUNK = 1 << 22  # token starts per scan chunk (~4 MB of bools)

# GPT-2 byte-level alphabet characters (printable ranges + chr(256..323) for
# the remaining bytes): a stored token's length is its byte length iff all in set.
_BYTE_CHARS = frozenset(
    map(chr, (*range(33, 127), *range(161, 173), *range(174, 256), *range(256, 324)))
)


def render_chat(messages: Sequence[Mapping[str, object]]) -> str:
    """Render turns as `<|role|>text<|end|>`; a final empty assistant is the open prompt."""
    items = list(messages)
    parts: list[str] = []
    for index, message in enumerate(items):
        role = str(message.get("role", ""))
        if role not in ROLES:
            raise _Refusal(f"no role {role!r} in the chat format", "use system, user or assistant")
        content = message.get("content", "")
        text = "" if content is None else str(content)
        open_prompt = role == "assistant" and index == len(items) - 1 and not text
        parts.append(f"<|{role}|>{text}{'' if open_prompt else END}")
    return "".join(parts)


def token_bytes(tokenizer: Tokenizer, ids: Sequence[int]) -> int:
    """Exact byte length of `ids` from stored token strings, never per-token decode."""
    lookup = getattr(tokenizer, "id_to_token", None)  # direct API only; no _inner bridge
    if lookup is None:
        raise _Refusal("tokenizer exposes no id_to_token", "pass a BPE tokenizer")
    total = 0
    for token in ids:
        piece = lookup(int(token))
        if piece is None:
            raise _Refusal(f"token {token} is not in the vocabulary", "encode with it")
        if any(char not in _BYTE_CHARS for char in piece):
            raise _Refusal(
                f"token {piece!r} contains a character outside the byte-level alphabet",
                "use byte-level BPE",
            )
        total += len(piece)
    return total


def _find(ids: np.ndarray, pattern: np.ndarray) -> np.ndarray:
    """Starts where `pattern` occurs in `ids`, scanning in bounded chunks."""
    width = int(pattern.size)
    if width == 0 or ids.size < width:
        return np.empty(0, dtype=np.int64)
    found: list[np.ndarray] = []
    for start in range(0, ids.size - width + 1, _CHUNK):
        window = ids[start : start + _CHUNK + width - 1]
        views = np.lib.stride_tricks.sliding_window_view(window, width)
        found.append(np.flatnonzero((views == pattern).all(axis=1)).astype(np.int64) + start)
    return np.concatenate(found)


def _turn_spans(
    ids: np.ndarray, assistant_ids: Sequence[int], end_ids: Sequence[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(marker_start, content_start, span_end)` per complete turn; outers in-array."""
    if len(assistant_ids) == 0 or len(end_ids) == 0:
        raise _Refusal(
            "the assistant and end marker sequences cannot be empty", "encode both markers"
        )
    if ids.dtype.kind in "iu":
        bounds = np.iinfo(ids.dtype)
        for marker in (*assistant_ids, *end_ids):
            if not bounds.min <= int(marker) <= bounds.max:
                raise _Refusal(
                    f"marker token id {marker} does not fit dtype {ids.dtype}",
                    "pick marker ids inside the stored token range",
                )
    a = np.asarray(assistant_ids, dtype=ids.dtype)
    e = np.asarray(end_ids, dtype=ids.dtype)
    a_pat = a[1:] if a.size > 1 else a
    e_pat = e[:-1] if e.size > 1 else e
    a_starts = _find(ids, a_pat)
    if a.size > 1:  # the dropped `<` must be a token inside this array
        a_starts = a_starts[a_starts > 0]
        marker_starts = a_starts - 1
    else:
        marker_starts = a_starts
    content_starts = a_starts + int(a_pat.size)
    e_starts = _find(ids, e_pat)
    if e.size > 1:  # the token carrying the dropped `>` must be inside this array
        e_starts = e_starts[e_starts + int(e_pat.size) < int(ids.size)]
    slot = np.searchsorted(e_starts, content_starts, side="left")
    matched = slot < e_starts.size
    return (
        marker_starts[matched],
        content_starts[matched],
        e_starts[slot[matched]] + int(e_pat.size) + (1 if e.size > 1 else 0),
    )


def _mask_from(size: int, content_starts: np.ndarray, span_ends: np.ndarray) -> np.ndarray:
    """Boolean mask over `[0, size)` from turn spans (`add.at`: shared stops must not leak)."""
    delta = np.zeros(size + 1, dtype=np.int32)
    np.add.at(delta, content_starts, 1)
    np.add.at(delta, span_ends, -1)
    return np.cumsum(delta[:-1], dtype=np.int32) > 0


def assistant_mask(
    ids: np.ndarray, *, assistant_ids: Sequence[int], end_ids: Sequence[int]
) -> np.ndarray:
    """Boolean per id: true on assistant content including its stop marker."""
    _, content_starts, span_ends = _turn_spans(ids, assistant_ids, end_ids)
    return _mask_from(int(ids.size), content_starts, span_ends)


class SFTBin:
    """Read-only SFT stream sampled into `(x, y, mask)` windows."""

    def __init__(
        self,
        path: str | Path,
        *,
        assistant_ids: Sequence[int],
        end_ids: Sequence[int],
        dtype: str = "uint16",
    ) -> None:
        self._bin = TokenBin(path, dtype)
        self._marker_starts, self._content_starts, self._span_ends = _turn_spans(
            self._bin.tokens, assistant_ids, end_ids
        )
        if self._marker_starts.size == 0:
            raise _Refusal(f"no {ASSISTANT} turn in {self._bin.path}", "rebuild the SFT bin")
        mask = _mask_from(len(self._bin), self._content_starts, self._span_ends)
        self._assert_terminators_supervised(mask, end_ids)
        check_sft_manifest(self._bin.path, tokens=len(self._bin), supervised=int(mask.sum()))
        self._tokenizer: Tokenizer | None = None

    def _assert_terminators_supervised(self, mask: np.ndarray, end_ids: Sequence[int]) -> None:
        """Every turn's stop token must be the corpus stop id and inside the mask."""
        if self._span_ends.size == 0:
            return
        terminators = (self._span_ends - 1).astype(np.int64)
        stop = int(end_ids[-1])
        if (np.asarray(self._bin.tokens[terminators]) != stop).any():
            raise _Refusal(
                f"an assistant turn does not end on the stop id {stop}",
                "rebuild with the same tokenizer/markers",
            )
        unsupervised = ~mask[terminators].astype(bool)
        if unsupervised.any():
            raise _Refusal(
                f"{int(unsupervised.sum())} of {terminators.size} turns have stop id {stop} "
                "outside the supervised mask: the loss would never teach the end marker",
                "rebuild with the same tokenizer/markers",
            )

    @classmethod
    def from_tokenizer(
        cls, path: str | Path, tokenizer_path: str | Path, dtype: str = "uint16"
    ) -> "SFTBin":
        """Build the loader, encoding the assistant/end spellings with `tokenizer_path`."""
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
        """Bytes per supervised token over exactly the `eval_batch` windows scored."""
        if self._tokenizer is None:
            raise _Refusal(
                f"{self._bin.path} was not built from a tokenizer; "
                "use SFTBin.from_tokenizer to measure its supervised bytes",
                "build via SFTBin.from_tokenizer",
            )
        if batches <= 0:
            raise _Refusal(
                f"{self._bin.path}: {batches} held-out batch(es) selected no tokens; "
                "bytes per token is undefined",
                "pass batches > 0",
            )
        windows = (self.eval_batch(i, batch, seq_len) for i in range(batches))
        tokens = np.concatenate([targets[mask.bool()].numpy() for _, targets, mask in windows])
        if tokens.size == 0:
            raise _Refusal(
                f"{self._bin.path}: the supervised mask selected 0 tokens over {batches} "
                "held-out batch(es); bytes per token is undefined",
                "score a complete assistant turn",
            )
        return token_bytes(self._tokenizer, tokens.tolist()) / tokens.size

    def __len__(self) -> int:
        return len(self._bin)

    def _need(self, batch_size: int, seq_len: int) -> int:
        need = _span(batch_size, seq_len)
        if len(self) < need:
            raise _Refusal(
                f"file holds {len(self)} tokens, a window needs {need}", "shorten seq_len"
            )
        return need

    def batch_masked(
        self, step: int, batch_size: int, seq_len: int, seed: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`(x, y, mask)` int64 `[batch_size, seq_len]`; empty-mask windows redrawn (<=REDRAWS)."""
        need = seq_len + 1
        starts = self._bin.window_starts(step, batch_size, seq_len, seed)
        rng = np.random.default_rng([seed, step])
        high = len(self) - need + 1
        masks = self._masked(starts, need)
        for _ in range(REDRAWS):
            empty = np.flatnonzero(masks.sum(axis=1) == 0)
            if empty.size == 0:
                break
            starts[empty] = rng.integers(0, high, size=empty.size)
            masks[empty] = self._masked(starts[empty], need)
        if (masks.sum(axis=1) == 0).any():
            raise _Refusal(
                f"a {seq_len}-token window has no {ASSISTANT} turn after {REDRAWS} redraws",
                "lengthen seq_len",
            )
        x, y = _shifted(self._bin.tokens, starts, need)
        return x, y, torch.from_numpy(masks.astype(np.int64))

    def _masked(self, starts: np.ndarray, need: int) -> np.ndarray:
        """Target mask per window: complete turns fully inside `[start, start + need)`."""
        masks = np.zeros((starts.size, need), dtype=bool)
        for row, start in enumerate(starts):
            stop = int(start) + need
            for turn in range(
                int(np.searchsorted(self._marker_starts, start, side="left")),
                int(np.searchsorted(self._marker_starts, stop, side="left")),
            ):
                end = int(self._span_ends[turn])
                if end <= stop:
                    begin = int(self._content_starts[turn]) - int(start)
                    masks[row, begin : end - int(start)] = True
        return masks[:, 1:]

    def eval_batch(
        self, index: int, batch_size: int, seq_len: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Held-out batch `index`: non-overlapping supervised windows, deterministic."""
        if index < 0:
            raise _Refusal(f"index must be >= 0, got {index}", "pass a non-negative batch index")
        need = self._need(batch_size, seq_len)
        starts = self._supervised_starts(need)
        first = index * batch_size
        chosen = starts[first : first + batch_size]
        if chosen.size < batch_size:
            raise _Refusal(
                f"only {starts.size} non-overlapping windows carry a {ASSISTANT} target, "
                f"batch {index} asks for windows {first}..{first + batch_size}",
                "score fewer held-out batches",
            )
        x, y = _shifted(self._bin.tokens, chosen, need)
        return x, y, torch.from_numpy(self._masked(chosen, need).astype(np.int64))

    def _supervised_starts(self, need: int) -> np.ndarray:
        starts: np.ndarray = np.arange(0, len(self) - need + 1, need)
        slot = np.searchsorted(self._marker_starts, starts, side="left")
        inside = slot < self._marker_starts.size
        keep = np.zeros(starts.size, dtype=bool)
        keep[inside] = self._span_ends[slot[inside]] <= starts[inside] + need
        return starts[keep]

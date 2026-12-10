"""Encode rendered chat turns so every role marker survives tokenization.

The base 32k BPE has no reserved role ids. It fuses the closing `>` of `<|end|>` with
the next `<`, ` <` into one token, and the closing `>` of a marker with a following
newline or space into one token. `assistant_mask` scans for the marker sequences, so a
fused `>` turns a real assistant turn into an invisible one and silently lowers the
supervised denominator. Splitting those spellings is the same text to the model and
keeps the mask honest.
"""

from __future__ import annotations

from typing import Any

Marker = str

#: The role spellings, without their closing `>`, in the order they are checked.
_MARKERS: tuple[Marker, ...] = ("<|system|", "<|user|", "<|assistant|", "<|end|")


def _starts(ids: list[int], pattern: list[int]) -> list[int]:
    """Every start where `pattern` occurs in `ids`."""
    if not pattern or len(pattern) > len(ids):
        return []
    return [
        start
        for start in range(len(ids) - len(pattern) + 1)
        if ids[start : start + len(pattern)] == pattern
    ]


def encode_chat(tokenizer: Any, text: str) -> list[int]:
    """Encode `text` and keep every role marker's closing `>` in its own token."""
    ids = list(tokenizer.encode(text, add_special_tokens=False).ids)
    space = tokenizer.encode(" ", add_special_tokens=False).ids
    less = tokenizer.encode("<", add_special_tokens=False).ids
    greater = tokenizer.encode(">", add_special_tokens=False).ids
    if len(space) != 1 or len(less) != 1 or len(greater) != 1:
        return ids
    fused: dict[int, list[int]] = {}
    for spelling, replacement in (("><", greater + less), (" <", space + less)):
        encoded = tokenizer.encode(spelling, add_special_tokens=False).ids
        if len(encoded) == 1:
            fused[encoded[0]] = replacement
    split: list[int] = []
    for token in ids:
        split.extend(fused.get(token, [token]))
    ids = split
    for marker in _MARKERS:
        pattern = tokenizer.encode(marker, add_special_tokens=False).ids
        # Walk backwards: a split inserts tokens after the current marker, so earlier
        # starts keep their positions.
        for start in reversed(_starts(ids, pattern)):
            position = start + len(pattern)
            if position >= len(ids):
                continue
            piece = tokenizer.id_to_token(ids[position])
            if piece is None or not piece.startswith(">") or piece == ">":
                continue
            rest = tokenizer.encode(piece[1:], add_special_tokens=False).ids
            ids[position : position + 1] = greater + rest
    return ids

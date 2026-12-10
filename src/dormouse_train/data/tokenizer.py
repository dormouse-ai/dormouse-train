"""The 32k BPE, loaded from the same JSON the data was tokenized with.

The file is a HuggingFace `tokenizers` JSON. Encode and decode go through that
library so a special token that appears in content survives the round trip; nothing
here re-derives BPE merges.
"""

from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer as _HFTokenizer

__all__ = ["Tokenizer"]


class Tokenizer:
    """A BPE vocabulary that turns text into ids and back."""

    def __init__(self, inner: _HFTokenizer) -> None:
        self._inner = inner

    @classmethod
    def from_json(cls, path: str | Path) -> Tokenizer:
        """Load the tokenizer JSON, naming a missing file."""
        source = Path(path)
        if not source.exists():
            raise ValueError(f"no tokenizer at {source}")
        return cls(_HFTokenizer.from_file(str(source)))

    def encode(self, text: str) -> list[int]:
        """Encode text without adding a BOS/EOS the trainer did not ask for."""
        return self._inner.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        """Decode ids, keeping special tokens so `decode(encode(x)) == x`."""
        return self._inner.decode(ids, skip_special_tokens=False)

    def token_to_id(self, token: str) -> int:
        """Return the id of one reserved spelling, naming it when absent."""
        value = self._inner.token_to_id(token)
        if value is None:
            raise ValueError(f"tokenizer has no {token!r}")
        return value

    def id_to_token(self, index: int) -> str | None:
        """The token's stored characters, which carry its exact bytes.

        A token holding part of a multi-byte character cannot be decoded on its own, so
        its byte length must come from these characters rather than from `decode`.
        """
        return self._inner.id_to_token(index)

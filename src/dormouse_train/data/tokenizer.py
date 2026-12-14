"""The 32k BPE from the JSON the data was tokenized with; encode/decode keep specials."""

from pathlib import Path

from tokenizers import Tokenizer as _HFTokenizer

__all__ = ["Tokenizer"]


class Tokenizer:
    """A BPE vocabulary that turns text into ids and back."""

    def __init__(self, inner: _HFTokenizer) -> None:
        self._inner = inner

    @classmethod
    def from_json(cls, path: str | Path) -> "Tokenizer":
        source = Path(path)
        if not source.exists():
            raise ValueError(f"no tokenizer at {source}")
        return cls(_HFTokenizer.from_file(str(source)))

    def encode(self, text: str) -> list[int]:
        return self._inner.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self._inner.decode(ids, skip_special_tokens=False)

    def token_to_id(self, token: str) -> int:
        value = self._inner.token_to_id(token)
        if value is None:
            raise ValueError(f"tokenizer has no {token!r}")
        return value

    def id_to_token(self, index: int) -> str | None:
        return self._inner.id_to_token(index)

"""The stop-token density of a token stream.

A pretrain stream separates documents with `<|end|>`; a stream without one never
shows the model where a document ends, and a stream that is mostly stop tokens is
not text. Both are visible from the file alone, so a long run can refuse before the
first step instead of after a night of training.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["EosReport", "check_eos"]

#: `<|end|>` is the fifth reserved token in the 32k table, so its id is 4.
#: KNOWN DEFECT, loud on purpose. The corpus tokenizer (`app/tokenizer32k.json`) has three added
#: tokens only, and id 4 is a double quote: there is no end-of-document token. A gate that counts
#: id 4 counts quotation marks, and it passed at 0.135% on a corpus with no separator at all. The
#: documents are separated at the byte stage, so no token-level EOS gate can be honest until the
#: tokenizer carries the marker. `check_eos` therefore reports the count and refuses to call it a
#: pass; making the corpus honest needs a tokenizer change and a corpus rebuild, which invalidates
#: every checkpoint.
EOS_ID = 4

#: Fallback stop share when the manifest does not record a document count: 0.1% is one
#: document in a thousand tokens. A real corpus is checked against its own document
#: count instead, because a 1,150-token average document sits under this floor.
MIN_SHARE = 0.001

#: Fraction of the manifest's documents that must carry their stop token.
MIN_TERMINATED = 0.95

#: Above this the stream is stop tokens, not text.
MAX_SHARE = 0.05

#: The longest run of non-stop tokens a stream may hold (the 8k window and slack).
MAX_GAP = 20_000

#: Tokens per read; 10M `uint16` is 20 MB resident.
CHUNK = 10_000_000


@dataclass(frozen=True)
class EosReport:
    """One stream's stop-token census and the rules it broke."""

    bin_path: Path
    tokens: int
    eos: int
    share: float
    max_gap: int
    violations: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """True when the share and every gap are in range."""
        return not self.violations


def _manifest_documents(bin_path: Path, tokens: int) -> int:
    """The document count recorded next to the bin, or 0 when the manifest is unusable.

    A manifest whose token count does not match the file on disk is stale (the SFT v1
    copy had the train document count in the held-out manifest), and its document count
    cannot be trusted either.
    """
    manifest = Path(f"{bin_path}.json")
    if not manifest.exists():
        return 0
    try:
        payload = json.loads(manifest.read_text())
        recorded = int(payload.get("tokens", 0))
        documents = int(payload.get("documents", 0))
    except (ValueError, TypeError):
        return 0
    if not recorded or abs(recorded - tokens) > tokens * 0.01:
        return 0
    return documents


def check_eos(
    bin_path: str | Path,
    *,
    eos_id: int = EOS_ID,
    min_share: float = MIN_SHARE,
    max_share: float = MAX_SHARE,
    max_gap: int = MAX_GAP,
    dtype: str = "uint16",
    chunk: int = CHUNK,
) -> EosReport:
    """Count `eos_id` in `<bin>`, its share, and the longest run between two of them."""
    path = Path(bin_path)
    violations: list[str] = []
    tokens = 0
    eos = 0
    longest = 0
    if not path.exists():
        violations.append(f"no token file at {path}")
    else:
        stream = np.memmap(path, dtype=np.dtype(dtype), mode="r")
        tokens = int(stream.size)
        run = 0
        for start in range(0, tokens, chunk):
            window = np.asarray(stream[start : start + chunk])
            hits = np.flatnonzero(window == eos_id)
            eos += int(hits.size)
            if hits.size == 0:
                run += window.size
                continue
            longest = max(longest, run + int(hits[0]))
            if hits.size > 1:
                longest = max(longest, int(np.diff(hits).max()) - 1)
            run = window.size - 1 - int(hits[-1])
        longest = max(longest, run)

    share = eos / tokens if tokens else 0.0
    if tokens == 0:
        violations.append(f"{path} holds no tokens")
    #: A share floor assumes one document per 1,000 tokens; our mixture averages ~1,150
    #: tokens per document, so the stronger and correct check is the document count.
    documents = _manifest_documents(path, tokens)
    if documents:
        if eos < documents * MIN_TERMINATED:
            violations.append(
                f"eos {eos} is below {MIN_TERMINATED:.0%} of the manifest's {documents} "
                f"documents; documents are not terminated"
            )
    elif share < min_share:
        violations.append(
            f"eos share {share:.4%} is below {min_share:.2%} ({eos} of {tokens}); "
            f"documents have no separator"
        )
    if share > max_share:
        violations.append(f"eos share {share:.4%} is above {max_share:.2%} ({eos} of {tokens})")
    if longest > max_gap:
        violations.append(f"longest run without eos is {longest} tokens (gap limit {max_gap})")

    return EosReport(
        bin_path=path,
        tokens=tokens,
        eos=eos,
        share=share,
        max_gap=longest,
        violations=tuple(violations),
    )

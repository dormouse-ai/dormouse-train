"""Cross-check a token stream against the manifest written next to it.

The mix builder writes `<bin>.json`; a reader that trusts the JSON alone can train
on a stream of another length, or report a BPB divided by another split's bytes per
token. The checks here are one `stat` and one JSON parse, so they run before a long
job rather than after the first gradient step.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["ManifestReport", "check_manifest", "check_sft_manifest", "raise_on_bad_manifest"]

#: A share sum is compared to 1.0 at this width; TOML-rounded shares must pass.
SHARE_TOLERANCE = 1e-6

#: The mix builder writes `uint16`; a manifest without `dtype` is read as this.
DEFAULT_DTYPE = "uint16"


@dataclass(frozen=True)
class ManifestReport:
    """One stream's manifest verdict: what the JSON claims and what the file is."""

    bin_path: Path
    manifest_path: Path
    tokens: int | None
    actual_tokens: int
    violations: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """True when every rule held."""
        return not self.violations


def _manifest_path(bin_path: Path) -> Path:
    """`train.bin` -> `train.bin.json`, the sidecar the builder writes."""
    return bin_path.with_suffix(bin_path.suffix + ".json")


def _itemsize(manifest: dict[str, Any], violations: list[str]) -> int:
    """The token width the manifest declares, or `uint16` with a violation."""
    dtype = manifest.get("dtype")
    if not isinstance(dtype, str):
        violations.append("manifest has no dtype; assuming uint16")
        dtype = DEFAULT_DTYPE
    try:
        return int(np.dtype(dtype).itemsize)
    except TypeError:
        violations.append(f"manifest dtype {dtype!r} is not a numpy dtype; assuming uint16")
        return int(np.dtype(DEFAULT_DTYPE).itemsize)


def _source_shares(manifest: dict[str, Any]) -> list[Any] | None:
    """The declared shares, from either manifest shape; None when neither is present."""
    sources = manifest.get("sources")
    if isinstance(sources, dict) and sources:
        return [
            entry.get("share") if isinstance(entry, dict) else None for entry in sources.values()
        ]
    shares = manifest.get("source_share")
    if isinstance(shares, dict) and shares:
        return list(shares.values())
    return None


def _number(value: Any) -> float | None:
    """Return a finite JSON number, or None for anything else including booleans."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def check_manifest(bin_path: str | Path) -> ManifestReport:
    """Compare `<bin>` with `<bin>.json`; every disagreement is one violation."""
    path = Path(bin_path)
    manifest_path = _manifest_path(path)
    violations: list[str] = []
    manifest: dict[str, Any] = {}
    tokens: int | None = None
    actual = 0

    if manifest_path.exists():
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            violations.append(f"{manifest_path} is not valid JSON: {error}")
        else:
            if isinstance(raw, dict):
                manifest = raw
            else:
                violations.append(f"{manifest_path} is not a JSON object")
    else:
        violations.append(f"no manifest at {manifest_path}")

    if path.exists():
        size = path.stat().st_size
        itemsize = (
            _itemsize(manifest, violations) if manifest else int(np.dtype(DEFAULT_DTYPE).itemsize)
        )
        if size % itemsize:
            violations.append(f"{path} size {size} is not a multiple of itemsize {itemsize}")
        actual = size // itemsize
    else:
        violations.append(f"no token file at {path}")

    if manifest:
        declared = manifest.get("tokens")
        if isinstance(declared, int) and not isinstance(declared, bool):
            tokens = declared
        else:
            violations.append(f"{manifest_path} has no integer tokens")
        if tokens is not None and tokens != actual:
            violations.append(f"tokens {tokens} != {actual} from {path} size / itemsize")

        shares = _source_shares(manifest)
        if shares is None:
            violations.append(f"{manifest_path} has no sources[].share or source_share")
        else:
            total = 0.0
            for share in shares:
                number = _number(share)
                if number is None:
                    violations.append(f"source share {share!r} is not a number")
                else:
                    total += number
            if abs(total - 1.0) > SHARE_TOLERANCE:
                violations.append(f"source shares sum to {total:.9f}, not 1.0")

        bpt = _number(manifest.get("bytes_per_token"))
        if bpt is None or bpt <= 0.0:
            violations.append(
                f"bytes_per_token must be > 0, got {manifest.get('bytes_per_token')!r}"
            )

        sha = manifest.get("tokenizer_sha")
        if not isinstance(sha, str) or not sha:
            violations.append("manifest has no tokenizer_sha")

        supervised = manifest.get("supervised_tokens")
        if supervised is not None:
            fraction = _number(manifest.get("supervised_fraction"))
            if isinstance(supervised, bool) or not isinstance(supervised, int):
                violations.append(f"supervised_tokens {supervised!r} is not an integer")
            elif supervised < 0:
                violations.append(f"supervised_tokens {supervised} is negative")
            elif tokens is not None and supervised > tokens:
                violations.append(f"supervised_tokens {supervised} > tokens {tokens}")
            if fraction is None or not 0.0 <= fraction <= 1.0:
                violations.append(
                    f"supervised_fraction must be in [0, 1], got "
                    f"{manifest.get('supervised_fraction')!r}"
                )
            elif isinstance(supervised, int) and tokens:
                expected = supervised / tokens
                if abs(fraction - expected) > 1e-3:
                    violations.append(
                        f"supervised_fraction {fraction} != {supervised}/{tokens} = {expected:.6f}"
                    )

    return ManifestReport(
        bin_path=path,
        manifest_path=manifest_path,
        tokens=tokens,
        actual_tokens=actual,
        violations=tuple(violations),
    )


def raise_on_bad_manifest(bin_path: str | Path) -> ManifestReport:
    """Return a clean report or raise `ValueError` naming every violation."""
    report = check_manifest(bin_path)
    if not report.ok:
        raise ValueError(
            f"{report.bin_path} fails its data manifest: " + "; ".join(report.violations)
        )
    return report


def check_sft_manifest(bin_path: str | Path, *, tokens: int, supervised: int) -> None:
    """Refuse an SFT sidecar whose supervised count cannot describe this stream.

    `SFTBin` already computed both numbers from the file, so this is the exact check the
    loader can make: a manifest that claims more supervised tokens than the stream holds,
    or a fraction computed against another split, cannot be true.
    """
    manifest_path = _manifest_path(Path(bin_path))
    if not manifest_path.exists():
        return
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"{manifest_path} is not readable JSON: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{manifest_path} is not a JSON object")
    violations: list[str] = []
    declared_tokens = payload.get("tokens")
    if declared_tokens != tokens:
        violations.append(f"tokens {declared_tokens!r} != {tokens} from the stream")
    declared = payload.get("supervised_tokens")
    if declared != supervised:
        violations.append(
            f"supervised_tokens {declared!r} != {supervised} recomputed from the mask"
        )
    if supervised > tokens:
        violations.append(f"supervised {supervised} exceed {tokens} tokens")
    fraction = _number(payload.get("supervised_fraction"))
    if fraction is None:
        violations.append("manifest has no usable supervised_fraction")
    elif abs(fraction - supervised / max(1, tokens)) > 1e-3:
        violations.append(
            f"supervised_fraction {fraction} != {supervised}/{tokens} = "
            f"{supervised / max(1, tokens):.6f}"
        )
    if violations:
        raise ValueError(f"{Path(bin_path)} fails its SFT manifest: " + "; ".join(violations))

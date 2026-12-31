#!/usr/bin/env python3
"""Validate an eval-contract heldout manifest: file sha, windows, denominator.

The manifest describes a uint16 token file tiled by TokenBin.eval_batch windows:
window j starts at j*(seq_len+1), spans seq_len+1 tokens, and scores seq_len
target tokens (start+1..start+seq_len). This tool recomputes every number it
can from the bytes on disk and refuses on any disagreement.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]  # train/
DEFAULT_MANIFEST = ROOT / "data-eval-contract" / "heldout.bin.json"
MIN_SCORED_TOKENS = 131_072
MIN_WINDOWS = 64
CONTRACT_SEQ_LEN = 2048


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_tokenizer(name: str, manifest_dir: Path) -> Path:
    path = Path(name)
    if path.is_absolute():
        return path
    for base in (ROOT, manifest_dir):
        candidate = base / path
        if candidate.exists():
            return candidate
    return ROOT / path


def fail(errors: list[str], message: str) -> None:
    errors.append(message)
    print(f"FAIL {message}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", nargs="?", default=str(DEFAULT_MANIFEST))
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve()
    print(f"manifest: {manifest_path}")
    errors: list[str] = []
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        print(f"FAIL cannot read manifest: {error}")
        return 1
    if not isinstance(manifest, dict):
        print("FAIL manifest is not a JSON object")
        return 1

    bin_name = manifest.get("file", manifest_path.name.removesuffix(".json"))
    bin_path = manifest_path.parent / bin_name
    if not bin_path.exists():
        print(f"FAIL no token file at {bin_path}")
        return 1

    dtype = np.dtype(manifest.get("dtype", "uint16"))
    itemsize = int(dtype.itemsize)
    size = bin_path.stat().st_size
    tokens = size // itemsize
    if size % itemsize:
        fail(errors, f"{bin_path} size {size} is not a multiple of itemsize {itemsize}")
    declared_tokens = manifest.get("tokens")
    if declared_tokens != tokens:
        fail(errors, f"tokens {declared_tokens!r} != {tokens} from {size} B / {itemsize}")
    declared_bytes = manifest.get("file_bytes")
    if declared_bytes is not None and declared_bytes != size:
        fail(errors, f"file_bytes {declared_bytes!r} != {size}")
    else:
        print(f"PASS file {bin_path} size {size} B = {tokens} {dtype} tokens")

    actual_sha = sha256_file(bin_path)
    if manifest.get("sha256") != actual_sha:
        fail(errors, f"sha256 {manifest.get('sha256')!r} != {actual_sha}")
    else:
        print(f"PASS sha256 {actual_sha}")

    # Windows: deterministic TokenBin.eval_batch tiling.
    evaluation = manifest.get("eval")
    if not isinstance(evaluation, dict):
        fail(errors, "manifest has no eval object")
        evaluation = {}
    seq_len = evaluation.get("seq_len")
    window_tokens = evaluation.get("window_tokens")
    stride = evaluation.get("window_stride")
    count = evaluation.get("windows")
    scored_per_window = evaluation.get("scored_tokens_per_window")
    if seq_len != CONTRACT_SEQ_LEN:
        fail(errors, f"eval.seq_len {seq_len!r} != {CONTRACT_SEQ_LEN}")
    if count is None or not isinstance(count, int) or count < MIN_WINDOWS:
        fail(errors, f"eval.windows {count!r} < {MIN_WINDOWS}")
        count = 0
    if window_tokens != (seq_len or 0) + 1:
        fail(errors, f"eval.window_tokens {window_tokens!r} != seq_len+1")
    if stride != window_tokens:
        fail(errors, f"eval.window_stride {stride!r} != {window_tokens!r}")
    if scored_per_window != seq_len:
        fail(errors, f"eval.scored_tokens_per_window {scored_per_window!r} != {seq_len!r}")

    windows = manifest.get("windows")
    scored_total = 0
    intervals: list[tuple[int, int]] = []
    if not isinstance(windows, list):
        fail(errors, "manifest has no windows list")
        windows = []
    if count and len(windows) != count:
        fail(errors, f"windows list length {len(windows)} != eval.windows {count}")
    for index, window in enumerate(windows):
        if not isinstance(window, dict):
            fail(errors, f"window {index} is not an object")
            continue
        start = window.get("start")
        need = window.get("need")
        scored_start = window.get("scored_start")
        scored_n = window.get("scored_tokens")
        expected_start = index * (stride if isinstance(stride, int) else 0)
        if window.get("index") != index:
            fail(errors, f"window {index} has index {window.get('index')!r}")
        if start != expected_start:
            fail(errors, f"window {index} start {start!r} != {expected_start}")
        if need != window_tokens:
            fail(errors, f"window {index} need {need!r} != {window_tokens!r}")
        if scored_start != (start + 1 if isinstance(start, int) else None):
            fail(errors, f"window {index} scored_start {scored_start!r} != start+1")
        if scored_n != seq_len:
            fail(errors, f"window {index} scored_tokens {scored_n!r} != {seq_len!r}")
        if not isinstance(start, int) or not isinstance(need, int):
            continue
        end = start + need
        if end > tokens:
            fail(errors, f"window {index} ends at {end} > tokens {tokens}")
        if isinstance(scored_start, int) and isinstance(scored_n, int):
            intervals.append((scored_start, scored_start + scored_n))
            scored_total += scored_n
    if intervals:
        intervals.sort()
        for (_, previous_end), (next_start, _) in itertools.pairwise(intervals):
            if next_start < previous_end:
                fail(errors, "scored target intervals overlap")
                break
    if windows and isinstance(stride, int) and tokens != len(windows) * stride:
        fail(errors, f"token count {tokens} != {len(windows)} windows * {stride}")
    declared_scored = manifest.get("scored_tokens")
    if declared_scored != scored_total:
        fail(errors, f"scored_tokens {declared_scored!r} != summed windows {scored_total}")
    if scored_total < MIN_SCORED_TOKENS:
        fail(errors, f"scored tokens {scored_total} < {MIN_SCORED_TOKENS}")
    else:
        print(
            f"PASS windows {len(windows)} x {seq_len} scored = {scored_total} tokens "
            f"(stride {stride}, file {tokens} tokens)"
        )

    # Tokenizer identity and denominator recomputation.
    tokenizer_name = manifest.get("tokenizer")
    tokenizer_sha = manifest.get("tokenizer_sha")
    tokenizer_path = resolve_tokenizer(str(tokenizer_name), manifest_path.parent)
    if not tokenizer_path.exists():
        fail(errors, f"no tokenizer at {tokenizer_path}")
        ids = None
        tokenizer = None
    else:
        actual_tok_sha = sha256_file(tokenizer_path)
        if actual_tok_sha != tokenizer_sha:
            fail(errors, f"tokenizer_sha {tokenizer_sha!r} != {actual_tok_sha}")
        else:
            print(f"PASS tokenizer_sha {actual_tok_sha} ({tokenizer_path.name})")
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        ids = np.fromfile(bin_path, dtype=dtype)

    if tokenizer is not None and ids is not None:
        vocab_size = tokenizer.get_vocab_size(with_added_tokens=True)
        max_id = int(ids.max()) if ids.size else -1
        if max_id >= vocab_size:
            fail(errors, f"max token id {max_id} >= tokenizer vocab {vocab_size}")
        ids_list = ids.tolist()
        text = tokenizer.decode(ids_list, skip_special_tokens=False)
        whole_bytes = len(text.encode("utf-8"))
        measured_bpt = whole_bytes / len(ids_list)
        declared_bpt = manifest.get("bytes_per_token")
        if not isinstance(declared_bpt, (int, float)) or declared_bpt <= 0:
            fail(errors, f"bytes_per_token {declared_bpt!r} is not positive")
        elif abs(measured_bpt - float(declared_bpt)) > 1e-5 * measured_bpt:
            fail(
                errors,
                f"bytes_per_token {declared_bpt!r} != recomputed {measured_bpt!r} "
                f"({whole_bytes} B / {len(ids_list)})",
            )
        else:
            print(
                f"PASS denominator bytes_per_token {measured_bpt:.9f} "
                f"({whole_bytes} utf-8 B / {len(ids_list)} tokens)"
            )

        scored_bytes = 0
        scored_seen = 0
        for window in windows:
            start = window["scored_start"]
            n = window["scored_tokens"]
            target_ids = ids_list[start : start + n]
            scored_bytes += len(
                tokenizer.decode(target_ids, skip_special_tokens=False).encode("utf-8")
            )
            scored_seen += len(target_ids)
        measured_scored_bpt = scored_bytes / scored_seen if scored_seen else 0.0
        declared_scored_bpt = manifest.get("bytes_per_token_scored")
        if scored_seen != scored_total:
            fail(errors, f"scored target slice read {scored_seen} != {scored_total}")
        if not isinstance(declared_scored_bpt, (int, float)) or declared_scored_bpt <= 0:
            fail(errors, f"bytes_per_token_scored {declared_scored_bpt!r} is not positive")
        elif abs(measured_scored_bpt - float(declared_scored_bpt)) > 1e-5 * measured_scored_bpt:
            fail(
                errors,
                f"bytes_per_token_scored {declared_scored_bpt!r} != recomputed "
                f"{measured_scored_bpt!r} ({scored_bytes} B / {scored_seen})",
            )
        else:
            print(
                f"PASS denominator bytes_per_token_scored {measured_scored_bpt:.9f} "
                f"({scored_bytes} utf-8 B / {scored_seen} tokens)"
            )

        origin_name = manifest.get("origin_tokenizer")
        origin_sha = manifest.get("origin_tokenizer_sha")
        if origin_name and origin_sha:
            origin_path = resolve_tokenizer(str(origin_name), manifest_path.parent)
            if not origin_path.exists():
                fail(errors, f"no origin tokenizer at {origin_path}")
            else:
                actual_origin_sha = sha256_file(origin_path)
                if actual_origin_sha != origin_sha:
                    fail(errors, f"origin_tokenizer_sha {origin_sha!r} != {actual_origin_sha}")
                else:
                    origin = Tokenizer.from_file(str(origin_path))
                    if origin.decode(ids_list, skip_special_tokens=False) != text:
                        fail(
                            errors,
                            f"decode differs between {tokenizer_path.name} and {origin_path.name}",
                        )
                    else:
                        print(
                            f"PASS origin_tokenizer_sha {actual_origin_sha} "
                            f"({origin_path.name}); identical decode on all {tokens} tokens"
                        )

    if errors:
        print(f"RESULT: FAIL ({len(errors)} violation(s))")
        return 1
    print(
        f"PASS compatibility TokenBin.eval_batch: eval_batches={len(windows)} "
        f"batch=1 seq_len={seq_len}"
    )
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

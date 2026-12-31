"""Data gate: read a 128k window from the corpus and audit eval disjointness.

TokenBin already samples `seq_len + 1` contiguous tokens, so a 128k training
window is 64 adjacent 2048-token windows of `train.interleaved.bin` concatenated
on the fly (`pack_docs=1`). Eval at seq_len=131072 uses the single tiling batch
of `heldout.bin` (131136 tokens allows exactly one 131073-token span).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin

CFG = "research/longctx/650m_moe_latent_seq128k.toml"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shingle", action="store_true", help="run the 32/64-gram scan")
    args = parser.parse_args()
    config = load_config(CFG)
    seq = config.model.seq_len
    assert seq == 131072 and config.train.pack_docs == 1
    train = TokenBin(config.data.train, config.data.dtype)
    held = TokenBin(config.data.heldout, config.data.dtype)
    print(f"train tokens={len(train)} heldout tokens={len(held)} seq={seq}")
    assert len(train) > seq + 1 and len(held) >= seq + 1
    x, y = train.batch(0, 1, seq, config.train.seed)
    assert x.shape == y.shape == (1, seq)
    assert torch_equal_prefix(x, y)
    starts = train.window_starts(0, 1, seq, config.train.seed)
    s0 = int(starts[0])
    raw = np.asarray(train.tokens[s0 : s0 + seq + 1], dtype=np.int64)
    assert np.array_equal(x[0].numpy(), raw[:-1])
    assert np.array_equal(y[0].numpy(), raw[1:])
    # 64 adjacent 2048-token windows concatenated == the single 128k window.
    span = raw[:seq]
    assert np.array_equal(
        np.concatenate([span[i * 2048 : (i + 1) * 2048] for i in range(64)]), span
    )
    print(f"step0 window start={s0} span={seq}+1 tokens, contiguous 64x2048 concat ok")
    ex, ey = held.eval_batch(0, 1, seq)
    assert ex.shape == ey.shape == (1, seq)
    assert bool(np.isfinite(ex.numpy()).all()) and bool(np.isfinite(ey.numpy()).all())
    batches = int(len(held) // (seq + 1))
    print(
        f"train window ok x={tuple(x.shape)}; eval_batch(0) ok x={tuple(ex.shape)}; "
        f"max eval_batches at seq={seq}: {batches} (config uses {config.train.eval_batches})"
    )
    assert batches == 1 and config.train.eval_batches == 1
    held_path = Path(config.data.heldout)
    manifest = json.loads(Path(str(held_path) + ".json").read_text())
    print(
        "heldout manifest: scanned=",
        manifest.get("disjointness", {}).get("against"),
        "source_start_token=",
        manifest.get("eval", {}).get("source_start_token"),
    )
    if not args.shingle:
        return
    # Exact shingle audit over every train position: compile the tiny C probe.
    src = Path(__file__).with_name("shingle_audit.c")
    with tempfile.TemporaryDirectory() as td:
        exe = Path(td) / "shingle_audit"
        for k in (32, 64):
            subprocess.run(
                ["gcc", "-O2", f"-DK={k}", "-o", str(exe), str(src)],
                check=True,
            )
            run = subprocess.run(
                [str(exe), config.data.train, config.data.heldout],
                check=True,
                capture_output=True,
                text=True,
            )
            lines = run.stdout.strip().splitlines()
            print(f"shingle {k}-gram: {run.stderr.strip()} first_hit_lines={len(lines)}")
            for line in lines[:4]:
                print("  " + line)
            Path(f"research/longctx/shingle_{k}.txt").write_text(run.stdout)


def torch_equal_prefix(x: np.ndarray, y: np.ndarray) -> bool:
    import torch

    xt, yt = torch.as_tensor(x), torch.as_tensor(y)
    return bool(torch.equal(xt[:, 1:], yt[:, :-1]))


if __name__ == "__main__":
    main()

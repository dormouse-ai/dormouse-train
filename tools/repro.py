"""A five-minute reproduction: build a tiny corpus, train five steps, score it.

A stranger with a GPU should not need our 2 TB of data to see the engine work. This
writes a 512-token BPE from synthetic text, packs it into the same uint16 bins the real
runs use, and runs the CLI on it. Everything lands in `/tmp/dormouse-repro` unless an
`--out` is given, so the command is safe to run anywhere.

    python tools/repro.py            # cpu, ~20 s
    python tools/repro.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

WORDS = (
    "the",
    "model",
    "learns",
    "a",
    "mixture",
    "of",
    "text",
    "code",
    "and",
    "arithmetic",
    "every",
    "step",
    "reads",
    "a",
    "window",
    "of",
    "tokens",
    "and",
    "predicts",
    "the",
    "next",
    "one",
    "the",
    "loss",
    "falls",
    "while",
    "the",
    "learning",
    "rate",
    "warms",
    "up",
)

#: Enough lines that the tiny vocabulary sees every word many times.
LINES = 20_000


def build(out: Path) -> tuple[Path, Path, Path]:
    """Write a tokenizer and two token bins; return their paths."""
    out.mkdir(parents=True, exist_ok=True)
    corpus = out / "corpus.txt"
    rng = np.random.default_rng(0)
    corpus.write_text("\n".join(" ".join(rng.choice(WORDS, size=16)) for _ in range(LINES)))

    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.BpeTrainer(
        vocab_size=32_768, special_tokens=["<unk>", "<pad>", "<end>"], show_progress=False
    )
    tokenizer.train([str(corpus)], trainer)
    token = out / "tokenizer.json"
    tokenizer.save(str(token))

    ids = np.asarray(tokenizer.encode(corpus.read_text()).ids, dtype=np.uint16)
    half = ids.size // 2
    train, heldout = out / "train.bin", out / "heldout.bin"
    ids[:half].tofile(train)
    ids[half:].tofile(heldout)
    bytes_per_token = len(corpus.read_text().encode("utf-8")) / ids.size
    for path, count in ((train, half), (heldout, ids.size - half)):
        Path(f"{path}.json").write_text(
            json.dumps(
                {
                    "tokens": int(count),
                    "documents": 1,
                    "dtype": "uint16",
                    "bytes_per_token": round(bytes_per_token, 6),
                }
            )
        )
    return token, train, heldout


def write_config(out: Path, token: Path, train: Path, heldout: Path) -> Path:
    """The smallest config that exercises the real trainer, not a mock."""
    path = out / "repro.toml"
    path.write_text(
        f"""
[model]
layers = 2
d_model = 64
n_heads = 4
n_kv_heads = 2
head_dim = 16
d_ffn = 128
vocab = 32768
seq_len = 64

[data]
train = "{train}"
heldout = "{heldout}"
tokenizer = "{token}"
dtype = "uint16"

[train]
tokens = 20_000
batch = 4
lr = 3e-4
warmup = 0.1
schedule = "wsd"
grad_clip = 1.0
grad_checkpoint = true
seed = 7
out = "{out / "run"}"
eval_batches = 2
eval_every = 5
ckpt_every = 5
bytes_per_token = 4.0
"""
    )
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("/tmp/dormouse-repro"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=5)
    args = parser.parse_args()

    #: The gate runs in a scratch directory that outlives the process, so a second run would find
    #: the previous checkpoint and refuse to start. It owns everything under its own `run` path,
    #: so it clears that instead of asking the caller for a new directory each time.
    previous = args.out / "run"
    if previous.exists():
        shutil.rmtree(previous)
    token, train, heldout = build(args.out)
    config = write_config(args.out, token, train, heldout)
    command = [
        sys.executable,
        "-m",
        "dormouse_train.cli",
        "train",
        "--config",
        str(config),
        "--steps",
        str(args.steps),
        "--device",
        args.device,
    ]
    print(" ".join(command))
    subprocess.run(command, check=True)
    journal = args.out / "run" / "run.jsonl"
    rows = [json.loads(line) for line in journal.read_text().splitlines()]
    steps = [row for row in rows if row.get("kind") == "step"]
    evals = [row for row in rows if row.get("kind") == "eval"]
    print(f"repro ok: {len(steps)} steps, {len(evals)} evals, artifact {journal}")


if __name__ == "__main__":
    main()

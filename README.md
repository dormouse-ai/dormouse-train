# dormouse-train

Training engine for dormouse models: PyTorch, Python 3.13, uv. One config, one journal,
one checkpoint per run, and a gate for every mechanism that claims to be on.

The shipped model is a hybrid: 14 Kimi Delta Attention layers and 4 grouped-query
attention layers, a second pass over the middle of the stack, ternary weights with a
low-rank FFN, 32k BPE, 8k context, about 75M parameters. The engine trains it on one 16 GB
consumer GPU at ~23k tokens/s.

## Quick start

```bash
uv sync --extra dev        # needs ../core and ../dormouse-kernels checked out beside this repo
make repro                 # synthetic corpus, five real optimizer steps, one eval, CPU
make check                 # ruff, format, mypy, file-size, anti-slop, pytest + coverage
```

`make repro` builds a 32k tokenizer from synthetic text, packs it into the same `uint16`
bins the real runs use, and runs the CLI on it, so the engine can be exercised without a
dataset. It writes to `/tmp/dormouse-repro`.

Training a real run:

```bash
PYTHONPATH=src:../core/src:../dormouse-kernels/src ../app/.venv-cuda/bin/python \
  -m dormouse_train.cli train --config configs/train_100m_tsct.toml
PYTHONPATH=src:../core/src:../dormouse-kernels/src ../app/.venv/bin/python \
  -m dormouse_train.cli health --dir runs/tsct_scratch    # step age, checkpoint age, exit 1 when stale
```

## What is in the box

| area | pieces |
|---|---|
| model | `gqa`, `kda`, `csa`, `hca`, `loops`, `mod`, `mor`, `tsct` (low-rank + ternary), `fused` Triton path |
| data | `TokenBin` / `SFTBin` memmap windows, `minhash` near-duplicate dedup, `manifest` and `eos` invariants, `dorm doctor` |
| train | WSD/cosine schedules, gradient accumulation, gradient checkpointing, CUDA graph of a whole step, NaN guard, atomic checkpoints, `health` |
| optim | AdamW with decay groups, Muon, 8-bit AdamW, ADana |
| eval | held-out BPB per stream and per source, `tools/bench.py` (MMLU, ARC, HellaSwag, OpenBookQA, GSM8K), `tools/chat_probes.py` |
| post | SFT bins with an assistant mask, `tools/evolve.py` verifier-driven self-evolution, EGGROLL utilities |

## Invariants the engine enforces

- Every enabled mechanism must report a counter, or the run refuses to start. A flag that
  is on and silent is a bug, not a default.
- A non-finite loss never enters the optimizer state: the eager path skips the update, the
  captured graph scrubs and masks the gradients.
- A fresh run refuses a directory that already holds a checkpoint or a journal with steps.
- A checkpoint loads with `weights_only=True`; the config travels as plain data.
- `dorm doctor` refuses a corpus whose manifest disagrees with the file, whose documents
  are not terminated, or whose shares do not sum to one.

## Layout

```
src/dormouse_train/{model,data,train,optim,eval,posttrain}
tools/          benchmark, eval, data builders, one-off studies
configs/        every run is a TOML; the model geometry lives here, not in code
deploy/         systemd units and the health script
paper/          the technical report (LaTeX + figures)
```

Boundaries: `data` never imports `model`, `model` never imports `train`, `train` never
imports `posttrain`. `core` and `kernels` are dependencies only. One public class per
module; a second one requires `__concepts__`.

## Status

Pretraining, the CUDA-graph path, ternary weights and the benchmark suite are measured; the
post-training stages (DPO, RLVR, retrieval) are implemented in parts and not yet validated
end to end. Numbers live in the journal and in `CHANGELOG.md`, never in prose alone.

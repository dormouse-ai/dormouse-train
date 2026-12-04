# Changelog

All notable changes to `dormouse-train`. Format follows Keep a Changelog; versions are
tagged on `main`.

## [0.1.1] — 2026-12-04

### Added

- `cuda_graph` for ternary weights: the straight-through count is measured once during
  capture and reported per replay, which is exact by construction. Measured on a 74M
  ternary model: 0.566 → 0.356 s/step, 14.5k → 23.0k tokens/s.
- `tools/repro.py` and `make repro`: a synthetic 32k-BPE corpus, five real optimizer steps
  and one eval on CPU, so a stranger can run the engine without our data.
- `dorm-train health --dir RUN`: newest step, its age, tokens per step, checkpoint step;
  exit 1 when the journal stops moving. Shipped with a systemd timer in `deploy/`.
- `python -m dormouse_train.data.minhash`: MinHash near-duplicate dedup, 4.5 ms per
  10k-character document, wired into the pretrain builder behind `--dedup-minhash`.
- `tools/bench.py`: one benchmark suite (MMLU, ARC-Easy, HellaSwag, OpenBookQA by option
  log-probability; GSM8K by generated answer) with one prompt renderer for every model.
- `tools/evolve.py`: verifier-driven self-evolution round (sample, check, keep passes,
  fine-tune on them).
- Packaging metadata: license, authors, classifiers, URLs, `dorm-train` console script.

### Changed

- A checkpoint now loads with `weights_only=True`: the config travels as plain data, so a
  shared `.pt` cannot execute code.
- Checkpoints are written every 2k steps instead of 5k, and the completed step is stamped
  beside the file through a temporary and a rename.
- `optim/__init__.py` re-exports only the names the trainer and tools import.

### Fixed

- A non-finite loss no longer enters the optimizer moments: the eager path zeroes the
  gradients, skips the update and reports `nan_guard`; the graph path scrubs gradients and
  scales them by a device-side finite mask, because a replay cannot branch.
- A fresh run refuses to start over a live run directory, and refuses a journal that holds
  steps but no checkpoint.
- `--init-from` together with `--resume` is refused instead of silently overwriting the
  warm start.
- A resume from an eager checkpoint into the graph path rebuilds the device learning-rate
  tensor instead of failing.

## [0.1.0] — 2026-12-03

First tagged engine: config, token bins, GQA/KDA/CSA/HCA blocks, loops, Muon, 8-bit
AdamW, ADana, SFT bins, BPB evaluation, CUDA graphs, file-size and anti-slop gates.

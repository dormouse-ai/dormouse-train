# dormouse-train

Training engine for dormouse models: PyTorch, Python 3.13+, uv. One TOML config, one run
journal, one checkpoint per run, and a counter for every mechanism that claims to be on.

The released model is `configs/masterpiece.toml`: three shared blocks (KDA, KDA, GQA;
`d_model=768`) run for 12 passes over a skip-free loop, and every pass is supervised. After
the loop, 32 rank-32 delta experts add capacity through routing. Weights are ternary, the
FFN is stored as a rank-256 factor pair, and the token table is stored as a rank-128 factor
pair. That is 17,787,075 parameters, 7.44 MB at two bits per weight, a 2,048-token context
and a 32,768-token vocabulary. Depth is shared, not stacked.

## Quick start

The engine imports `dormouse-core` from a sibling checkout. Clone it beside this repository
before installing:

```bash
git clone https://github.com/dormouse-ai/dormouse-core ../core
make install
make repro
make check
```

`make install` runs `uv sync --extra dev` and installs the `dorm-train` console script.

`make repro` builds a 32,768-token BPE from synthetic text, packs it into the same `uint16`
bins the real runs use, and runs five optimizer steps and one eval on CPU in about 20
seconds. It writes to `/tmp/dormouse-repro`, so it needs no dataset and no GPU.

`make check` is the gate: file-size ratchet, anti-slop AST scan, ruff, format, mypy, and
pytest with an 80% coverage floor.

The fused Triton path lives in the separate `dormouse-kernels` repository and is optional.
Without it the engine runs the eager path and the kernel tests skip. With access, clone it
at `../dormouse-kernels` and run `make install-kernels`.

## Training

```bash
dorm-train plan   --config configs/masterpiece.toml
dorm-train doctor --config configs/masterpiece.toml
dorm-train train  --config configs/masterpiece.toml
dorm-train health --dir runs/masterpiece
dorm-train eval   --config configs/masterpiece.toml
```

The shipped configs point `[data]` at our token bins. Replace those paths before a run.
`train --resume` continues from `ckpt.pt`; `train --steps N` caps the run at an absolute
step count. `health` exits 1 when the journal stops moving.

## Invariants the engine enforces

- File-size ratchet: no source file above 600 lines, and no file above 10 baseline lines may
  grow more than 20%.
- Anti-slop AST gate: the training path may not call `.item()` or touch `data_ptr`, both of
  which serialize a step. Tests and tools are exempt.
- Coverage floor: `make check` fails below 80% statement coverage of `dormouse_train`.
- Model file budget: `train.max_file_mb` builds the model and refuses the run when its
  quantised file would exceed the budget, before the first step.
- NaN firewall: a non-finite loss never reaches the optimizer. The eager path skips the
  update; the captured CUDA graph decides finiteness before scrubbing gradients, then masks
  the update to zero.
- Safe checkpoints: `ckpt.pt` loads with `torch.load(..., weights_only=True)`. The config
  travels as plain data, and an unknown schema version is refused with a migration hint.
- Counter or refuse: every enabled mechanism must report a counter, or the run does not
  start. A flag that is on and silent is a bug.

## What this does not do

- No distributed training, FSDP, or multi-node path. One process, one GPU (or CPU).
- No inference server, export format, or serving runtime. `ckpt.pt` is a training
  checkpoint, not a release artifact.
- Post-training is partial. SFT has a masked loss, but DPO, RLVR, and retrieval are not
  validated end to end. The last SFT checkpoint scored at chance on MMLU, ARC-Easy,
  HellaSwag, and OpenBookQA and did not emit EOS; the benchmark tools measure, they do not
  establish capability.
- No claim of beating a larger model at equal FLOPs. At equal FLOPs a 96-layer stack beat
  8 loop passes, 1.487 against 1.507 BPB. The loop's case is equal file size. The numbers
  and their limits are in `docs/ARCHITECTURE.md`.
- GPU tests need a CUDA card. `make check` runs the CPU suite and skips the `gpu` marker.

## Layout

```
src/dormouse_train/model      blocks, loop, delta experts, ternary and FP4, patching
src/dormouse_train/data       token bins, manifests, EOS, MinHash, SFT
src/dormouse_train/train      step, CUDA graph, checkpoint, health
src/dormouse_train/eval       BPB, verifier, abstention
src/dormouse_train/optim      AdamW, Muon, 8-bit AdamW, ADana
src/dormouse_train/posttrain  SFT and self-evolution entry points
configs/                      one TOML per run; geometry lives here, not in code
tools/                        reproduction, benchmarks, one-off studies
docs/ARCHITECTURE.md          measured numbers and what they do and do not support
```

Boundaries: `data` never imports `model`, `model` never imports `train`, `train` never
imports `posttrain`. `dormouse-core` and `dormouse-kernels` are dependencies only. One
public class per module; a second one requires `__concepts__`.

## License

Apache-2.0. See `LICENSE`, `NOTICE`, `CITATION.cff`, `CONTRIBUTING.md`, and `SECURITY.md`.

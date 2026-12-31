# AGENTS.md - dormouse-train

Practice for agents working in this repository (v3 branch).

## Worktree per task, never the main tree

One agent, one worktree. Create it from the current mainline branch; do not edit another
agent's files in a shared tree. If a file is already modified by someone else, stop and
report. One logical change per branch; max three hyphenated words in the name.

## Setup

`dormouse-core` is a sibling checkout (`../core`); `dormouse-kernels` is optional and
lives at `../dormouse-kernels`. From a fresh checkout:

```bash
git clone --depth 1 --branch v0.1.0 https://github.com/dormouse-ai/dormouse-core ../core
make install          # uv sync --frozen --extra dev
make repro            # CPU reproduction, /tmp/dormouse-repro
```

`make install-kernels` syncs `--extra kernels` for the fused Triton path. `make smoke`
runs a 20-step smoke on `configs/train_100m_gqa.toml`. The console script is
`dorm-train` (`python -m dormouse_train.cli`), commands: `plan`, `smoke`, `doctor`,
`preflight`, `train`, `health`, `eval`.

## The one gate

`make check` must be green; no merge with a red gate. It runs, in order:

1. `bash tools/file-size.sh` (660-line cap, 120% growth ratchet)
2. `.venv/bin/python tools/anti_slop.py` (no `.item()` / `data_ptr` in `src/`)
3. `.venv/bin/python -m ruff check .`
4. `.venv/bin/python -m ruff format --check .`
5. `.venv/bin/python -m mypy src` (strict)
6. `.venv/bin/python -m pytest -q --cov=dormouse_train --cov-report=term-missing`
   (coverage floor 80, `pyproject.toml`)
7. `.venv/bin/python tools/repro.py --out /tmp/dormouse-repro`

Individual checks: `ruff check .`, `ruff format --check .`, `mypy src`, `make test`
(`pytest -q`). GPU tests are marked `gpu` (`pytest -m gpu`) and need CUDA; CI runs them
only when `vars.GPU_RUNNER_ONLINE == 'true'`. Do not weaken, delete, or skip a test to
make the gate green.

## Structure

- `src/dormouse_train/model`: KDA, MSA2, GQA, AttnRes, MoE/latent, lowbit/quant,
  actstore, decode, KV codec, loops, bits.
- `src/dormouse_train/train`: step, CUDA graph, checkpoint, health, resume, identity.
- `src/dormouse_train/data`, `eval`, `optim`, `posttrain`, `conveyor`, `tools`.
- `configs/`: shipped TOML configs; `configs/archive/` holds old research sweeps.
- `research/`: experiment reports and JSON artifacts; `docs/`: architecture and state.
- `tests/`: pytest suite. Boundaries: `data` never imports `model`, `model` never
  imports `train`, `train` never imports `posttrain`; one public class per module, a
  second needs `__concepts__`.

## Measurements before claims

Every number in docs or `research/` carries its journal or report path. A claim without
a path is deleted. State verdicts honestly: FAIL / NO-GO stay in the docs. A checkpoint
from a dirty tree is not reproducible; do not claim a green result from a dirty tree
without saying so. `runs/`, checkpoints, token bins and logs are not committed.

## Release is a tag, not a commit

`tools/tag-release.sh` commits only version and changelog, then pushes only the tag.
One change per commit, Conventional Commits (`type(scope): summary`); stage the reviewed
files explicitly, never `git add .`. No push or history rewrite without approval.

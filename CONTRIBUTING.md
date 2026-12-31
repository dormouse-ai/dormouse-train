# Contributing

## Setup

Clone the public dependency beside this repository, then install and run the reproduction:

```bash
git clone https://github.com/dormouse-ai/dormouse-core ../core
make install
make repro
make check
```

The fused Triton path lives in `dormouse-kernels`, a separate repository. It is optional.
Without it the engine uses the eager path and the kernel tests skip. With access, clone it
at `../dormouse-kernels` and run `make install-kernels`.

## Gates

`make check` must pass before a pull request. It runs:

- `tools/file-size.sh`: source files stay under 600 lines and under 120% of their recorded
  baseline.
- `tools/anti_slop.py`: no `.item()` or `data_ptr` in the training path.
- `ruff check`, `ruff format --check`, and strict `mypy`.
- `pytest` with an 80% coverage floor.
- `tools/repro.py`: synthetic CPU reproduction (5 optimizer steps and one eval).

Do not weaken, delete, or skip a test to make a gate pass. If a test encodes a wrong
invariant, fix the code or the test and explain why in the commit. A raised limit, a blanket
`# noqa`, or a skipped test is a review blocker.

## Changes

One change per commit, in Conventional Commits form (`type(scope): summary`). Do not commit
`runs/`, token bins, checkpoints, or other data. The repository ignores them; keep it that
way. Do not change a hyperparameter, a checkpoint layout, or training behaviour without a
measured reason in the commit message.

## License

By contributing, you agree that your contribution is licensed under Apache-2.0, the license
in `LICENSE`.

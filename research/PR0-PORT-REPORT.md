# PR0 port report — replay + gate prerequisite for PR1 (2026-12-12)

Worktree `/home/sehaxe/dormouse2/wt/pr0-replay-gate`, branch
`prereq/replay-gate` off `origin/main@946c54f`. Nothing committed,
staged, or pushed. Main tree (`config-budget@f9c22f5`, dirty) untouched
except this report.

## Source commit

`git show --stat 4962a6a` (train repo): 2 files, 243 insertions —
`src/dormouse_train/data/replay.py` (77 l.) and
`src/dormouse_train/train/gate.py` (166 l.). Not an ancestor of
`origin/main`; `origin/main` is an ancestor of it. The commit itself
contains no unrelated hunks. The `main..4962` diff additionally shows
`.github/workflows/*` changes from the parent lineage, not from
`4962a6a`; those were not ported.

Blocker reproduced on clean worktree before porting:
`ModuleNotFoundError: No module named 'dormouse_train.data.replay'`
at `src/dormouse_train/train/trainer.py:30`.

## Correction to the extension premise (trainer gate usage)

Clean `origin/main` `trainer.py` already contains the gate/replay
usage: imports at `:30` (`ReplayMix`) and `:40` (`BaseGate`), gate
construction from `config.train.gate_every`/`config.data.base_heldout`
at `:296-313`, `gate.start(...)` at `:313`, `ReplayMix(...)`
construction at `:420-424`, and `gate.check(done, journal)` in the
loop at `:653-654`. `git diff origin/main f9c22f5 -- trainer.py` has
zero added/removed lines matching `BaseGate|gate_every|base_heldout|
ReplayMix|replay_fraction`: that seam is identical on main and HEAD.

The dirty main-tree trainer (`git diff f9c22f5`, 721+/602−) is a
whole-`run()` restructure (journal buffering, indentation); its gate
construction is byte-identical to HEAD/main modulo indentation. None
of it was ported.

The only main→HEAD trainer change in the replay/gate seam, and the
only trainer hunk ported here:

- `src/dormouse_train/train/trainer.py` (+3/−1): pass
  `counters=counters` to `ReplayMix(...)` (the HEAD replay module's
  counter wiring; without it `replay_rows`/`replay_loss_mass` never
  count) and update the adjacent `sft_mask` counter `why` text to
  match supervised-replay semantics.

## Files ported

| File | Lines | Source |
|---|---|---|
| `src/dormouse_train/data/replay.py` | 96 (new) | `f9c22f5` — see deviation below |
| `src/dormouse_train/train/gate.py` | 166 (new) | `4962a6a`; verified identical in `f9c22f5` |
| `src/dormouse_train/config.py` | +15 | `f9c22f5` fields `DataConfig.replay/replay_fraction/base_heldout`, `TrainConfig.gate_every` |
| `src/dormouse_train/config_load.py` | +6 | `f9c22f5` loader lines for the same four keys |
| `src/dormouse_train/config_validate.py` | +31 | `f9c22f5` validation block after the `data.kind` check |
| `src/dormouse_train/train/trainer.py` | +3/−1 | `f9c22f5` hunk above |
| `tests/test_replay.py` | 141 (new) | `f9c22f5` |
| `tests/test_base_gate.py` | 84 (new) | `f9c22f5` |
| `tests/test_config.py` | +43/−1 | hand-added: `data` param on `write_config` + 3 tests pinning the four loader lines and two refusals (no upstream test covers the new keys) |

Total vs `origin/main`: tracked 98 insertions / 2 deletions (5 files)
plus 487 lines of new files = 585 insertions, 2 deletions, 9 files.

Deviation, stated plainly: `replay.py` is the `f9c22f5` version
(96 l.), not the `4962a6a` version (77 l.). The 4962 version masks
replay rows to 0, which HEAD's own test and docstring record as a
bug ("a zero mask made the SFT mean ignore them"); `76a9f5f` fixed it
to supervised rows (mask 1, fraction `(0, 1]`, optional counters).
`test_replay.py` pins the fixed semantics, so porting 4962's file
with HEAD's test cannot pass. If the manager wants byte-exact
`4962a6a`, revert this one file (−19 l.) and drop `test_replay.py`'s
mask/counter assertions. Related wart preserved from HEAD and flagged
for debuggers: config validation refuses `replay_fraction >= 1.0`
while `ReplayMix` allows `1.0`; also the `replay_fraction` field
comment in `config.py` was reworded to supervised wording (HEAD's
comment still says "mask marks those rows unsupervised").

Conflicts resolved: none. All insertions anchored on identical
context in `origin/main`.

## Verification (worktree, CPU, threads ≤ 4, no GPU)

Invocation used for every run below (worktree has no `.venv`; the
main-tree venv python is used with worktree `src` first on
`PYTHONPATH` — this is also the fix for the earlier 5
`dormouse_core.counters` import errors, which were an environment
mistake — `dormouse_core` lives in `/home/sehaxe/dormouse2/core/src`,
not under the worktree):

```
cd /home/sehaxe/dormouse2/wt/pr0-replay-gate
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
PYTHONPATH=/home/sehaxe/dormouse2/wt/pr0-replay-gate/src:/home/sehaxe/dormouse2/core/src \
/home/sehaxe/dormouse2/train/.venv/bin/python ...
```

Import proof:

```
core counters: /home/sehaxe/dormouse2/core/src/dormouse_core/counters.py
trainer: /home/sehaxe/dormouse2/wt/pr0-replay-gate/src/dormouse_train/train/trainer.py
Trainer OK: Trainer | ReplayMix: ReplayMix | BaseGate: BaseGate
```

Validator proof (inline TOML load, `gate_every=50`,
`replay_fraction=0.1`, `kind="sft"`):

```
LOADED gate_every=50 replay_fraction=0.1 base_heldout=base.bin replay=replay.bin
EMPTY-BASE LoudError: train.gate_every > 0 needs data.base_heldout. Escape: ...
```

Tests (same invocation, `-q`):

- `tests/test_replay.py tests/test_base_gate.py tests/test_config.py
  tests/test_freeze.py` → **93 passed, 0 failed, 0 skipped**,
  exit 0 (5 replay + 4 base-gate + 74 config incl. 3 new + 10 freeze).
- `tests/test_trainer.py` → **14 passed, 4 failed, 0 skipped**:
  `test_a_signalled_stop_saves_and_journals_the_signal`,
  `test_resume_continues_the_same_trajectory`,
  `test_resume_drops_steps_the_journal_already_recorded`,
  `test_a_resume_restores_the_gradient_clip`. All resume/checkpoint
  trajectory assertions in pretrain paths (`gate_every=0`, no replay).
  A/B proof they are not PR0-caused: with `trainer.py` reverted to
  `origin/main` (hunk saved to a patch, then reapplied) the same four
  fail (`FFFF`). On clean `origin/main` they were unreachable —
  `test_trainer.py` could not even collect without `data/replay.py`.
  They belong to the PR1 checkpoint/resume scope, not PR0.
- Ruff: new files, `config_load.py`, `trainer.py`, `test_config.py`
  clean (`check` + `format --check`). Pre-existing on clean main,
  verified in the `infra-pr1` worktree and **not** fixed here:
  `config.py` RUF022 (`__all__` unsorted, `:13`),
  `config_validate.py` I001 (`:1`), `config_load.py` format
  (`loop_pass_signal`, `:376`), `tools/file-size.sh` 19 FAIL files
  (same set as clean main; `trainer.py` 890 l. was already FAIL at 888).
  `tests/test_conventions.py` does not exist on main.
- Mypy: `replay.py gate.py config.py config_load.py
  config_validate.py` → clean. `trainer.py` → 1 pre-existing error at
  `:730` (`gate = gate_stats(...)` assigns `dict[str, float]` to the
  `BaseGate | None` variable) in untouched eval code identical on main.

Mechanism grep over the full diff (tracked + new files):
`step_jepa` 0, `tape` 0, `vision` 0, `search` 0.

## Explicitly NOT included

- HEAD trainer hunks outside the replay seam: `warm_start`,
  `code_identity` journal block, `allow_code_drift` /
  `allow_row_cap_drift` / `config_path` kwargs, `weight_bits_schedule`,
  `quant.set_width`, `code_cache` discard, `weight_bits_for`.
- The dirty trainer restructure (journal `begin`/try-finally, 721+/602−).
- HEAD's `DataConfig.dtype` required-field change (main's
  `dtype: str = "uint16"` default kept).
- The `.github/workflows/*` lineage changes between `origin/main` and
  `4962a6a`'s parent (not in `4962a6a` itself).
- Everything PR1-owned: freeze patterns, `code_identity.py`, CLI
  `--allow-code-drift`, checkpoint drift/`warm_start`, fla pin,
  `uv.lock`.

## Commands for the two debuggers

```
cd /home/sehaxe/dormouse2/wt/pr0-replay-gate
git status --porcelain && git diff --stat origin/main   # 5 tracked files, +98/−2; 4 untracked new files
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=/home/sehaxe/dormouse2/wt/pr0-replay-gate/src:/home/sehaxe/dormouse2/core/src \
  /home/sehaxe/dormouse2/train/.venv/bin/python -c "from dormouse_train.train.trainer import Trainer; print('OK')"
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=/home/sehaxe/dormouse2/wt/pr0-replay-gate/src:/home/sehaxe/dormouse2/core/src \
  /home/sehaxe/dormouse2/train/.venv/bin/python -m pytest tests/test_replay.py tests/test_base_gate.py tests/test_config.py tests/test_freeze.py -q   # expect 93 passed
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=/home/sehaxe/dormouse2/wt/pr0-replay-gate/src:/home/sehaxe/dormouse2/core/src \
  /home/sehaxe/dormouse2/train/.venv/bin/python -m pytest tests/test_trainer.py -q   # expect 14 passed, 4 resume failures (pre-existing, A/B-proven)
/home/sehaxe/dormouse2/train/.venv/bin/ruff check src/dormouse_train/data/replay.py src/dormouse_train/train/gate.py src/dormouse_train/train/trainer.py tests/test_replay.py tests/test_base_gate.py tests/test_config.py
git diff origin/main | grep -ci step_jepa   # expect 0 (also: tape, vision, search)
```

Remaining blockers for PR0 green: none for import/config/gate/replay
scope. The 4 `test_trainer` resume failures and the pre-existing
ruff/mypy/file-size findings on main are outside PR0's diff; PR1 must
not be merged expecting green `test_trainer` until its checkpoint
scope lands.

# PR1 port report — infra freeze/drift/fla-pin (2026-12-12, implementer, uncommitted)

Worktree: `/home/sehaxe/dormouse2/wt/infra-pr1`
Branch: `infra/freeze-drift-allowances` @ `origin/main@946c54f` (no commit, nothing staged)
Prep: `research/PR1-PREPARATION.md`; patches `research/pr1-patches/01-04` applied clean (`git apply --check` + apply, in order).

## Files changed (613 insertions, 10 deletions tracked + 2 new files)

| File | +/− | Note |
|---|---|---|
| `pyproject.toml` | 1/0 | patch 04: `flash-linear-attention>=0.6.1` |
| `uv.lock` | 437/2 | regenerated in worktree (`uv lock`, `--check` ok); 439 changed lines, under the 500 stop threshold |
| `src/dormouse_train/cli.py` | 6/0 | patch 03: `--allow-code-drift` + pass-through |
| `src/dormouse_train/train/freeze.py` | 13/1 | patch 01: `format` gains keystore/loop_gates/step_jepa/tape; new `format_frozen` |
| `src/dormouse_train/train/code_identity.py` | new, 246 l. | patch 02 (stdlib+torch; `tree_sha256`) |
| `src/dormouse_train/train/checkpoint.py` | 69/3 | hand port: import, `__all__` += `warm_start`, `Checkpoint.code`, `save(code=)`, `load(allow_code_drift=True)` drift check, `warm_start()` with dirty keystore/step_jepa allowances. 548 l. total |
| `src/dormouse_train/train/trainer.py` | 8/2 | hand port: `allow_code_drift` kwarg (default False), `self.allow_code_drift`, `warm_start(load(..., allow_code_drift=...))` in build, restore pass-through, start-journal field. 894 l. total |
| `src/dormouse_train/train/resume.py` | 2/1 | hand port: `restore(allow_code_drift=False)` → `load(...)` |
| `tests/test_freeze.py` | 28/0 | 2 tests: keystore + loop_gates `format_frozen` slices |
| `tests/test_checkpoint.py` | 49/1 | `warm_start` import; FACTORED + 4 tests (format head, missing keystore, unexpected key, missing table factor) appended at EOF |
| `tests/test_code_identity.py` | new, 165 l. | HEAD `SMALL`/`tiny_config` minus rowlr `GROWN`; HEAD `test_a_checkpoint_carries_the_code_it_ran`, `test_load_refuses_a_mismatched_tree_unless_allowed`; dirty CLI drift test |

Deferred per prep, absent from diff: trainer identity block + `save(code=)` sites,
`optim/rowlr.py`, preflight command, checkpoint flock/`_read_checkpoint` split and
save-lock/truncate hardening, PR2/PR4 freeze parametrized test, PR5 moe-rank test,
HEAD identity-journal and row-cap tests.

## Deviations from prep

1. **Pre-existing `origin/main` breakage the prep missed (blocker-adjacent).**
   Clean `origin/main@946c54f` cannot import `Trainer`: `train/trainer.py:30`
   imports `..data.replay` and `:40` imports `.gate.BaseGate`, both absent on main
   (added in `4962a6a` on an unmerged branch); main `trainer.run()` also reads
   `config.train.gate_every`, `config.data.base_heldout`, `config.data.replay`,
   `config.data.replay_fraction`, none of which exist in main `config.py`.
   PR1 did not cause or fix this. To verify, the worktree temporarily held
   `data/replay.py` + `train/gate.py` copied from HEAD `config-budget@f9c22f5` and
   2 temporary config fields with HEAD defaults; all were reverted/removed after
   the test runs below. The PR1 diff contains none of them.
   Debuggers must restore the shims to run `test_freeze.py`/`test_code_identity.py`
   in this worktree (commands below). Manager decision needed: fix main on its own,
   or accept PR1 CI inheriting the breakage.
2. `Checkpoint.code` placed after `rng` per prep (HEAD has it before `rng`);
   defaulted field, ordering inert.
3. `load()` drift check adapted to main's inline load (no flock/`_read_checkpoint`
   split, per prep). HEAD docstring's flock paragraph dropped.
4. `test_code_identity.py` docstring trimmed (row-clamp sentence removed; rowlr deferred).

## Test results (CPU, worktree venv, `uv run --no-sync`)

With temporary shims (deviation 1), full targeted run green:

```
command: uv run --no-sync python -m pytest tests/test_freeze.py tests/test_code_identity.py tests/test_checkpoint.py -q
output: ................................ [100%]        (exit 0)
counts: test_freeze.py 12 collected, test_code_identity.py 3, test_checkpoint.py 17; total 32 passed, 0 failed
```

Without shims (exact PR1 diff on clean main), as debuggers will first see it:

```
command: uv run --no-sync python -m pytest tests/test_freeze.py tests/test_code_identity.py tests/test_checkpoint.py -q
output: ModuleNotFoundError: No module named 'dormouse_train.data.replay' ... ERROR test_freeze.py, ERROR test_code_identity.py (collection); test_checkpoint.py alone: 17 passed [100%]
```

The CLI drift test's refusal half works even unshimmed (`checkpoint: code drift
accepted: ...` printed on the allowed arm before dying on missing `gate_every`).

Ruff on touched files:

```
command: uv run --no-sync ruff check <9 touched files>
output: All checks passed!
command: uv run --no-sync ruff format --check <9 touched files>
output: 1 file would be reformatted (checkpoint.py:212 mkstemp wrap), 8 already formatted
note: clean origin/main checkpoint.py fails the same check (verified via stdin, exit 1) — pre-existing, left untouched.
```

Mypy (`uv run --no-sync mypy src`, with shims): `Found 20 errors in 8 files`.
None on PR1-added lines. Breakdown: `train/checkpoint.py:146,154`
`cuda.is_initialized` untyped-call (pre-existing main code; HEAD's cast deferred);
`train/trainer.py` 5 errors all pre-existing config mismatches
(`DataConfig.replay`/`replay_fraction` attr-defined ×4, `gate` assignment ×1);
remaining 13 in untouched files (`data/sft.py`, `model/*`, `tools/serve_openai.py`).
Without shims mypy additionally errors on the missing replay/gate imports (main breakage).

File-size ratchet: `bash tools/file-size.sh` → 19 FAIL files, identical set to
clean `origin/main` (prep-measured). Counts rose as predicted:
`train/checkpoint.py` 482→548, `train/trainer.py` 888→894. No new failing file.
`make check` not run to completion (unchanged pre-existing red; not worsened).

## Entanglement warnings for debuggers

- PR1-written checkpoints carry no `code` stamp (trainer identity block deferred),
  so drift refusal fires only on externally stamped checkpoints. `load()` default
  is `allow_code_drift=True`; `Trainer` default is False. Audit direct `load()` callers.
- `warm_start` `step_jepa.*` allowance and freeze `step_jepa.`/`tape.` patterns are
  inert on main (no such modules); they must not be "fixed" into requiring PR4.
- `checkpoint.py:212` ruff-format failure and the 20 mypy errors are pre-existing on
  main; do not let PR1 absorb reformats or the `_CUDA_INITIALIZED` cast (hardening PR).
- fla pin pulls 437 lockfile lines incl. transformers/typer — `deps.yml` review per prep.
- Shim files (`data/replay.py`, `train/gate.py`, 2 config fields) are NOT in the diff;
  if a debugger finds them absent, that is deviation 1, not a port omission.

## Exact next commands for debuggers

```bash
cd /home/sehaxe/dormouse2/wt/infra-pr1
git diff --stat && git status --porcelain        # expect 9 modified + 2 new, nothing staged
# restore verification shims (deviation 1; remove again before any commit):
git -C /home/sehaxe/dormouse2/train show HEAD:src/dormouse_train/data/replay.py > src/dormouse_train/data/replay.py
git -C /home/sehaxe/dormouse2/train show HEAD:src/dormouse_train/train/gate.py > src/dormouse_train/train/gate.py
# + add DataConfig.base_heldout and TrainConfig.gate_every (HEAD defaults) to config.py
uv run --no-sync python -m pytest tests/test_freeze.py tests/test_code_identity.py tests/test_checkpoint.py -q
uv run --no-sync ruff check src/dormouse_train/train/checkpoint.py src/dormouse_train/train/trainer.py src/dormouse_train/train/resume.py src/dormouse_train/train/freeze.py src/dormouse_train/train/code_identity.py src/dormouse_train/cli.py tests/test_freeze.py tests/test_checkpoint.py tests/test_code_identity.py
bash tools/file-size.sh   # expect the same 19 FAIL files as clean main
```

Suggested angles: (1) drift semantics — defaults, journal field, `load()` callers,
PR1-no-stamp consequence; (2) scope/entanglement — diff contains only prep's minimal
list, inert patterns stay inert, shims/pre-existing reds not smuggled in.

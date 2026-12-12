# PR1 debugger 2 — scope purity, entanglement, regression risk (2026-12-12, read-only)

Worktree `/home/sehaxe/dormouse2/wt/infra-pr1`, branch
`infra/freeze-drift-allowances` @ `origin/main@946c54f` + uncommitted diff.
Angle only: scope/entanglement/regression. Drift semantics not covered (debugger 1).

## Verdict: ISSUES (scope clean, one pre-existing entanglement blocker)

Scope purity: PASS. Entanglement: BLOCKER, pre-existing on `origin/main`, not
caused by PR1. PR1 as constituted cannot be independently green on clean main.

## Scope diff vs prep (`PR1-PREPARATION.md` minimal list, pipeline §3)

Initial `git status --porcelain` in this audit: exactly 9 modified + 2 new,
nothing staged, `git diff --stat` 613+/10− tracked — matches the port report
table line for line. Every hunk maps to a prep item:

| Prep item | Diff evidence |
|---|---|
| freeze patterns + `format_frozen` | `train/freeze.py` +13/−1: `keystore./loop_gates./step_jepa./tape.` regex strings only |
| new `train/code_identity.py` | untracked, 246 l. (patch 02) |
| cli `--allow-code-drift` | `cli.py` +6/0, parser + pass-through only |
| fla pin | `pyproject.toml` +1/0 |
| checkpoint hand port | `checkpoint.py` +69/−3: import, `__all__`, `code` field, `save(code=)`, drift check in `load()`, `warm_start()` |
| trainer hand port | `trainer.py` +8/−2: kwarg, journal field, `warm_start(...)` in build, restore pass-through |
| resume | `resume.py` +2/−1 |
| tests | `test_freeze.py` +28 (2 tests), `test_checkpoint.py` +49/−1 (FACTORED + 4 tests), new `test_code_identity.py` 165 l. (3 tests) |

- Mechanism code: none. No tape/IVF/JEPA/TSCT/vision code; only inert
  `step_jepa.`/`tape.` prefix strings in freeze patterns and `warm_start`
  allowances, exactly as prep item 1/5 prescribes. Deferred items verified
  absent: no `train/preflight.py`, no `optim/rowlr.py`, no trainer identity
  block (`code_identity(` count in trainer.py/cli.py = 0), no flock.
- Drive-by edits: none found. Checkpoint `code` field placement after `rng`
  and the trimmed test docstring are the port report's stated deviations 2/4.
- Formatting churn: none over threshold. Largest touched file is
  `checkpoint.py` (+69 additive substantive); no file carries >50 lines of
  format-only churn. The one-line import rewrap in `test_checkpoint.py` is
  tied to adding `warm_start`.
- Minor scope nit (prep-faithful, not a violation): `code_identity()`
  (`code_identity.py:206-246`) plus `_extensions/_package_dir/_project_roots/
  _canonical` have no caller in PR1 — only `tree_sha256` is imported
  (`checkpoint.py:32`). About 40 l. dead until the identity PR. Trimming them
  would deviate from prep patch 02; flag for manager, severity low.

## Entanglement: PR1 is not independently green on clean `origin/main` (blocker)

Verified in the initial (unshimmed) worktree state of this audit: `git status`
showed no `data/replay.py`, no `train/gate.py`, no `config.py` change;
`ls` on both paths failed; `git ls-tree origin/main` lists neither file.
Import chain on clean main:

- `train/trainer.py:30` `from ..data.replay import ReplayMix`,
  `train/trainer.py:40` `from .gate import BaseGate` — both modules absent.
- `cli.py:22` imports `Trainer` → `tests/test_code_identity.py:21` imports `cli`.
- `tests/test_freeze.py` imports `Trainer` → collection error unshimmed.
- `Trainer.run()` also reads `config.train.gate_every` (`trainer.py:302`),
  `config.data.base_heldout` (`:303,311`), and on the SFT path
  `config.data.replay_fraction`/`config.data.replay` (`:419-429`) — none exist
  in main `config.py`.

Exact missing pieces (all present on `config-budget@f9c22f5`, none on main):

1. `src/dormouse_train/data/replay.py` — 77–96 l. depending on version.
2. `src/dormouse_train/train/gate.py` — 166 l.
   (1+2 already committed as `4962a6a` "data: add the SFT replay mix and the
   base gate HEAD already imports", 243 insertions; ancestor of `f9c22f5`,
   not of `origin/main`.)
3. `DataConfig.replay`, `DataConfig.replay_fraction`, `DataConfig.base_heldout`
   (`f9c22f5:config.py:449,452,455`) + `TrainConfig.gate_every` (`:555`),
   plus their loader lines in `config_load.py` (HEAD parses all four).

Severity: high for CI (collection errors in `test_freeze.py` /
`test_code_identity.py`, `Trainer` unimportable), zero as a PR1 defect — clean
`origin/main@946c54f` is already broken; PR1 neither caused nor worsened it.
`tests/test_checkpoint.py` is unaffected (imports checkpoint/config/model only).

Recommendation: land a prerequisite PR first, do not fold into PR1. `4962a6a`
plus the 4 config fields and loader lines (~260 l. total) is already authored
as a standalone fix whose stated purpose is "so main is importable"; merging
it first costs one small review and keeps PR1's scope pure (folding an
SFT-replay/gate mechanism into an infra freeze/drift PR breaks the one-logical-
change rule). Note the port's 2-field temporary shim (`base_heldout`,
`gate_every`) is enough for non-SFT test paths only; a real prerequisite must
include `replay`/`replay_fraction` or the SFT branch at `trainer.py:419` still
raises `AttributeError`.

Concurrent-state note: during this audit (22:01 local) debugger 1 restored
temporary shims into the same worktree (`replay.py`, `gate.py`,
`config.py` +2 fields marked `TEMP SHIM (debugger1) revert`). My shimmed-state
test results below are from that state and are labeled as such; the unshimmed
verdict rests on the initial status/ls evidence above. The shims are not part
of the PR1 diff and must not be committed with PR1.

## uv.lock verdict: clean, fla-only

`uv.lock` 437+/2− decomposed by parsing old vs new TOML: 18 packages added
(`flash-linear-attention 0.6.1`, `fla-core 0.6.1`, and transitives:
transformers 5.27.1, typer, rich, pydantic, einops, kernels, safetensors,
regex, tomlkit, annotated-doc/types, markdown-it-py, mdurl, shellingham,
typing-inspection), 0 removed, 0 version changes to existing packages. The
only modified entry is root `dormouse-train` metadata (new dependency plus
marker re-emission, which accounts for the 2 deleted lines). No accidental
upgrades.

- `uv lock --check` → exit 0.
- `uv sync --frozen --extra dev --dry-run` → exit 0, "Would make no changes"
  (venv already satisfies the new lock; `fla 0.6.1` / `transformers 5.27.1`
  present in site-packages, the import is `fla.ops.parallax`, lazy at
  `model/parallax.py:98`). Full non-dry sync not run; dry-run is the check
  stated here.

## Regression risk: tests I ran myself

- `uv run --no-sync python -m pytest tests/test_checkpoint.py -q` → 17 passed
  (matches port report post-revert count; this file runs unshimmed).
- Shimmed state only (debugger-1 shims present, see note above):
  `tests/test_freeze.py tests/test_code_identity.py -q` → 15 passed (12 + 3).
- Import smoke (shimmed): `checkpoint`, `freeze`, `code_identity`, `resume`,
  `cli`, `trainer` all import; `freeze.PATTERNS` includes `format_frozen`.
  Unshimmed, `trainer`/`cli`/`test_freeze`/`test_code_identity` fail at the
  missing imports listed above.
- File-size ratchet in worktree: `bash tools/file-size.sh` → 19 FAIL files,
  same set as clean main per prep/port (checkpoint 548, trainer 894 still
  FAIL for pre-existing reasons; `code_identity.py` 246 new but under cap;
  `cli.py` 176 ok). No new failing file. Script exit 1 is pre-existing.
- `load()` signature change is keyword-only with default `True`
  (`checkpoint.py` load), so existing positional callers are unaffected;
  semantics of the default are debugger 1's angle.

## New files vs repo conventions

- `code_identity.py` (246 l.): zero public classes, functions only — the
  one-public-class-per-module rule (second class needs `__concepts__`) is
  satisfied trivially. Placement in `train/` matches the `.code_identity`
  import from `checkpoint.py:32`. No duplicate tree-hash utility exists on
  main (`git grep HEAD` for `tree_sha256`/`ls-tree`/`ls-files` in `src/`:
  none; `corpus_stamp` and `selfmod.digest` hash different domains).
  One minor duplication: `_canonical` (`code_identity.py:161`) re-implements
  `checkpoint._plain` (`checkpoint.py:306`) plus dataclass handling — ~10 l.,
  inside the currently-unused `code_identity()` path. Nit, not a blocker.
- `test_code_identity.py` (165 l.): 3 tests, `SMALL`/`tiny_config` helpers
  copied trimmed per prep; no deferred identity-journal or row-cap test
  present (verified by reading the file).

## Bottom line for the manager

PR1 diff is scope-pure and prep-faithful. Do not merge it onto main expecting
green CI until the prerequisite (4962a6a + 4 config fields + loader, ~260 l.)
lands; then PR1 needs no changes. Remove debugger-1 TEMP shims from the
worktree before any commit.

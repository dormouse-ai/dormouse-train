# PR1 preparation — infra freeze/drift/fla-pin (2026-12-12, prep only)

No commits, no staging, no push, no worktree created by this prep.
Verified read-only: HEAD `config-budget@f9c22f5`, `origin/main@946c54f`
(30 ahead, 0 behind, unchanged during prep). Inventory baseline was
158 dirty entries (`research/PR-PIPELINE.md:13`); tree is now 197-198
(41 tracked-modified + 156 untracked) — concurrent work is landing in
this tree, recheck `git status --porcelain | wc -l` before porting.

Verdict up front: pipeline §3's PR1 file list is NOT cherry-pickable
as written (see Deviations). With the minimal port below it is
self-contained. Manager ports in a worktree, then 2 debuggers verify;
this prep does not self-certify.

## Patches already generated (apply clean on origin/main)

`research/pr1-patches/` — generated with read-only `git diff`, then
dry-run verified against an extracted `origin/main` tree
(`/tmp/opencode/pr1-main-check`, `patch -p1 --dry-run`):

| Patch | Source | Lines | Dry-run |
|---|---|---|---|
| `01-freeze.patch` | `git diff origin/main -- train/freeze.py` (HEAD `format_frozen` + dirty patterns, one region) | 25 | clean |
| `02-code-identity.patch` | `git diff origin/main..HEAD -- train/code_identity.py` (new module) | 252 | clean |
| `03-cli-flag.patch` | `git diff HEAD -- cli.py` (dirty `--allow-code-drift` only) | 24 | clean, offsets -11/-13 |
| `04-pyproject-fla.patch` | `git diff HEAD -- pyproject.toml` (dirty fla line only) | 12 | clean |

Everything else needs a hand port (context absent on main — below).
Do NOT copy dirty `uv.lock` (HEAD-based, +433 fla deps); regenerate
in the worktree after patch 04: `uv lock`, then `uv lock --check`.

## Minimal self-contained PR1 (port onto clean origin/main)

Branch: `infra/freeze-drift-allowances` (pipeline §3 name).

Whole/patch files:
1. `01-freeze.patch` — patterns gain `keystore.`/`loop_gates.`/
   `step_jepa.`/`tape.` in `format` + `format_frozen`
   (`train/freeze.py:32,41` worktree). Inert regexes; the modules
   exist on main except step_jepa (pattern matches nothing until PR4).
2. `02-code-identity.patch` — new `train/code_identity.py` (246 l.,
   stdlib+torch only). **Missing from pipeline §3 list**; checkpoint
   imports `tree_sha256` from it (`checkpoint.py:33` HEAD).
3. `03-cli-flag.patch` — `--allow-code-drift` parser arg + pass-through
   (`cli.py:57,180` worktree). HEAD's `preflight` command hunks in the
   same file are excluded (needs `preflight.py`, absent on main).
4. `04-pyproject-fla.patch` + regenerated `uv.lock` — pins
   `flash-linear-attention>=0.6.1` already imported by
   `model/parallax.py` on main. Triggers `deps.yml` review.

Hand ports (insertion points are origin/main line numbers):

5. `train/checkpoint.py` (main 482 l.):
   - after `from ..config import Config` (main:31): `from .code_identity import tree_sha256`
   - `__all__` (main:33): add `"warm_start"`
   - `Checkpoint` dataclass after `rng` field (main:114): add
     `code: dict[str, Any] | None = None` + HEAD comment (HEAD:118)
   - `save()` signature after `rng` param (main:164): add
     `code: dict[str, Any] | None = None,`; payload dict add
     `**({"code": code} if code is not None else {}),` (HEAD:174,208)
   - `load()` (main:312): signature `*, allow_code_drift: bool = True`;
     HEAD docstring; `Checkpoint(..., code=raw.get("code"))`; before
     return, drift check vs `tree_sha256()` — raise `LoudError`
     (message contains `allow-code-drift`) when `not allow_code_drift`,
     else print `checkpoint: code drift accepted: ...` (HEAD:336-384).
     Minimal port skips HEAD's flock/`_read_checkpoint` split — defer
     with the checkpoint-hardening tests below (debugger decision).
   - append `warm_start()` = HEAD function (HEAD:446-469, absent on
     main entirely) with dirty allowances (worktree checkpoint.py:451-470):
     missing filter `key.startswith(("head.", "keystore.", "step_jepa."))`
     + matching error text/docstring lines.
   - Exclude HEAD's other checkpoint hunks (save-lock/truncate_journal
     rewrite/rng guards, main..HEAD hunks @@-190..-314).
6. `train/trainer.py` (main 888 l.):
   - `__init__` after `init_from` param (main:79): `allow_code_drift: bool = False,`
     (exclude `config_path`/`allow_row_cap_drift`, HEAD:81,83)
   - after `self.init_from = init_from` (main:117): `self.allow_code_drift = allow_code_drift`
   - build (main:175): replace `model.load_state_dict(load(initial).model)` with
     `warm_start(model, load(initial, allow_code_drift=self.allow_code_drift).model)`
     (extend existing `.checkpoint` import with `warm_start`)
   - run/restore call (main:290): after `reset_optimizer=self.reset_optimizer,`
     add `allow_code_drift=self.allow_code_drift,` (exclude row-cap line)
   - start journal (main:376): after `init_from=...` add
     `allow_code_drift=self.allow_code_drift,` (dirty trainer.py:423 analog;
     dirty context's identity fields do not exist on main)
   - Exclude: identity block (HEAD :399-404 `code_identity(...)` +
     `git_head`/`git_dirty`/`config_sha`, :430 `journal.write("code_identity")`,
     :432-435 `self.code = {...}`, save `code=` sites :511,:894) — defer to a
     follow-up identity PR. Consequence: PR1-written checkpoints carry no
     `code` field, so `load()` drift check no-ops for them; only
     externally stamped checkpoints are refused. Flag in PR body Risks.
   - Exclude dirty step_jepa journal hunks (:427-438, :705-732) → PR4;
     dirty loop-depth-eval hunk (:769-776) → not PR1 (owner TBD).
7. `train/resume.py` (2 lines): `restore()` signature (main:194) add
   `allow_code_drift: bool = False,`; (main:208)
   `load(checkpoint_path, allow_code_drift=allow_code_drift)`.
   Exclude rowlr hunk (HEAD:276-283 `restore_rows`, needs
   `optim/rowlr.py` absent on main).
8. No new config.toml keys: `allow_code_drift` is a Trainer kwarg +
   CLI flag only. No `config*.py` changes in PR1.

Tests (assemble trimmed in worktree; do not take dirty files whole):
- `tests/test_freeze.py`: take dirty
  `test_the_format_frozen_slice_trains_the_keystore` (:76) +
  `test_the_format_frozen_slice_trains_the_loop_gates` (:87) only
  (keystore/loop fields exist on main). Defer parametrized
  `test_the_format_slices_train_step_jepa_and_tape` (:183) to PR2/PR4:
  `step_jepa_weight` does not exist in main `config.py`.
- `tests/test_checkpoint.py`: take HEAD `FACTORED` (:667) + 3 HEAD
  warm_start tests (:668-706) + dirty
  `test_warm_start_accepts_a_missing_keystore` (:680); add `warm_start`
  to the checkpoint import (main:14). Defer HEAD truncate/step-marker/
  atomic/lock tests (checkpoint-hardening PR) and dirty
  `test_warm_start_refuses_a_dense_moe_checkpoint_into_a_ranked_one`
  (:708) to PR5 (needs dirty `model/moe.py`/`block.py` rank pass-through;
  main moe has no `gate.u/gate.v`).
- `tests/test_code_identity.py` (new file, trimmed from HEAD+dirty):
  take HEAD `test_a_checkpoint_carries_the_code_it_ran` (:95) +
  `test_load_refuses_a_mismatched_tree_unless_allowed` (:113) + dirty
  `test_cli_train_refuses_code_drift_without_the_flag_and_journals_it_with`
  (:192); copy HEAD helpers `SMALL`/`tiny_config` (:30-80) minus rowlr
  `GROWN`. Defer HEAD `test_a_run_writes_code_identity_as_the_second_record`
  (:81, needs trainer identity block) and
  `test_row_cap_survives_save_and_a_changed_median_refuses` (:148,
  needs `optim/rowlr.py` + `allow_row_cap_drift` plumbing).

## Entanglement summary (file:line, worktree unless noted)

Must-port dependencies pipeline §3 omitted: `train/code_identity.py`
(whole file), `checkpoint.py` HEAD :33,:118,:174,:208,:336-384,:446-469,
`trainer.py` HEAD :82,:126,:188,:318, `resume.py` HEAD :207,:211,
`freeze.py` HEAD `format_frozen`, tests HEAD bases above.
Deferred (stay out): trainer identity block HEAD :399-435,:511,:894;
rowlr (`optim/rowlr.py`, resume HEAD :276-283, trainer :83,:127,:319,
test_code_identity HEAD :24,:148); preflight (`preflight.py`, cli HEAD
import/handler); checkpoint hardening (save flock/truncate, HEAD
test_checkpoint truncate/lock tests); PR5 moe-rank test; PR2/PR4
freeze parametrized test; dirty trainer jepa :427,:705 + loop :769.

## Deviations from PR-PIPELINE.md inventory

1. §3 says drift plumbing is "already committed... cherry-pick if
   missing on main". On `origin/main` there is NO `allow_code_drift`
   anywhere (`git grep origin/main` empty), no `code_identity.py`, no
   `warm_start`, no `format_frozen`, no `test_code_identity.py`.
   Committed-on-`config-budget` hunks must be hand-ported selectively;
   whole-file `main..HEAD` diffs drag audit-wave code (checkpoint
   142 insertions, trainer 98, rowlr/preflight modules).
2. §3 test list understates committed bases: `test_code_identity.py`
   is a new 188-line HEAD file (not just dirty +41);
   `test_checkpoint.py` HEAD adds 369 lines (truncate/lock/warm_start),
   dirty adds 26 (§1a counts dirty only).
3. Dirty trainer `git add -p` region l.423 sits in HEAD identity-journal
   context absent on main — patch will not apply; hand-insert (above).
   Adjacent dirty loop-depth hunk (:769) is in no PR list yet.
4. Tree grew 158 → 197-198 entries during prep; HEAD/main unchanged.
5. `uv.lock` must be regenerated on main worktree, not copied.

## File-size ratchet (pre-existing red, must not worsen the failing set)

`bash tools/file-size.sh` on extracted clean `origin/main`: exit 1,
19 FAIL files (incl. `train/checkpoint.py` 482 vs baseline 282,
`train/trainer.py` 888 > 660 cap; `cli.py` 170 vs 154 ok). Baseline
file is identical main↔worktree. Minimal PR1: cli ~176 (+14%, ok),
freeze/resume/code_identity under cap or baseline-less, checkpoint
~552 and trainer ~896 still FAIL for the same pre-existing reasons —
same 19-file failing set, no new failures, counts up. `make check`
cannot go green until manager rebaselines (stated reason) or splits
files — separate decision, not smuggled into PR1.

## Evidence already run (existing dirty tree, CPU, --no-sync)

```
command: uv run --no-sync python -m pytest tests/test_freeze.py tests/test_code_identity.py -q
output: 19 passed in 20.14s        (test_freeze 14 collected, test_code_identity 5)
command: uv run --no-sync python -m pytest tests/test_checkpoint.py -k warm_start -q
output: 5 passed, 23 deselected in 2.11s   (test_checkpoint 28 collected)
```
Caveat: dirty-tree counts include PR2/PR4/PR5-dependent tests
(step_jepa/tape freeze test, moe-rank warm_start test). Manager
re-runs in the worktree after the trimmed port; those counts differ.

Template check: `.github/pull_request_template.md` already has
`## Evidence` with command/output block (:9-14) — satisfies
`triage.yml` (body >= 120 chars, `## What`, `## Evidence`). No edit.
Proposed delta (separate hunk if manager wants it in PR1, else
follow-up): after Gates add

```
## Rollback

Flag off (`--allow-code-drift` absent refuses drifted loads) or revert
this commit; no migration, no config change.

## Not built

<explicitly out of scope for this PR>
```

## Commit message draft

```
infra: freeze allowances, code-drift flag, fla pin

Freeze patterns gain inert keystore./loop_gates./step_jepa./tape.
entries (format + format_frozen); warm_start accepts a missing
keystore./step_jepa. beside head.; a checkpoint stamped with a
foreign tree_sha256 is refused unless --allow-code-drift is passed
(Trainer default off, load() default on for direct callers); pin
flash-linear-attention>=0.6.1, already imported by model/parallax.py.

Evidence (existing dirty tree, CPU):
command: uv run --no-sync python -m pytest tests/test_freeze.py tests/test_code_identity.py -q
output: 19 passed in 20.14s
command: uv run --no-sync python -m pytest tests/test_checkpoint.py -k warm_start -q
output: 5 passed, 23 deselected in 2.11s
file-size: clean origin/main exits 1 with 19 pre-existing FAIL
files; this change adds no new failing file (see PR body).
```

## PR body draft

```
## What

Infra only, no mechanism: freeze-pattern allowances for the modules
PR2-PR4 add, a code-drift refusal behind --allow-code-drift (Trainer
default off), warm_start() accepting missing keystore./step_jepa.,
and the flash-linear-attention>=0.6.1 pin parallax.py already imports.
One logical change: checkpoints and freeze slices stop silently
mis-training when a base lacks a new module.

## Why

Checkpoint drift plumbing and warm_start exist on config-budget but
not on main; without them the dirty tree's cli/trainer flag is dead
and a warm start into a keystore/step_jepa arm would refuse or, under
strict load_state_dict, crash. Measurement: research/PR-PIPELINE.md
S1c/S3 (hunk inventory); no new number claimed by this PR.

## Evidence

command: uv run --no-sync python -m pytest tests/test_freeze.py tests/test_code_identity.py -q
output: <manager re-runs in worktree; dirty-tree prep run: 19 passed in 20.14s>
command: uv run --no-sync python -m pytest tests/test_checkpoint.py -k warm_start -q
output: <prep run: 5 passed, 23 deselected in 2.11s>
command: make check
output: <paste in worktree; known pre-existing red: file-size ratchet
19 FAIL files on clean origin/main, unchanged set by this PR>

## Gates

- [ ] make check run in worktree (file-size red is pre-existing, see Risks)
- [ ] git diff --cached -- tests shows additions only, no skipped/deleted test
- [ ] new numbers have journal paths + counter proof (n/a: no new mechanism counter)
- [ ] no file over 660 lines (or baseline updated with reason)
- [ ] no secrets / absolute private paths

## Files

branch: infra/freeze-drift-allowances off origin/main@946c54f
patch files: research/pr1-patches/01-04 (freeze, code_identity, cli, pyproject)
hand ports: checkpoint.py, trainer.py, resume.py; trimmed tests:
test_freeze.py (2 tests), test_checkpoint.py (warm_start subset),
test_code_identity.py (new, 3 tests); uv.lock regenerated in worktree.

## Risks / rollback

Rollback: drop --allow-code-drift (default refusal returns) or revert
this commit; no migration, no config key added. Risks: (1) PR1-written
checkpoints carry no code stamp (trainer identity block deferred), so
drift refusal applies only to externally stamped checkpoints;
(2) checkpoint load flock from HEAD is deferred with the hardening
tests; (3) file-size counts for checkpoint.py/trainer.py rise while
already over baseline/cap on main - failing set unchanged at 19.

## Not built

Trainer code-identity journal block, optim/rowlr.py row-cap restore,
preflight command, checkpoint save-lock/truncate hardening, and the
PR2/PR4/PR5-coupled tests named in research/PR1-PREPARATION.md.

OpenSpec: no change claimed or archived by PR1. Allowances are
prerequisites for openspec/changes/tape-content-read (PR2),
pyramid-ivf (PR3), step-jepa-segments (PR4); loop-input-injection is
proto-only and untouched. Spec deltas ride with their mechanism PRs.
```

## Manager command sequence (not executed here)

```bash
cd /home/sehaxe/dormouse2/train
git fetch origin
git worktree add ../wt/infra-pr1 -b infra/freeze-drift-allowances origin/main
cd ../wt/infra-pr1
for p in /home/sehaxe/dormouse2/train/research/pr1-patches/0*.patch; do git apply "$p"; done
uv lock && uv lock --check
# hand-port checkpoint.py / trainer.py / resume.py per insertion points above
# assemble trimmed tests per above; then:
git add -p src/dormouse_train/train/checkpoint.py  # if hand-edited, plain add instead
git add src/dormouse_train/train/freeze.py src/dormouse_train/train/code_identity.py \
  src/dormouse_train/cli.py src/dormouse_train/train/trainer.py \
  src/dormouse_train/train/resume.py pyproject.toml uv.lock \
  tests/test_freeze.py tests/test_checkpoint.py tests/test_code_identity.py
git diff --cached --stat   # must match the file list above exactly
uv run --no-sync python -m pytest tests/test_freeze.py tests/test_code_identity.py tests/test_checkpoint.py -k "warm_start or format or code or drift" -q
make check                 # paste output; file-size red pre-existing (19 files)
git commit -m "infra: freeze allowances, code-drift flag, fla pin"
git push -u origin infra/freeze-drift-allowances
gh pr create --title "infra: freeze allowances, code-drift flag, fla pin" --body-file <body.md>
# then 2 debuggers verify from the worktree before merge (harness rule)
```

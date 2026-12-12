# PR1 debugger-1 fixes (2026-12-12, fix pass on uncommitted PR1 diff)

Worktree: `/home/sehaxe/dormouse2/wt/infra-pr1` @ `infra/freeze-drift-allowances` (still
uncommitted, nothing staged). Source report: `research/PR1-DEBUGGER1.md` (same worktree).
Probes: before = `/tmp/opencode/dbg1_probe.py` run to completion pre-fix (exit 0, all
findings reproduced); after = `/tmp/opencode/dbg1_probe_after.py` (adapted cases below)
plus `/tmp/opencode/dbg1_dyn.py` (trainer stamp + eval flag, run while test shims were
temporarily restored). All runs: `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, worktree venv.

## Per finding

### HIGH-1 fixed — extension hashes now in the compared digest
`train/code_identity.py` `_scan()` folds `_extensions()` (the existing discovery:
imported `.so`/`.pyd`/`.dylib` under project roots, sorted) into the digest as
`ext:<relpath>:<sha256|deleted>` lines. Probe A2: before, changing the imported
`ignored_ext.so` bytes left `tree_sha256` unchanged; after, digest changes with the
bytes and again when the imported `.so` is deleted.

### MEDIUM-1 fixed — digest from contents only
`_scan()` file set = tracked paths (working bytes; a deleted tracked file still
contributes `missing`) union untracked unignored files on disk
(`git ls-files --others --exclude-standard`), caches excluded (`__pycache__`, `.pyc`).
Untracked imports are still reported in the `code_identity()` record but no longer
enter the digest, and staging (`git add` / `git rm --cached`) moves a file between
the two lists without changing the set. Probe A1: import between two digests on the
identical tree now yields equal digests (before: import of an untracked `.py`
changed the hash, unimport reverted it). Probe A5: `git add` and `git rm --cached`
no longer move the digest. Behaviour change, safe direction: untracked files
present on disk now count whether imported or not (before: unimported untracked
invisible), and gitignored imported `.py` files no longer count (import state
irrelevant by construction).

### MEDIUM-2 fixed — trainer stamps both save sites
`Trainer._code_stamp()` computes `code_stamp()` once (lazy, cached per run) and both
`save()` sites pass `code=`: the stop-save (`trainer.py:474`) and the periodic/final
save (`trainer.py:841`). Dynamic check (`dbg1_dyn.py`): a 1-step CPU run's checkpoint
loads strict (`allow_code_drift=False`) and carries
`code={'tree_sha256': ..., 'head': '946c54f...', 'dirty': True}` on this dirty worktree.
Unstamped legacy checkpoints still skip the check in `load()` (pre-stamp semantics
unchanged); PR1-written artifacts are now stamped regardless.

### MEDIUM-3 fixed (scoped) — eval flag; six tools explicit; bare default untouched
- `cli.py`: `eval` gains `--allow-code-drift`; `_evaluate(..., allow_code_drift=False)`
  threads it to `load()`. Eval default flips from warn-accept to refuse for stamped
  drifted checkpoints (unstamped still load). Dynamic: forged drift stamp → `LoudError`
  without flag, loads and scores (bpb=1.7662) with flag; parser default False / flag True.
- Train path journal verified: shipped test asserts `starts[0]["allow_code_drift"] is True`
  (passed in shimmed run below); trainer start record unchanged by this pass.
- `load()` default (`allow_code_drift=True`) unchanged, per instruction.
- Explicit warn-only (argument + comment) at the six sites debugger1 named:
  `src/dormouse_train/tools/pass_sweep.py:35`, `tools/adana_ab.py:94`,
  `tools/arith_exact.py:105`, `tools/e2e_probe.py:119`, `tools/format_head_probe.py:69`,
  `tools/jacobian_norm.py:159`.
- Residual, deliberately untouched (bare default warn, inventoried for re-debug):
  `tools/loop_bias_ab.py:152`, `tools/lsh_measure.py:42`,
  `tools/memory_ffn_measure.py:101`, `tools/mtp_accept.py:35`, `tools/pack_arms.py:86`,
  `tools/pass_curve.py:81`, `tools/pass_delta.py:41`, `tools/pass_state.py:72`,
  `tools/read_calibration.py:66`, `tools/selfmod.py:247,280,411,461,556`,
  `tools/sensitivity.py:66`, `tools/verified_value_bpb.py:41`,
  `tools/verified_value_reason.py:258`, `tools/written_weights.py:205`
  (18 sites in 14 files; same one-line explicit-allow treatment applies if wanted).

### MEDIUM-4 fixed — one canonical flat stamp shape
New producer `code_identity.code_stamp()` returns exactly
`{"tree_sha256", "head", "dirty"}`. `checkpoint.save()` flattens a raw nested
`code_identity()` record (`tree.sha256` + `git.head`/`git.dirty_tracked`) to that
shape before writing; `load()` also accepts the nested form (legacy stamps) and
raises `LoudError` for a stamp dict with no tree digest at all (probe B3: before,
strict refused via `saved=None` mismatch and the default arm warned `None vs <hash>`;
now both arms refuse loudly). Probe B4: raw nested stamp strict-loads on the
identical tree and the stored `checkpoint.code` is the flat shape (before: refused
even on the identical tree). Round-trip B2: `code_stamp()` → save → strict load
passes; tracked mutation → `LoudError`; restore → passes.

### MEDIUM-5 fixed — empty file set raises, no constant collision
`_scan()` raises `LoudError` when the file set (and extension list) is empty, instead
of returning `sha256("")`. Non-repository roots fall back to a filesystem walk
(minus `.git`/`.venv`/caches), so a wheel-style tree digests its contents. Probe A5
after: truly empty non-repo and empty git repo both raise `LoudError`; a fresh repo
with a file on disk but nothing staged now digests that file (index-independent,
the MEDIUM-1 fix) rather than colliding on the constant; two distinct-content
non-repo trees no longer collide.

### LOWs fixed (≤2 lines each)
- LOW-1: non-dict `code` → `LoudError` at both `save()` (before writing) and `load()`
  (forged string stamp). Before: `AttributeError: 'str' object has no attribute 'get'`
  at `checkpoint.py:401`. Probe B5 both arms now raise `LoudError`.
- LOW-4 (config crash): treated via canonicalization in `_canonical()`, not raised:
  non-finite floats become their string (`nan`/`inf`/`-inf`, so `allow_nan=False`
  never crashes a launch) and sets/frozensets become repr-sorted lists. Probe B6:
  NaN+set+inf config canonicalizes and is order-independent (before: `ValueError` /
  `TypeError`).
- LOW-2/LOW-3: not in the ≤2-line fix list; unchanged (whole-repo digest, per-load
  rescan cost, train-path journal record already correct).

## Probe before → after (adapted script, exit 0 both)

| Case | Before | After |
|---|---|---|
| A1 import between digests | import changes hash, unimport reverts | equal digests either way |
| A2 imported `.so` bytes change | `tree_sha256` blind | digest changes (also on delete) |
| A5 index ops | `git add` / `rm --cached` move digest; no-index = `sha256("")` | index ops inert; empty raises `LoudError` |
| B2 stamped ckpt strict | unstamped strict-loads silently; raw stamp refuses same tree | stamped loads identical, refuses mutation, loads after restore |
| B4 nested round-trip | strict refuses same tree (`saved=None`) | loads; stored flat |
| B5 non-dict code | `AttributeError` | `LoudError` (save and load) |
| B6 NaN/set config | `ValueError`/`TypeError` | canonicalizes, order-independent |

Full after-output: A1×5 True, A2×2 True, A5×8 True, B2×6 True, B4 True, B3 True,
B5×2 True, B6 True (`/tmp/opencode/dbg1_after.txt`).

## Tests (worktree venv, threads=4)

```
# shim-free final state:
uv run --no-sync python -m pytest tests/test_checkpoint.py -q        -> 17 passed
# with port-report shims temporarily restored (replay.py, gate.py, TEMP config fields):
uv run --no-sync python -m pytest tests/test_freeze.py tests/test_code_identity.py tests/test_checkpoint.py -q
                                                                            -> 32 passed (12+3+17)
OMP_NUM_THREADS=4 ... python /tmp/opencode/dbg1_dyn.py               -> MEDIUM-2/3 dynamic checks pass
uv run --no-sync ruff check <src touched files>                      -> All checks passed!
uv run --no-sync ruff format --check <src touched files>             -> clean except checkpoint.py mkstemp wrap
```

Ruff notes: `checkpoint.py` format failure is the pre-existing `tempfile.mkstemp`
wrap (HEAD version fails identically, verified). `tools/arith_exact.py` (2 errors)
and `tools/format_head_probe.py` (6 errors) ruff findings are pre-existing: HEAD
versions carry the identical 8 errors; none fall on lines this pass added. Mypy not
rerun (port-report baseline: 20 pre-existing errors with shims, none on PR1 lines;
scoped `aft_inspect` returned PARTIAL/no-answer for Python).

## Shim discipline (final state)

Shims were restored only to run the shimmed test command and the dynamic check, then
removed: `data/replay.py` and `train/gate.py` deleted, `config.py` restored via
`git checkout`. Verification on final state:

```
git diff src/dormouse_train/config.py | wc -l        -> 0
git diff | grep -ci 'TEMP SHIM|SHIM'                 -> 0
ls src/dormouse_train/data/replay.py src/dormouse_train/train/gate.py -> both absent
```

## Final diff stat (uncommitted, nothing staged)

```
15 files changed, 677 insertions(+), 19 deletions(-)   # tracked
 pyproject.toml, cli.py, tools/pass_sweep.py, checkpoint.py, freeze.py, resume.py,
 trainer.py, test_checkpoint.py, test_freeze.py, tools/{adana_ab,arith_exact,e2e_probe,
 format_head_probe,jacobian_norm}.py, uv.lock
Untracked new: train/code_identity.py (336 lines), tests/test_code_identity.py (165),
research/PR1-DEBUGGER1.md, research/PR1-DEBUGGER2.md, research/PR1-DEBUGGER1-FIX.md (this file)
```

## Remaining risks for re-debug

- Sourceless staleness: digest now counts untracked-present files, so any stray
  untracked file in the checkout moves the digest (safe-side false refusals on
  strict resume); conversely gitignored paths (e.g. a gitignored module actually
  executed) are invisible except via the imported-extension/imported-record channel.
- Extensions: only imported `.so` files contribute (existing discovery); an
  unimported rebuilt extension under `src/` still does not move the digest.
- Stamp timing: trainer stamp is computed lazily at the first save and cached for
  the run; source edits after the first save do not restamp mid-run checkpoints.
- `load()` on a stamped checkpoint now raises `LoudError` when the current tree is
  empty (MEDIUM-5) even on the warn arm, and refuses malformed stamps (no tree
  digest) on both arms; both are deliberate but are behaviour changes from PR1.
- Eval writes no journal: the eval flag acceptance is stdout-only (as before);
  only the train path journals `allow_code_drift`.
- 18 further bare `load()` tool sites listed under MEDIUM-3 keep the warn default.
- Whole-repo digest cost/false positives (LOW-2) unchanged.

---

## W-A fix (2026-12-12): extension contribution is import-independent

Residual from the reconciliation addendum in `PR1-DEBUGGER1.md`: `_extensions`
folded only *imported* `.so` files under roots rooted at the worktree, so
importing triton/model added `.venv/.../libtriton.so` to the digest of an
identical tree (`d5925f5e…` → `122b3868…`). The `.venv` exclusion covered only
the `_walk` fallback.

### Chosen enumeration

`_extensions()` now enumerates extension files from the **filesystem** under
the same roots (`_project_roots`: checkout root + `PYTHONPATH` + package
dirs, resolved, de-nested, non-directories and the empty `_package_dir`
`Path("")` dropped so the digest cannot depend on cwd), os.walk with
`.git`/`.venv`/`__pycache__` pruned, and hashes the **contents** of every
`*.so`/`*.pyd`/`*.dylib` found, sorted by path. `.venv` is excluded entirely
(a root or resolved path containing a `.venv` component is skipped):
site-packages binaries are pinned by `uv.lock`, which is itself digested as
a tracked file, so excluding them loses no drift signal. Safe-side change,
stated in the code comment: an *unimported* repo-owned `.so` is now visible
(previously invisible). One import-state input remains deliberately: an
imported extension whose file no longer exists (deleted-but-mapped inode)
is still named `deleted`; it can only fire on an already-drifted tree and
only toward refusal. Measurement on this checkout: 0 non-`.venv` extensions,
walk+hash in milliseconds, full `tree_sha256()` scan ~0.35 s — pure content
enumeration is far under the 10 s fallback threshold, so no names-only
fallback was needed.

### Probes (separate processes, same tree; `git status --porcelain` = 20 before and after)

`/tmp/opencode/wa_probe.py`, threads=2. All digests equal, `ext_count=0`
(no non-`.venv` extension exists in this tree):

| Process | Digest |
|---|---|
| minimal (code_identity only) | `2f9743fbf9f652300dcc0e0a44392be54b803152495732deed077cee6e50c580` |
| torch | `2f9743fbf9f652300dcc0e0a44392be54b803152495732deed077cee6e50c580` |
| numpy | `2f9743fbf9f652300dcc0e0a44392be54b803152495732deed077cee6e50c580` |
| triton | `2f9743fbf9f652300dcc0e0a44392be54b803152495732deed077cee6e50c580` |
| `dormouse_train.model.model` | `2f9743fbf9f652300dcc0e0a44392be54b803152495732deed077cee6e50c580` |

HIGH-1 regression (`/tmp/opencode/wa_high1.py`, temp replica repo, scratch
gitignored unimported `src/scratch_ext.so` — ext channel only): v1
`6c75e847…` → bytes modified `999fe6f3…` (changed) → deleted `ffcc52fb…`
(changed again). Empty non-repo root still raises `LoudError`; two distinct
non-repo trees still digest distinctly; a `.so` modified inside the replica's
`.venv/` leaves the digest inert (uv.lock-pinned exclusion verified).

### Tests

```
uv run --no-sync python -m pytest tests/test_checkpoint.py -q                    -> 17 passed (shim-free, final state)
# shims temporarily restored (replay.py+gate.py from 4962a6a, base_heldout+gate_every TEMP SHIM fields):
uv run --no-sync python -m pytest tests/test_freeze.py tests/test_code_identity.py tests/test_checkpoint.py -q
                                                                                 -> 32 passed (12+3+17), exit 0
uv run --no-sync ruff check src/dormouse_train/train/code_identity.py           -> All checks passed!
uv run --no-sync ruff format --check src/dormouse_train/train/code_identity.py  -> 1 file already formatted
```

Shim discipline (final state): shims removed, `config.py` restored;
`git diff src/dormouse_train/config.py | wc -l` → 0; `TEMP SHIM` in tracked
diff → 0; `git status --porcelain | wc -l` → 20 (unchanged); tracked diff
stat unchanged (15 files, 677+/19-; `code_identity.py` is untracked).

### Remaining risks

- Extension roots outside the checkout (PYTHONPATH/package dirs) contribute
  absolute paths to the digest lines, as before: a stamp made on one machine
  layout false-refuses on another (safe direction, unchanged).
- A broad `PYTHONPATH` root makes the walk proportionally broad; measured
  trivial here, but a root pointed at a huge tree would slow every stamp/load.
- A repo-owned extension built into a `.venv`-named path is excluded by
  design (uv.lock covers pinned site-packages only; a hand-placed binary
  there would be invisible — same blind spot `_walk` already had).
- The `deleted`-mapped import line is import-state dependent by design (see
  above); it fires only when the file is already gone from disk.

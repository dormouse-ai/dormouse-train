# PR1 debugger 1 — drift semantics correctness (2026-12-12, read-only audit)

Worktree: `/home/sehaxe/dormouse2/wt/infra-pr1` @ `infra/freeze-drift-allowances` (uncommitted).
Angle ONLY: drift semantics. Scope/entanglement is debugger 2's angle; nothing here judges it.

## Verdict (this angle): ISSUES

The strict arm works where it is wired (Trainer/resume + stamped checkpoints), and
`warm_start`'s allowlist is tight. But the digest `load()` compares is not a pure
function of the tree, is blind to compiled extensions, and PR1's own checkpoints are
unstamped, so the default-refuse story has three holes below. Probes: shimmed shipped
tests (32 passed) + `/tmp/opencode/dbg1_probe.py` (temp-repo + checkpoint pairing +
warm_start prefix probes, all arms executed, not traced-only, except where marked).

## Evidence commands

```
# report's shims restored temporarily (data/replay.py, train/gate.py, 2 config fields), then reverted
uv run --no-sync python -m pytest tests/test_freeze.py tests/test_code_identity.py tests/test_checkpoint.py -q
-> 32 passed (12 + 3 + 17)

uv run --no-sync python /tmp/opencode/dbg1_probe.py   # exit 0, sections A1-A5, B1-B6, C1-C9 below
# after shim revert:
uv run --no-sync python -m pytest tests/test_checkpoint.py -q   -> 17 passed
```

## What the digest actually is (traced, `train/code_identity.py`)

- `_tracked` (:93-95): `git ls-files -z` — the **index**, whole repo (src, configs, docs, data paths — everything tracked).
- `_blob` (:69-76): raw working-tree bytes, git-style sha1 (`blob <len>\0<bytes>`); unreadable -> `"missing"`.
- `_scan` (:174-196): entries = tracked paths (working bytes) + **untracked `.py` files present in `sys.modules`** (`_imported_files` :98-113); digest = sha256 over sorted `path:blob` lines (:189,195). `dirty_tracked` = tracked paths whose working blob != HEAD blob (:184-185).
- `tree_sha256()` (:199-203) is the only thing `load()` compares. Extensions/PythonPath/versions/config live only in the full `code_identity()` record (:206-246), which PR1 never calls.
- Config: `config.sha256` = raw file bytes; `config.canonical_sha256` = sha256 of sorted-key compact JSON of the dataclass (:220-233). Formatting-only edit changes file sha, not canonical (probe B6 ✓); semantic change changes canonical (B6 ✓). But `load()` never compares config at all — dead semantics in PR1.

## Findings

### HIGH-1. Digest blind to compiled extensions — the motivating incident class
`_scan` never includes `_extensions` (:125-144); a rebuilt/replaced imported `.so`
changes nothing in `tree_sha256`. Probe A2: changed bytes of imported `ignored_ext.so`,
`tree_sha256` unchanged, while full-record extension hash differs. The module docstring
(:3-7) motivates the whole file with a `(deleted)` mapped extension; the load-time check
cannot see that class. (HEAD journals the extension list, but the stamp `load()` compares
is tree-only.) Fix direction: fold extension hashes into the compared digest, or state
in PR body that drift refusal does not cover extension rebuilds.

### MEDIUM-1. Digest is a function of process state + index, not the tree alone
- Import-state: same on-disk tree, hash changes when an untracked `.py` is imported and
  reverts when unimported (probe A1: `untracked-IMPORTED changes hash: True`, `returns
  after unimport: True`). Stamp-time (run start, imports done) vs load-time (load may
  precede lazy imports) asymmetry gives false refusals; reproducibility of a stamp
  across processes is not guaranteed. Untracked **unimported** files are invisible (A1 ✓),
  gitignored imported `.py` are counted (A1 ✓ — good).
- Index-state: `git add` of a new file changes the digest with zero byte changes;
  `git rm --cached` reverts it (probe A5), though the file/code is identical.
Harm direction is mostly safe-side (false refuse), but the value is not "the tree sha"
as `load()`'s message claims (`checkpoint.py:405-406`).

### MEDIUM-2. PR1-produced checkpoints are unstamped; strict load silently accepts them
Trainer save sites pass no `code=` (`trainer.py:455`, `:821`); identity block deferred
(prep §6, report deviation). `load()` skips the check entirely when `code is None`
(`checkpoint.py:400`). Probe B2: unstamped checkpoint strict-loads with no warning
even after tree mutation. Documented in prep/PR-body Risks, but the consequence is
PR1 alone gives **zero** end-to-end drift protection for trainer-written artifacts;
refusal fires only on externally stamped ones. Merge gate should name the identity
follow-up as the load-bearing piece.

### MEDIUM-3. `load()` default is accept-and-print; eval/tools paths never refuse
`load(..., allow_code_drift=True)` (`checkpoint.py:321`). Strict sites: Trainer
init-from (`trainer.py:179`) and resume via `restore(allow_code_drift=False)`
(`resume.py:206,209`), CLI `--allow-code-drift` -> Trainer (`cli.py:47-50,167`).
Warn-only sites (default): `cli.py:102` `_evaluate` — the `eval` subparser has **no**
`--allow-code-drift` flag (`cli.py:57-60`), so eval of a drifted stamped checkpoint
proceeds with a stdout print and no journal (eval writes none); plus
`tools/pass_sweep.py:35`, `tools/adana_ab.py:94`, `tools/arith_exact.py:105`,
`tools/e2e_probe.py:119`, `tools/format_head_probe.py:69`, `tools/jacobian_norm.py:159`.
"Default refuse" in PR text holds only on the Trainer arms. Deliberate per prep
("load() default on for direct callers"), but the eval hole should be an explicit
decision, not an accident of the default.

### MEDIUM-4. Stamp-shape trap: `code_identity()` output is not a valid stamp
`load()` expects flat `{"tree_sha256", "head", "dirty"}` (`checkpoint.py:401-406`);
`code_identity()` returns nested `{"tree": {"sha256": ...}, "git": {...}}`
(`code_identity.py:223-230`). `save(code=)` accepts any dict unvalidated
(`checkpoint.py:199`). Probe B4: stamping raw `code_identity()` output makes
`saved=None`, so strict load refuses **even on the identical tree**, and the default
arm prints a misleading "drift accepted: None vs <hash>". HEAD's trainer maps the
shape explicitly (train tree `trainer.py:444-448`), but PR1 ships the API with no
producer, no validation, and no shape-pinning test. When the identity PR lands this
is the first thing it must not get wrong; a `save()`-side assertion on the key would
close it cheaply now.

### MEDIUM-5. Empty/no-git edge collides to a constant
No index (fresh `git init`, nothing added) or non-repo root: `_tracked` = [] ->
digest is `sha256("")` regardless of files on disk (probe A5 ✓). Two unrelated trees
(or a wheel install hitting the `default_root` fallback, `code_identity.py:52-53`)
share one "identity" and cross-accept. Edge for this repo (always a checkout), real
for installed wheels.

### LOW-1. Corrupt stamp handling
Non-dict `code` (e.g. `"bogus"`) crashes `AttributeError: 'str' object has no
attribute 'get'` at `checkpoint.py:401`, not `LoudError` (probe B5). Dict missing
`tree_sha256` -> `saved=None` -> strict refuses / default warns with `None` (B3, safe
direction). Missing `code` entirely -> silent accept both arms (B2; intended
pre-stamp semantics per prep, see MEDIUM-2). Validate `isinstance(code, dict)` in load.

### LOW-2. Whole-repo digest: false positives, cost
Any tracked-file edit (docs, `.toml`, this diff itself) changes the digest -> strict
refusal on non-code change (safe direction, will annoy). Every stamped `load()`
re-reads all tracked bytes + several git subprocesses (`checkpoint.py:402`); fine at
~20 MB, but it runs per load, uncached. CRLF: working bytes hashed raw
(`code_identity.py:69-76`), LF->CRLF rewrite changes digest (probe A3) even where git
sees the same blob. Symlink: target bytes followed; repointing to a same-content
target is invisible (probe A4). Submodule gitlink: `_blob` on the directory ->
`OSError` -> constant `"missing"`, submodule commit invisible (traced `code_identity.py:69-76,181-183`; NOT RUN).

### LOW-3. Journal recording of allow=true — holds on train path, stdout-only elsewhere
Trainer start record always carries `allow_code_drift` (`trainer.py:382`); shipped
test asserts `starts[0]["allow_code_drift"] is True` (`tests/test_code_identity.py:163-165`),
passed in shimmed run. Cannot be silently lost for train/resume/init-from runs that
reach the start record. Loss windows: acceptance in `build()` (`trainer.py:179`)
precedes the start record (`trainer.py:362`); a crash between leaves only the stdout
line (`checkpoint.py:414`). All MEDIUM-3 paths record nothing anywhere.

### LOW-4. `code_identity()` crashes on NaN/set config values
`allow_nan=False` (`code_identity.py:221`): probe B6 NaN -> `ValueError`, set ->
`TypeError`. TOML floats can be `inf`; if the identity PR calls this at run start, a
config edge crashes launch. Not reachable in PR1 (never called).

## Verified correct (probes + shipped tests)

- Save/load pairing (probe B1, monkeypatched `checkpoint.tree_sha256` to a temp repo):
  stamp current -> strict loads; mutate tracked file -> strict `LoudError` naming both
  trees + `--allow-code-drift`; default arm loads and prints `code drift accepted`;
  restore file -> strict loads again. Matches `tests/test_code_identity.py:93-125`.
- CLI: refusal without flag, journalled accept with flag
  (`tests/test_code_identity.py:128-165`, shimmed run green).
- `warm_start` (`checkpoint.py:418-445`, probe C1-C9): missing allowed **only**
  `head.*`/`keystore.*`/`step_jepa.*` (anchored `startswith`, dot required — `headx.`
  and nested `blocks.0.keystore.` refused; partial head allowed). `embed.*` refused
  (C1 + shipped test `test_checkpoint.py:387-393`). Unexpected keys refused in both
  directions, including allowed-prefix keys in the checkpoint (C7 + shipped :378-384).
  No broader hole found. Note: `tape.`/`loop_gates.` are freeze-trainable
  (`freeze.py:32-35`) but warm-start-refused (C2/C3) — conservative inconsistency,
  safe direction; a future tape warm start will need the allowlist revisited.
  Same-key shape mismatch still surfaces as torch `RuntimeError`, not `LoudError`
  (pre-existing strict-load behavior, unchanged by PR1).
- Determinism given fixed (index, imports, bytes): repeat hash identical (A1);
  deleted tracked file changes hash via `"missing"` (A5 ✓).

## Commands run by this debugger

```
uv run --no-sync python -m pytest tests/test_freeze.py tests/test_code_identity.py tests/test_checkpoint.py -q  (shims in)  -> 32 passed
uv run --no-sync python /tmp/opencode/dbg1_probe.py                                                                  -> exit 0 (A/B/C arms above)
uv run --no-sync python -m pytest tests/test_checkpoint.py -q                                                       (shims out) -> 17 passed
```

Shims (`data/replay.py`, `train/gate.py`, 2 `config.py` fields) were removed and
`config.py` restored; worktree status identical to pre-audit except this report.

---

# RE-DEBUG verdict (2026-12-12, after debugger-1 fix pass; independent probes)

Verdict for this angle: **PASS** (no new HIGH; residuals below are MEDIUM-LOW/LOW and
disclosed or safe-direction). Probes reproduced from scratch, not the fix report's
scripts: `/tmp/opencode/redebug_probe.py`, `/tmp/opencode/redebug_probe2.py`
(temp repos under `/tmp/opencode/redebug{1,2}`), plus the fix pass's
`/tmp/opencode/dbg1_dyn.py` executed under port-report shims for MEDIUM-2/3.

## Per-finding verification

- **HIGH-1 FIXED.** Imported gitignored `.so`: byte change moved digest
  (`3401abbf…→75a48670…`), delete moved it again. Tracked `.so` (incl. subdir)
  counted via entries (probe2). Residual as documented: an *unimported* gitignored
  `.so` is invisible (digest equal after byte change) — acceptable, since code that
  never imported cannot have executed; if a later process imports it before `load`,
  the mismatch direction is false-refuse (safe).
- **MEDIUM-1 FIXED.** Import/unimport between digests: equal. `git add` and
  `git rm --cached`: equal. Deleted tracked file still moves digest via `missing`.
- **MEDIUM-2 FIXED.** Both save sites pass `code=self._code_stamp()`
  (`trainer.py:474` stop-save, `:841` periodic/final; `_code_stamp` at `:133`). Dynamic
  1-step CPU run under shims: checkpoint carries flat
  `code={'tree_sha256': …, 'head': '946c54f…', 'dirty': True}` and strict-loads
  (`allow_code_drift=False`). Dynamic exercised the final-save site; stop-save is the
  identical expression by grep. Legacy unstamped checkpoints still skip the check
  (pre-stamp semantics, unchanged).
- **MEDIUM-3 SCOPED, acceptable.** Eval flag verified dynamically: forged drift stamp
  refused without `--allow-code-drift`, loads with it (bpb=1.7662), parser default
  False. Inventory exact: broader grep of checkpoint `load(` call sites (tools + src)
  = 27 total = 18 bare residual + 6 explicit-warn tools + 3 threaded
  (cli/trainer/resume). All 18 residual sites/lines in the fix report match current
  files (spot-checked `tools/loop_bias_ab.py:152`, `tools/selfmod.py:247,280,411,461,556`,
  `tools/verified_value_reason.py:258`, plus full per-file recount). Cosmetic: the
  report's line numbers for the 6 explicit sites are 1–2 low (actual:
  pass_sweep src `:37`, adana_ab `:95`, arith_exact `:106`, e2e_probe `:120`,
  format_head_probe `:70`, jacobian_norm `:160`).
- **MEDIUM-4 FIXED.** `code_stamp()` returns exactly `{tree_sha256, head, dirty}`;
  save of a raw nested `code_identity()` record stores flat, strict-loads on the
  identical tree, and refuses after a tracked mutation (restores after revert).
- **MEDIUM-5 FIXED.** Truly empty non-repo and empty git repo both raise `LoudError`
  (not `sha256("")`); no-index repo with a file on disk digests contents; distinct
  non-repo trees do not collide.
- **LOW-1 FIXED.** Non-dict stamp raises `LoudError` at save and at load under both
  arms (`allow_code_drift` True/False); no `AttributeError`.

## New findings from the fixes (none HIGH)

- **MEDIUM residual (disclosed tradeoff): gitignored imported `.py` is now invisible.**
  Probe: adding/importing `ignored_mod.py` left the digest at the committed-tree
  value. Pre-fix PR1 counted it when imported (import-state dependent); the fix makes
  the digest import-independent by construction, so a gitignored/vendored `.py`
  actually executed under the root can drift without moving the digest. Safe-side
  alternative would reintroduce MEDIUM-1. The `.so` channel still covers compiled
  vendored code. Not HIGH: normal tracked/untracked code is covered.
- **Float/set canonicalization collisions (LOW, journal-only).** NaN vs `0.0` and NaN
  vs missing key produce different digests; no crash, order-independent. But
  `float('nan')` ≡ string `"nan"`, `inf` ≡ `"inf"`, and `{1,2}` ≡ `[1,2]` ≡ `(1,2)`
  collide in `canonical_sha256` (`code_identity.py:198,201` — type tag dropped).
  That hash is recorded, never compared by `load()`, so no refusal is bypassed.
- **Save accepts stamps load always refuses (LOW).** `save(code={"bogus": 1})`
  succeeds; `load()` then raises `LoudError` on both arms (no-digest stamp). Producers
  in-tree (`code_stamp()`, trainer) never do this; direct-API misuse only. Save-side
  validation would close it.
- **Untracked-present semantics (intended, safe-side).** Any new untracked unignored
  file (e.g. a new test file) moves the digest → strict resume refuses until removed
  or `--allow-code-drift`. That is the fix's stated design (contents on disk, index-
  free), disclosed in the fix report risks. False-refusal rate is real in a dirty
  dev tree; direction is safe.
- **Stamp cached at first save (LOW).** `Trainer._code_stamp()` computes once,
  lazily at first save, caches for the run (`trainer.py:123-136`). Edits between run
  start and first save land in the stamp though not executed; edits after first save
  never restamp later checkpoints. Running-process modules are already loaded, so
  the executed-code gap is limited to lazy imports/subprocesses; disclosed.
- **`_scan` exclusions checked.** `_noise` drops `__pycache__` paths and `.pyc/.pyo`
  only; `_walk` (non-repo fallback only) also drops `.git`/`.venv`. Probe: `.pyc`
  under `__pycache__` excluded (intended); unimported `.so` under `__pycache__`
  excluded, but the same `.so` imported counts via the extension channel. A normal
  tracked-dir `.so` is **not** excluded (counted; probe2). Only absurd placements
  (tracked file inside a `__pycache__` dir) escape, and then only if unimported.

## Tests run (CPU, threads=4, worktree venv)

```
OMP_NUM_THREADS=4 uv run --no-sync python /tmp/opencode/redebug_probe.py   -> all core arms PASS (above; collision probes positive as labelled)
OMP_NUM_THREADS=4 uv run --no-sync python /tmp/opencode/redebug_probe2.py  -> tracked .so x3 True
uv run --no-sync python -m pytest tests/test_checkpoint.py -q (shim-free)   -> 17 passed
# shims restored per PR1-PORT-REPORT (replay.py, gate.py, base_heldout+gate_every), then:
uv run --no-sync python -m pytest tests/test_freeze.py tests/test_code_identity.py tests/test_checkpoint.py -q -> 32 passed
OMP_NUM_THREADS=4 uv run --no-sync python /tmp/opencode/dbg1_dyn.py        -> trainer stamp strict-loads; eval flag arms pass
```

## Shim discipline (final state, verified after removal)

```
rm data/replay.py train/gate.py; git checkout -- src/dormouse_train/config.py
git diff src/dormouse_train/config.py | wc -l   -> 0
git diff | grep -ci 'TEMP SHIM|SHIM' equivalent -> 0 shim lines in tracked diff
git diff --stat -> 15 files, 677+/19- (identical to pre-audit)
shim-free test_checkpoint.py re-run after removal -> 17 passed
```

Final state is shim-free. Verdict: **PASS** for the debugger-1 angle.

---

## Reconciliation addendum (2026-12-12, vs DAILY-AUDIT-2026-12-12-B W-A): MEDIUM-1 only half-fixed

This supersedes the unqualified "MEDIUM-1 FIXED" above. Angle B's W-A is right.
Threads=2, CPU, separate processes, same worktree bytes (`git status --porcelain`
20 entries before and after, unchanged; `/tmp/opencode/recon_probe.py`):

| Import set | Digest | Extensions folded |
|---|---|---|
| minimal (`code_identity` only) | `d5925f5e…` | 3 |
| torch first | `d5925f5e…` | 3 |
| + numpy | `d5925f5e…` | 3 |
| + triton | `122b3868…` | 4 |
| + `dormouse_train.model.model` (Angle B exact path, shim-free OK) | `122b3868…` | 4 |

Absolute values differ from Angle B's `bb628b…`/`23d9a9…` because the tree moved
(shims removed, this report appended); the within-run mechanism is identical: the
sole delta is `ext:.venv/lib/python3.15/site-packages/triton/_C/libtriton.so:03236851…`
added when triton/model is imported.

Which `.venv`: the worktree's own. `default_root()` = worktree toplevel, which
contains `.venv/` (gitignored, so file entries exclude it, but `_extensions` at
`code_identity.py:149-177` roots the search at `[root] + PYTHONPATH + package_dirs`
and accepts any imported `.so` under any root — site-packages under
`wt/infra-pr1/.venv` passes via root). `_walk`'s `.venv` exclusion (`:123`) only
covers the non-repo file fallback, not `_extensions`. "Minimal" already includes
torch+numpy `.so` (3) because `code_identity` imports torch at `:30`; fla import
fails shim-free/venv-state as-is: `ModuleNotFoundError: No module named
'flash_linear_attention'`.

So: the `.py` import-state arm of MEDIUM-1 is fixed; the extension arm survives —
digest depends on which `.so` modules the process happened to import (triton is
lazy via model import). HIGH-1 intent itself verified in a temp replica
(`/tmp/opencode/recon_high1.py`): imported scratch `.so` byte-change and delete
both move the digest; unimported gitignored `.so` invisible, as designed.
Remaining risk: strict `load()` from a lean process against a trainer-stamped
(model-imported) checkpoint false-refuses an identical tree — safe direction,
masked on shipped Trainer/eval arms where both processes import the model.
Fix direction (Angle B's): exclude `.venv`/site-packages from `_extensions` roots
or fold only extensions under `src/`.

---

## Re-debug after W-A fix (2026-12-12)

Angle 1 (drift semantics) re-verification, independent probes
(`/tmp/opencode/wa_probe.py` executed as-is — note its minimal/torch arms both
pre-import torch at `wa_probe.py:4`, and `code_identity` imports torch anyway at
`code_identity.py:30`, so those two arms are the same import set by construction;
the triton/model arms are the discriminating ones — plus my own
`/tmp/opencode/redebug_wa.py` temp-replica probes). Threads=4. `git status
--porcelain` = 20 before probes, 20 after, unchanged.

### Digest equality (W-A) — FIXED

Separate processes, same tree bytes: minimal, torch, numpy, triton,
`dormouse_train.model.model` (shim-free import works) all =
`c23601c8a459c587e2f6de1ddf4f322d5cc0074bbe922d41c6ea90ed60c48057`, `ext_count=0`
in every process. Absolute value differs from the fix record's `2f9743fb…`
because untracked research files digested as present changed since (the W-A
section of `PR1-DEBUGGER1-FIX.md` and the reconciliation addendum above were
appended); equality within one tree state is the claim, and it holds. Scan time
0.32–0.38 s per digest — the ~0.35 s claim checks out.

### HIGH-1 regression — holds, semantics changed as designed

Temp replica (`redebugwa/r`): gitignored repo-owned `src/scratch.so` modify →
digest changes, delete → changes again (all three states distinct; the one FAIL
line in my probe output was a mislabeled check in the probe, not the code —
cleanup restored the no-extension baseline). A `.so` inside the replica's
`.venv/` is inert whether unimported or fake-imported: `_extensions` prunes
`.git`/`.venv`/`__pycache__` dirnames in the walk, skips roots/paths containing
a `.venv` component, and the deleted-mapped loop skips `.venv` paths too
(`code_identity.py:188-217`). Unimported repo-owned extensions are now visible
(safe-side change, stated in the docstring at `:181-183`).

### MEDIUM-1 `.py` arm — still holds

Temp replica: import/unimport of an untracked `.py` between digests equal;
`git add` and `git rm --cached` inert.

### Regression hunt in `_scan`/`_extensions`

- Symlinks: a `.so` symlink resolves to its target and dedupes by resolved path
  (link + target = one ext entry); editing the target moves the digest. A broken
  `.so` symlink yields a `deleted` entry named by the resolved target path.
  Directory symlinks are not followed (`os.walk` default), so no loop risk.
- Roots: `_project_roots` (`:153-169`) drops `""`/`"."` package dirs (no cwd
  dependence), drops non-directories, resolves, and de-nests keeping first-seen
  order — probed: `[r, "", r, r/src, r/src]` → `[r]`.
- Deleted-but-mapped: still fires (`:205-217`) only for an imported `.so` whose
  file is gone and was not found by the walk — i.e. only on an already-drifted
  tree, only toward refusal. Probed with a fake module: digest moves while the
  fake module is registered, restores when removed. This remains the one
  deliberate import-state input, disclosed in the code comment.

### Tests and shim discipline

```
shim-free:  uv run --no-sync python -m pytest tests/test_checkpoint.py -q -> 17 passed
shims restored per port report (replay.py, gate.py from train HEAD; TEMP SHIM
  base_heldout + gate_every in config.py), then removed again:
            uv run --no-sync python -m pytest tests/test_freeze.py tests/test_code_identity.py tests/test_checkpoint.py -q
            -> 32 passed (12+3+17), no delta vs fix record
final shim-free: git diff config.py = 0 lines; TEMP SHIM in tracked diff = 0;
  replay.py/gate.py absent; status 20 entries unchanged; shim-free
  test_checkpoint.py re-run after removal -> 17 passed
```

### Angle-1 residuals still open by design (accurately disclosed)

Untracked-present files move the digest (`_scan` tracked ∪ untracked-unignored,
`code_identity.py:267-279`; stated in `PR1-DEBUGGER1-FIX.md` remaining risks) —
safe-side false refusals. Trainer stamp is computed lazily at first save and
cached (`trainer.py:123-136,474,841`; comment says so) — edits after first save
never restamp. Plus the residuals already recorded above: gitignored imported
`.py` invisible, canonical-hash type collisions (journal-only), save accepting
no-digest stamps, 18 bare tool `load()` sites keeping the warn default.

### Verdict (angle 1): PASS

W-A fixed and verified independently; HIGH-1 and MEDIUM-1 `.py` arm hold; no new
HIGH or MEDIUM regression found in the walk changes. The OPEN items above are
the previously disclosed by-design residuals, not new defects.

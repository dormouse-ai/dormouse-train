# M10 conveyor — Debugger A fix section

Date: 2026-12-13. Worktree `/home/sehaxe/dormouse2/wt/v3-m10-conveyor`
(branch `v3-m10-conveyor` @ `2baf6a3`, uncommitted). Source findings:
`research/M10-DEBUGGER-A.md` (1 MEDIUM, 2 LOW). Edits only in the conveyor
package + `tests/test_conveyor.py`; no commit.

## F1 (MEDIUM) relocated/relative runs break sha validation — FIXED

- `src/dormouse_train/conveyor/manifest.py:171` `entry()`: files inside the
  run dir are now stored as run-relative paths (`tokenize/tokenize.out`);
  external inputs keep absolute paths. Previously absolute (or run-prefixed)
  paths made validation hash the original tree after a copytree relocation.
- `manifest.py:220`: `validate_manifest` resolves rows/gates against the
  manifest's own run dir (`manifest_path.resolve().parent.parent`) first;
  absolute stored paths (legacy manifests, external inputs) fall back to
  themselves via `_resolve`.
- Chosen `--out` form: absolute-resolved at startup — `core.py:268`
  (`Path(out_dir).resolve()`) and `__main__.py:69` (CLI default
  `runs/conveyor` → `<cwd>/runs/conveyor`). Sha recompute semantics unchanged.

## F2 (LOW) producer subfields not enforced — FIXED

- `manifest.py:39` `REQUIRED_PRODUCER_FIELDS` =
  `entry, git_head, tree_sha256, config_sha256, dirty, deps`; `:206-211`
  presence enforced, `git_head` must be a non-empty string.
- Legacy manifests missing `git_head` are rejected by design (stated).
  `deps` presence required, value unrestricted (`"unknown"` passes).

## LOW tree_sha256/deps labelling — no code change

Verified honest after F1: `tree_sha256` still hashes only the conveyor
package `*.py` (`manifest.py:53-60`, docstring "not PR1 whole-tree
identity"), `deps` literal `"unknown"` map (`manifest.py:142`). Scope
unchanged by these fixes.

## Evidence (CPU, threads≤2, stub stages only)

- Suite: `14 passed in 3.75s` (10 baseline + 4 new: relocated-copy tamper
  `tests/test_conveyor.py:206`, relative-out validate+resume `:225`,
  CLI relative-out `:242`, producer-fields `:267`).
- Relocate probe: CLI dry-run exit 0 → copytree → clean copy validates
  exit 0 → 1-byte flip in copy `tokenize.out` → status exit 1,
  `outputs sha/bytes mismatch tokenize/tokenize.out` (+ downstream inputs).
- Relative-out probe: `run/resume/status --out relrun` in tmp cwd all exit 0.
- `ruff check` + `ruff format --check` + `mypy` clean on the package;
  grep `shell=True`/`systemctl`/network imports in package: 0 hits.
  Package LOC 881 (≤900); tests 294.

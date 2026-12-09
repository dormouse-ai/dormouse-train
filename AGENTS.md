# AGENTS.md — dormouse train

Adopted from `anomalyco/opencode`'s practice of instructing many agents in one repository.

## Worktree per task, never the main tree

**One agent, one worktree.** `git worktree add ../wt/<task> -b <branch> origin/main`.
The main checkout is for the manager only. Evidence: opencode `AGENTS.md:4` bases
every worktree on `origin/dev`.

## One logical change per branch

**A branch that does two things is two branches.** Max three hyphenated words in the name:
`fix-keystore-collision`, not `fix-keystore-collision-and-add-retrieval-tests-and-bump-lr`.
Evidence: `AGENTS.md:35`, `:52`.

## Never edit another agent's files

If a file is already modified by someone else, stop and report. Six agents editing one tree
cost this project two days and one lost checkpoint.

## Context is split by package

Do not read the whole repo. `train/`, `core/`, `kernels/` each have their own guide.
Evidence: opencode carries 21 `AGENTS.md` files and 10 skills for this reason.

## The one gate

`make check` = `ruff check .` -> `ruff format --check .` -> `mypy src` -> `pytest --cov`.
No merge with a red gate. Evidence: `check.yml:30-35` runs lint plus the official compiler.

## Test split

**PR: affected tests only.** **Push/nightly: full suite.**
`pytest --lf --ff` for the fast path, `pytest` for the full.
Evidence: `check-test.yml:3-6`, `:128-132`.

## Release is a tag, not a commit

`tools/tag-release.sh` commits only version and changelog, then pushes only the tag.
Evidence: `release.yml:84-99`, `tag-release.sh:33-40`, `:50`.

## Measurements before claims

Every number in `research/` carries its journal path. A claim without a path is deleted.

## Mechanical checks over review prose

A PR that does not fill the template is closed by the workflow, not argued with.
Evidence: `triage-pr-standards.yml:100/159/236`, `triage-slop.yml:57-63`.

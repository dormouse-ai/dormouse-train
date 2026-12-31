# CI/CD audit — dormouse-train vs the AnomalyCo-style practice this repo recorded

2026-12-12. Read-only audit (this file is the only write). CPU only; full
`make check` / GPU tests not run. Cheap checks actually executed:
`bash tools/file-size.sh` (dirty tree), `make -n regression`, `uv lock --check`,
and a `git show origin/main:<path>` reconstruction of the ratchet against
`origin/main`'s own baseline. One `gh api` probe for branch protection (see §8).

HEAD `f9c22f5` (`config-budget`), 30 ahead of `origin/main` `946c54f`; working
tree dirty (246 porcelain entries at audit time, still growing — the tree is
not a CI subject, `origin/main` is). Several findings below differ between
HEAD and `origin/main`; both are stated.

## 0. Target, as this repo itself recorded it (not web claims)

Sources in-repo: `research/ANOMALY-PRACTICES.md` (read at anomalyco commits
`48967cd`/`7d682a3`/`5cbcc05`, 2026-12-08/09 — `:7-9`),
`research/CI-CD.md:15-27`, `research/REPO-STRUCTURE.md:106`.

| Recorded AnomalyCo practice | Record |
|---|---|
| Two-tier CI: PR = lint + official `tsc` + affected tests; push/nightly = full tier | `ANOMALY-PRACTICES.md:24,68-95` |
| Affected-only test selection on PR (`turbo test --affected`) | `:25,87-92` |
| Machine PR hygiene: title regex, linked issue, template sections, slop-PR closure | `:23,58-66` |
| One logical change per PR; short ≤3-word hyphen branches, worktrees, `dev` base | `:21-22,43-50` |
| Gate before tag; release commit touches only version+changelog; tag pushed alone | `:28-30,99-111` |
| Credential split: build jobs get no secrets; sign/publish in protected env, artifacts as data | `:31,113-117`; `REPO-STRUCTURE.md:106` |
| Generated artifacts regenerated and diffed in CI | `:26,94-95` |
| One version source + changelog edited by release job | `:28,99-102` |

Anything about anomalyco repos *today* beyond these records is REPORTED and
was not web-checked in this audit (see §8).

## 1. Workflow inventory (HEAD tree)

| File | Triggers | Jobs (timeout) | Action pins | Install |
|---|---|---|---|---|
| `check.yml` | `push` (all) + PR `:3-5` | `check` 20m `:17`; `gpu` 40m `:79`, `if: vars.GPU_RUNNER_ONLINE=='true'` `:77` | `checkout@v4`, `setup-uv@v5` `:19-20` | siblings clone `:33-40`, `uv sync --frozen … --no-install-package dormouse-kernels` `:45` (+ optional token pip install `:47`) |
| `pr-fast.yml` | PR `:6-7` | `affected` 15m `:19` | same majors `:21,24` | same frozen `:39` |
| `nightly.yml` | cron `0 2 * * *` + dispatch `:6-9` | `full` 60m `:18` | same + `github-script@v7` `:48` | same frozen `:36` |
| `deps.yml` | PR, paths `pyproject.toml`/`uv.lock` `:6-7` | `review` **no timeout** `:14-16` | `dependency-review-action@v4` `:18` | `pip install uv` (unpinned) `:23`, `uv lock --check` `:24` |
| `security.yml` | cron Mon 03:00 + push to `main` `:5-9` | `codeql`, `secrets` — **no timeouts** `:16,24` | `codeql-action@v3` `:20,23` | none (grep only `:34,42`) |
| `triage.yml` | `pull_request_target` opened/edited/reopened `:6-7` | `standards` — **no timeout** `:15-16` | `github-script@v7` `:18` | n/a (API script) |
| `release.yml` | push tags `v*` `:6-8` | `build` 25m `:16` | majors + `upload-artifact@v4` `:51`, `softprops/action-gh-release@v2` `:55` | same frozen `:34`; `KERNELS_TOKEN` in the build job `:32` |

Sibling precedent: `../dormouse-kernels/.github/workflows/ci.yml` SHA-pins
actions (`checkout@3d3c42e… # v7.0.1`) and offers `workflow_call`. Train pins
nothing to a SHA anywhere.

## 2. Dimension tables

Costs are agent-hours for the fix PR (incl. its own CI), excluding waiting.

### D1. Required checks & branch protection

| | |
|---|---|
| CURRENT | `check.yml:3-5` runs on push+PR. GitHub classic protection on `main` (one `gh api …/branches/main/protection` probe, captured before a TLS hang killed retries): `required_status_checks{strict:true, contexts:["check"]}`; `required_pull_request_reviews{dismiss_stale:true, require_code_owner_reviews:false, required_approving_review_count:0}`; `enforce_admins:false`; `required_linear_history:true`; force-push/deletion off; signatures off. No CODEOWNERS file exists (checked repo root + `.github/`). |
| GAP | Only the single `check` job gates merge. `pr-fast` (`affected`), `deps` (`review`), `triage` (`standards`), `security` (`codeql`/`secrets`) are never required contexts, so a PR can merge with any of them red/absent. 0 approvals + `enforce_admins:false` = an admin direct-push to `main` bypasses the gate entirely (the push-triggered `check` runs *after* the fact). `triage.yml` cannot gate anyway: the script only comments (`:48-57`), never `setFailed`/exit — unlike the recorded AnomalyCo slop closure (`ANOMALY-PRACTICES.md:64`). |
| FIX | GitHub-side (no repo diff): add `affected` + `review` to required contexts once they are reliably green (D3 first); set `enforce_admins:true`; decide approvals ≥1. Repo-side so triage *can* gate: `triage.yml` script add `core.setFailed(problems.join('; '))` in the non-empty branch. |
| Cost | settings 0.25 h; triage fail 0.5 h |

### D2. Local == CI parity (`make check` vs `check.yml`)

| Step | `Makefile:13-20` (local) | `check.yml:52-72` (CI) | Same? |
|---|---|---|---|
| 1 | `bash tools/file-size.sh` | ruff check `:53` | order differs |
| 2 | `anti_slop.py` | ruff format `:56` | |
| 3 | `ruff check .` | mypy `:59` | |
| 4 | `ruff format --check .` | ratchets: file-size + anti_slop `:64-66` | same set, moved last |
| 5 | `mypy src` | pytest `:69` | |
| 6 | `pytest -q --cov=dormouse_train --cov-report=term-missing` | `pytest --cov --cov-report=term-missing` (no `-q`) | cov target default vs explicit |
| 7 | `tools/repro.py --out /tmp/dormouse-repro` | `make repro` `:72` → `Makefile:28-29` | **identical** (the one island) |

Interpreter/install also differ: local assumes `.venv` + `PYTHONPATH=src:../core/src:../dormouse-kernels/src` (`Makefile:1-2,7`:
plain `uv sync --frozen --extra dev`, siblings must pre-exist); CI clones
`../core` at `v0.1.0` (`:33-40`), syncs with `--no-install-package
dormouse-kernels` (`:45`), then runs gates via `uv run …` (`:53,56,59,69`) —
`uv run` without `--frozen/--no-sync` may re-lock/re-sync, masking a stale
lockfile locally-green/CI-red (deps job catches staleness only on path-matched PRs).

**FROZEN verdict:** HEAD workflows *do* use `uv sync --frozen` (all four
syncing workflows). **`origin/main` does not**: `git diff origin/main HEAD --
.github/workflows/check.yml` shows main still has
`sed -i '/dormouse-core = { path/d; …'` + `uv add --no-sync "dormouse-core @ …@v0.1.0"`
+ non-frozen `uv sync`. The PR-PIPELINE-noted drift is fixed only on the
unmerged `config-budget` branch. Nightly on main therefore still rewrites
`pyproject.toml` in-runner, the exact failure mode CI-CD/PR-PIPELINE describe.

| FIX | Make CI call the local gate: replace `check.yml:52-69` steps with one step `run: make check` (venv from the frozen sync is `.venv`, `Makefile:1`). Or minimum: reorder ratchets first + `uv run --frozen --no-sync …`. Land the HEAD workflow hunks (`siblings`+frozen in check/nightly/pr-fast/release) as the first PR off `origin/main`. |
|---|---|
| Cost | 0.5–1 h |

### D3. Gate coverage

| Gate | CURRENT (file:line) | GAP |
|---|---|---|
| file-size ratchet | cap 660, growth 120%, floor 10 (`tools/file-size.sh:34-36`); `CONTRIBUTING.md:22` still says 600 | **RED on clean `origin/main`**: reconstructed vs main's own baseline (72 entries, 102 src files): **19 FAILs** — cap: `config_validate.py` 964, `loops.py` 751, `lowbit_mm.py` 696 (not in baseline), `model.py` 884, `trainer.py` 888; growth: `config.py` 581/379, `config_load.py` 523/429, `data/bin.py` 140/91, `data/manifest.py`, `eval/bpb.py`, `model/__init__.py`, `decode.py`, `model_loss.py`, `scan.py`, `tape.py`, `eightbit.py` 621/212, `checkpoint.py` 482/282, `graph.py`, `spectral.py`. Dirty HEAD tree: 25 FAILs (executed). Rebaselining (`--update`) cannot fix the 5 cap FAILs. |
| lint / format / types | ruff check+format, mypy strict (`pyproject.toml:63-86`; `check.yml:53-59`) | present both sides; order only (D2) |
| unit tests | `pytest --cov` in check (`:69`), full `-q` in release (`release.yml:41`), affected-only in pr-fast (`pr-fast.yml:45-68`) | release runs **no** cov/ratchets/mypy/repro — weaker than the PR gate it publishes from |
| coverage floor | `fail_under = 80` (`pyproject.toml:106`, = `CONTRIBUTING.md:26`); nightly overrides `--cov-fail-under=93` (`nightly.yml:43`) | two floors: PR passes at 80, night may fail (or be permanently red) at 93. Actual % unverified (suite not run). |
| repro/seed | `tools/repro.py` in check via `make repro` (`check.yml:72`); deterministic seed 0 (`tools/repro.py` `default_rng(0)`) | ok in check; absent in nightly/release |
| regression band | nightly step `run: make regression` (`nightly.yml:44-45`) | **BROKEN**: train `Makefile` has no `regression` target — `make -n regression` → "No rule to make target". Nightly cannot pass that step regardless of code. (`CI-CD.md:10` and `nightly.yml:3` claim the band exists.) |
| anti-slop | `tools/anti_slop.py` bans `.item()`/`data_ptr`; allowlist hardcodes `eightbit_triton.py:269-274` line numbers | allowlist rots silently on any edit above those lines (false red or, if "fixed" by deleting, false green) |
| secrets / paths | weekly+main-push only (`security.yml:5-9`); 3 regex shapes (`:34`), home-path grep (`:42`, exempts `research/`) | a secret in a PR branch is not scanned until after merge to main; no gitleaks-class tool |
| lockfile freshness | `uv lock --check` in deps job only (`deps.yml:24`); verified locally today: exit 0 ("Resolved 86 packages") | path-filtered: a pyproject change via a path the filter misses (it covers the two right files) — mainly the unpinned `pip install uv` (`:23`) makes the check non-reproducible |
| generated artifacts | none in train CI | AnomalyCo recorded practice (`ANOMALY-PRACTICES.md:26`) unimplemented; `pyproject.toml:42` kernels-wheel URL couples train releases to a train-repo asset (see D5) |

| FIX | P0: split-or-cap-raise PR per cap FAIL (reason stated, per `file-size.sh:19-33` history note); rebaseline growth files in the same PR. Add `regression` target to `Makefile` (port the seeded band) *or* delete `nightly.yml:44-45` + the claim. Add `pull_request:` trigger to the `secrets` job. Pick one coverage floor from a measured run. |
|---|---|
| Cost | ratchet green: 4–10 h (splits) or 1 h (cap raise + rebaseline, review-heavy); regression target 2–4 h, stopgap removal 0.25 h; secrets trigger 0.25 h; coverage measure+set 1 h |

### D4. GPU / nightly / kernel parity (Lean v3)

| CURRENT | GAP |
|---|---|
| Nightly: cron+dispatch, CPU full suite at cov 93 + broken regression step + auto-issue (`nightly.yml:6-9,42-56`). GPU job exists only when `vars.GPU_RUNNER_ONLINE=='true'` (`check.yml:77`), runs `pytest tests -m gpu` (`:104`), 40m. `make smoke` (`Makefile:25-26`) is referenced by no workflow. | No scheduled GPU job, no smoke train in CI. GPU-runner variable state unverifiable (§8). When the GPU job is skipped the required `check` context still passes — GPU redness can never block. |
| `wt-v3/v3/check.sh:1-25` = openspec validate → `lake build` (Lean) → reference tests → kernel-vs-reference compare. | **Integrated nowhere**: not referenced in train `.github/workflows/*`, and not in `wt-v3/.github/workflows/*` either (grep-verified). The strongest parity gate in the container runs only by hand. |
| `dormouse-kernels` has its own SHA-pinned `ci.yml` with `workflow_call`. | Train CI never calls it (no reusable-workflow reference in any train workflow); kernels tests skip silently without `KERNELS_TOKEN` (`check.yml:49`). |

| FIX | New `v3.yml` (scheduled + dispatch, non-required until green): install lean toolchain, run `bash v3/check.sh` from a wt-v3 checkout — or fold into kernels CI as `workflow_call` and call it from train `check.yml`. Add `make smoke` to nightly after D3 regression fix. |
|---|---|
| Cost | v3 job 2–4 h (toolchain pinning is the risk); smoke step 0.25 h |

### D5. Release pipeline

| CURRENT | GAP vs recorded practice |
|---|---|
| Tag `v*` → frozen install → `pytest -q` → `uv build` → clean-venv wheel install+import (`release.yml:40-50`) → `softprops/action-gh-release@v2` with `dist/*` (`:51-59`). `tools/tag-release.sh` refuses a dirty tree, tags, pushes only the tag. | 1. **Credential split absent**: the build job holds `KERNELS_TOKEN` (`:32`) *and* `contents: write` (`:11`) *and* executes repo code — the exact shape `ANOMALY-PRACTICES.md:113-117`/`REPO-STRUCTURE.md:106` record as the thing to avoid. 2. Tag-release is weaker than the recorded original: no version-only-diff enforcement, no tag↔`pyproject.toml` version-match check, no changelog check (`tools/tag-release.sh:1-8` whole file). 3. "Gate before tag" is inverted: the tag already exists when the workflow runs; the gate protects publish, not tagging. 4. No `make build` target in train (release calls `uv build` directly); smoke import checks `dormouse_train` + `model.lowbit_mm` only, not the `dorm-train` entrypoint (`pyproject.toml:23`). 5. Trigger `tags: ['v*']` accepts any `v*` tag. dorm-runtime (Rust, `REPO-STRUCTURE.md:118`) lives outside this repo — its pipeline is out of audit scope/unverified. |

| FIX | Split `release.yml` into `build` (no secrets, no write perm) → `publish` (`environment: release`, `contents: write`, downloads artifact, runs no repo code beyond smoke-import of the built wheel). Strengthen `tag-release.sh`: fail if `git diff --name-only` (pre-tag) or the tag tree differs outside `pyproject.toml`/`uv.lock`/`CHANGELOG.md`; fail if tag ≠ `pyproject.toml` version. Regex trigger `v[0-9]+.[0-9]+.[0-9]+`. |
|---|---|
| Cost | 2–3 h |

### D6. PR hygiene

| CURRENT | GAP |
|---|---|
| Template: `## What/Why/Evidence/Gates/Files` (`pull_request_template.md:1-27`) with command/output slots (`:11-14`), no-test-weakening and 660-line checkboxes (`:19-22`). Title/conventional-commit rule exists only in `CONTRIBUTING.md:34`. `tools/check_pr.py`/`pr.sh`: **absent** (ls-verified). No CODEOWNERS. No OpenSpec field in template (4 open changes under `openspec/changes/`). | Triage enforces less than the template promises and less than recorded AnomalyCo practice: title ≥12 chars (`triage.yml:28`), not the conventional/title regex (`ANOMALY-PRACTICES.md:60`); body ≥120 + `## What`/`## Evidence` (`:25-27`) — no `## Why`, no Gates verification, **no linked issue** (`:61` recorded), and outcomes are comments only (D1). "OpenSpec change:" line missing, so spec-less mechanism PRs (vision-encoder, `PR-PIPELINE.md:140-145`) pass the bot. `PR-PIPELINE.md:257-263` already flagged missing Rollback/Not-built lines. Branch names in practice (`feat/…` in `PR-PIPELINE.md:159-216`) contradict the recorded ≤3-hyphen-words/no-prefix rule (`ANOMALY-PRACTICES.md:21`) — a deliberate-or-drift decision nobody recorded. |

| FIX | Template: add `OpenSpec change: <name|none + reason>`, `Rollback: <flag off>`, `Not built: <…>` under `## What`. Triage: title regex aligned with `CONTRIBUTING.md:34` (pick one source of truth), require `## Why`, require linked-issue/keyword or `spec:` exception, `core.setFailed` (D1). Add `CODEOWNERS` (`.github/` human-only per `REPO-STRUCTURE.md:124` proposal) and flip `require_code_owner_reviews` GitHub-side. Optional local mirror `tools/check_pr.py` (same regexes) so authors see it pre-push. |
|---|---|
| Cost | template+triage 0.5–1 h; CODEOWNERS 0.25 h; check_pr.py 1 h |

### D7. Flakiness / timeouts / cache / concurrency

| CURRENT | GAP |
|---|---|
| Timeouts: check 20m, gpu 40m, pr-fast 15m, nightly 60m, release 25m. **No timeout**: `deps.yml`, `security.yml` (both jobs), `triage.yml` → GitHub default 360 min. Concurrency cancel-in-progress: `check.yml:7-9`, `pr-fast.yml:9-11` only. Cache: `setup-uv@v5 enable-cache: true` in 5 workflows (default keying on the lockfile — setup-uv default behaviour, REPORTED not locally verified). | Three workflows can burn 6 h on a hung job. Nightly/release/security have no concurrency group (overlapping nightly runs; two tags racing one release). No retries anywhere (no flaky-test retry config in `pyproject.toml:100-103` either). `pr-fast.yml:48` `git merge-base origin/main HEAD` assumes a fetched `origin/main` under `fetch-depth: 0` (`:22-23`) — brittle if the default branch or remote ref shape changes; stem-grep mapping (`:57-61`) misses dynamically-imported/renamed modules and the `-m "not gpu and not slow"` fallback (`:52`) uses a `slow` marker never declared (`pyproject.toml:103` declares only `gpu`). |

| FIX | `timeout-minutes: 10` on deps/review, security/codeql+secrets, triage/standards. Concurrency: nightly `group: nightly, cancel-in-progress: false`; release `group: release-${{ github.ref }}, cancel-in-progress: false` (never cancel a publish). Declare `slow` marker or drop it from `pr-fast.yml:52,65`. |
|---|---|
| Cost | 0.5 h total |

## 3. Prioritized fix list

### P0 — blockers to a green, gating CI

1. **file-size ratchet red on clean main** (19 FAILs, §D3).
   Sketch (split preferred; cap-raise only with stated reason per
   `tools/file-size.sh:19-33`): split `config_validate.py`/`model.py`/
   `trainer.py`/`loops.py`/`lowbit_mm.py` below 660; then
   `bash tools/file-size.sh --update` in the same PR for growth files.
   Verify: on a clean `origin/main` worktree, `bash tools/file-size.sh`
   exits 0.
2. **Nightly regression step calls a nonexistent target** (`nightly.yml:44-45`).
   Sketch: add `regression:` target to `Makefile` running the seeded band,
   or delete the step + fix `nightly.yml:3`/`CI-CD.md:10` claims.
   Verify: `make -n regression` exits 0; dispatch nightly once.
3. **Land the frozen-sync workflow hunks on main** (main still `sed`+`uv add`,
   §D2). Sketch: cherry-pick `siblings`+`uv sync --frozen` hunks from
   `git diff origin/main HEAD -- .github/workflows/` into PR1.
   Verify: `grep -rn 'uv add' .github/workflows/` empty;
   `grep -rn 'uv sync --frozen' .github/workflows/` hits in all 4 syncing files.
4. **Protection reality** (GitHub-side): add `affected`+`review` required
   contexts after 1–3 are green; `enforce_admins: true` (decision).
   Verify: re-run the `gh api …/branches/main/protection` probe.

### P1 — parity and enforcement

5. **CI = `make check`** (§D2): replace `check.yml:52-69` with `run: make check`;
   interim: reorder ratchets first + `uv run --frozen --no-sync`.
   Verify: `diff <(grep -E 'run:' .github/workflows/check.yml) <(sed -n 13,20p Makefile)` shows one gate.
6. **Triage actually gates** (§D6+D1): `core.setFailed`, title regex =
   `CONTRIBUTING.md:34`, require `## Why` + linked issue/OpenSpec line.
   Verify: open a title-`fix` PR; `standards` job fails with the comment.
7. **Secrets scan on PRs** (§D3): add `pull_request:` to `security.yml:5-9`
   (secrets job only via `if:`/`needs` split if CodeQL-on-PR cost matters).
   Verify: push a fake `sk-…{20,}` string in a scratch branch; job red, then revert.
8. **One coverage floor**: measure once (`pytest --cov` on clean main),
   set `pyproject.toml:106` and `nightly.yml:43` to the same number.
   Verify: both greps print the same value; `make check` cov line ≥ floor.
9. **Release credential split + tag discipline** (§D5): two jobs,
   `environment: release` on publish; `tag-release.sh` version-only-diff +
   tag==version checks; tag regex. Verify: `bash tools/tag-release.sh v0.0.0-test`
   on a dirty/version-mismatched tree exits 1 before pushing.
10. **CODEOWNERS + owner reviews** (§D6): add `.github/CODEOWNERS`
    (`.github/` human-only; `src/dormouse_train/{data,model,optim,train,eval}/` owners).
    Verify: PR touching `.github/` requests the owner; flip
    `require_code_owner_reviews` GitHub-side.

### P2 — polish

11. Timeouts + concurrency groups (§D7 sketch). Verify: `grep -n timeout-minutes .github/workflows/*.yml` covers every job.
12. SHA-pin actions (kernels-repo precedent) + Dependabot `github-actions`
    ecosystem; replace `deps.yml:23` pip-uv with `setup-uv` at the same pin
    as other workflows. Verify: `grep -rhoE 'uses: [^ ]+@[0-9a-f]{40}' .github/workflows/ | wc -l` equals total `uses:` count.
13. Local `tools/check_pr.py` mirroring triage regexes; template
    Rollback/Not-built/OpenSpec lines (§D6). Verify: `python tools/check_pr.py` on a bad title exits 1.
14. `CONTRIBUTING.md:22` 600→660; declare `slow` marker (`pyproject.toml:103`)
    or drop from `pr-fast.yml`; anti_slop allowlist by symbol not line number.
    Verify: `grep -rn '600 lines' CONTRIBUTING.md` empty.
15. v3/Lean + kernels `workflow_call` scheduled job (§D4); `make smoke` in
    nightly. Verify: scheduled run reaches `v3 gate: PASS` (`wt-v3/v3/check.sh:25`).
16. Generated-artifact check if/when a generated surface lands in train
    (recorded AnomalyCo practice, currently nothing to regen). Verify: n/a until then.

## 4. What could NOT be verified from this machine

| Item | Why |
|---|---|
| Rulesets list, `GPU_RUNNER_ONLINE` / `KERNELS_TOKEN` presence | `gh api` probe: protection JSON captured once, then TLS hang → killed; variables/rulesets inconclusive. Re-probe when GitHub is reachable. |
| GPU runner existence/labels, self-hosted capacity | same; no runner visible from repo |
| Actual coverage % and full-suite pass/fail | full suite deliberately not run (CPU-only, cheap-checks mandate) |
| Flakiness history / Actions run durations / cache hit rates | no run history pulled |
| Reachability of `pyproject.toml:42` kernels wheel URL and sibling tags | not fetched (offline audit) |
| dorm-runtime release pipeline | outside the train repo (`REPO-STRUCTURE.md:118`); not audited |
| anomalyco/opencode CI *today* | only the in-repo records at 2026-12-08/09 commits (§0); present-tense claims beyond that are REPORTED, unverified |

In-repo facts verified directly: all 7 workflow files (above), `Makefile`,
`pyproject.toml`, template, absence of CODEOWNERS/`tools/check_pr.py`,
file-size ratchet red on clean `origin/main` (19) and dirty HEAD (25),
missing `regression` target, `uv lock --check` exit 0, HEAD-vs-main workflow
diff (`uv add` only on main), `wt-v3/v3/check.sh` unreferenced by any workflow.

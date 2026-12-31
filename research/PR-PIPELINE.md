# PR pipeline inventory — dormouse-train (2026-12-12 audit)

Read-only audit. Nothing staged, committed, or pushed by this document.
HEAD verified: `config-budget` @ `f9c22f5`
(`f9c22f567d15b569dae51d6777a52297c13ffbb0`), **30 commits ahead of
`origin/main` (`946c54f`), 0 behind**. `origin/night/dec10` @ `a19823e`
is an ancestor of HEAD (HEAD is 5 ahead of it, 25 ahead of main).
`gh pr list` worked once: PR #2 "Night work: protocol, install, research
records, 191M" on `night/dec10`, OPEN (2026-12-10). `gh pr view 2` failed:
GraphQL POST TLS handshake timeout. GitHub reachability: REST list OK,
GraphQL view timed out — treat `gh` as flaky, retry before relying on it.

Working tree: 158 porcelain entries = 34 tracked-modified files
(`git diff --stat`: 2,239 insertions, 98 deletions) + 124 untracked.
Nothing is staged.

## 1. Inventory by change

### 1a. Tracked-modified files grouped

| Group | Files (diffstat) |
|---|---|
| pyramid-ivf | `model/ivf.py` (+37: `TwoLevelIndex.probe()`/`n_cells`, euclidean ranking), `model/keystore.py` (+278: IVF search path + causal candidate masking `cand < position + pos_offset`), hunks in `config.py`/`config_load.py`/`config_validate.py`/`model.py`/`train/wiring.py`, `tests/test_keystore_ivf.py` (new, 259 l.) |
| tape-content-read | `model/tape.py` (+78), hunks in `config*.py` (`tape_address_mode`), `model/model.py` (tape build + `tape_content_reads` counter), `train/wiring.py` (arm), `tests/test_tape.py` (+365) |
| step-jepa-segments | `model/step_jepa.py` (new, 210 l.), `model/model_loss.py` (+48), hunks in `config*.py` (`step_jepa_*`), `model/model.py` (head build), `train/trainer.py` (journal params), `train/wiring.py` (arm), `tests/test_step_jepa.py` (new, 317 l.), `configs/step_jepa_{a_control,b_arm,b2_arm,c_arm}.toml` (new) |
| step-jepa2 (faithful, unwired) | `model/step_jepa2.py` (new, 565 l.) + `tests/test_step_jepa2.py` (new, 160 l.). **Not imported by the model path** — only its test imports it. Standalone experimental module. |
| loop-input-injection | **No src change.** `model/loops.py` diff (+111) is the vision insertion (below), not injection. Injection exists only as untracked `tools/loop_inject_proto.py` (+ sibling protos). Grep: no `loop_input_injection`/`loop_inject` in `src/`. |
| vision-encoder (**no OpenSpec change**) | `model/vision_encoder.py` (new, 128 l.), `model/loops.py` (`insert_vision_encoder`), `model/model.py` (vision hunks), `config*.py` (`vision_*` fields), `tests/test_vision_encoder.py` (new, 192 l.), `tools/vision_smoke.py` |
| shared-infra | `train/freeze.py` (patterns add `keystore.`, `loop_gates.`, `step_jepa.`, `tape.`), `train/checkpoint.py` (`warm_start` allows missing `keystore.`/`step_jepa.`), `cli.py`+`trainer.py` (`--allow-code-drift` plumbing; `checkpoint.load`/`resume.py` already committed on this branch), `pyproject.toml` (+`flash-linear-attention>=0.6.1`, used by existing `model/parallax.py`) + `uv.lock` (+433), `model/__init__.py` (+2) |
| tsct/quant fixes | `model/block.py` (TSCT rank pass-through; `native_ternarize(bits=4)` instead of reading global `factor_bits` — the block-0 int4 fix), `model/moe.py` (rank param + single-expert eager shortcut), `model/fp4_bwd.py` (K>1024 chunked quantise), `model/lowbit_mm.py` (alignment 128→64), validate hunk for `factor_bits` refusal |
| tests (shared) | `test_freeze.py` (+50), `test_checkpoint.py` (+26), `test_code_identity.py` (+41), `test_config.py` (±27), `test_trainer.py` (+40), `test_moe_dispatch.py` (+50), `test_quant.py` (+30), `test_fp4_pair_pack.py` (+73), `test_agentic_run.py` (+31), `test_anneal.py` (+18) |
| configs/tools | `configs/sft_posttrain.toml` (M) + 9 new `sft_posttrain_*.toml`, `tools/agentic/evaluate.py` (M) |

### 1b. Untracked non-src material

- **Configs**: `sft_posttrain_{fix1,fix2,fix3,full,full_r2cont,keystore,loop,plain,smoke}.toml`,
  `three_block_{a,b}.toml`, `configs/speed100k/` (60K), step_jepa arms (above).
- **Tools (~28)**: builders (`build_sft_posttrain_fix{,2,3}.py`, `gen_ocr_smoke.py`),
  prototypes (`*_proto.py`, `step_jepa*_test.py`, `pyramid_ivf.py`, `tape_*.py`,
  `loop_inject_proto.py`, `keystore_probe.py`, `jepa_*_diag.py`), `train_tokenizer64k.py`,
  `night_supervisor2.sh` + `tools/night_stages/`.
- **Research**: ~37 `.md` notes + ~15 `.json` result files (incl.
  `jepa-step-results.json`, `step_jepa2*_results.json`, `pure_text_*.json`,
  `tokenizer64k-measurement.json`).
- **NEVER COMMIT**: `data-ocr-smoke/` (1.6 GB, untracked, not gitignored),
  `data-posttrain-fix{,2,3}/` (2.2–2.7 MB each, not covered by `.gitignore`
  `data-posttrain/`), `tokenizer64k_atomic.json` (4.6 MB artifact),
  `research/speed100k_data/` (1.3 MB generated data). Manager: add
  `data-ocr-smoke/`, `data-posttrain-fix*/` to `.gitignore` in the tools PR
  or a `chore/gitignore` PR before any broad `git add`.

### 1c. Shared files: splittable by hunk, not by file

Verdict: **cannot be split per-PR by whole file; can be split by hunk**
(`git add -p`). Hunks sit in separate regions per mechanism, verified via
`git diff -U0` headers:

| File | tape hunks | ivf hunks | jepa hunks | vision hunks | infra hunks |
|---|---|---|---|---|---|
| `config.py` | `tape_address_mode` l.256 | `keystore_*` l.418 | `step_jepa_*` l.384 | `vision_*` l.352 | — |
| `config_load.py` | `tape_address_mode` l.441 | `keystore_*` l.317 | `step_jepa_*` l.330 | `vision_*` l.270 | — |
| `config_validate.py` | l.177 | l.272 | l.1088 | l.1037 | `factor_bits` refusal l.678 |
| `model/model.py` | l.134, 587 | l.377 | l.388 | l.233 | — |
| `train/trainer.py` | — | — | l.427, 705 | — | drift l.423 |
| `train/wiring.py` | l.148 | l.46 | l.155 | — | — |
| `train/checkpoint.py` | — | `keystore.` allowance | `step_jepa.` allowance | — | one hunk, both |
| `train/freeze.py` | `tape.` in pattern | `keystore.` in pattern | `step_jepa.` in pattern | — | one hunk, all |

Rules that keep each PR buildable:

1. A mechanism PR takes **all its hunks together**: config field +
   loader pass-through + validate block + model build + wiring arm +
   its freeze/checkpoint allowances. Splitting any one away breaks
   import or `MissingReport` arming.
2. `freeze.py`/`checkpoint.py` allowances are regex/prefix only — safe
   to land in the infra PR first (inert when the mechanism is absent).
3. Stage with `git add -p <file>` per hunk-region above; after staging,
   `git diff --cached --stat` must show only that PR's files, then run
   the gate (§4) on the staged tree (worktree, §5).

## 2. OpenSpec reconciliation

All four `tasks.md` files still have every box unchecked — checkboxes
were never ticked during implementation. Do not archive on implementation
alone; tick from evidence, then apply the spec deltas below.

### pyramid-ivf — implemented, renamed. Archive after delta.
- Impl: `keystore_search`/`keystore_ivf_clusters`/`keystore_ivf_probes`
  (spec: `ivf_probes`); counter `keystore_ivf_probes` (spec: `ivf_search`
  + journalled `ivf_scanned`); callsite is `KeyStore` search with causal
  masking, via `TwoLevelIndex.probe()` (spec task 2.1 asked to pin this
  callsite before editing — now pinned in code, must be recorded in spec).
- Done: flag+counter (1.1/1.2 in renamed form), mechanism (2.1), tests
  `test_keystore_ivf.py` (3.1/3.2). Offline gate 4.1 already met by
  `tools/pyramid_ivf.py` (recall@1 1.000 @ p=64, 3.79% scanned); the
  model-path reproduction through counters still needs recording.
- Spec delta before archive: rename flag/counter in proposal+tasks,
  record callsite + causal masking, tick 1.1–3.2, record 4.1 numbers
  (incl. wall-time caveat 1.518s vs 0.240s), keep 4.2 Gaussian control
  labelled as expected-miss. **Archive-ready after delta.**

### tape-content-read — implemented, counter renamed. Archive after delta + gate.
- Impl: `tape_address_mode` matches spec; counter is
  `tape_content_reads` (plural) in `model.py:590`, `loops.py:771`,
  `wiring.py:150` (spec: `tape_content_read`); extra validate rule
  `tape_cells >= seq_len` for content mode (beyond spec 1.1).
- Tests: `test_tape.py` +365 lines. Spec 3.1/3.2 probes need their
  numbers recorded; 4.1 gate (reverse32 >= 0.50, copy32 >= 0.80) was
  NOT-YET-MEASURED in the spec — manager must paste the measured values
  from the agent report/`research/TAPE-*.md` into the PR body and spec.
- Spec delta: counter rename, extra validate rule, tick 1.1–3.2, record
  4.1/4.2 numbers. **Archive-ready after delta.**

### step-jepa-segments — partially implemented, names diverged. Do NOT archive yet.
- Impl fields: `step_jepa_weight`, `step_jepa_var_weight`,
  `step_jepa_cov_weight`, `step_jepa_contrast_weight` (spec:
  `step_jepa_segment_mode` + `step_jepa_contrastive_weight`).
  **There is no `step_jepa_segment_mode` in src.** Counter armed is
  `step_jepa_loss` (spec 1.2 names `step_jepa_contrastive`).
- Open: 2.1 span-source decision (spec: record in `JEPA-INTEGRATION.md`
  follow-up) and 2.2 tool-call segmentation unverified in spec terms;
  4.2 GPU A/B NOT-YET-MEASURED (proposal: held-out 1.3207 vs 1.2898
  control, 0/3 tasks — inconclusive-to-negative).
- `step_jepa2.py` (faithful module) is a separate unwired experiment,
  not part of this change's tasks.
- Spec delta required before archive: rename fields/counter, state
  plainly whether tool-call segmentation landed or turn-run fallback is
  the shipped behaviour, record 4.2 numbers or mark task deferred with
  reason. **No archive until 2.1/2.2 are answered in the spec.**

### loop-input-injection — proto only. Deferred, no src PR.
- Zero src change (see §1a). Tasks 1.1–4.2 all open; 2.2 explicitly
  says STOP if `research/LOOP-INJECT-PROTO.md` verdict does not exist
  (file is `research/LOOP-INJECT.md`, untracked). 4.1/4.2 NOT-YET-MEASURED.
- **Recommendation: defer the change.** Land only a docs/proto PR
  (openspec change + `tools/loop_inject_proto.py` + research note) in
  the tools batch, or hold entirely. No archive, no mechanism PR until
  prototype verdict + 4.1 numbers exist.

### vision-encoder — implemented, no spec at all.
- Needs its own `openspec/changes/vision-encoder/` (proposal+tasks,
  flag `vision_encoder` default-off + `vision_tokens` counter semantics
  already in code) before its PR, or an explicit manager decision to
  ship spec-less. Template requires one logical change; a spec-less
  mechanism PR will not pass review discipline this repo set for itself.

## 3. PR sequence (manager executes; nothing pre-staged)

Branching: template (`pull_request_template.md:26`) prescribes
`git worktree add ../wt/<task> -b <branch> origin/main`. **Do not branch
off dirty `config-budget`** (30 ahead of main, 158 dirty). Each PR below
is a fresh branch off `origin/main`; the manager cherry-picks or
re-applies hunks from the `config-budget` tree per file (worktree shares
the object store, so `git cherry-pick`/`git diff` against `f9c22f5` works).
Shared files: `git add -p` by §1c regions. Serial order matters: PR1
first (inert allowances), mechanism PRs after; 2–4 independent of each
other once PR1 lands.

### PR1 `infra/freeze-drift-allowances` — "infra: freeze allowances, code-drift flag, fla pin"
`git add`: `src/dormouse_train/train/freeze.py`
`src/dormouse_train/train/checkpoint.py` `src/dormouse_train/cli.py`
`pyproject.toml` `uv.lock`, plus ONLY the drift hunks of
`train/trainer.py` (`git add -p`, region l.423) and tests
`tests/test_freeze.py tests/test_checkpoint.py tests/test_code_identity.py`.
(Drift plumbing in `resume.py`/`checkpoint.load` is already committed on
`config-budget` but is 30 commits ahead of `main` — verify with
`git log origin/main..HEAD -- src/dormouse_train/train/resume.py` and
cherry-pick if missing on main; the CLI flag without it is dead.)
Why: inert, unblocks PR2–PR4 allowances; `deps.yml` reviews the fla pin.

### PR2 `feat/tape-content-read` — "tape: content-addressed reads behind tape_address_mode"
`git add -p`: tape hunks of `config.py` (l.256), `config_load.py` (l.441),
`config_validate.py` (l.177), `model/model.py` (l.134, 587),
`train/wiring.py` (l.148); whole files `model/tape.py`, `tests/test_tape.py`;
spec delta commit in `openspec/changes/tape-content-read/` (counter rename,
gate numbers). Evidence: `uv run --no-sync python -m pytest tests/test_tape.py -q`
+ copy/reverse probe numbers from `research/TAPE-INMODEL.md` /
`research/TAPE-REVERSE.md`.

### PR3 `feat/keystore-ivf-search` — "keystore: IVF probe search with causal masking"
`git add -p`: ivf hunks of `config.py` (l.418), `config_load.py` (l.317),
`config_validate.py` (l.272), `model/model.py` (l.377), `train/wiring.py`
(l.46); whole files `model/ivf.py`, `model/keystore.py`,
`tests/test_keystore_ivf.py`; spec delta in `openspec/changes/pyramid-ivf/`.
Evidence: pytest `tests/test_keystore_ivf.py tests/test_tape.py` (causal
masking regression cross-check) + recall numbers from
`research/PYRAMID-IVF.md` reproduced through the model path.

### PR4 `feat/step-jepa-head` — "step-jepa: default-off head, contrastive term, journalled parts"
`git add -p`: jepa hunks of `config.py` (l.384), `config_load.py` (l.330),
`config_validate.py` (l.1088), `model/model.py` (l.388),
`train/trainer.py` (l.427, 705), `train/wiring.py` (l.155);
whole files `model/step_jepa.py`, `model/model_loss.py`,
`tests/test_step_jepa.py`, `configs/step_jepa_*.toml` (4 arms);
spec delta (renames + 2.1/2.2 answer, change stays unarchived).
Evidence: pytest `tests/test_step_jepa.py tests/test_config.py` +
`research/JEPA-INTEGRATION.md` A/B numbers (1.3207 vs 1.2898 — state
inconclusive honestly in body).
Then **PR4b** `feat/step-jepa2-faithful` — "step-jepa2: faithful module, unwired":
`model/step_jepa2.py tests/test_step_jepa2.py` only, body states unwired
experiment + follow-up wiring decision. Optional; droppable without
breaking PR4.

### PR5 `fix/tsct-moe-quant-alignment` — "fix: TSCT rank through MoE, block-0 int4 width, fp4 alignment"
`git add`: `model/block.py model/moe.py model/fp4_bwd.py model/lowbit_mm.py`,
`git add -p` factor_bits hunk of `config_validate.py` (l.678);
tests `test_moe_dispatch.py test_fp4_pair_pack.py test_quant.py test_config.py`.
Evidence: those four test files + `research/MOE-VS-DELTA.md` if it carries
the measurement.

### PR6 `feat/vision-encoder` — "vision: native patch encoder behind vision_encoder flag"
**Blocked on spec**: create `openspec/changes/vision-encoder/` first
(manager decision). Then `git add -p` vision hunks of `config.py` (l.352),
`config_load.py` (l.270), `config_validate.py` (l.1037), `model/model.py`
(l.233); whole files `model/vision_encoder.py`, `model/loops.py`,
`tests/test_vision_encoder.py`, `tools/vision_smoke.py`.
Evidence: pytest `tests/test_vision_encoder.py`.

### PR7 `tools/configs-research-batch` — "tools: sft builders, prototypes, research records"
`git add`: `configs/sft_posttrain.toml configs/sft_posttrain_*.toml
configs/three_block_*.toml configs/speed100k/`, builder tools
(`build_sft_posttrain_fix*.py gen_ocr_smoke.py train_tokenizer64k.py`),
`tools/night_supervisor2.sh tools/night_stages/`, `.gitignore` additions
for `data-ocr-smoke/` + `data-posttrain-fix*/`, all research `.md` except
the mechanism notes already claimed by PR2–PR4 (or include them here and
drop from earlier PRs — pick one home per file). **Exclude** data dirs,
`tokenizer64k_atomic.json`, result JSONs unless manager wants artifacts
committed (repo precedent: `research/*.json` artifacts exist on main).
Prototype scripts (`*_proto.py`, `step_jepa*_test.py`, `pyramid_ivf.py`,
`tape_*.py`, `loop_*` tools) ride along explicitly listed, or defer to a
PR8 `tools/prototypes`. Do not let PR7 exceed one logical change —
template: "If this touches two things, split it."

### PR body skeleton (matches template; fill Evidence per PR)

```
## What
<one logical change, flag default-off, counter name>

## Why
<measured number + journal path, e.g. research/PYRAMID-IVF.md>

## Evidence
command: uv run --no-sync python -m pytest <files> -q
output: <paste counts>

## Gates
- [ ] make check green locally (in worktree, §4)
- [ ] git diff --cached -- tests shows additions only
- [ ] new numbers have journal paths + counter proof
- [ ] no file over 660 lines (or baseline updated with reason)
- [ ] no secrets / absolute private paths

## Files
branch: <name> off origin/main; staged hunks per PR-PIPELINE.md §1c
```
Template gaps vs the anomalyco-style practice `triage.yml` enforces:
no rollback/"not built" line, no reviewer/serial-gate field, Files section
is a worktree instruction rather than a file list. Recommend adding
`Rollback: flag off` + `Not built:` lines to the template in PR1's repo
(human PR, not this audit). Triage bot requirements the body must satisfy:
title >= 12 chars and descriptive, body >= 120 chars, `## What` and
`## Evidence` headings present.

## 4. CI readiness

Workflows present: `check.yml` (ruff check, ruff format --check, mypy src,
file-size ratchet + anti_slop, pytest --cov, `make repro`; GPU job gated),
`pr-fast.yml` (tests for changed modules by stem-grep), `nightly.yml`
(full suite --cov-fail-under=93, `make regression`), `deps.yml`
(dependency-review + `uv lock --check` on pyproject/uv.lock changes —
**PR1 triggers it**), `security.yml` (CodeQL weekly + on main push),
`triage.yml` (PR body standards), `release.yml` (tag-triggered).

`Makefile check` = `file-size.sh` → `anti_slop.py` → `ruff check` →
`ruff format --check` → `mypy src` → `pytest --cov` → `tools/repro.py`.
Predicted red points, in order:

1. **file-size ratchet already FAILs on this tree**: `config.py` 674 lines
   (>660 cap), `config_validate.py` 1,169 (>660), and >120%-of-baseline
   FAILs on files today did not touch (`data/bin.py`, `data/sft.py`, …)
   — the `tools/file-size.baseline` is stale relative to HEAD. Manager
   must run `bash tools/file-size.sh` on clean `origin/main` first; if
   red there too, that is a pre-existing blocker to fix (rebaseline with
   stated reason) before any PR's `make check` can be green.
2. **Full suite unknown**: brief reports 595 targeted tests passed at
   audit; no such count exists in `research/` (grep found none). Last
   committed full-suite evidence is `a19823e` "1388 tests" on the night
   branch. Every PR must run full `make check`, not only targeted files.
3. **mypy/format**: today's audit fixes claimed them fixed; unverified
   here (cheap-grep mandate). Re-run; `config_validate.py` at 1,169 lines
   is the likeliest mypy/format hotspot.
4. **pr-fast stem mapping**: new modules (`step_jepa2`, `vision_encoder`)
   select tests by `\bstem\b` grep — fine, their tests mention them.
5. **Coverage floor 93** (nightly): mechanism PRs add tests, low risk;
   prototype tools PR adds uncovered code only if under `src/` (it is not).

Blockers: (a) 158-file dirty tree must never land as one PR — use §3
worktrees; (b) `config-budget` branch itself is 30 ahead of main — decide
whether it becomes one reviewed PR (not recommended: 30 commits mixing
mechanisms) or is mined per §3 and abandoned; (c) gitignore gaps for
data dirs (§1b) before any broad add; (d) vision-encoder has no spec;
(e) loop-input-injection is proto-only, defer.

## 5. Manager command sequence (exact, per PR)

```bash
cd /home/sehaxe/dormouse2/train
git fetch origin
# per PR (example PR2; substitute branch/files from §3):
git worktree add ../wt/tape-content-read -b feat/tape-content-read origin/main
cd ../wt/tape-content-read
# apply hunks from the config-budget tree (object store is shared):
git -C /home/sehaxe/dormouse2/train diff f9c22f5 -- src/dormouse_train/model/tape.py \
  | git apply            # or hand-copy; whole-file cases only
git add -p src/dormouse_train/config.py   # tape hunk only (§1c regions)
git add <whole files per §3>
git diff --cached --stat                  # must match the PR file list exactly
make check                                # full gate, paste output into PR body
git commit -m "tape: content-addressed reads behind tape_address_mode"
git push -u origin feat/tape-content-read
gh pr create --title "tape: content-addressed reads behind tape_address_mode" \
  --body-file <body.md>                   # skeleton §3; retry on TLS timeout
# after merge: tick openspec tasks from evidence, apply spec delta, then
# archive the change (openspec archive) in a follow-up docs commit
```

Verification in this audit: `git status --porcelain | wc -l` = 158 before
and after (only this file added); `git diff --cached` empty throughout.
No `git add`, commit, or push was executed.

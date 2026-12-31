# ECOSYSTEM: repo split map + conveyor artifact contracts

Date: 2026-12-13. Docs only; no code edits, no runs beyond git/ls/wc reads
(OMP_NUM_THREADS=2), no commit.

Owner directive: the engine is a full conveyor for us -- data ingest/dedup/
tokenize -> pretrain -> posttrain (SFT/RLVR) -> eval gates -> ternary export
-> serve; local dev cards now, MTS multi-H100 later. Best, most reliable,
minimal, fastest ecosystem. Standing rules: Python entry points only (no
shell), systemd installed only by the user personally, single-path in the
engine core, blueprint phases 0-4 (`research/ENGINE-V3-BLUEPRINT.md`).

Inputs read: `ARCHITECTURE.md` (repo split rule, layer contracts),
`research/ENGINE-V3-BLUEPRINT.md` phases 0-4, `research/MTS-H100-ENGINE.md`
(cluster design -- cited, not duplicated), `research/REWRITE-PRACTICES.md`
(revised top-5, section R4), `research/BEST-DATA.md` (pipeline stages),
`research/TRAIN-UNDERSTANDING.md` (stage/gate recipe),
`research/NEXT-MODEL-GATES.md` (P/W/C/L gates),
`research/PR1-PREPARATION.md` (tree-sha identity scheme),
`research/RUNTIME-RELEASED.md`, `research/REPO-STRUCTURE.md`.

Labels: MEASURED = read from disk/git this session; DESIGN-NEW = no
existing implementation cited.

## 1. Current-state inventory (measured 2026-12-13, committed HEAD)

Dirty-state warning honoured: structure below is committed HEAD
(`git ls-tree`/`git grep HEAD`/`git log`). Worktree LOC and dirty counts
are reported separately and never used as structure.

| repo / checkout | remote | HEAD (branch) | committed size | committed py lines | tags / cadence | freeze |
|---|---|---|---|---|---|---|
| `app/` dormouse | `dormouse-ai/dormouse` | `8a08e6d` (`perf/opaque-custom-ops`), 80 ahead / 6 behind `origin/master` | 284.1 MB, 335 files | src 12,601; tests 12,581; tools 8,099 | 121 commits 2026-11-15..12-04; tags `v0.1.0-rc1`, `archive-2026-12-02` | none (no `api.txt`) |
| `core/` dormouse-core | `dormouse-ai/dormouse-core` | `8237d4d` (`master`), 1 ahead / 0 behind `origin/master` | 0.2 MB, 41 files | src 630; tests 651 | 20 commits 2026-11-15..12-10; `v0.1.0`, `v0.1.1` (2026-12-04) | **YES**: `api.txt` + `api-frozen` CI job (`.github/workflows/ci.yml:119,134`) |
| `dormouse-kernels/` | `dormouse-ai/dormouse-kernels` | `5cf2737` (`master`), 1/0 | 1.2 MB, 119 files | src 8,092; tests 4,152; benches 297; **build/ 7,629 (committed duplicates)** | 31 commits 2026-11-21..12-10; `v0.1.0` (2026-12-03) | **PARTIAL**: `api.txt` present, **no api-frozen job** (grep `.github/`: 0 hits) |
| `train/` dormouse-train | `dormouse-ai/dormouse-train` | `f9c22f5` (`config-budget`), 30 ahead / 0 behind `origin/main` | 20.1 MB, 936 files | src 22,844; tests 17,860; **tools 29,813**; paper 714 | 509 commits 2026-12-02..12-10; `v0.1.0`..`v0.2.1` (12-04..12-06); **PR #6 `prereq/replay-gate` OPEN, PR #5 `infra/freeze-drift-allowances` OPEN**, PR #2 stale OPEN | none (no `api.txt`); PR1 freeze/code-identity stack pending in PR #5 |
| `bulba` | `sehaxe/bulba` | `8d61060` (`master`), 7/0 | 4.0 MB, 369 files | skills/eval py ~9,758 | 25 commits 2026-08-09..12-01; no tags | n/a |
| `wt/site` | `dormouse-ai/site` | `16aa85f` (`main`), 1/0 | 21.4 MB, 96 files | web (html/js/css) 2,181 lines | 35 commits 2026-11-15..12-11; no tags | n/a |
| dorm-runtime | `dormouse-ai/dorm-runtime` | **no local checkout found** (not in `bulba/`, not in `dormouse2/`) | released artifact only: binary 84,832 B + model 8,197,422 B = 8.28 MB, C++17 (`research/RUNTIME-RELEASED.md:9-14`) | n/a | tag `v0.1.0`, released 2026-12-08 (`RUNTIME-RELEASED.md:3,10`) | format-level (see section 2) |

Findings that drive the split decisions:

1. **`app` has data binaries in git**: largest committed blobs are
   `data-prep-2h/demo_pretrain.bin` 122.7 MB, `demo_dclm.bin` 93.9 MB,
   `demo_synth.bin` 28.8 MB (245 MB of the 284 MB tree). This is the
   anti-pattern the datasets verdict below exists to prevent.
2. **`train/tools` (29,813 committed py lines) exceeds `train/src`
   (22,844)**: 171 `tools/*.py` files are the de-facto verify+sandbox,
   unbudgeted and uncounted against the blueprint's 6,800-line src cap
   (`ENGINE-V3-BLUEPRINT.md:61-72`). `train/kernels/rmsnorm.py` sits at
   repo root, outside both `src/` and the kernels repo.
3. **Floating sibling deps**: `train/pyproject.toml:60-61` pins
   `dormouse-core = {path = "../core", editable = true}` and likewise
   kernels; `app/pyproject.toml:8` takes core `@master` (unpinned). Local
   dev therefore loads whatever sibling checkout state happens to be
   present. Train also pulls a kernels wheel hosted as a **train release
   asset** (`train/pyproject.toml:42`, `dormouse-train/releases/download/
   v0.2.1/...kernels-0.1.0...whl`): kernels distribution is coupled
   backwards into the consumer's cadence.
4. **Consumers**: `dormouse_core` is imported by 235 files across
   train+app+kernels `src/`; `dormouse_kernels` by 24 files in train+app
   `src/`. Core has a real multi-repo consumer; kernels' consumer is the
   engine repos.
5. **Dirty trees (measured, not structure)**: train 332 status entries
   (244 untracked, 57 modified, 31 deleted; tracked diff 57 files,
   +5,207/-868); app tracked diff 34 files, +32,886/-216,313 (large
   worktree deletions in flight); core 7, kernels 6, bulba 13, site 28.
   Any migration step must freeze (M0) before it can reason about refs.
6. **Storage emergency (measured)**: `/home` is 100% full, 2.3 GB avail
   (`df`, this session). `BEST-DATA.md:329,334-336` already recorded
   `/home` pressure against `runs/` at 51.8 GB. Data/checkpoint storage
   placement is urgent, not architectural taste.
7. **`wt/site` is its own repo checkout**, not a worktree (`wt/site/.git`
   is a directory; `--git-common-dir` resolves inside itself; remote
   `dormouse-ai/site`). It commits binaries: `deck/light/rendered/
   deck.pdf` 10.2 MB, `model.bin` 7.3 MB.
8. **Current train CLI** (`train/src/dormouse_train/cli.py:30-69`):
   `plan`, `smoke`, `doctor`, `preflight`, `train`, `health`, `eval`.
   No ingest/dedup/tokenize/export/serve/publish verbs exist yet --
   those are DESIGN-NEW, named in section 3.

## 2. Split decisions (ARCHITECTURE.md rule applied honestly)

Rule (`/home/sehaxe/dormouse2/ARCHITECTURE.md:22-24`): a repo separates
when it has its own consumer, its own release cadence, or a need to be
frozen. Everything that changes in one commit lives in one repo;
boundaries inside a repo are enforced by linter/CI, not git
(`ARCHITECTURE.md:49-62`).

| candidate | consumer? | cadence? | freeze? | verdict | evidence (2 lines) |
|---|---|---|---|---|---|
| dormouse-core | yes: 235 importer files, any plugin (`ARCHITECTURE.md:38`) | slow: 20 commits, semver tags | yes: `api.txt` + `api-frozen` job live | **KEEP-SEPARATE** | Only split besides kernels that passes all three tests today. `v0.1.1` tagged 2026-12-04 with API frozen in CI. |
| dormouse-kernels | yes: train+app engine (24 importer files) | slow: 31 commits, one tag | needed, **job missing**: `api.txt` exists, no `api-frozen` job (grep 0 hits), `build/` duplicates committed (19 files, 7,629 lines) | **KEEP-SEPARATE, fix freeze** | Consumer is the GPU, cadence is per-op parity (`ARCHITECTURE.md:39`). Fix = add the missing job + purge `build/` (M2); distribution moves from train-release wheel to kernels' own release. |
| train (dormouse-train) | self (the project) | daily: 509 commits in 8 days | no | **KEEP-SEPARATE as THE conveyor repo** | data+model+train+post+eval+serve change in the same commits (`ARCHITECTURE.md:40`). Home of engine, conveyor, verify, sandbox, rent_bench, research, configs, manifests. |
| app (dormouse) | none: train supersedes it; nobody imports `dormouse` (train imports core/kernels directly) | stale: HEAD is a duplicate of merged work, 6 behind `origin/master` | no | **RETIRE (merge already happened historically)** | Its one unique contribution now is negative evidence: 245 MB of `.bin` in git. Archive after a 1-day audit for unique scripts; never develop here again. |
| verify/ harness | train CI only | every engine commit | no | **MERGE-INTO-TRAIN as top-level `verify/`** | Own repo would force version ping-pong on every kernel change (the 6-PR failure `ARCHITECTURE.md:42-45` warns against). Import-boundary CI (`verify/import_boundary_test.py`, `ENGINE-V3-BLUEPRINT.md:43-50,560-561`) + sync gate give the boundary benefit at zero pin cost. Today verify lives in `tests/` (17,860 lines) + `tools/` -- consolidation is blueprint Phase 3/4 work, not a repo split. Extraction trigger: a second engine consumer appears. |
| sandbox / experiments + tools protos | none (humans/agents only) | daily experiments | no | **MERGE-INTO-TRAIN as top-level `sandbox/`** | Experiments must import engine HEAD the same day; a separate experiments repo is a skew machine. Blueprint already budgets `sandbox/` uncounted and imported by nothing (`ENGINE-V3-BLUEPRINT.md:71,112` ~40 `tools/*_proto.py` move there). Keep only runnable launchers in `tools/` (bench, rent_bench, gates). |
| dorm-runtime (C++ inference) | yes: end users / devices, no Python (`RUNTIME-RELEASED.md:9-14`) | release-driven: `v0.1.0` 2026-12-08 | yes: **export file-format version** | **KEEP-SEPARATE (already own repo)** | Different language, consumer, and cadence all pass the rule independently. Contract: train export writes format `name@major.minor`; runtime refuses unknown major by name; exporter refuses unsupported arch (today: KDA/multi-pass refused, `RUNTIME-RELEASED.md:37-38`) -- the conveyor export stage must name its supported-arch matrix and refuse loudly outside it, never silently degrade. No local checkout exists; conveyor contract tests clone the pinned runtime SHA on demand. |
| bulba harness | agent workflow, not engine users | independent (25 commits since Aug) | no | **KEEP-SEPARATE** | Consumer is the development process itself; engine artifacts must not depend on it at runtime. Conveyor driver is authored under bulba discipline but ships in train. (Verified: no dorm-runtime inside bulba.) |
| site / deck / docs | public web readers | publish-driven (`wt/site` commits are deck pushes) | no | **KEEP-SEPARATE (already own repo), purge binaries** | Deploy target and cadence differ from engine (`ARCHITECTURE.md` consumer test). Engineering docs (`train/research/`) stay in train -- same-commit rule. Site repo drops `deck.pdf`/`model.bin` from git to release assets/object storage (M10). |
| datasets / artifacts storage | conveyor stages (internal) | per-build | manifests frozen by sha | **NOT-A-REPO** | Binaries: local `/mnt` object storage, MTS object storage at cluster scale, **never git**. Manifests (small JSON) live in train, referenced by config sha. LFS verdict: **NO for bins** -- size math from `BEST-DATA.md:329-352`: final mix bin 7.65 GB, raw pool 14.5 GB stream-deleted to a 2 GB shard cap, hard15 pools 4 GB each (2B tok x uint16), checkpoints GB-scale. LFS would make every clone pay GB quotas for data that is regenerable from manifest+source lists. Git (no LFS) is fine only for tokenizers (3 x 2.7 MB in train HEAD) and fixtures <10 MB. The `app` 245 MB-in-git precedent is the measured cost of getting this wrong. |
| rent_bench kit | conveyor preflight (collective probe, topology selection) | per node-type | no | **MERGE-INTO-TRAIN `tools/rent_bench/` (already there)** | Consumer is the train conveyor itself (`REWRITE-PRACTICES.md:551-566` C4/C5 extend `probe_gpu.py`/`bench_throughput.py`). Own repo would sever probe results from the gates that consume them. |
| conveyor driver | train only | changes with every stage | no | **NOT-A-REPO: top-level `conveyor/` package in train** | Thin `dorm` verbs in `cli.py`; driver logic outside the 6,800-line engine src budget (`ENGINE-V3-BLUEPRINT.md:61-69`) because it is orchestration, not engine. Splitting it out would put the pin exactly where manifests must record code identity. |

### 2.1 Versioning / pinning rules per split

- **core**: semver tags; consumers pin `dormouse-core@<tag>` (deploy) or
  sibling path **only with the checkout SHA recorded** (dev). `api.txt`
  regeneration only in the same commit as a version bump
  (`core/.github/workflows/ci.yml:139` message already states this).
  Expanding `api-frozen` to train: **no** -- train is the consumer; its
  contract is the pin-matrix test (section 4), not a frozen API dump.
- **kernels**: semver tags + add the missing `api-frozen` job against its
  existing `api.txt`; publish wheels from **kernels' own releases**, never
  as train release assets (removes the backward coupling at
  `train/pyproject.toml:42`).
- **train**: tags per conveyor-capable release (`v0.2.1` today).
  Lockstep exception: a core/kernels API break lands as core tag ->
  kernels tag (if needed) -> train pin bump, three small PRs, never a
  floating `@master` or unrecorded sibling state.
- **dorm-runtime**: format version is the contract; train pins
  `runtime@<tag>` for contract tests; runtime tags never gate engine
  merges -- only export-stage merges.
- **site, bulba**: independent; no pins either way.

### 2.2 Skew risks + mitigation

| risk | measured exposure today | mitigation (contract) |
|---|---|---|
| Sibling-path deps load unrecorded states | train editable `../core`, `../dormouse-kernels` (`pyproject.toml:60-61`); app `@master` | Every conveyor manifest records dependency git SHAs + tags (section 3 header). Pin-matrix CI: train@HEAD must import and smoke-run against core@tag + kernels@tag (`tests/test_pin_matrix.py`, DESIGN-NEW). |
| Kernels wheel hosted in train releases | `pyproject.toml:42` | Kernels own-release wheels; train pins wheel URL by version+sha256. |
| Export format drift (train writes, runtime reads) | exporter already refuses KDA (`RUNTIME-RELEASED.md:38`) | Format `major.minor` in artifact manifest; runtime refuses unknown major; contract test: export tiny model -> pinned runtime loads it -> top-1 agreement vs reference (the `RUNTIME-RELEASED.md:30` validation shape: 8/8 top1, mean |dlogit| stated). |
| `build/` duplicates committed in kernels | 19 files / 7,629 lines | Purge + gitignore (M2); split re-check grep in acceptance. |
| verify/sandbox inside train quietly becoming shipped code | tools = 29,813 lines vs src 22,844 | Import-boundary gate: `src/` imports nothing from `verify/sandbox/research` (`ENGINE-V3-BLUEPRINT.md:50`); src LOC counter in CI. |

## 3. Conveyor design (artifact contracts)

Stage graph (10 stages, linear with gate barriers):

```
ingest -> dedup -> tokenize -> pretrain -> anneal -> sft -> rlvr(gated)
       -> eval-gates -> export -> serve/publish
```

Producer/consumer entry points are Python only: `dorm-train <verb>`
(existing verbs `plan/doctor/preflight/train/eval/health/smoke` at
`cli.py:33-69`; new verbs DESIGN-NEW, named below). No shell wrappers;
the driver spawns stages via `sys.executable -m dormouse_train...`.

### 3.1 Common artifact manifest header (DESIGN-NEW, one schema)

Every stage writes `runs/<run-id>/<stage>/manifest.json`, committed
atomically (write temp + rename, the existing checkpoint pattern).
One schema for all stages; stage-specific fields append, never redefine:

```json
{
  "schema_version": 1,
  "stage": "tokenize",
  "producer": {
    "entry": "dorm-train tokenize",
    "git_head": "<sha>", "tree_sha256": "<PR1 code_identity>",
    "config_sha256": "<sha256 of canonical config>",
    "dirty": ["<path>", "..."],
    "deps": {"dormouse-core": "<sha/tag>", "dormouse-kernels": "<sha/tag>"}
  },
  "inputs":  [{"path": "...", "sha256": "...", "bytes": 0}],
  "data": {"mix_manifest_sha256": "...", "tokens": 0,
           "tokenizer_sha256": "...", "vocab": 0,
           "bytes_per_token": 0.0, "bytes_per_token_from": "<manifest path>"},
  "seed": 0,
  "counters": {"<mechanism>": 0},
  "topology": {"device_class": "...", "world": 1, "caps": {}},
  "parent_manifests": ["<sha256>", "..."],
  "gates": [{"name": "...", "result": "pass|fail", "threshold": "...",
             "evidence": "<path>"}],
  "outputs": [{"path": "...", "sha256": "...", "bytes": 0}],
  "created_at": "<ISO8601>"
}
```

Identity fields reuse the PR1 scheme as designed in
`research/PR1-PREPARATION.md:41-65`: `tree_sha256()` over the source
tree + `config_sha` + `git_head`, drift on load refused unless
`--allow-code-drift` (flag journalled). `bytes_per_token` is always
recomputed from its own manifest, never copied across streams
(`BEST-DATA.md:307-310`; `NEXT-MODEL-GATES.md:49` P7). A gate row with
no evidence path is not a pass.

### 3.2 Per-stage contracts

| # | stage | input artifact | output artifact | entry point | failure / resume | promotion gate |
|---|---|---|---|---|---|---|
| 1 | ingest | source list (config: HF ids/revisions or `/mnt` byte files) | raw doc shards (doc-separated, `\x00` for owned byte files) + ingest manifest with per-source counts | `dorm-train ingest --config` (DESIGN-NEW) | per-shard commit; rerun skips shards whose sha matches manifest; raw shard deleted after encode commits (stream-delete, `BEST-DATA.md:305-306`) | source license/terms readable at build freeze or the pre-registered fallback fires (`BEST-DATA.md:314-324`); counts recomputed from written shards |
| 2 | dedup | raw shards | deduped shards + kept/dropped counts per source | `dorm-train dedup --config` (DESIGN-NEW) | signature files per shard are resumable state; band-merge is the only barrier step | exact sha256 dedup then MinHash cross-source vs owned+heldout (`BEST-DATA.md:285-296`); heldout disjointness asserted in manifest (NEXT G8 shape) |
| 3 | tokenize | deduped shards + tokenizer file | uint16 `.bin` shards + `<bin>.json` manifest (tokens, tokenizer sha, vocab, bytes/token recomputed) | `dorm-train tokenize --config` (DESIGN-NEW; today: offline builders) | encode per shard, atomic bin+manifest pair; corrupt pair = shard absent on resume | manifest gates G1-G9 at build and at trainer load (`BEST-DATA.md:307-310`): tokenizer sha == file sha, markers 1 token (P6, `NEXT-MODEL-GATES.md:48`), vocab gate (P8) |
| 4 | pretrain | tokenized bin + config + optional `--init-from` | checkpoints (`ckpt.<step>`, atomic) + `run.jsonl` segments | `dorm-train train --config [--resume] [--init-from]` (exists) | `--resume` per checkpoint with code-identity drift refusal; resume bit-exactness spot check (C3) | launch: P1-P10 pre-launch gates (`NEXT-MODEL-GATES.md:43-52`) + L1-L9 (`:126-149`); in-run: W1-W7 watchdogs (`:81-87`); every save: C1 reload-and-rescore (`:93`). Stage share: 90% of D (`TRAIN-UNDERSTANDING.md:65`) |
| 5 | anneal / midtrain | pretrain checkpoint + anneal bin slice | anneal checkpoints | `dorm-train train --config <anneal.toml> --init-from <ckpt>` (exists, new config shape) | same resume semantics; anneal slice drawn last, disjoint from main slice by manifest | same §3 eval rule at stage end; anneal-vs-flat is itself BET-A2 until A/B'd (`TRAIN-UNDERSTANDING.md:66`); final 10% inside D, math 12%->14% |
| 6 | SFT (posttrain) | base checkpoint + SFT bin (assistant-masked) + replay stream | posttrain checkpoints | `dorm-train train --config <sft.toml>` (exists; `data.kind="sft"`) | warm-start refusals by name (P9: unexpected key / vocab mismatch refuse before step 1, `NEXT-MODEL-GATES.md:51`) | base-forgetting gate every 50 steps, abort >2% (W2, `NEXT-MODEL-GATES.md:82`); oracle-synthetic >=15% of supervised tokens, replay mass counter == rows x seq_len (P4 table, `:60-69`); held-out cells resolved on reload, not journal |
| 7 | RLVR / agentic games | SFT checkpoint + task set with exact checkers | **gated**: rejection-sampling SFT data today; RL policy updates only after gate | `dorm-train rlvr --config` (DESIGN-NEW; today `tools/agentic/` generators + checkers) | episodes are idempotent records; a crashed episode is discarded, never partially credited | **REFUSED today, measured**: pass@8 = pass@1 = 6% on 288 tasks, 94% of groups have no success (`TRAIN-UNDERSTANDING.md:68,88-91,190`). Entry gate: train-split pass@8-pass@1 >= 10 pts AND pass@1 >= 20% before any RL run. Until then stage 7 output = checker-verified SFT rows only |
| 8 | eval gates | any checkpoint + heldout manifest | eval report artifact (BPB live+average on reload, compositional suite, AA-component local harness scores) | `dorm-train eval --config --checkpoint` (exists for BPB; compositional DESIGN-NEW beyond BPB) | read-only stage; rerun is free and must reproduce within tolerance | promotion rule (`TRAIN-UNDERSTANDING.md:163-175`): BPB delta <= +0.01 vs incumbent AND compositional aggregate +>=1.0 pt (95% interval excludes 0, 3 seeds) AND no domain regresses >2.0 pts; BPB alone never promotes. Reload-score both live and average weights; W1 divergence >0.05 BPB quarantines live (`NEXT-MODEL-GATES.md:151-163`). AA-component harness reuses local eval rigs; text-facts domain is PENDING build (`TRAIN-UNDERSTANDING.md:160`) |
| 9 | export | promoted checkpoint + export config (arch, format) | ternary/FP8 artifact `model.<fmt>@major.minor` + export manifest with supported-arch matrix | `dorm-train export --config --checkpoint` (DESIGN-NEW) | export is pure function of checkpoint+config; rerun overwrites only via atomic rename | refuse by name outside supported matrix (today KDA/multi-pass refused by runtime exporter, `RUNTIME-RELEASED.md:37-38`); parity: top-1 agreement + stated |dlogit| tolerance vs fp32 reference (`RUNTIME-RELEASED.md:30` shape); format major recorded in manifest |
| 10 | serve / publish | exported artifact (or checkpoint for Python serve) | running service (local) / release assets + site entry | `dorm-train serve --config` (exists as `tools/serve_openai.py`/`decode`; promote to verb) and `dorm-train publish` (DESIGN-NEW) | serve is stateless w.r.t. conveyor; publish = upload artifact+manifest to release/object storage, then record URL+sha in manifest | serve: smoke generation finite + structural markers 1-token (P6). publish: sha256 of uploaded bytes == manifest sha (recompute after upload); runtime binary pinned by tag for C++ serve path |

Stage proportions and loss-mass rules are inherited, not redesigned:
pretrain-main 90% / anneal 10% inside D, token-CE 100%, counterfactual
data only inside caps after gate A-0 (`TRAIN-UNDERSTANDING.md:57-68,124-131`);
RL 0% in the floor recipe (`TRAIN-UNDERSTANDING.md:192-197`).

Installed-gate inventory (reuse, do not re-spec): P1-P10/W1-W7/C1-C3/L1-L9
(`NEXT-MODEL-GATES.md`), BEST-DATA G1-G9 manifest gates (`BEST-DATA.md:307-310`),
blueprint acceptance 14 points (`ENGINE-V3-BLUEPRINT.md:554-591`), MTS
resume-equivalence tolerance (bitwise at restore, <=1e-6 rel over 10 steps,
<=0.02 paired over 200; `MTS-H100-ENGINE.md:52`).

Gaps marked design-new: unified manifest schema (3.1), compositional
eval harness build-out incl. text-facts domain, ingest/dedup/tokenize/export/serve/publish verbs, conveyor driver (3.3).

### 3.3 Orchestration: single Python conveyor driver (spec only)

One driver, Python only: `dorm-train run --config configs/conveyor.toml`
spawns each stage as `sys.executable -m dormouse_train <verb>` (never
shell). No systemd handling in code: if a unit is wanted, the driver
can print a unit template for the user to install personally --
installing it is the user's act, per standing rules.

- **Stage queue**: linear chain with gate barriers. A stage starts only
  when every parent manifest exists, its recorded input shas match the
  files on disk, and parent gates are `pass`. Gate `fail` stops the run
  with the evidence path printed; there is no override flag (an
  `--allow-code-drift`-style exception must journal itself, PR1 shape).
- **Resource classes**: each stage declares `cpu | gpu1 | gpuN`. The
  GPU-window watcher generalises today's `gpulock`/`health` pair
  (`train/gpulock.py`, `cli.py:62-64` `--max-age 900`): before a gpu
  stage it polls (a) free VRAM >= config requirement, (b) no foreign
  process holding >2 GiB (the `tools/phase1_bench.py` refusal shape,
  `MTS-H100-ENGINE.md:62`), (c) per-device locks (per-device, not
  global -- the global lock kills rank 1 today, `REWRITE-PRACTICES.md:585`).
  Watcher timeout is a config value with a loud refusal, never a silent
  skip to occupied hardware.
- **Journal merge**: stages write per-stage journal segments;
  multi-rank stages write rank0-only journals with per-rank fields
  labelled (contract C6: one step line per step, counters all-reduced
  SUM at eval boundaries before `check()`, `REWRITE-PRACTICES.md:588-603`).
  The driver merges segments into one run index keyed by
  `(stage, step)`; a duplicate or missing pair is `LoudError` at merge,
  not a silent dedupe.
- **Kill-safe resume**: driver state (`state.json` in the run dir) is
  rewritten atomically after every stage commit and, for shard stages,
  after every shard. Restart re-enters at the first stage whose output
  manifest is absent or sha-mismatched; completed stages are never
  recomputed. Kill-one-rank behaviour at MTS scale (bounded abort,
  resume from last committed checkpoint, never silent continuation on
  N-1 ranks) is specified in `MTS-H100-ENGINE.md` section 5 and the
  drill in `REWRITE-PRACTICES.md:537-549` (C3) -- cited, not duplicated.
- **Topology**: `gpuN` world size comes from the startup caps/topology
  probe (`MTS-H100-ENGINE.md` sections 1-2; collective pre-flight and
  topology selection C4/C5 in `REWRITE-PRACTICES.md:551-586`), journalled
  in the run start record before step 0. Local dev = world 1 or 2
  consumer cards through the same code path.

Estimated size (DESIGN-NEW, spec estimate): driver ~600-900 lines +
~150 lines of CLI verbs + watcher ~150 lines (mostly generalising
gpulock/health). Deliberately outside the 6,800-line engine budget;
if it grows past ~1,200 lines it is doing engine work and must be cut
back to orchestration only.

## 4. Migration order + acceptance

Ordered, each step independently shippable, no big-bang. Binding
constraint: PR1 infra lands before any engine/conveyor phase touches
checkpoint identity (`ENGINE-V3-BLUEPRINT.md:513-523`); PR #5 and PR #6
are already open on GitHub. Dirty-tree reality: M0 freezes first --
nothing below reasons about refs until the tree state is decided by
the manager (commit, stash, or discard per file, never `git add .`).

| step | what | cost (agent-h) | risk |
|---|---|---:|---|
| M0 FREEZE | Decide the 332-entry train dirty tree + app deletions; record SHAs of record (this doc section 1); ban new data binaries in git (`app` 245 MB precedent); move `/home`-full pressure: dataset/checkpoint roots to `/mnt` object storage | 2-4 h + copy wall | low; blocks everything else |
| M1 LAND PR STACK | Merge PR #5 (`infra/freeze-drift-allowances`: freeze patterns, `tree_sha256` code identity, `--allow-code-drift`, fla pin) then PR #6 (`prereq/replay-gate`) onto train `main` | 4-8 h review/CI each | low: patches dry-run clean on `origin/main` (`PR1-PREPARATION.md:15-26`) |
| M2 KERNELS FREEZE FIX | Add `api-frozen` job to kernels CI (api.txt exists, job absent); purge committed `build/` (19 files) + gitignore; kernels wheels from kernels' own releases at tags | 2-4 h | low |
| M3 APP RETIRE | Audit `app` for unique scripts/recipes worth moving to train `sandbox/`; tag archive; mark read-only. No history rewrite without owner approval | 4-8 h | low (decision, not code) |
| M4 VERIFY/SANDBOX CONSOLIDATION | Inside train: protos -> `sandbox/`, launchers stay in `tools/`, `verify/` gates (sync, import-boundary) per blueprint Phase 3/4 (`ENGINE-V3-BLUEPRINT.md:532-538`); root `kernels/rmsnorm.py` -> `kernel/` or kernels repo per op parity | 24-40 h spread across blueprint phases | medium: import moves touch many files; per-op revert stays available |
| M5 DRIVER V0 + DRY RUN | Conveyor driver (3.3) with stub stages; manifest schema (3.1); acceptance dry-run below | 24-48 h | medium: new code, but stubs touch no engine path |
| M6 DATA STAGES REAL | ingest/dedup/tokenize verbs implementing `BEST-DATA.md:278-310` (stream-delete, MinHash sharded, manifest gates at build+load), storage on `/mnt` | 40-80 h (MinHash band-merge unmeasured is the risk, `BEST-DATA.md:291-294`) | medium-high: wall-time, not correctness |
| M7 EVAL-GATE STAGE | Compositional harness (agent+math domains from existing generators; text-facts PENDING build) + AA-component scoring wired as stage 8 with the section-3 promotion rule | 24-40 h | medium: new eval code needs its own gates 1-3 (`NEXT-MODEL-GATES.md:99-109`) |
| M8 EXPORT CONTRACT | `dorm-train export` v1: format versioning, supported-arch refusal matrix, parity vs fp32 reference; contract test against pinned `dorm-runtime@v0.1.0` SHA | 16-32 h | medium: KDA export does not exist in runtime today (`RUNTIME-RELEASED.md:38`) -- scope is the matrix, not new runtime features |
| M9 MTS STAGED PRETRAIN | Cluster phases per `MTS-H100-ENGINE.md` section 8 and revised top-5 (`REWRITE-PRACTICES.md:646-666`): C1/C6 inside blueprint Phase 1, drills + topology selection at cluster phase. Not duplicated here | per MTS doc | high: needs Gate-0 probes on real H100s |
| M10 SITE/STORAGE CLEANUP | Site repo: `deck.pdf` + `model.bin` out of git to release assets; train tokenizer copies stay (8 MB, legal under the <10 MB rule) | 2-4 h | low |

### 4.1 Acceptance additions (measurable, on top of blueprint section 8)

1. **Conveyor dry-run**: `dorm-train run --config configs/conveyor-dryrun.toml`
   exits 0 on CPU in <10 min with stub stages + tiny model, producing all
   10 stage manifests, schema-valid, every output sha recomputed and
   matching. Command and output recorded per standing evidence rules.
2. **Pin matrix**: `tests/test_pin_matrix.py` -- train@HEAD imports and
   3-steps smoke-runs against core@tag (`v0.1.1`) and kernels@tag
   (`v0.1.0`) in a clean venv (no sibling paths). Fails if either pin is
   removed or floated to `@master`.
3. **Split re-check grep**: `git ls-tree -r HEAD` over train/core/kernels
   contains no blob >50 MB except tokenizers, no `build/` path in
   kernels, no `.bin` data file in any repo. Scripted, exit-code gated.
4. **Manifest completeness**: every artifact dir under a run has
   `manifest.json` with all section-3.1 header fields; `dirty` list
   present (empty list is a value, absent key is a fail).
5. **Driver kill-resume**: kill the driver mid-stage in the dry-run,
   rerun; outputs sha-identical to the uninterrupted run, completed
   stages not recomputed (mtime evidence).
6. **Export contract**: exported tiny artifact loads in pinned
   `dorm-runtime` tag; top-1 agreement and |dlogit| tolerance printed
   and within the pre-registered band; unsupported arch refuses by name.

### 4.2 End state: repo list

| repo | contents (1 line) |
|---|---|
| `dormouse-core` | frozen discipline layer: config, counters, journal, errors, registry; `api-frozen` CI |
| `dormouse-kernels` | Triton ops, one impl per op, parity-gated; own tag releases + wheels; `api-frozen` CI |
| `dormouse-train` | engine (<=6,800 src lines) + conveyor driver + `verify/` + `sandbox/` + `tools/` launchers incl. rent_bench + configs + research + data manifests |
| `dorm-runtime` | C++17 inference binary; consumes versioned export format |
| `site` | public site/deck; binaries in release assets, not git |
| `bulba` | agent harness/skills; no runtime role in the conveyor |
| `dormouse` (app) | archived read-only after M3 audit |
| (not a repo) | datasets + checkpoints: `/mnt` (local) / MTS object storage; manifests in train by sha |


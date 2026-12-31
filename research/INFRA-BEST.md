# INFRA-BEST: best-infrastructure adoption map (Bun, FFmpeg, Burn, OpenCode)

Date: 2026-12-13. Docs only; no code edits, no commit, no archive action taken.
Scope: `train` repo conveyor `data -> pretrain -> posttrain -> eval -> export -> serve`.
Local cards are dev only; the cluster target is multi-H100 at MTS later
(`research/REWRITE-PRACTICES.md:462-486`, cluster revision 2026-12-13).
Standing constraints, not negotiable here: Python entry points only, no shell
in our code (`research/NO-SHELL.md:3-7`); systemd units installed by the user
personally, agents never create them (`research/NO-SHELL.md:259-274`);
single-path core, no runtime flags (blueprint R8,
`research/ENGINE-V3-BLUEPRINT.md:161-170`); at most 3B class, config system
stays TOML + `dorm-train` CLI (`pyproject.toml:22-24`).

Companions, cited not duplicated: phases 0-4 and acceptance 1-14 in
`research/ENGINE-V3-BLUEPRINT.md`; ranked practices 1-10, cluster revision,
and its reject list in `research/REWRITE-PRACTICES.md`; CI gaps P0 in
`research/CI-AUDIT.md`; shell replacement map in `research/NO-SHELL.md`.
`research/ECOSYSTEM.md` did not exist at read time (`ls` verified 2026-12-13);
nothing here pre-empts it. When it lands, its agent-file layout wins over
section 8 proposals that conflict.

Method per adopted practice: source project + exact mechanism (cite file/doc
read), our gap today (cite our file:line or measured number), adoption design
inside blueprint phases 0-4 or the new cluster phase, cost in agent-hours
(ah) and LOC, acceptance gate command. Costs are agent-hours for the fix
including its own CI, matching `research/CI-AUDIT.md:52`.

## 0. Sources actually read (2026-12-13)

| Source | Read | URL / path |
|---|---|---|
| Bun | README (`main`) | https://raw.githubusercontent.com/oven-sh/bun/main/README.md |
| Bun | Test runner docs (incl. `--check`, `--parallel`, `--shard`, `--timings`, `--rerun-each`, JUnit reporter) | https://bun.com/docs/test/index |
| Bun | Single-file executable docs (`--compile`, bytecode, PGO order profile) | https://bun.com/docs/compiler/executables |
| Bun | Package manager docs (frozen lockfile, trustedDependencies, hardlink backend, `--offline`) | https://bun.com/docs/pm/cli/install |
| FFmpeg | README (`master`): libav* library list, tools ffmpeg/ffplay/ffprobe | https://raw.githubusercontent.com/FFmpeg/FFmpeg/master/README.md |
| FFmpeg | INSTALL.md: `./configure`, out-of-tree build, maintainer double-build notice | https://raw.githubusercontent.com/FFmpeg/FFmpeg/master/INSTALL.md |
| FFmpeg | FATE manual (`doc/fate.texi`): `make fate`, `fate-list`, subsets, THREADS random, GEN refs | https://raw.githubusercontent.com/FFmpeg/FFmpeg/master/doc/fate.texi |
| Burn | README (`main`): backends, autodiff/fusion/remote decorators, swap-backend claim | https://raw.githubusercontent.com/burn-rs/burn/main/README.md |
| Burn | Crate directory listing, 36 crates (`gh api repos/tracel-ai/burn/contents/crates`) | https://github.com/tracel-ai/burn/tree/main/crates |
| OpenCode | Repo resolution (`gh repo view sst/opencode` and `anomalyco/opencode`): both resolve to `anomalyco/opencode`, default branch `dev` | https://github.com/anomalyco/opencode |
| OpenCode | README (`dev`), Agents docs, Config docs, Skills docs, Commands docs | https://raw.githubusercontent.com/anomalyco/opencode/dev/README.md ; https://opencode.ai/docs/agents/ ; https://opencode.ai/docs/config/ ; https://opencode.ai/docs/skills/ ; https://opencode.ai/docs/commands/ |
| OpenCode | `.github/pull_request_template.md`, `CONTRIBUTING.md`, `.github/workflows/check.yml` (`dev`) | https://raw.githubusercontent.com/anomalyco/opencode/dev/.github/pull_request_template.md ; https://raw.githubusercontent.com/anomalyco/opencode/dev/CONTRIBUTING.md ; https://raw.githubusercontent.com/anomalyco/opencode/dev/.github/workflows/check.yml |
| OpenCode | `.github` listing and workflow name list (`gh api`), CODEOWNERS content (base64 decoded) | https://github.com/anomalyco/opencode/tree/dev/.github |
| Ours | `research/ENGINE-V3-BLUEPRINT.md` (609 lines), `research/REWRITE-PRACTICES.md` (674), `research/CI-AUDIT.md` (234), `research/NO-SHELL.md`, `pyproject.toml`, `src/dormouse_train/cli.py` outline, `Makefile`, `.github/pull_request_template.md`, workflow inventory in CI-AUDIT | local reads 2026-12-13 |
| GitHub | `gh repo list dormouse-ai --limit 200`, `gh repo list sehaxe --limit 200`, `gh pr view 6`, `gh pr view 5` | see section 10 |

UNVISITED (never invented): https://ffmpeg.org/fate.html (request timed out);
FFmpeg `doc/fate.txt` (404; `doc/fate.texi` read instead); upstream OpenCode
`.opencode/agents/` directory listing via API (404; the upstream repo carries
no such directory at that path, docs layout in section 8 used instead); one
`gh api .../contents/.opencode` call died on TLS handshake timeout.

Two brief corrections from primary sources. (1) Bun is not a Zig codebase at
the fetched commit: README says "written in Rust and powered by
JavaScriptCore" (Bun README, What is Bun). The reject in section 7 covers a
toolchain transplant either way. (2) Burn resolves to `tracel-ai/burn`, not
`burn-rs/burn` (README badges and links point at tracel-ai; `burn-rs` URL
redirects there). OpenCode resolves to `anomalyco/opencode` (section 8):
`sst/opencode` returned the same `nameWithOwner`, URL, and `dev` branch.

## 1. Bun: what transfers is the single-entry, one-command, frozen-install shape

Bun mechanism, as read: one executable ships runtime + script runner + test
runner + package manager ("instead of 1,000 node_modules for development, you
only need `bun`", Bun README). Tests run in the runtime with typecheck behind
one flag (`bun test --check` fails before any test runs on a type error, test
docs). Install has a frozen mode that installs exact locked versions and
fails naming the first changed dependency (`bun install --frozen-lockfile`,
`bun ci`, install docs), refuses dependency lifecycle scripts unless listed
in `trustedDependencies` (install docs), and installs via hardlink/clonefile
from a content cache instead of copying (install docs, Platform-specific
backends). Standalone executables bundle code + runtime and move parse cost
to build time (compiler/executables docs, Deploying to production).

Our gap today: the entry point exists (`dorm-train = dormouse_train.cli:main`,
`pyproject.toml:22-24`; subcommands plan/smoke/doctor/preflight/train/health/
eval per `src/dormouse_train/cli.py:30-69` outline) but cold start pays a
torch import at module top (189-line cli imports torch at top,
`research/NO-SHELL.md:22-24`), so a doctor/health probe costs an engine
import. Install parity is split: HEAD workflows use `uv sync --frozen` but
`origin/main` still runs `sed` + `uv add` + non-frozen sync
(`research/CI-AUDIT.md:82-88`). Local `make check` order differs from CI
(`research/CI-AUDIT.md:63-80`).

### 1.1 (B1) Lazy subcommand imports in the `dorm-train` entry

Source: Bun does no work at startup beyond the invoked subcommand; compiled
executables move even parsing to build time (compiler docs). Transferable
form for Python: no torch import on the doctor/status/health path.
Gap: `src/dormouse_train/cli.py` imports torch at module top
(`research/NO-SHELL.md:22`); `dorm plan` must stay runnable on a bare dev box
without a GPU stack fully loaded (blueprint core owns CLI dispatch, thin,
`research/ENGINE-V3-BLUEPRINT.md:63`).
Design (Phase 0, inside `ci-frozen-gates` change): move torch-touching imports
into the train/eval/preflight handlers only; doctor/status/health import
config + journal readers only. This is a cold-start practice, not a
single-binary claim: Python cannot bundle torch, and section 9 rejects
pretending otherwise.
Cost: 3-5 ah, ~40 LOC moved, no new files.
Gate: `python -X importtime -c "import dormouse_train.cli" 2>&1 | grep -c torch` prints 0 on the doctor path, and `time python -m dormouse_train.cli doctor --config configs/train138m.toml` recorded in the PR body (baseline taken in the same PR; gate ratchets after).

### 1.2 (B2) One command that runs the whole local gate, CI calls the same command

Source: `bun test --check` runs typecheck then tests in one invocation (test
docs, Type check your tests); OpenCode CI keeps the official `tsc` as source
of truth instead of the bundler's own checker (`.github/workflows/check.yml`,
comment above Typecheck step). Transferable form: one local command is the
gate; CI runs that command verbatim, and the typecheck inside it is the
strict one (`mypy strict` already configured, `pyproject.toml` [tool.mypy]).
Gap: local vs CI order and install differ (`research/CI-AUDIT.md:63-80`);
blueprint already requires "one command local==CI" (`research/
ENGINE-V3-BLUEPRINT.md:452`).
Design (Phase 0): `check.yml` check job becomes a single `run: make check`
after the frozen sync, exactly the fix sketched at `research/CI-AUDIT.md:90`;
interim reorder ratchets first. `dorm-train` gains no new subcommand for this;
the NO-SHELL Python convention (`python -m dormouse_train.tools.<slug>`,
`research/NO-SHELL.md:14-16`) covers the verify runner when `verify/run_all.sh`
is ported (section 2.2).
Cost: 1-2 ah incremental (the reorder half is already P0 in CI-AUDIT D2);
~10 LOC of workflow YAML.
Gate: `diff <(grep -E 'run:' .github/workflows/check.yml) <(sed -n 13,20p Makefile)` empty, per `research/CI-AUDIT.md:183`.

### 1.3 (B3) Frozen install + no lifecycle scripts from dependencies

Source: `--frozen-lockfile` fails naming the first changed dependency; only
`trustedDependencies` may run lifecycle scripts (install docs). Transferable
form: `uv sync --frozen` everywhere, `uv.lock` committed, no dependency
postinstall step trusted by default.
Gap: `origin/main` non-frozen (above); deps job installs uv unpinned via pip
(`research/CI-AUDIT.md:41`, `:106`); coverage floors disagree 80 vs 93
(`research/CI-AUDIT.md:101`).
Design (Phase 0): land the HEAD frozen-sync hunks on main in all 4 syncing
workflows (blueprint P0-3, `research/ENGINE-V3-BLUEPRINT.md:467-470`);
replace `pip install uv` with the same pinned `setup-uv` the other workflows
use (`research/CI-AUDIT.md:206`); unify the coverage floor once measured.
Supply-chain ranking and SBOM deferral live in REWRITE practice 3
(`research/REWRITE-PRACTICES.md:98-139`); not re-costed here.
Cost: counted there (4-6 ah subset). Incremental here: 0.
Gate: `grep -rn 'uv add' .github/workflows/` empty and `uv lock --check` exit 0 (blueprint section 5.3 item 3).

## 2. FFmpeg: layering and probes

FFmpeg mechanism, as read: the README lists libraries by layer,
`libavutil` (hashers, utility) under `libavcodec`/`libavformat`
(codecs, containers/IO) under `libavfilter` (directed filter graphs), with
thin tools on top: `ffmpeg` (manipulate/convert), `ffprobe` (simple analysis
tool to inspect multimedia), `ffplay` (minimal player). INSTALL.md adds the
maintainer rule: build FFmpeg twice, first minimal so third parties can build
against libavutil/libavfilter/libavcodec/libavformat without circular
dependencies, then full.

### 2.1 (F1) Layered packages, thin probe tool, no upward imports

Our gap today: blueprint section 1 already draws this map
(`core <- data/kernel <- model <- train <- serve`, serve never imports train,
`research/ENGINE-V3-BLUEPRINT.md:35-51`) but the tree still carries the
dissolved packages `optim/`, `eval/`, `posttrain/` as live directories
(`src/dormouse_train/` listing, 2026-12-13) and runs 24,385 code lines
against a 6,800 budget (`research/ENGINE-V3-BLUEPRINT.md:23`).
Design (Phases 3-4, blueprint section 7): phase 3 consolidates kernels,
phase 4 deletes/moves per the MINIMAL batches; the infra addition here is the
ffprobe discipline: `dorm status`/`dorm doctor`/`cli health` stay read-only
inspectors over `run.jsonl` and config (never import train, never mutate).
That is already the serve/doctor shape; the gate is what is new, not code.
Cost: 0 incremental (inside blueprint phases 3-4 budgets).
Gate: `python verify/import_boundary_test.py` exit 0 (blueprint acceptance 3,
`research/ENGINE-V3-BLUEPRINT.md:560-561`) plus an ndjson-probe unit test that
doctor on a finished run dir writes nothing (`git status --porcelain runs/` clean after).

FFmpeg's minimal-first double build maps to our sibling install: `dormouse-core`
must install and typecheck alone before train resolves it (core has no
inbound deps from data/model per blueprint section 1). CI today clones
siblings per job (`research/CI-AUDIT.md:75-80`); the gate is a `core`-only
install job in the fast stage proving no circular import crept in.
Cost: 1 ah. Gate: fast-stage job `uv sync --frozen -p dormouse-core` (sibling) green with train absent from the checkout.

### 2.2 (F2) FATE-style verify harness: samples, subsets, reference regen, aggregation

FATE mechanism, as read (fate.texi): extended regression suite run client
side (`make fate` after `make fate-rsync` pulls samples), listable
(`make fate-list`), runnable per named subset (`make fate-ffprobe_compact`),
thread-count variable including `THREADS=random99` to expose thread
regressions, reference regeneration explicit (`GEN=1` generates missing or
mismatched references), results aggregated server side per slot named
`arch-os-compiler-version` with `configure.log`, `compile.log`, `test.log`,
`report`, `version` artifacts. Samples are uploaded 24h before the push and
old checkouts keep working because files are not replaced/removed.
Our gap today: parity exists as `verify/run_all.sh` order (blueprint section
5.2, `research/ENGINE-V3-BLUEPRINT.md:421-441`) but on main the regression
band target does not exist at all: nightly calls `make regression`, no such
target, nightly cannot pass that step (`research/CI-AUDIT.md:103`,
`research/ENGINE-V3-BLUEPRINT.md:464-466`). The Lean/parity `wt-v3/v3/check.sh`
is integrated in no workflow (`research/CI-AUDIT.md:118`).
Design (Phase 0 fix + Phase 1 harness): (a) add the seeded `make regression`
target (200-step band, blueprint P0-2) as the FATE `make fate` equivalent;
(b) parity subsets named per op (`fate-<op>` analogue:
`python -m dormouse_train.verify.parity --op ternary_quant`), listable via
`--list`; (c) reference regen only via explicit `--regen` flag that prints a
diff summary and requires the baseline change in the same commit (blueprint
acceptance 11, `research/ENGINE-V3-BLUEPRINT.md:580-581`); (d) nightly
aggregation artifact: one JSON per run with slot fields
`{host, gpu, driver, commit, config_sha, dtype, world}` plus tok/s and peak
VRAM, uploaded as a workflow artifact (probe-noise and ratchet protocol in
REWRITE practices 1 and 5, `research/REWRITE-PRACTICES.md:23-67,181-212`;
cluster cell shape in its revision, `:480`). The verify runner itself must be
Python, per NO-SHELL: `python -m dormouse_train.verify.run_all` replaces
`verify/run_all.sh` when the shell port reaches it; until then the .sh is
named debt, not precedent.
Cost: regression target 2-4 ah (CI-AUDIT estimate, `research/CI-AUDIT.md:111`);
parity subset CLI + aggregation JSON 6-10 ah, ~300 LOC in `verify/` (outside
src budget, blueprint section 1.1 verify ~2,500 line envelope).
Gate: `make -n regression` exit 0 now; after landing, nightly artifact
contains one JSON with all slot fields and `verify/parity` subset run for a
single op exits 0 in under 2 minutes on CPU.

### 2.3 (F3) Out-of-tree build and configure-time validation

FFmpeg mechanism: `configure` may run from another directory against the
source tree; samples path fixed at configure time (INSTALL.md step 1,
fate.texi Introduction). Transferable form: validate everything knowable
before compute starts, from a clean checkout, in a directory that is not the
source tree.
Our gap today: `dorm plan` already prints batch/VRAM/FLOP before a long run
(AGENTS CLI contract, dormouse2 root) and blueprint puts preflight inside
core config validation (`research/ENGINE-V3-BLUEPRINT.md:77-81`), but resume
identity still misses same-shape function changers (`kda_chunk` digest class,
`research/ENGINE-V3-BLUEPRINT.md:506`), and release builds a wheel without
the `dorm-train` entrypoint smoke (`research/CI-AUDIT.md:129`).
Design (Phase 0/1): `dorm plan` refuses by name on unknown/missing config
keys (round-trip property in REWRITE practice 4); release smoke runs the
built wheel's `dorm-train --help` in a clean venv (D5 fix,
`research/CI-AUDIT.md:131`); config-hash stamping rides PR1 code-identity
(section 9.3). Cost counted in REWRITE practice 3/4 and CI-AUDIT D5 (2-3 ah).
Gate: `tools/tag-release.sh` dirty/version-mismatch exits 1; clean-venv wheel
install + `dorm-train --help` exit 0 (`research/CI-AUDIT.md:195-196`).

## 3. Burn: backend-as-decorator, crate discipline, and the Rust non-adoption

Burn mechanism, as read: backend architecture lets you swap backends keeping
the same model code, enable multiple backends in one application, choose
device at runtime through `Device` (README, Backend). Autodiff, fusion, and
remote execution are backend decorators: autodiff "decorates a concrete
backend, so autodiff cannot execute by itself"; fusion composes with other
decorators such as autodiff (README, Autodiff/Fusion details). The crate
listing shows 36 crates: `burn-core`, `burn-tensor`, `burn-autodiff`,
`burn-fusion`, `burn-cubecl`/`burn-cuda`/`burn-rocm`/`burn-wgpu`/`burn-flex`
backends, `burn-train`, `burn-dataset`, `burn-store`, plus a dedicated
`burn-backend-tests` and `burn-backend-extension` crate.

### 3.1 (U1) Build-time backend descriptor, no env dispatch mid-step

Our gap today: there is no caps/backend descriptor module (grep for
`caps|backend` in `src/dormouse_train` finds only comment words and one env
switch: `src/dormouse_train/model/kda_fla.py:26`, "set the env to 0 to
disable"). An env read at call time is exactly the runtime flag class R8
bans (`research/ENGINE-V3-BLUEPRINT.md:163-167`).
Design (Phase 3, kernel consolidation): introduce one build-time descriptor
in `core` config (the Burn `Device` analogue): chosen fields `device class,
dtype path, graph capture on/off` frozen at `build_model` time, passed to
`kernel/` ops as explicit tensor-bundle args (blueprint section 1.2 sketches,
`research/ENGINE-V3-BLUEPRINT.md:142-148`). Decorator analogue: counters and
graph capture wrap the compiled step in `train/`, they never become alternate
step implementations inside `src/`. The env disable in `kda_fla.py` dies in
phase 3 with the backend switch it guards, replaced by a config field that
`config_validate` refuses when inconsistent. At the cluster phase the
descriptor gains `world/topology` fields (REWRITE cluster practices C1-C2,
`research/REWRITE-PRACTICES.md:490-530`), still build-time, still no env.
Cost: 8-12 ah, ~150 LOC (descriptor + validator + kda_fla cleanup), inside
phase 3 kernel budget shifts.
Gate: `grep -rn "environ\|getenv" src/dormouse_train/model src/dormouse_train/kernel` empty; a config naming two backends refuses by `LoudError` naming the key (unit test in the phase 3 change).

### 3.2 (U2) One parity suite per backend-shaped crate, not 36 Python packages

Burn's `burn-backend-tests` crate is the transferable unit: each backend
gets the same contract tests. Our analogue already exists in blueprint shape
(`verify/references/` oracles + `verify/parity/` per op,
`research/ENGINE-V3-BLUEPRINT.md:326-375`); the infra rule to adopt is
naming: every `kernel/` op ships `verify/references/<op>.py` (numpy or
formula oracle, never a golden hash of our own output per dormouse2 AGENTS)
and `verify/parity/<op>` green before merge. 36 Rust crates do not become
36 Python packages: import machinery is free in Rust, in Python it is file
ratchet pressure (660 cap, `research/CI-AUDIT.md:98`) and cold-start cost.
Cost: 0 incremental (blueprint phase 3 per-op changes each carry their
parity gate; REWRITE practice 4 property tests extend the oracle side).
Gate: phase 3 acceptance line `verify/parity/` all green
(`research/ENGINE-V3-BLUEPRINT.md:537`) and the sync gate 0 hits.

### 3.3 (U3) Explicit non-adoption: Rust trainer rewrite

Burn proves a Rust training loop can iterate fast (README, Rust for
Research). We still reject rewriting our trainer in Rust, scale-independent
reasons, restating REWRITE (`research/REWRITE-PRACTICES.md:408-416,483`):
hand-written backward re-opens the silent-zero-gradient class our counters
were built to catch; torch autograd + Triton iteration speed is the dev
loop; mypy-strict + property tests already buy most of the type safety.
Rust keeps its planned place only in the serve loader/runtime (separate
repo, `research/REWRITE-PRACTICES.md:411-413`). Multi-H100 makes this
stronger, not weaker: rank-silent bugs (#1-#3 in REWRITE cluster C1) are the
expensive class, and they are caught by counters/collectives in Python
today, not by a language swap.

## 4. OpenCode harness architecture mapped to bulba + dorm CLI

OpenCode mechanism, as read. Repo packages (CONTRIBUTING.md, Packages list):
`packages/schema` (wire/storage contracts), `packages/core` (domain +
persistence), `packages/protocol` (public API), `packages/server` (HTTP
server + runtime composition), `packages/client` (generated clients),
`packages/cli` (entrypoint + lifecycle), `packages/plugin` (plugin API).
Verification runs per affected package, never edit generated clients
(CONTRIBUTING.md, Verification). Config layering (Config docs): system dir
(`/etc/opencode` on Linux) loads agents/commands/skills/plugins for every
user and outranks user and project config; user config at
`~/.config/opencode/opencode.json(c)`; project config at `opencode.json(c)`
or `.opencode/opencode.json(c)`, discovered upward to the filesystem root;
secrets enter only via `{env:VAR}` / `{file:path}` substitution, never as
committed literals (Config docs, Variables). Permissions are ordered
allow/ask/deny rules, last match wins, expressed per agent or globally
(Agents docs, Permissions).

### 4.1 (O1) Harness packages map, plugin surface stays outside the engine

Mapping: `schema` -> `dormouse_core` contracts (counters, config types);
`core` -> `train` engine packages (blueprint section 1); `protocol` ->
`serve/` public decode API (blueprint `DecodeSession`,
`research/ENGINE-V3-BLUEPRINT.md:155-159`); `cli` -> `dorm-train` entry plus
`tools.<slug>` Python modules (NO-SHELL convention); `plugin` -> bulba
skills/agents layer, never a runtime plugin loader inside `src/`.
Generated-artifact rule transfers directly: `api.txt` in core is generated
by CI api-frozen check; never hand-edit generated client/file outputs
(CONTRIBUTING Verification analogue; core rule in dormouse2 AGENTS).
Gap today: `serve/` does not exist as a package (src listing shows no serve
dir; tools/serve_openai.py is the operational entry,
`research/NO-SHELL.md:25-26`), and posttrain/ still sits in src as a DELETE
class package (`research/ENGINE-V3-BLUEPRINT.md:111`).
Design (Phases 4 + cluster): phase 4 creates `serve/` (450-line budget,
blueprint section 1.1) and deletes posttrain to sandbox; the plugin surface
for conveyor stages (data round, SFT chain, quality chain) is the
`tools.<slug>` module registry from NO-SHELL sections 2-3, invoked as
`python -m dormouse_train.tools.<slug>`, each with `--dry-run`/`--stub`
smoke (NO-SHELL section 0). Cost: counted in NO-SHELL phases 0-3 (~4,450 LOC
total port, `research/NO-SHELL.md:249-257`); incremental here 0.
Gate: `tests/test_no_shell.py` parametrized dry-run+stub green (NO-SHELL
section 5) and `git ls-files '*.sh'` empty (same gate, tracked shell zero).

### 4.2 (O2) Config layering for our repos

Adopt, concretely: machine/user layer `~/.config/opencode/opencode.jsonc`
holds provider keys by `{env:...}`/`{file:~/.secrets/...}` reference only,
never literals committed anywhere (Config docs, Variables); project layer
`<repo>/.opencode/opencode.jsonc` committed, holds only model pins per agent
role, permission rules, and skill paths, no secrets, no absolute home paths.
Precedence for us: system (none today) > user > repo `.opencode/` > repo
root `opencode.jsonc` if both exist (avoid both; docs warn every `.opencode`
config overrides every direct config). Agent definitions merge in config
order, permission rules append, last match wins (Agents docs, Merging):
bulba global agents (section 8) are the base layer, a repo `.opencode/` may
only narrow (deny more), never widen a read-only role.
Cost: section 8 layout, 3-5 ah one-time.
Gate: `grep -rn "sk-\|apiKey.*[A-Za-z0-9]\{20,\}" --include="*.jsonc" .opencode/` empty in every dormouse repo; secrets job triggers on PR (blueprint P0-7) so committed literals fail CI.


## 5. Top-8 adoption order (cumulative cost, incremental to companions)

REWRITE practices 1-5 and blueprint Phase 0 P0 items are already ranked and
costed (`research/REWRITE-PRACTICES.md:370-385`); rows below count only the
infra increment beyond them to avoid double counting.

| # | Adoption (section) | Phase | Cost ah | Cumulative ah |
|---|---|---|---:|---:|
| 1 | Lazy CLI imports, torch-free doctor path (B1) | 0 | 3-5 | 5 |
| 2 | CI runs `make check` verbatim (B2) | 0 | 1-2 | 7 |
| 3 | FATE regression target + nightly slot artifact skeleton (F2a/d) | 0-1 | 6-10 | 17 |
| 4 | Agent single-source layout + repo `.opencode/` (O2, section 8) | 0 infra | 3-5 | 22 |
| 5 | PR gate set: template, draft rule, triage setFailed, CODEOWNERS text (section 9) | 0 infra | 3-5 | 27 |
| 6 | Parity subsets per op + explicit regen (F2b/c) | 1-3 | 4-6 | 33 |
| 7 | Build-time backend descriptor, kill env dispatch (U1) | 3 | 8-12 | 45 |
| 8 | Cluster FATE aggregation per (world, topology, dtype) cell + core-only install job (F1/F2, REWRITE R1) | cluster | 10-16 | 61 |

Order rationale: rows 1-5 are settings and small code moves that make every
later gate trustworthy; row 6 needs the Phase 1 baseline; row 7 rides the
Phase 3 kernel consolidation so the descriptor is born with the consolidated
kernels, not retrofitted; row 8 is bought only when cluster runs are real.

## 6. First 3 executable steps after the PR stack (PR0 #6, PR1 #5)

Current stack as read 2026-12-13: PR #6 `prereq: port replay mix and base
gate onto main`, head `prereq/replay-gate`, base `main`, OPEN, not draft
(`gh pr view 6`). PR #5 `infra: freeze allowances, code-drift flag, fla pin`,
head `infra/freeze-drift-allowances`, base `prereq/replay-gate`, OPEN, not
draft, body states "Stacked on prereq/replay-gate (PR0)" (`gh pr view 5`).
Local branches also pushed: `config-budget` (= HEAD f9c22f5), core and
kernels siblings are separate repos (section 9.3).

1. Merge PR0 #6 first (squash, section 9.2), then retarget PR #5 base to
   `main` and rebase `infra/freeze-drift-allowances` before its merge.
   Blueprint sequencing is binding: PR1 infra lands before any engine phase
   (`research/ENGINE-V3-BLUEPRINT.md:513-523`). Delete `prereq/replay-gate`
   only after PR #5 merges (section 9.2 cleanup rule).
2. One Phase-0-only PR off `main` with CI-AUDIT P0 items 1-3 and the F2
   regression target: ratchet rebaseline/splits, `make regression` target,
   frozen-sync hunks in all 4 workflows. Gate: `bash tools/file-size.sh`
   exit 0 on clean tree, `make -n regression` exit 0, `grep -rn 'uv add'
   .github/workflows/` empty (blueprint section 5.3 items 1-3).
3. One infra PR for the PR gate set (section 9.1): template additions
   (Stacked-on, Rollback, Not built), triage `core.setFailed`, draft rule in
   check.yml (`if: !github.event.pull_request.draft` analogue), CODEOWNERS
   file. Owner flips protection settings by hand (section 9.2 checklist).
   No engine code in this PR.

## 7. Explicit REJECT list (scale-independent reasons)

- Rust trainer rewrite: section 3.3. Cost grows with IO/collective surface,
  not GPU count; counters in Python catch the silent class today.
- Zig/Rust build-system transplant from Bun (own build tool replacing
  uv/setuptools): Bun's speed comes from hardlink install + frozen lockfile
  + compiled runtime (install/compiler docs read), none of which a build
  tool transplant buys for a Python/torch repo. It would replace one locked
  manifest (`uv.lock`, `uv lock --check` exit 0 verified in CI-AUDIT) with a
  foreign one and break the sibling editable-install flow
  (`pyproject.toml` [tool.uv.sources]). Adopt B3's frozen/no-lifecycle rules
  inside uv instead.
- FFmpeg configure flag surface (hundreds of `--enable-*` toggles producing
  combinatorial builds): violates single-path R8 and the LoudError config
  rule (unknown keys refuse by name). Adopt only out-of-tree validation
  (F3) and minimal-first dependency order (F1).
- Bun runtime or Burn framework as a dependency for the Python engine: no
  mechanism transfers at runtime; the value was process shape (one entry,
  one gate command, frozen install), captured in B1-B3.
- 36-crate package explosion in Python (Burn U2 boundary): file ratchet and
  cold start punish it; parity-per-op naming captures the contract value.
- Runtime plugin loader inside `src/` (OpenCode `packages/plugin` shape):
  breaks the one-way import boundary (verify/sandbox/research import the
  engine, never reverse, blueprint section 1) and R8. Plugins live in the
  bulba skill/agent layer and `tools.<slug>` modules (O1).
- Agents creating systemd units or changing branch protection: owner-manual
  by standing rule (NO-SHELL section 6; section 9.2 checklist).
- Shell verify runner as permanent shape (`verify/run_all.sh`): kept only
  until the NO-SHELL Python port (`python -m dormouse_train.verify.run_all`);
  new shell in our code is rejected outright.

## 8. Addendum A: OpenCode agent, command, skill files vs bulba today

### 8.1 Upstream facts (docs read, section 0 citations)

Agent files: Markdown at `~/.config/opencode/agents/<name>.md` (global) or
`.opencode/agents/<name>.md` (project); discovered upward from cwd to the
filesystem root; nested path becomes the agent ID (`team/reviewer.md` ->
`team/reviewer`) unless frontmatter `name` overrides (Agents docs,
Locations). Frontmatter fields accepted: `description`, `mode`
(primary/subagent/all), `model` (`provider/model#variant`), `system` (JSON
form; in Markdown the body is the system prompt), `permissions` (ordered
rules, last match wins), `steps`, `hidden`, `color`, `disabled`, `request`.
Legacy V1 fields (`tools`, `permission`, `temperature`, `prompt`,
`maxSteps`, `disable`) are deprecated in V2 (Agents docs, Options footer).
Built-ins: `build` primary full-access, `plan` primary read-only,
`general` and `explore` subagents (Agents docs, Built-ins). Deny-by-default
is expressed as an explicit ordered list, e.g. reviewer:
`{action: edit, resource: "*", effect: deny}` before any allow exception;
broad rules first, exceptions after (Agents docs, Permissions example).
Commands: `.opencode/commands/<name>.md` (global twin at
`~/.config/opencode/commands/`), frontmatter `description`, `agent`,
`model`, `subagent`; body is the prompt template with `$ARGUMENTS`/`$1..`
substitution; shell blocks (!`cmd`) run outside the permission flow, docs
warn to use only trusted command sources (Commands docs). Skills:
`.opencode/skills/<id>/SKILL.md` (or flat `<id>.md`) with frontmatter
`name` (display only), `description` (advertising text), optional
`metadata.opencode/autoinvoke: false`; ID is path-derived, case-sensitive;
discovery order global compat dirs, then `~/.config/opencode/skills`, then
project `.opencode/skills` upward, project wins on collisions (Skills docs,
Discovery/Precedence). Config layering and `{env:}`/`{file:}` secret
references: section 4.2.

### 8.2 Ours today: bulba agents, one symlink, one missing model pin

Verified by `ls -la`/`stat`/`diff -rq` 2026-12-13 (read-only):
`~/.config/opencode/agents` is a symbolic link to `/home/sehaxe/bulba/agents`
(created 2025-09-25 per link timestamp), same inode for `bulba.md` on both
sides, `diff -rq` reports identical content. So there is already a single
source of truth on this machine: the bulba repo files. The other global
dirs (`commands/`, `skills/`) exist under `~/.config/opencode/`; their
backing stores were not inventoried here.

Frontmatter diff vs upstream shape: `bulba-implementer.md` (44 lines),
`bulba-reviewer.md` (86), `bulba-verifier.md` (37), `bulba-merger.md` (77)
all carry `description`, `mode: subagent`, `model:
opencode-go/muse-ember-1.1-free` at line 4, `steps`, and an ordered
`permissions` list (implementer allows `edit *` and denies
`git commit/push/reset/clean/checkout *` shell; reviewer/verifier/merger
deny `edit *` first, then deny destructive shell). That matches the
upstream Agents-docs reviewer example almost field for field. Discrepancy
with the addendum brief: the primary `bulba.md` (62 lines) has
`description`, `mode: primary`, `color` and no `model:` line, so the
primary runs on the session model by design (Agents docs: subagent inherits
parent model when none configured; primary likewise). If a fixed manager
model is wanted, add the pin to `bulba.md`; do not claim it exists today.
No repo-local `.opencode/` exists in train, core, dormouse-kernels, or
bulba today (`ls` verified: all four absent), so per-repo narrowing
(section 4.2) has nowhere to live yet. `~/.config/opencode/` also carries
many `opencode.json.bak-*` files and `backup-v1/`: machine-local clutter,
never committed, worth pruning by hand (owner-manual, not an agent edit).

### 8.3 Proposed ideal layout (single source per layer)

- `bulba` repo (source of truth for roles): `agents/bulba.md` (primary,
  model pin added or explicitly left to session), `agents/bulba-
  implementer.md`, `agents/bulba-reviewer.md`, `agents/bulba-verifier.md`,
  `agents/bulba-merger.md`, `commands/` (review/plan/verify prompt
  templates, `subagent: true` where child-only), `skills/<id>/SKILL.md`
  directory form with supporting files beside SKILL.md. Global install =
  the existing symlink `~/.config/opencode/agents -> <bulba>/agents` (keep,
  document in bulba README); add symlinks for `commands` and `skills` the
  same way instead of copies. Never commit: provider keys, `*.bak-*`
  configs, session backups (the sehaxe `opencode-setup` repo, section 10,
  is the cautionary example).
- Each dormouse repo (`train`, `core`, `dormouse-kernels`):
  `.opencode/opencode.jsonc` committed with `$schema`, per-agent model pins
  only if a repo needs a different model, and narrowing permissions
  (extra denies: e.g. kernels repo reviewer denies `edit src/**` outside
  kernels). `.opencode/commands/` only for repo-specific commands (e.g.
  train: `bench`, `parity`); `.opencode/skills/` only for repo-specific
  skills (e.g. train: release/tagging). No agent redefinition in repos:
  roles stay global in bulba, repos narrow. This matches upstream
  precedence (project sources win on same ID) without forking role bodies.
- Permission minimalism by role: implementer = edit allow `*`, shell deny
  `git commit *`, `git push *`, `git reset *`, `git clean *`, `git
  checkout *`, `rm -rf *`, plus deny `gh pr merge *` / `gh api *protection*`;
  it never commits (manager commits, bulba AGENTS rule 3). Reviewer =
  edit deny `*` first, shell allow only read/test commands, deny `git
  commit/push/checkout/restore *`, `rm *`. Verifier = same as reviewer plus
  deny `edit *` redundantly (defense in depth, matches today). Merger =
  edit deny `*`, shell deny `git push --force*` and every push to `main`,
  allow only the merge command after PASS (today's shape; keep). Primary
  bulba = no permissions block today (full access by design as manager); if
  a deny layer is added later it must still allow subagent launch and
  `git commit` (manager commits reviewed tasks only).
- Naming: agent IDs kebab-case, `bulba-<role>` for subagents as today;
  skill IDs match directory names (`^[a-z0-9]+(-[a-z0-9]+)*$`, Skills docs
  recommendation); command files lowercase verb names.

Cost: 3-5 ah (bulba README symlink doc + three repo `.opencode/` dirs +
optional `bulba.md` model pin decision recorded). LOC: ~60 committed lines
across repos. Gate: `readlink ~/.config/opencode/agents` resolves into the
bulba checkout; `grep -rn "apiKey\|sk-" .opencode/opencode.jsonc` empty in
each repo; a repo-local narrow deny provably wins (launch reviewer in train,
attempt edit, denied).

## 9. Addendum B: PR development practice and current-stack gaps

### 9.1 Upstream practice (files read, section 0)

OpenCode PR template (`.github/pull_request_template.md`): "Issue for this
PR / Closes #", "Type of change" checkboxes, "What does this PR do?" (warns
large AI-generated descriptions may be ignored/closed), "How did you verify
your code works?", screenshots for UI, checklist (tested locally, no
unrelated changes), footer: template not followed = automatic rejection.
CONTRIBUTING.md (Pull Requests): bug fixes/chores/tests must reference an
existing issue (`Fixes #123`/`Closes #123`); docs/refactor/feature exempt
from the automated linked-issue check; new functionality needs a feature
request + design approval before the implementation PR; base branches on
`dev`; keep PRs small and focused; conventional titles `type(scope):
summary` with types feat/fix/docs/chore/refactor/test. CI
(`.github/workflows/check.yml`): triggers on PR to `dev`/`beta` plus push to
`dev`; job skipped while PR is draft (`if: !github.event.pull_request.draft`);
actions SHA-pinned (`actions/checkout@34e1148... # v4.3.1`); concurrency
group per PR with cancel-in-progress; steps: lint, official `tsc`
typecheck, lint changed files against merge first parent. CODEOWNERS
(decoded): only `/.github/workflows/release.yml` and `/.github/release/`
require owner review, because release jobs holding secrets run only there;
comment states it is the only path needing a code-owner review.

### 9.2 Proposed gate set for dormouse-train / core / kernels

Our template today (`.github/pull_request_template.md` in train, read
2026-12-13): What / Why (measurement or issue, journal path required) /
Evidence (command+output block) / Gates checklist (make check green, no
test deleted/skipped/weakened via `git diff -- tests`, counter proof,
660-line cap, no secret/absolute path) / Files (worktree rule). It is
already stricter on evidence than upstream; it lacks Stacked-on, Rollback,
and Not-built lines flagged in CI-AUDIT
(`research/CI-AUDIT.md:139-143`, `:257-263` in PR-PIPELINE record).

Adopt, concretely:
- Title: `type(scope): summary`, types `feat|fix|infra|docs|test|refactor`,
  scope = blueprint package (`core|data|kernel|train|serve|verify|ci`).
  Examples in stack fit already: `prereq: port replay mix and base gate onto
  main` (PR #6; type `prereq` or `infra`), `infra: freeze allowances,
  code-drift flag, fla pin` (PR #5). Enforce by the triage regex, one source
  of truth (CI-AUDIT D6).
- Body: keep our What/Why/Evidence/Gates/Files; add `Closes #` or
  `Stacked on #<n>` line, `Rollback:` (revert of the single change commit),
  `Not built:` lines; for engine changes add `OpenSpec change: <name>` and
  `prereg.md` link (REWRITE practice 2). Draft rule: skip expensive CI while
  draft (upstream `check.yml` gate), required contexts apply only at
  ready-for-review; PR #5/#6 are non-draft today, correct for merge-ready
  stack PRs.
- Required checks (after P0 fixes, owner flips protection): `check`
  (make check, B2), `affected` (pr-fast), `review` (deps), plus new
  `fast` (ratchet/lean/import-boundary subset, blueprint section 5.3) and
  `verify` (parity) contexts once green. Today only `check` is required,
  0 approvals, `enforce_admins:false` (`research/CI-AUDIT.md:58-60`).
- CODEOWNERS by path (proposed text; owner handle `@sehaxe` placeholder
  until a team exists): `/.github/workflows/release.yml` +
  `/.github/release/` owner-only (upstream rule, release secret boundary);
  `/src/dormouse_train/kernel/` owner; `/src/dormouse_train/train/` owner;
  `/lean/` owner; `/openspec/specs/` owner; `/.github/` owner-only;
  everything else default owner review. Flip
  `require_code_owner_reviews` GitHub-side only (owner-manual below).
- Stacked-PR discipline: base = parent head branch (`prereq/replay-gate`
  for PR #5), retarget to `main` immediately after the parent merges, then
  rebase; never merge a stacked child before its base; one logical change
  per PR (template rule). Merge method: squash with PR title as the commit
  subject, because blueprint rollback is `git revert` of one change commit
  (`research/ENGINE-V3-BLUEPRINT.md:525-530`) and branch protection already
  requires linear history (`research/CI-AUDIT.md:58`). Squash loses
  intra-PR commit history; acceptable because evidence lives in PR body +
  OpenSpec archive, not commit archaeology.
- Cleanup: delete head branch on merge (GitHub setting, owner enables
  once); never delete a base branch with open children; after the stack
  lands, prune local stale branches (18 local branches listed 2026-12-13,
  e.g. `cascade/measure`, `chat-corpus`, `demo-fix`: local-only cleanup by
  owner/manager, not a repo gate).
- Modes: no `shop`/`prod` extra modes; draft = WIP (CI-light), ready =
  full gates. No auto-merge.

OWNER-MANUAL settings checklist (text for the user; agents must never
change these, read-only probe only): branch protection on `main`:
required status contexts = check + affected + review (+ fast/verify when
green); require approvals >= 1 (decide 0 vs 1, today 0); require code owner
reviews = on once CODEOWNERS lands; enforce_admins = true; require linear
history = keep on; block force pushes/deletes = keep on; require signed
commits = decide (today off). Repo settings: auto-delete head branches on
merge; allow squash only (disable merge commit + rebase if squash-only is
chosen); vulnerability alerts/secret scanning on. CODEOWNERS flip and
rulesets are UI/API actions by the owner personally, same class as systemd
units (NO-SHELL section 6).

### 9.3 Gap list for the current stack (no edits made)

From PR metadata read and CI-AUDIT P0s; ideal template/CI would flag today:

- PR #6 (base `main`, OPEN, non-draft): body is strong (evidence counts,
  two debuggers PASS, residuals named incl. replay counters never
  `enable()`d) but has no `Closes #`, no Rollback/Not-built lines, title
  type `prereq` is outside the conventional set; ideal CI would also flag
  that its base `main` runs the non-frozen sync (P0-3) and red ratchet
  (P0-1), so a green merge proves little until step 2 of section 6 lands.
- PR #5 (base `prereq/replay-gate`, OPEN, non-draft): body states the stack
  link and evidence (32 passed, two debuggers, residuals); ideal template
  would add Rollback + Not-built + retarget instruction; CI would flag the
  same base-branch P0s plus absent required contexts beyond `check`.
- Pushed branches: `config-budget` (local HEAD f9c22f5, 30 ahead of
  `origin/main` per CI-AUDIT header), `origin/infra/freeze-drift-allowances`,
  `origin/prereq/replay-gate`, `origin/night/dec10` exist; ideal discipline
  flags `config-budget` as a long-lived integration branch (content belongs
  in PRs off `main`, blueprint PR1 tranche sequencing) and `night/dec10`
  as stale after its night passes.
- Repo gates today (CI-AUDIT, HEAD vs main): ratchet red on clean main
  (19 FAILs, P0-1); nightly regression target missing (P0-2); main CI
  non-frozen `sed`+`uv add` (P0-3); only `check` gates merge, 0 approvals,
  `enforce_admins:false`, no CODEOWNERS (P0-4/5); coverage floors 80 vs 93
  disagree (P0-6); release job holds `KERNELS_TOKEN` with write permission
  and PRs get no secrets scan (P0-7). Full evidence:
  `research/CI-AUDIT.md:155-177,179-214`. Manager applies body/CI fixes
  after reading this list; nothing here edits branches, bodies, or settings.

## 10. GitHub repo archive inventory (read-only, 2026-12-13)

Commands run: `gh repo list dormouse-ai --limit 200 --json
name,url,pushedAt,isArchived,description` (succeeded, 13 repos) and the same
for `sehaxe` (first attempt failed verbatim: `Post
"https://api.github.com/graphql": net/http: TLS handshake timeout`; retry
succeeded, 60 repos). Verdicts: ARCHIVE-CANDIDATE / KEEP-ACTIVE /
KEEP-REFERENCE. Hard rules applied: never a candidate if pushed within the
last 30 days (from 2026-12-13), never `dormouse-train`, `dormouse-core`,
`dormouse-kernels`/`dist-kernels`, or active bulba repos. Nothing was
archived by this doc; the manager executes after reading.

Eligible archive candidates: 39 total, all under `sehaxe`; 0 under
`dormouse-ai` (every org repo was pushed within 30 days or is already
archived). Count check: grep `ARCHIVE-CANDIDATE` rows below.

### 10.1 dormouse-ai (13)

| name | last push | archived? | verdict | reason |
|---|---|---|---|---|
| dormouse-core | 2026-12-12 | no | KEEP-ACTIVE | stable API repo, pushed today; frozen-api CI |
| dormouse-kernels | 2026-12-12 | no | KEEP-ACTIVE | kernel sibling, pushed today |
| dormouse-train | 2026-12-12 | no | KEEP-ACTIVE | this conveyor repo, pushed today |
| site | 2026-12-10 | no | KEEP-ACTIVE | org landing + docs, pushed 3d ago |
| dorm-runtime | 2026-12-10 | no | KEEP-ACTIVE | planned Rust serve runtime, pushed 3d ago |
| papers | 2026-12-08 | no | KEEP-REFERENCE | papers incl. retractions, pushed 5d ago |
| dormouse-loops | 2026-12-06 | no | KEEP-REFERENCE | loop research + retraction, 7d ago (30d rule) |
| dormouse-quant | 2026-12-05 | no | KEEP-REFERENCE | ternary vs FP4 result, 8d ago (30d rule) |
| dormouse-experts | 2026-12-05 | no | KEEP-REFERENCE | delta experts result, 8d ago (30d rule) |
| dormouse-tape | 2026-12-05 | no | KEEP-REFERENCE | tape result, 8d ago (30d rule) |
| dormouse | 2026-11-29 | yes | KEEP-REFERENCE | old engine, already archived; no action |
| plan | 2026-11-15 | no | KEEP-REFERENCE | consolidated plan, 28d ago (30d rule; superseded by train research docs) |
| .github | 2026-11-15 | no | KEEP-ACTIVE | org profile + community health files |

### 10.2 sehaxe (60)

| name | last push | archived? | verdict | reason |
|---|---|---|---|---|
| starosta-bot | 2026-12-09 | no | KEEP-ACTIVE | pushed 4d ago (30d rule) |
| OAiP-Laba7 | 2026-12-08 | no | KEEP-ACTIVE | coursework, 5d ago (30d rule) |
| OAiP-Laba6 | 2026-12-08 | no | KEEP-ACTIVE | coursework, 5d ago (30d rule) |
| OAiP-Laba5 | 2026-12-08 | no | KEEP-ACTIVE | coursework, 5d ago (30d rule) |
| oaip-labs | 2026-12-08 | no | KEEP-ACTIVE | aggregated labs repo, 5d ago |
| openkuma-hardware | 2026-12-01 | no | KEEP-ACTIVE | hardware project, 12d ago (30d rule) |
| openkuma-app | 2026-12-01 | no | KEEP-ACTIVE | companion app, 12d ago (30d rule) |
| OAiP-Laba4 | 2026-11-29 | no | KEEP-ACTIVE | coursework, 14d ago (30d rule) |
| OAiP-Laba3 | 2026-11-25 | no | KEEP-ACTIVE | coursework, 18d ago (30d rule) |
| dormouse | 2026-11-18 | no | KEEP-REFERENCE | old research engine (superseded by dormouse-ai/dormouse-train); 25d ago so 30d rule bars candidacy until 2026-12-19 |
| bulba | 2026-11-18 | no | KEEP-ACTIVE | active harness repo; agent source of truth (section 8.2) |
| bulba-music | 2026-11-08 | no | KEEP-ACTIVE | live personal app, not an experiment stub |
| Vesktop | 2026-11-06 | no | ARCHIVE-CANDIDATE | upstream Discord-app fork snapshot, no own description |
| vibe-coding | 2026-11-06 | no | ARCHIVE-CANDIDATE | one-off, empty description |
| gostpadi | 2026-11-04 | no | KEEP-REFERENCE | unknown contents, empty description; insufficient evidence to call experimental |
| portal | 2026-10-31 | no | KEEP-ACTIVE | live Flask portal |
| labpad | 2026-10-28 | no | KEEP-ACTIVE | live report editor project |
| oaiplab2 | 2026-09-27 | no | ARCHIVE-CANDIDATE | duplicate lab repo ("popa"), superseded by oaip-labs |
| riga-1921-bialystok-1939 | 2026-09-25 | no | KEEP-REFERENCE | personal history text, not code experiment |
| OAiP-Laba2 | 2026-09-21 | no | ARCHIVE-CANDIDATE | single lab, superseded by aggregated oaip-labs |
| OAiP-Laba1 | 2026-09-15 | no | ARCHIVE-CANDIDATE | single lab, superseded by aggregated oaip-labs |
| burn | 2026-09-01 | no | ARCHIVE-CANDIDATE | fork of upstream burn (upstream description verbatim) |
| opencode-setup | 2026-08-28 | no | ARCHIVE-CANDIDATE | config+session backup, superseded by bulba symlink source; verify no secrets before archiving |
| bulbamarket | 2026-08-28 | no | ARCHIVE-CANDIDATE | one-off, empty description |
| aria-chat | 2026-08-28 | no | ARCHIVE-CANDIDATE | one-off chat experiment, duplicate pair with aria |
| aria | 2026-08-28 | no | ARCHIVE-CANDIDATE | one-off experiment, duplicate pair with aria-chat |
| cubecl-fix | 2026-08-28 | no | ARCHIVE-CANDIDATE | dated backup fork ("backup 2026-08-28") |
| guitarte | 2026-08-28 | no | ARCHIVE-CANDIDATE | dated backup fork ("backup 2026-08-28") |
| burn-fused | 2026-08-28 | no | ARCHIVE-CANDIDATE | dated backup fork ("backup 2026-08-28") |
| cubek | 2026-08-26 | no | ARCHIVE-CANDIDATE | fork of upstream CubeK |
| cubecl | 2026-08-26 | no | ARCHIVE-CANDIDATE | fork of upstream CubeCL |
| burn-msa | 2026-08-08 | no | ARCHIVE-CANDIDATE | one-off Burn feature fork (top-K KV), research moved to train |
| burn-attnres | 2026-08-08 | no | ARCHIVE-CANDIDATE | one-off Burn feature fork |
| burn-rope | 2026-08-08 | no | ARCHIVE-CANDIDATE | one-off Burn feature fork |
| burn-mhc | 2026-08-08 | no | ARCHIVE-CANDIDATE | one-off Burn feature fork |
| burn-bitnet | 2026-08-08 | no | ARCHIVE-CANDIDATE | one-off Burn feature fork |
| burn-situ | 2026-08-08 | no | ARCHIVE-CANDIDATE | one-off Burn feature fork |
| burn-sct | 2026-08-07 | no | ARCHIVE-CANDIDATE | one-off Burn feature fork |
| burn-nope | 2026-08-07 | no | ARCHIVE-CANDIDATE | one-off Burn feature fork |
| burn-kda | 2026-08-07 | no | ARCHIVE-CANDIDATE | one-off Burn feature fork |
| burn-gdn2 | 2026-08-07 | no | ARCHIVE-CANDIDATE | one-off Burn feature fork |
| burn-mtp | 2026-07-31 | no | ARCHIVE-CANDIDATE | one-off Burn feature fork |
| burn-es | 2026-07-31 | no | ARCHIVE-CANDIDATE | one-off Burn feature fork |
| burn-swiglu | 2026-07-31 | no | ARCHIVE-CANDIDATE | one-off Burn feature fork |
| burn-antihall | 2026-07-31 | no | ARCHIVE-CANDIDATE | one-off Burn feature fork |
| burn-jepa | 2026-07-31 | no | ARCHIVE-CANDIDATE | one-off Burn feature fork |
| burn-engram | 2026-07-31 | no | ARCHIVE-CANDIDATE | one-off Burn feature fork |
| burn-rmsnorm | 2026-07-31 | no | ARCHIVE-CANDIDATE | one-off Burn feature fork |
| burn-fastblt | 2026-07-31 | no | ARCHIVE-CANDIDATE | one-off Burn feature fork |
| burn-ttt | 2026-07-30 | no | ARCHIVE-CANDIDATE | one-off Burn feature fork |
| burn-dspark | 2026-07-30 | no | ARCHIVE-CANDIDATE | one-off Burn feature fork |
| sehaxe | 2026-07-30 | no | KEEP-ACTIVE | profile README repo |
| opencode-desktop-tauri | 2026-07-13 | no | ARCHIVE-CANDIDATE | fork experiment of OpenCode desktop |
| aria-burn | 2026-07-09 | yes | KEEP-REFERENCE | already archived; no action |
| busel-ai | 2026-06-29 | yes | KEEP-REFERENCE | already archived; no action |
| bulb | 2026-06-18 | no | ARCHIVE-CANDIDATE | one-off pacman-helper experiment, superseded ecosystem-wise by bulba |
| Phos | 2026-06-18 | no | KEEP-REFERENCE | personal history text |
| tetoscriber | 2026-06-14 | no | ARCHIVE-CANDIDATE | one-off tool, empty description |
| prismlauncher-cracked-pkgbuild | 2026-06-01 | no | ARCHIVE-CANDIDATE | one-off cracked-package fork |
| bulba1 | 2026-05-21 | yes | KEEP-REFERENCE | already archived predecessor of bulba; no action |

Skipped by design under the 30-day rule (revisit after 2026-12-19 for the
November items): `sehaxe/dormouse` becomes eligible then; `dormouse-ai/plan`
and `dormouse-ai/.github` are keepers regardless (.github) or reference
(plan). Upgrade path for every candidate is the same: manager confirms
contents once (especially `opencode-setup` for secrets), then archives;
unarchive is one click if a candidate turns out live.

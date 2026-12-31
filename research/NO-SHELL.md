# NO-SHELL — shell-script inventory and Python replacement map

Date: 2026-12-13. Scope: `train` repo main tree `/home/sehaxe/dormouse2/train`.
Owner rule: **zero shell scripts in our code.** Everything reliable/top-tier lives in
Python entry points inside the engine. systemd services are created/enabled **only by
the user personally**; agents never create, install, or enable units. At most an
example unit text in docs (section 6).

This is a design doc only. No script was run for this inventory; state was read with
`git ls-files`, `wc -l`, `head`/`grep`, and one brief `ps` snapshot (never signalled).

## 0. Chosen convention (one, for every replacement)

**`python -m dormouse_train.tools.<slug>`**, module `src/dormouse_train/tools/<slug>.py`
with `main(argv: list[str] | None = None) -> int` and the usual
`if __name__ == "__main__": raise SystemExit(main())` guard.

Why not `dorm-train` subcommands (`src/dormouse_train/cli.py`)?

- `cli.py` is the engine surface: `plan|smoke|doctor|preflight|train|health|eval`
  (`cli.py:30-69`, entry `dorm-train = dormouse_train.cli:main`, `pyproject.toml:22-23`).
  It is 189 LOC and imports torch at module top. Orchestration chains are long-running
  detached supervisors, not requested engine commands; stuffing 20+ of them into the
  argparse table bloats one file against the file-size ratchet (cap 620 LOC).
- Precedent already exists: `src/dormouse_train/tools/` holds `serve_openai.py`,
  `turing.py`, `pass_sweep.py` — operational entry points run as modules.
- One exception needs **no new module**: `deploy/dormouse-health.sh` is a 7-line wrapper
  around the existing `python -m dormouse_train.cli health` (`cli.py:62-64,146-157`).
  Delete the wrapper; callers use the CLI directly.

Shared primitives go in one private helper, `src/dormouse_train/tools/_orchestrate.py`
(~350 LOC, built in Phase 0): `run_logged(argv, env, timeout, log)` (append + timestamp,
return exit code, never `shell=True`), `wait_pid_dead(pid, poll)`,
`wait_ckpt_step_stable(path, quiet_s)`, `gpu_free_mib(index)` (parse `nvidia-smi` CSV via
`subprocess`, same query strings the shell uses today), `http_ok(url, timeout)`
(`urllib.request`, replaces `curl -sf -m 2`), `deadline_epoch(spec)` (HH:MM / ISO /
epoch, next-occurrence rule), marker writer (`<stage>.done/.failed/.stopped` +
`stages.tsv` row), `deadline_cut(epoch)` = min(stage timeout, seconds to wall).
Child processes are always argv lists with `sys.executable` where the shell used a venv
python; repo root and `PYTHONPATH=src:../core/src:../dormouse-kernels/src` are derived
from `Path(__file__)` instead of the hardcoded `/home/sehaxe/...` strings several
scripts carry. Signal escalation ports `timeout --signal=INT --kill-after=60` as
`Popen` + `terminate()` + 60 s grace + `kill()`.

Smoke convention (every replacement): `--dry-run` prints the full plan (stage graph,
argv, env, timeouts, markers) and exits 0 without touching GPU/training; `--stub`
replaces each child command with `sys.executable -c` recording the argv to a JSONL
calls file and exiting with a scripted code (`--fail <stage>` forces rc=1 for one
stage), all state under a `--root <tmp>` dir. `tests/test_no_shell.py` parametrizes
dry-run+stub over every module. Several scripts already have exactly these flags
(`generate_batch.sh`, `run_agent_data_round.sh`, `run_agent_sft.sh`,
`run_chat_sft.sh`, both supervisors) — port the semantics verbatim, do not invent new ones.

## 1. Inventory (verified by listing, 2026-12-13)

### 1.1 Tracked in `train` — 24 files, 2232 LOC (`git ls-files '*.sh'`)

| LOC | file |
|---:|---|
| 615 | `tools/night_supervisor.sh` |
| 261 | `tools/run_agent_data_round.sh` |
| 228 | `tools/agentic/generate_batch.sh` |
| 181 | `tools/run_agent_sft.sh` |
| 161 | `tools/agentic/night_after_training.sh` |
| 128 | `tools/local_lo.sh` |
| 121 | `tools/file-size.sh` |
| 102 | `tools/run_chat_sft.sh` |
| 67 | `tools/agentic/base_fanout.sh` |
| 53 | `tools/night_sft.sh` |
| 46 | `deploy/quality_chain.sh` |
| 46 | `tools/pack_arms.sh` |
| 45 | `tools/pack_retry.sh` |
| 45 | `tools/switch_to_v2mix.sh` |
| 20 | `tools/agentic/run_all.sh` |
| 19 | `tools/cont_probe_watch.sh` |
| 19 | `tools/sft_then_resume.sh` |
| 17 | `tools/loop_depth_sweep.sh` |
| 13 | `tools/depth_3seed.sh` |
| 11 | `tools/loop_ab.sh` |
| 11 | `tools/loop_ab2.sh` |
| 8 | `tools/build_sft_v3.sh` |
| 8 | `tools/tag-release.sh` |
| 7 | `deploy/dormouse-health.sh` |

Tracked non-`.sh` files with a shell shebang on line 1: **0** (grep over
`git ls-files` excluding `*.sh`). Every tracked `.sh` has a shell shebang.

### 1.2 Untracked in `tools/` of the train tree — 2 files, 511 LOC

| LOC | file | note |
|---:|---|---|
| 503 | `tools/night_supervisor2.sh` | untracked; supersedes `night_supervisor.sh` pattern, discovers `tools/night_stages/*.sh` dynamically |
| 8 | `tools/night_stages/30-multimodal-smoke.sh` | untracked; only current dynamic stage |

### 1.3 Gitignored run artifacts — 22 files, 772 LOC (not tracked, not gated)

`runs/**/*.sh` (`runs/` is in `.gitignore:10`): one-off experiment launchers
(`depth/queue*.sh`, `lrgrid/chain.sh`, `tape_state/run_arms.sh`, `fp4bwd/run_all.sh`,
…). Policy: **do not port individually.** They are disposable launch records; the
generic replacement is `tools.train_arms` (section 3, Phase 1) for future launches,
and these files die with their run dirs. They must not be copied into tracked paths.

### 1.4 Out-of-repo ACTIVE/QUEUED scripts in `/tmp/opencode` (6 files, 147 LOC)

None running at inspection time (brief `ps`: no train/supervisor/stack process; only
the unrelated `/home/sehaxe/bin/ram-guard.sh`, PID 970, outside this repo).

| LOC | file | state |
|---:|---|---|
| 13 | `/tmp/opencode/stack2k/run_stack.sh` | queued bench chain (ctrlA→stack→ctrlB, GPU1 <2 GiB gate); not running |
| 31 | `/tmp/opencode/stack2k2/run_stack2.sh` | queued bench chain (8192 trio + 32768 pair, `gpu_free` gate per arm); not running |
| 23 | `/tmp/opencode/g1_c_dw/probe_excursion.sh` | header says NOT RUN (no GPU window); queued excursion probes (1600 steps each) |
| 25 | `/tmp/opencode/g1_c_dw/run_p1.sh` | queued/single-arm probe launcher; not running |
| 25 | `/tmp/opencode/g1_c_dw/run_p1ctl.sh` | queued control probe launcher; not running |
| 30 | `/tmp/opencode/g1_c_dw/run_probe.sh` | queued probe launcher; not running |

`/tmp/opencode/posttrain_0700.sh` (named in the task brief): **not present** on
2026-12-13 — deleted, renamed, or never landed in this directory. Re-check before
cutover; do not assume it exists. `/tmp/opencode/head-check/` and
`/tmp/opencode/pr1-main-check/` contain full checkout copies of the tracked set
(duplicates, not active scripts) — excluded from counts.

### 1.5 Separate worktrees and sibling repos (1 line each, not inventoried deeply)

- `wt-v3` (`/home/sehaxe/dormouse2/wt-v3`, branch `v3`): mirrors the train tracked
  `.sh` set (same 24-file layout) — migrate by syncing from main tree, do not port twice.
- `app` (`/home/sehaxe/dormouse2/app`): 3 tracked — `scripts/ab_chain.sh`,
  `scripts/ab_speed.sh`, `tools/watch_train.sh`.
- `core` (`/home/sehaxe/dormouse2/core`): 0 tracked `.sh`.
- `dormouse-kernels` / `dist-kernels`: 0 tracked `.sh`.

## 2. Per-script replacement map (in-repo)

Est. Python LOC assumes `_orchestrate.py` exists (Phase 0); shell→Python is ~1.0–1.3×
for wrappers, supervisors grow (signal handling, argv discipline) but share helpers.
Callers = `git grep` basename hits outside the script itself, plus shell-internal callers.

### Phase 1 — inactive/tiny wrappers first (no chains, no GPU waits)

| script (LOC) | purpose (1 line) | callers | Python entry point | logic to port | smoke | est. |
|---|---|---|---|---|---|---:|
| `tools/build_sft_v3.sh` (8) | rebuild SFT mix bin into `$OUT` (default 10M tokens) | none | `tools.build_sft_v3` | `rm -rf $OUT` guard → `shutil.rmtree` only under repo/data root; `exec build_sft_mix.py argv` | `--dry-run` prints argv; `--stub` | 25 |
| `tools/tag-release.sh` (8) | tag+push release version, branch not pushed | `.github/workflows/release.yml`, `AGENTS.md` | `tools.tag_release` | `git diff --quiet` dirty check, `git tag -a`, `git push origin <tag>` via subprocess argv; refuse dirty | `--dry-run` (no git writes); stub git via fake `git` shim on PATH | 45 |
| `tools/loop_ab.sh` (11) | 3 training arms (base/passattn/randdepth) × 3000 steps | none | `tools.loop_ab` → fold into `tools.train_arms` | per-arm `rm -rf runs/ab_<arm>`, env `DORMOUSE_LOSS_CHUNK=256`, sequential `cli train` | `--dry-run` lists 3 argv; `--stub` | 40* |
| `tools/loop_ab2.sh` (11) | 3 arms (mix/film/mixfilm) vs baseline × 3000 steps | none | `tools.train_arms` (same module, arm list arg) | same pattern, arm names differ | same | incl.* |
| `tools/depth_3seed.sh` (13) | depth claim: 3 shapes × 3 seeds × 2000 steps | none | `tools.train_arms` | nested loop, `rm -rf runs/depth_<n>_s<seed>` | `--dry-run` lists 9 argv | incl.* |
| `tools/loop_depth_sweep.sh` (17) | loop3→loop4 sweep to 5199 steps, sequential | none | `tools.train_arms` | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, timestamped banners | `--dry-run` | incl.* |
| `tools/cont_probe_watch.sh` (19) | CPU chat probe every 4000 steps of cont run | none | `tools.cont_probe_watch` | poll `ckpt.step` every 60 s; fire `cont_probe.py` when step crosses multiple of 4000 (both files checked, rename-atomic read) | `--stub` with fake run dir + fabricated `ckpt.step` sequence | 70 |
| `tools/night_stages/30-multimodal-smoke.sh` (8) | OCR smoke arms B vs A, 500 steps | discovered by `night_supervisor2.sh` (`NIGHT_STAGES_DIR`) | `tools.multimodal_smoke` | ensure data (`gen_ocr_smoke.py` if `train_images.npy` missing), `exec vision_smoke.py --arms B,A` | `--dry-run`; stage registry gains a Python-stage entry (section 4) | 30 |

\* `train_arms` is one generic module (~120 LOC) replacing loop_ab/loop_ab2/
depth_3seed/loop_depth_sweep and the `runs/**/*.sh` launch pattern: `--arm NAME=CONFIG:STEPS`
repeatable, `--rm-run` guard, env passthrough. Do not create four near-identical modules.

### Phase 2 — mid-size chains (single-night or single-demo, some already have `--dry-run`)

| script (LOC) | purpose | callers | entry point | logic to port | smoke | est. |
|---|---|---|---|---|---|---:|
| `deploy/dormouse-health.sh` (7) | fail loudly when training journal stalls (systemd timer) | none in-tree (timer unit is user-side) | **none — delete wrapper**, use `python -m dormouse_train.cli health --dir … --max-age …` | nothing to port; timer example in section 6 points at the CLI | existing CLI `health` tests | 0 |
| `deploy/quality_chain.sh` (46) | pretrain→SFT→bench→chat-probes chain, evidence-gated | `configs/README.md` | `tools.quality_chain` | ckpt existence gate; stage1 `cli train --init-from` (fail→stop chain, propagate rc); stage2 `bench.py run`; stage3 `chat_probes.py`; `SFT_OUT` parsed from config text (port to `load_config().train.out`, no grep/cut) | `--dry-run` + `--stub` (fake ckpt in tmp root) | 110 |
| `tools/pack_arms.sh` (46) | packing arms P1/P2/P3/b8/b16/p2graph in order | none | `tools.pack_arms` | `nvidia-smi` free-MiB ≥6000 wait loop (poll 20 s, banner 60 s), `.failed/` quarantine rename, delegates to `pack_arms.py` | `--dry-run`; `--stub` with fake `free_mib` | 110 |
| `tools/pack_retry.sh` (45) | one packing arm retried ≤240× until card window opens | none | `tools.pack_retry` | free-MiB gate (sleep 3), `--resume` when `ckpt.pt` exists, failed-run rename to `.failed/<arm>.<attempt>`, sleep 2 | `--stub` (fake free_mib + scripted child rc sequence) | 100 |
| `tools/switch_to_v2mix.sh` (45) | wait corpus rebuild → doctor → swap pretrain unit to v2mix | none | `tools.switch_to_v2mix` | poll 120×120 s for rebuild; read `bytes_per_token` from manifest JSON (port the inline heredoc python as a real function); rewrite config value (**atomic write, keep backup** — replaces `sed -i`); `cli doctor` gate; `systemctl --user stop dormouse-flagship-loop2` / `start dormouse-v2mix-loop2` on **pre-existing user units only** | `--dry-run`; `--stub` must stub systemctl (never real) | 130 |
| `tools/night_sft.sh` (53) | wait pretrain ckpt → SFT → score → hand GPU back; writes MD report | none | `tools.night_sft` | 36×300 s ckpt wait; stop/start `dormouse-flagship-loop2` (existing unit); train+eval+probes appended into report file | `--dry-run` + `--stub` (stub systemctl+train) | 120 |
| `tools/sft_then_resume.sh` (19) | detached SFT then resume flagship unit | none | `tools.sft_then_resume` (or fold into `night_sft` with `--no-wait`) | systemctl stop/start flagship, report file in `/tmp/opencode` | `--dry-run`+`--stub` | 70 |
| `tools/run_chat_sft.sh` (102) | demo: base chat eval → format SFT → eval → 20-prompt acceptance; refuses while pretrain PID 1905152 lives | `configs/README.md` | `tools.run_chat_sft` | guard-PID refusal (cuda only), `--dry-run` already exists, device flag, staged eval/probe calls | `--dry-run` (existing semantics); `--stub` | 190 |
| `tools/run_agent_sft.sh` (181) | demo: base agent eval → agent SFT (cont_v2) → 3-task eval → one JSON | `configs/README.md`, `night_supervisor.sh` stage 03 | `tools.run_agent_sft` | guard-PID refusal, `--dry-run`, `--device cpu/cuda`, JSON summary emission | `--dry-run`; `--stub` | 300 |
| `tools/local_lo.sh` (128) | isolated OpenCode instance vs local ckpt; `serve`/`run`/`status` subcommands, never touches user config/service/port | none | `tools.local_lo` | isolated `OPENCODE_CONFIG`/XDG dirs under root; pidfile liveness (`kill -0`→`os.kill(pid,0)`); `setsid` server spawn → `subprocess.Popen(start_new_session=True)`; port-in-use curl→`http_ok`; `exec opencode --standalone run` → `os.execvp` after server ready | `status` subcommand is read-only smoke; `--dry-run` prints config/server argv | 230 |
| `tools/agentic/base_fanout.sh` (67) | fan base model over N ports × N runner processes (model not thread-safe) | `tools/agentic/run_all.sh` | `tools.base_fanout` | per-port already-serving probe; `setsid` server spawns with logs; ≤90 s readiness poll per port; slice task file across runners | `--dry-run`; `--stub` (fake http_ok) | 170 |
| `tools/agentic/run_all.sh` (20) | e2e agentic pipeline: validate → oracle → fanout → run.py → sft.py | none | `tools.run_all` | sequential calls, `RUN_BASE` gate, delegates to `base_fanout` module function (not subprocess to a script) | `--dry-run` | 60 |
| `tools/agentic/night_after_training.sh` (161) | wait dense2 train PID exit → GPU-free wait → trajectories until 06:00 → build SFT bin | none | `tools.night_after_training` (flows into supervisor design, section 4) | `/proc/<pid>/cmdline` poll (sleep 20), `free_vram` wait, `timeout --signal=INT --kill-after=60` batch, own XDG homes under `/tmp/opencode`, never signals the training pid | `--dry-run`+`--stub` with fake pid (dead pid → immediate path) | 280 |
| `tools/agentic/generate_batch.sh` (228) | resumable Bonsai trajectory batch, coverage×target, hard wall-clock stop | `tools/run_agent_data_round.sh`, `night_supervisor.sh`, `tools/agentic/report_batch.py` | `tools.generate_batch` | `--until/--target/--label/--workers/--timeout/--guard-pid/--dry-run` surface preserved; passes loop: guard-pid wait (sleep 20), VRAM-free wait, `run.py --runs <computed> --clean --resume` under `timeout --signal=INT --kill-after=60 <left-120>`, 120 s reserve for teacher stop+summary; copied-`run.py` cwd/`PYTHONPATH` handling | `--dry-run` exists (port first); `--stub` with tmp data dir | 380 |
| `tools/run_agent_data_round.sh` (261) | one data round e2e: batch→render→train→eval→probe, hard stop, guard-pid | `night_supervisor.sh` stage 05 | `tools.run_agent_data_round` | 8-step chain incl. delegating to `generate_batch` module fn; `--until/--dry-run` semantics; refuses while guard pid alive (reads `/proc/<pid>/cmdline`) | `--dry-run` exists; `--stub` | 420 |

### Phase 3 — detached supervisors LAST (section 4 cutover protocol)

| script (LOC) | purpose | callers | entry point | logic to port | smoke | est. |
|---|---|---|---|---|---|---:|
| `tools/night_supervisor.sh` (615) | one unattended resumable night chain, hard 11:00 wall; stages 01-wait→02-capture/03-sft/04-batch→05-round→06-report with deps + NEEDS_CARD flags | none (self-contained; calls `run_agent_sft.sh`, `generate_batch.sh`, `run_agent_data_round.sh`) | `tools.night_supervisor` | full state machine: `--dry-run` plan (stage_command table), `--stub/--fail/--root/--deadline/--pretrain-pid`, markers `.done/.failed/.stopped/.skipped` + `summary_numbers`/`collect_summary`/`write_round` (ROUND.md), `card_probe`/`wait_for_card` (pid-dead + `ckpt.step` stable), batch-end=min(07:45 pref, deadline−900 s) | `--dry-run` (existing); `--stub --fail 04-batch --root <tmp>` (existing pattern — must-pass in CI) | 750 |
| `tools/night_supervisor2.sh` (503, untracked) | unattended GPU/CPU queue, hard stop 09:00+03; fixed stages 01-moe-a…05-threeblock-b (1800 s timeouts) + dynamic `night_stages/*` discovery | none (`night_stages/30-multimodal-smoke.sh` is its child) | `tools.night_supervisor2` (share engine with above: one `tools/_supervisor.py` core, two stage tables — do not duplicate the state machine) | `discover_dynamic`, `stage_needs_gpu`, `stage_timeout`, `stage_journal`/`journal_summary`/`journal_peak`, `wait_for_gpu` (free-MiB poll vs deadline), `run_stage` (`timeout -k 30`, effective timeout = min(stage, wall-left)), `write_report`, env overrides (`NIGHT_ROOT/NIGHT_DEADLINE/NIGHT_STAGE_TIMEOUT/NIGHT_FREE_MIB/NIGHT_POLL_SECONDS/NIGHT_STAGES_DIR`) | `--dry-run/--stub/--fail` exist; stub in tmp root is the CI gate | 650 (incl. shared core) |

Both supervisors already implement dry-run/stub; the Python ports must reproduce marker
filenames, `stages.tsv` columns, and log layout byte-for-byte so a chain interrupted
mid-cutover can be resumed by either implementation (section 4).

### CI-only script

| script (LOC) | purpose | callers | entry point | logic to port | smoke | est. |
|---|---|---|---|---|---|---:|
| `tools/file-size.sh` (121) | file-size ratchet over `src/**/*.py` (cap 620 LOC; growth ≤20% over 10-line floor vs baseline) | `Makefile:14`, `.github/workflows/check.yml:65`, `STYLE.md`, `CONTRIBUTING.md`, `tests/test_tooling.py` | `tools.file_size` | baseline TSV read/write (`tools/file-size.baseline` → keep filename or rename with baseline migration in same commit), same violation messages/exit codes | existing `tests/test_tooling.py` synthetic-violation tests, retargeted at the module | 180 |

## 3. Shared replacement for `runs/**/*.sh` launchers

`tools.train_arms` (Phase 1) is the sanctioned pattern for ad-hoc arm sweeps:
repeatable `--arm config:steps`, `--env KEY=VAL`, `--max-free-wait` optional.
Future experiment launchers are Python invocations recorded in the run dir
(`command.json` next to `run.jsonl`), never new `.sh` files — tracked or not.

## 4. Supervisor cutover protocol (Applies to Phase 3, and to any `/tmp/opencode` chain)

1. **Never edit a running script.** If a supervisor/batch/fanout process is alive
   (`ps` shows its argv), the `.sh` file is frozen: no edits, no `chmod`, no moves.
   The replacement is built alongside under a new name.
2. Build the Python version; pass `--dry-run` diff against the shell `--dry-run`
   output (same stage graph, same timeouts, same marker paths) in a temp root.
3. Stub-test in a temp dir: `--stub --fail <stage> --root <tmp>` proves markers,
   resume-skip of `.done` stages, and deadline-stop behavior without GPU.
4. Switch launch **only between stages**: let the current stage finish (or fail),
   then start the Python supervisor with the same `--root`; it must resume from
   existing markers, not restart completed stages. Old `.sh` stays frozen in
   `/tmp/opencode` (copy, never move the original path mid-chain) until the chain ends.
5. Only after the chain's final report is written may the `.sh` be deleted (tracked
   removal in the same commit as the gate flip, section 5).
6. `/tmp/opencode` queued chains (`stack2k`, `stack2k2`, `g1_c_dw/*`) convert as
   `tools.<slug>` modules or `train_arms` invocations **before their next launch**;
   a queued-but-not-started `.sh` may be replaced freely, a started one never.

Current state (2026-12-13): no supervisor/batch/stack process is running, and
`night_supervisor2.sh`'s default deadline (2026-12-12T09:00+03:00) has passed, so
Phase 3 can start from a clean slate — re-verify with `ps` at cutover time regardless.

## 5. CI gate design

One machine-checkable gate, wired into `check.yml` before the test job (and mirrored
in `Makefile`):

```bash
# tracked shell files: must be zero
test "$(git ls-files '*.sh' | wc -l)" = "0"

# shell shebangs on tracked files: must be zero (no allowlist — see below)
git ls-files -z | xargs -0 grep -lE '^#![[:space:]]*/(usr/bin/env[[:space:]]+)?(ba|da|z|k)?sh\b' 2>/dev/null | tee /dev/stderr; test ! -s /dev/stderr

# local (untracked) scripts under tools/ and deploy/: must be zero outside .venv/runs
test -z "$(find tools deploy -name '*.sh' -print -quit)"
```

Plus the Python smoke suite: `tests/test_no_shell.py` — parametrized `--dry-run`
(exit 0, plan mentions every stage/arm) and `--stub` (tmp root, markers present,
forced-fail stage yields `.failed` + nonzero exit) for every `tools.<slug>` module;
`tests/test_tooling.py` retargeted from `tools/file-size.sh` to `tools.file_size`.
**No allowlist.** No tracked script genuinely cannot convert: the hardest cases are
shell idioms with direct Python equivalents (process waits → `os.kill(pid,0)`/`/proc`
reads, `curl -sf` → `urllib`, `timeout --signal=INT --kill-after` → `Popen` escalation,
`setsid` → `start_new_session=True`, `sed -i` → atomic read/rewrite, `nvidia-smi`
parsing → the same query via subprocess). If a future script claims an exception, it
must be named here with justification before the gate gains any exemption mechanism.

Cost roll-up (estimates, Python LOC to write, incl. tests where noted):

| phase | shell LOC retired | Python est. | content |
|---|---:|---:|---|
| 0 | 0 | ~450 | `_orchestrate.py` helpers + `test_no_shell.py` harness |
| 1 | ~850 (incl. untracked stage) | ~500 | tiny wrappers + `train_arms` + `cont_probe_watch` + `file_size` |
| 2 | ~1830 | ~2100 | chains, fanout, generate_batch, data round |
| 3 | 1118 | ~1400 | both supervisors (shared core) + cutover stub tests |
| **total** | **3798 tracked+untracked** (`runs/` 772 excluded by policy) | **~4450** | one-time; deletes 26 files |

## 6. systemd — example text only, user installs personally

**Agents never create, install, enable, or `daemon-reload` units.** The texts below
are documentation for the user to install by hand if they wish
(`cp` into `~/.config/systemd/user/`, then the user runs
`systemctl --user daemon-reload` and `enable --now` themselves).

**Recommendation: the night supervisor does not need systemd.** It is a one-night,
deadline-bound, resumable state machine whose state lives in marker files; detached
launch (`setsid python -m dormouse_train.tools.night_supervisor2 --root … >>log 2>&1 &`,
exactly how the shell version runs today) plus markers already gives resumability,
and a service manager's restart policy fights the hard-wall semantics (a restarted
unit must re-derive "which stages are done" from markers anyway, while `OnFailure=`
pagings and journald plumbing add failure modes a `<root>/supervisor.log` does not).
Use systemd only where it is genuinely the right tool: the periodic **health timer**
(the existing `dormouse-health.sh` header already assumes it).

Example health timer (user-installed; points at the existing CLI, no wrapper script):

```ini
# ~/.config/systemd/user/dormouse-health.service  (EXAMPLE TEXT — user installs personally)
[Unit]
Description=Dormouse training journal health check

[Service]
Type=oneshot
WorkingDirectory=/home/sehaxe/dormouse2/train
ExecStart=/home/sehaxe/dormouse2/train/.venv/bin/python -m dormouse_train.cli health --dir /home/sehaxe/dormouse2/train/runs/tsct_scratch --max-age 900
```

```ini
# ~/.config/systemd/user/dormouse-health.timer  (EXAMPLE TEXT — user installs personally)
[Unit]
Description=Run dormouse health check every 5 minutes

[Timer]
OnBootSec=2min
OnUnitActiveSec=5min
Unit=dormouse-health.service

[Install]
WantedBy=timers.target
```

Scripts that stop/start **pre-existing user units** (`night_sft.sh`,
`sft_then_resume.sh`, `switch_to_v2mix.sh` → `dormouse-flagship-loop2`,
`dormouse-v2mix-loop2`): the Python ports keep calling
`systemctl --user stop|start|is-active <unit>` via subprocess argv (real mode only,
stub mode records the call) — they never create the unit files. The units' existence
and contents remain the user's responsibility (referenced in `configs/README.md:18-19`).

## 7. Hazards found during inventory

- **Stale hardcoded guard PID 1905152** in `generate_batch.sh`, `run_chat_sft.sh`,
  `run_agent_sft.sh`, `run_agent_data_round.sh` (default): if that PID is now an
  unrelated process, the refusal logic misfires. Ports must require explicit
  `--guard-pid` (no magic default) or verify `/proc/<pid>/cmdline` matches train.
- **Destructive defaults**: `build_sft_v3.sh` `rm -rf $OUT`; `loop_ab*`/`depth_3seed`
  `rm -rf runs/...`. Ports keep the semantics but refuse paths outside the repo root
  or a `--root` sandbox.
- **`sed -i` on a tracked config** in `switch_to_v2mix.sh` (bytes_per_token rewrite):
  port as atomic rewrite with backup; never in-place truncate.
- **Supervisor2 dynamic stages execute `bash -c "$cmd"`** and `night_stages/*.sh`:
  ports must register stages as argv lists / Python module functions — no `shell=True`,
  no string commands. This is the one place a naive transliteration would import a
  shell injection surface.
- **`systemctl --user stop` of the flagship unit** mid-chain (3 scripts): a failed
  later stage can leave pretraining stopped. Ports preserve the current
  stop→work→start sequencing and the report-file trail, and stub mode must never
  issue real systemctl calls.
- **Detached server sprawl** (`base_fanout.sh`, `local_lo.sh`): `setsid` children on
  fixed ports (8124+, local_lo port) with pidfile/curl probes. Ports keep probe-first
  (already-serving → reuse) and pidfile discipline; two concurrent fans are still a
  port-collision hazard, unchanged from today.
- **Hardcoded absolute paths** (`/home/sehaxe/dormouse2/train`,
  `/home/sehaxe/lo-logs`, `/tmp/opencode/...` logs in many scripts): ports derive
  roots from `__file__`/env overrides; `/tmp/opencode` log paths become `--log-dir`
  defaults, not constants.

## 8. Unknowns

- `/tmp/opencode/posttrain_0700.sh`: not found 2026-12-13 (see 1.4) — confirm
  whether it was deleted, renamed, or lives under another temp root before Phase 3.
- Whether `night_supervisor.sh` (dated chain, deadline 11:00) left state under its
  default root that `night_supervisor2` must resume from, or is fully superseded —
  check its root's marker dir before deleting the script.
- Contents of the two `/tmp/opencode/*-check/` copies vs HEAD (assumed duplicates;
  not diffed — cheap-reads scope).
- `app` repo's 3 `.sh` and `wt-v3`'s mirrored set are out of scope here; each repo
  needs its own NO-SHELL pass (same convention applies).

## 9. Phase 0 implementation (2026-12-13, helpers + harness only)

No `.sh` file was edited, deleted, or moved in this phase; no process was
launched except CPU test children (`sys.executable -c` fakes in tmp dirs).
Tracked `.sh` count is unchanged at 24.

Files created:

| file | LOC | contents |
|---|---:|---|
| `src/dormouse_train/tools/_orchestrate.py` | 614 | shared helpers + staged-chain runner (actual path: repo root is `train/`, package `dormouse_train.tools`, exactly as sec. 0 specifies) |
| `tests/test_no_shell.py` | 449 | helper unit tests, stub-chain proof, per-module smoke parametrization, zero-.sh gate ratchet |

Helper API (`dormouse_train.tools._orchestrate`):

- Roots/env: `repo_root()`, `merged_env(extra, root=...)` (`PYTHONPATH`
  prefix `src:../core/src:../dormouse-kernels/src` derived from `__file__`;
  the standalone `derived_pythonpath` was folded into `merged_env` to fit
  the 620-LOC file cap).
- Deadlines: `deadline_epoch(spec, now=...)` (epoch / `now` / HH:MM
  next-occurrence per `night_supervisor.sh:110-114` / ISO),
  `deadline_cut(stage_timeout, deadline)`, `effective_timeout(...)`
  (min(stage, wall-left) clamped >= 1 s, `night_supervisor2.sh:409-413`).
- GPU/claim: `gpu_free_mib(index)` (same `memory.free` CSV nounits query,
  `night_supervisor2.sh:342-348`), `parse_gpu_free_mib(text, index)`,
  `card_probe(claim_path)` (LOCK_EX|LOCK_NB dropped at once, :318-340),
  `wait_gpu_free(threshold_mib, deadline=..., poll_seconds=..., index=...,
  claim_path=..., free_fn=/clock=/sleep=/log=...)` (:351-368; unknown free
  reading counts as usable, :361). Injection points live here, not on
  `run_chain`.
- Probes: `http_ok(url, timeout=2)`, `pid_alive(pid)`,
  `wait_pid_dead(pid, poll_seconds=..., deadline=...)`,
  `wait_ckpt_step_stable(path, quiet_s, pid=..., deadline=...)`
  (`night_supervisor.sh:264-313` semantics).
- Execution: `run_logged(argv, env=..., timeout=..., log=..., cwd=...,
  kill_after=60)` — argv lists only (a string argv raises `TypeError`),
  timestamped log header, terminate+grace+kill escalation, rc 124 on
  timeout (:440), signal deaths as 128+signum.
- Markers: `marker_path(root, id, kind)`, `stage_state(root, id)`,
  `write_marker(root, id, kind, started=..., ended=..., rc=..., wall=...,
  reason=...)` — supervisor2 layout `markers/<id>.done|.failed|.stopped`
  (:208-219 body format, other kinds removed) plus a `stages.tsv` row
  appended per marker (sec. 0 addition; neither supervisor writes
  `stages.tsv` today — Phase 3 must either adopt these columns or drop
  them before claiming byte-compat).
- Journal hooks (minimal): `journal_peak(path)`, `journal_summary(path,
  label)` (port of :221-261, never raises). No REPORT.md/ROUND.md writer
  yet — that stays with the Phase 3 supervisor core.
- Chain: `Stage(id, argv, timeout=1800, needs_gpu=False, env=None,
  journal=None, title="")`, `StageResult`, `ChainResult` (`.states`,
  `.exit_code`, `.stopped`, `.planned`), `format_plan(stages, root,
  deadline)`, `run_chain(stages, root, deadline=None, stub=False,
  fail_stage_ids=(), dry_run=False, free_mib=8192, poll_seconds=60,
  gpu_index=None, claim_path=None, kill_after=60, on_stage=None)`.
  Semantics: `.done` skipped (resume, :377-381); failure/timeout writes
  `.failed` and the chain continues, exit 1 iff any stage failed
  (:439-448, :497-503); at/after the deadline the current and every
  still-pending later stage get `.stopped` (:384-390, :464-469), exit 0
  for a pure deadline stop. Stub mode runs no child, logs the argv, rc=1
  for fail ids matched exactly or by numeric prefix, skips the GPU wait
  (:392, :418-423). `dry_run` writes nothing. `run_chain` uses real
  `time.time`/`gpu_free_mib` (no clock/free injection); fake readings are
  injected at `wait_gpu_free` level in tests.

Stub proof (all in `tests/test_no_shell.py`, tmp dirs, `sys.executable`
fakes): 3-stage chain with the middle stage exiting 3 → states
done/failed/done, third stage still ran, `.failed` marker carries
`rc=3` + reason, exit 1; resume re-run skips the `.done` stage counter
(stays 1) and reruns the failed one (counter 2); past deadline → all
three `.stopped`, no stage executed, exit 0; per-stage timeout 0.5 s
against a 30 s sleeper → rc 124 `.failed`, next stage still runs; stub
mode records argv and forces the named stage to fail without executing
anything; dry-run writes nothing.

Gate-test ratchet choice: `test_zero_tracked_shell_files` asserts
`git ls-files '*.sh'` is a subset of the sec. 1.1 manifest (24 files,
ceiling `EXPECTED_CURRENT_SH_COUNT = 24`) and finally empty, and is
marked `@pytest.mark.xfail(strict=True, reason="NO-SHELL migration in
progress")`. The suite stays green (xfail) while the count ratchets
down; a new tracked `.sh` outside the manifest fails the inner asserts;
at count 0 the strict xfail flips to a failure, forcing the marker
removal and sec. 5 gate flip in the same commit. Per-module smoke tests
(`--dry-run`/`--stub` over the 22 slugs below) xfail individually until
each Phase 1-3 module lands, then run for real.

Phase 0 result: `19 passed, 45 xfailed` in `tests/test_no_shell.py`
(44 module smokes + 1 gate xfailed); `ruff check` + `ruff format --check`
clean and `mypy` clean on both new files; existing `test_tooling.py` +
`test_gpulock.py` untouched and green (15 passed). Helper is 614 LOC
against the 620 cap (doc estimate was ~350 for a thinner helper set; the
full sec. 0 list plus the chain runner is what fits).

Remaining Phase 1 entry points are unchanged from sec. 2: `build_sft_v3`,
`tag_release`, `train_arms` (absorbs `loop_ab`, `loop_ab2`, `depth_3seed`,
`loop_depth_sweep`), `cont_probe_watch`, `multimodal_smoke`, and
`file_size` (CI-only, Phase 1 per cost roll-up); `deploy/dormouse-health.sh`
still deletes its wrapper with no new module. Phase 2/3 slugs are likewise
unchanged; their smoke entries already exist above as xfails.

## 10. Phase 0 debugger fixes F1-F6 (2026-12-13)

Source reports: `research/NOSHELL-P0-DEBUGGER-A.md` (semantics),
`research/NOSHELL-P0-DEBUGGER-B.md` (scope/ratchet). Files touched only:
`src/dormouse_train/tools/_orchestrate.py` (619 LOC, inside the 620 cap)
and `tests/test_no_shell.py` (581 LOC). No `.sh` touched; tracked count
still 24, `git diff -- '*.sh'` empty.

| fix | change (file:line) | test |
|---|---|---|
| F1 spawn rc127 | `run_logged` catches `OSError` from `Popen`, logs `spawn failed: ...`, returns 127 (`_orchestrate.py:271-283`); chain then writes `.failed` + TSV row and continues, exit 1 via ANY_FAILED | `test_missing_executable_rc127_chain_continues` (`test_no_shell.py:473`): missing binary stage failed/127, next stage ran, rows `[01-missing, 02-ok]` |
| F2 atomic marker + guarded TSV | `write_marker` unlinks other kinds, writes `<name>.tmp` in the marker dir, `os.replace` commits (`_orchestrate.py:330-339`); TSV header+append wrapped in `try/except OSError: pass` after the commit (`:340-351`), marker is source of truth | `test_write_marker_atomic_replace` (`:490`, spies `os.replace`: 1 call, tmp in marker dir, none left); `test_tsv_failure_does_not_abort_chain` (`:511`, `stages.tsv` is a directory → chain completes, resume still skips) |
| F2 resume-skip rows | chosen semantics: resume-skips write NO `stages.tsv` row; state is derived from markers (`stage_state`), TSV records executions only (stated in `write_marker` docstring `:323-326`) | `test_resume_skips_done_reruns_failed` now asserts TSV ids `[01-ok, 02-bad, 02-bad]` across both runs |
| F3 env default | `run_logged` always passes `env=merged_env(env)` (`_orchestrate.py:276`), so `env=None` gets inherited env + derived PYTHONPATH prepend; explicit entries apply verbatim on top (explicit `PYTHONPATH` replaces derived). Docstring (`:252-258`) states sup2 derived no PYTHONPATH (it used `.venv/bin/python`) and that applying it by default is intentional, not silent | `test_run_logged_env_precedence` (`:194`): default child environ `PYTHONPATH` first entry is `<repo>/src`; explicit `{"PYTHONPATH": "/explicit-nos", "NOS_MARK": "yes"}` arrives verbatim. Asserted on environ, not `sys.path`, because the venv editable `.pth` puts `src` on `sys.path` regardless |
| F4 ratchet hoist | hard test `test_tracked_sh_matches_manifest_exactly` (`test_no_shell.py:150`) asserts count == manifest count == 24 and set equality — fails hard on any new `.sh` or drift either way. Zero gate `test_zero_tracked_shell_files` (`:158`) keeps only `tracked == []` under strict xfail (XPASS-fail at 0 still forces marker removal) | counts below |
| F5 parser + grace | `parse_gpu_free_mib` strict `int()` parse, negative → None (`_orchestrate.py:97-108`): `8192 MiB`, `N/A`, `8192.9`, `-5`, `8192,1024` all None (folded into `test_parse_gpu_free_mib`). `wait_gpu_free`: None is NOT usable (`:162`, deliberate divergence from sup2 `:361` empty-usable, stated in docstring). Grace aligned to sup2: `DEFAULT_KILL_AFTER_S = 30.0` (`:26`, replaces the sec. 0 `60` port) | `test_wait_gpu_free_none_is_not_free` (`:325`); grace asserted in `test_run_logged_timeout_kill` |
| F6 child-death asserts | timeout tests record the child pid before sleeping and assert `pid_alive(pid) is False` after rc124 | strengthened `test_run_logged_timeout_kill` (`:220`) + new `test_run_logged_timeout_kills_sigterm_ignoring_child` (`:239`, SIGTERM-IGN child killed via grace→kill, rc124, pid dead) |

LOC trims to stay under the 620 cap while adding F1/F2 code: merged
`pid_alive` OSError branches, compact `gpu_free_mib` return, trimmed
`wait_ckpt_step_stable`/`run_chain` docstrings (also fixes a dangling
line left in the `run_chain` docstring), single-string `format_plan`
head, TSV header inlined (no `_TSV_HEADER` constant), `Stage` argv
validation via a `bad_argv` flag.

Verification (threads<=2): `26 passed, 45 xfailed` in
`tests/test_no_shell.py`, vs Phase 0 baseline `19 passed, 45 xfailed`.
Delta +7 passed = 7 new tests (F1, F2-atomic, F2-TSV, F3, F4-hard,
F5-none, F6-SIGTERM); xfailed unchanged at 45 (44 module smokes + zero
gate). Strengthened existing tests (timeout pid-death, resume TSV rows,
parser garbage) add no count. Stub chain proof unchanged and green
(done/failed/done + resume). `ruff check` + `ruff format --check` clean,
`mypy` clean on `_orchestrate.py`. Grep for `shell=True`/`os.system`/
`os.popen` in `_orchestrate.py`: zero hits.
